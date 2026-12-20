"""
hpqtc_sim.py -- flow-level / packet-handshake Monte Carlo simulator for HPQTC.

Replaces the non-functional ns-3 scenario. Every cost parameter below is taken
from a published measurement (source in the comment) or is an explicit,
labelled assumption that the sensitivity experiment varies.

Model summary
  * N nodes uniform in a square at constant density, border router (node 0) in
    the centre.  Tiers: 30 % HIGH (Cortex-A8 class, line powered), 50 % MEDIUM
    (Cortex-M4 @168 MHz), 20 % LOW (ATmega128L @7.37 MHz).
  * IEEE 802.15.4 2.4 GHz O-QPSK, 250 kb/s, log-distance path loss with static
    log-normal shadowing plus per-epoch fading; BER from the 802.15.4 O-QPSK
    expression; PRR = (1-BER)^(8*bytes).
  * Unslotted CSMA/CA (macMinBE 3, macMaxBE 5, 4 backoffs), 3 MAC retries,
    6LoWPAN fragmentation (RFC 4944), reassembly timeout 5 s, 3 end-to-end
    message retries per handshake message.
  * RPL DODAG rebuilt every epoch, MRHOF (ETX, hysteresis 1.5) or the HPQTC
    PQC-aware OF (Eqs. 8-11, hysteresis 1.5*w1).
  * Handshakes (HELLO, HELLO_ACK, KEY_INIT, KEY_RESP, KEY_CONFIRM) are
    simulated frame by frame; data traffic is evaluated per epoch at flow level
    (per-hop success, M/M/1/K queues, waiting for link keys).
"""
import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import csr_matrix
from math import comb

# ---------------------------------------------------------------- platforms
# cycles per operation
M4 = dict(  # Cortex-M4.  ML-KEM: pqm4 benchmarks.md, m4fspeed (AVG).
    k512_kg=392423, k512_enc=390881, k512_dec=428167,
    k768_kg=642096, k768_enc=658754, k768_dec=707827,
    # P-256: Emill/P256-Cortex-M4 README (nRF52840, Cortex-M4F)
    ec_kg=327000, ec_ss=906000, sig=375000, ver=976000)
SIG_RATIO = M4['sig'] / M4['ec_kg']      # 1.147
VER_RATIO = M4['ver'] / M4['ec_ss']      # 1.077
A8 = dict(  # Cortex-A8 @1 GHz, eBACS supercop (bblack), medians
    k512_kg=542792, k512_enc=690458, k512_dec=864792,
    k768_kg=934917, k768_enc=1138500, k768_dec=1366583,
    ec_kg=1258271, ec_ss=4288562)
A8['sig'] = A8['ec_kg'] * SIG_RATIO      # assumption: same ratio as on M4
A8['ver'] = A8['ec_ss'] * VER_RATIO
AVR_P256_SS = 20.98e6                    # Park et al. 2020, ATmega128, P-256 scalar mult
AVR_KYBER512_TOTAL = 18.282e6            # Dong et al. 2026 (TCHES): Kyber-512 KeyGen+Encaps+Decaps on 8-bit AVR


def avr_cycles(kappa_kem=1.0):
    """AVR cycle counts.  P-256 ss is measured (Park et al. 2020); everything
    else is the M4 count scaled by kappa = AVR/M4 cycle ratio of the P-256
    scalar multiplication (assumption, varied in the sensitivity runs)."""
    kappa = AVR_P256_SS / M4['ec_ss']
    c = {k: v * kappa for k, v in M4.items()}
    # ML-KEM: keep the Cortex-M4 split between operations, but scale the
    # ML-KEM-512 total to the AVR measurement of Dong et al. (2026); kappa_kem
    # multiplies this calibrated value in the sensitivity runs.
    k512 = (M4['k512_kg'] + M4['k512_enc'] + M4['k512_dec']) * kappa
    cal = AVR_KYBER512_TOTAL / k512
    for k in list(c):
        if k.startswith('k'):
            c[k] *= cal * kappa_kem
    c['ec_ss'] = AVR_P256_SS
    return c


def platforms(kappa_kem=1.0, p_scale=1.0):
    return {
        0: dict(name='HIGH', f=1.0e9, P=1.0 * p_scale, cyc=A8),        # P: assumption
        1: dict(name='MED', f=168e6, P=0.132 * p_scale, cyc=M4),       # 40 mA @3.3 V
        2: dict(name='LOW', f=7.3728e6, P=0.024 * p_scale, cyc=avr_cycles(kappa_kem)),  # 8 mA @3 V
    }

# ---------------------------------------------------------------- radio / MAC
BYTE_T = 32e-6            # 250 kb/s
PHY_OH = 6                # preamble+SFD+len
MAC_OH = 11               # FCF(2)+seq(1)+PAN(2)+dst(2)+src(2)+FCS(2)
IPHC_OH = 10              # IPHC + UDP NHC
FRAG1_OH, FRAGN_OH = 4, 5
MAX_PSDU = 127
ACK_BYTES = 5 + PHY_OH
UNIT_BO = 320e-6
CCA_T = 128e-6
TURN_T = 192e-6
ACK_WAIT = 864e-6
MAX_RETRIES = 3
MAX_BO = 4
P_TX = 17.4e-3 * 3.0      # CC2420 0 dBm
P_RX = 18.8e-3 * 3.0
IDLE_DUTY = 0.01          # assumption: 1 % listen duty cycle (same for all schemes)
RDC_WAKEUP = 0.125        # ContikiMAC-style channel check interval (8 Hz); 0 = always-on radio
RDC_GUARD = 0.004         # phase-locked sender wakes this long before the receiver's check
REASM_TIMEOUT = 5.0
MSG_RETRIES = 3

PT_DBM, PL0, NEXP, NOISE_DBM = 0.0, 40.0, 3.3, -100.0
SIG_SHADOW, SIG_FADE = 4.0, 1.5


def ber_oqpsk(sinr_lin):
    s = np.zeros_like(sinr_lin, dtype=float)
    for k in range(2, 17):
        s += (-1) ** k * comb(16, k) * np.exp(20.0 * sinr_lin * (1.0 / k - 1.0))
    return np.clip((8.0 / 15.0) * (1.0 / 16.0) * s, 0.0, 0.5)


_SNR_GRID = np.arange(-15.0, 40.0, 0.02)
_BER_GRID = ber_oqpsk(10 ** (_SNR_GRID / 10.0))
_PRR_TAB = {}


def prr(snr_db, nbytes):
    """packet reception ratio of a frame of nbytes PSDU (table lookup of the
    802.15.4 O-QPSK BER expression)"""
    tab = _PRR_TAB.get(nbytes)
    if tab is None:
        tab = (1.0 - _BER_GRID) ** (8 * (nbytes + PHY_OH))
        _PRR_TAB[nbytes] = tab
    return np.interp(snr_db, _SNR_GRID, tab)


def fragments(payload):
    """frame sizes (PSDU bytes) for an application payload"""
    if payload + MAC_OH + IPHC_OH <= MAX_PSDU:
        return [payload + MAC_OH + IPHC_OH]
    first = 96
    sizes = [first + MAC_OH + FRAG1_OH + IPHC_OH]
    rem = payload - first
    while rem > 0:
        chunk = min(104, rem)
        sizes.append(chunk + MAC_OH + FRAGN_OH)
        rem -= chunk
    return sizes

# ---------------------------------------------------------------- crypto sizes
PK = {512: 800, 768: 1184}
CT = {512: 768, 768: 1088}
ECPUB, SIGB, MACB, HELLO = 33, 64, 16, 29
DATA_PAYLOAD = 50 + 12 + 16            # reading + GCM nonce + tag

W_OF = (0.4, 0.3, 0.2, 0.1)   # Eq. (5) weights w1..w4
SCHEMES = ['ECDH', 'MLKEM512', 'StaticHybrid', 'HPQTC', 'HPQTC-policy', 'Hybrid+OF', 'HPQTC-KEM', 'Hybrid+WD']
# (uses_ecdh, kem rule, OF, detection)
SCHEME_CFG = {
    'ECDH':         dict(ecdh=True,  kem='none',   of='mrhof', det=False),
    'MLKEM512':     dict(ecdh=False, kem='512',    of='mrhof', det=False),
    'StaticHybrid': dict(ecdh=True,  kem='512',    of='mrhof', det=False),
    'HPQTC':        dict(ecdh=True,  kem='tier',   of='pqc',   det=True),
    'HPQTC-policy': dict(ecdh=True,  kem='tier',   of='mrhof', det=False),
    'Hybrid+OF':    dict(ecdh=True,  kem='512',    of='pqc',   det=True),
    'HPQTC-KEM':    dict(ecdh=True,  kem='tierkem', of='pqc',  det=True),   # LOW links: ML-KEM-512 only
    'Hybrid+WD':    dict(ecdh=True,  kem='512',    of='mrhof', det=True),   # static hybrid + watchdog
}
TIER_KEM = {0: 768, 1: 512, 2: 0}


def link_cfg(scheme, tc, tp):
    """(ML-KEM level or 0, ECDH used?) for a link between tiers tc and tp"""
    cfg = SCHEME_CFG[scheme]
    rule = cfg['kem']
    if rule == 'none':
        return 0, True
    if rule == '512':
        return 512, cfg['ecdh']
    t = max(tc, tp)                    # weaker of the two tiers (0 = strongest)
    if rule == 'tierkem' and t == 2:
        return 512, False              # LOW links: ML-KEM-512 alone, no ECDH
    return TIER_KEM[t], cfg['ecdh']


def link_kem(scheme, tc, tp):
    return link_cfg(scheme, tc, tp)[0]


def hs_compute(plat, tier, kem, ecdh, role):
    """CPU cycles of one side of the handshake.
    child: returns (cycles before KEY_INIT, cycles after KEY_RESP)
    parent: returns (cycles between KEY_INIT and KEY_RESP, 0)"""
    c = plat[tier]['cyc']
    if role == 'child':
        pre = c['sig'] + (c['ec_kg'] if ecdh else 0) + (c[f'k{kem}_kg'] if kem else 0)
        post = c['ver'] + (c['ec_ss'] if ecdh else 0) + (c[f'k{kem}_dec'] if kem else 0)
        return pre, post
    mid = c['ver'] + c['sig'] + ((c['ec_kg'] + c['ec_ss']) if ecdh else 0) + (c[f'k{kem}_enc'] if kem else 0)
    return mid, 0


def hs_messages(kem, ecdh):
    e = ECPUB if ecdh else 0
    init = 1 + e + (PK[kem] if kem else 0) + SIGB
    resp = 1 + e + (CT[kem] if kem else 0) + SIGB + MACB
    return [('c', HELLO), ('p', HELLO), ('c', init), ('p', resp), ('c', 1 + MACB)]


class Sim:
    def __init__(self, n=200, scheme='HPQTC', mobility='static', load=0.1,
                 duration=3600.0, warmup=300.0, seed=1, mal_frac=0.0,
                 mal_drop=1.0, key_life=900.0, kappa_kem=1.0, p_scale=1.0,
                 epoch=None, density=800.0, tiers=(0.3, 0.5, 0.2), record_hs=True,
                 of_hyst_rel=None, rdc_wakeup=RDC_WAKEUP, of_w=W_OF):
        self.n, self.scheme, self.mob, self.load = n, scheme, mobility, load
        self.cfg = SCHEME_CFG[scheme]
        self.T, self.W = duration, warmup
        self.dt = epoch if epoch else (30.0 if mobility == 'static' else 10.0)
        self.key_life = key_life
        self.rdc = rdc_wakeup
        self.w_of = tuple(of_w)
        self.plat = platforms(kappa_kem, p_scale)
        sid = SCHEMES.index(scheme)
        mid = ['static', 'rwp', 'event'].index(mobility)
        # common random numbers: topology/mobility/shadowing shared by schemes
        self.rt = np.random.default_rng([seed, n, mid, int(mal_frac * 100), 7])
        self.rm = np.random.default_rng([seed, n, mid, int(mal_frac * 100), 11 + sid])
        side = np.sqrt(n * density)
        self.side = side
        pos = self.rt.uniform(0, side, (n, 2))
        pos[0] = side / 2
        self.pos = pos
        tier = self.rt.choice(3, size=n, p=list(tiers))
        tier[0] = 0
        self.tier = tier
        sh = self.rt.normal(0, SIG_SHADOW, (n, n))
        self.shadow = np.triu(sh, 1) + np.triu(sh, 1).T
        # malicious nodes (never root), chosen among non-root
        nm = int(round(mal_frac * n))
        self.mal = np.zeros(n, bool)
        if nm:
            self.mal[self.rt.choice(np.arange(1, n), nm, replace=False)] = True
        self.mal_drop = mal_drop
        # mobility state
        self.mobile = np.zeros(n, bool)
        if mobility != 'static':
            m = self.rt.random(n) < 0.30
            m[0] = False
            self.mobile = m
        self.dest = pos.copy()
        self.speed = np.zeros(n)
        self.pause = np.zeros(n)
        if mobility == 'rwp':
            self.dest[self.mobile] = self.rt.uniform(0, side, (self.mobile.sum(), 2))
            self.speed[self.mobile] = self.rt.uniform(1, 5, self.mobile.sum())
        self.events = []
        if mobility == 'event':
            for te in (600.0, 1500.0, 2400.0):
                self.events.append((te, self.rt.uniform(0.2 * side, 0.8 * side, 2)))
        self.record_hs = record_hs
        self.of_hyst_rel = of_hyst_rel   # pilot variant: relative hysteresis

    # ------------------------------------------------------------ mobility
    def move(self, t):
        dt = self.dt
        if self.mob == 'rwp':
            for i in np.where(self.mobile)[0]:
                if self.pause[i] > 0:
                    self.pause[i] -= dt
                    continue
                d = self.dest[i] - self.pos[i]
                dist = np.hypot(*d)
                step = self.speed[i] * dt
                if step >= dist:
                    self.pos[i] = self.dest[i]
                    self.dest[i] = self.rt.uniform(0, self.side, 2)
                    self.speed[i] = self.rt.uniform(1, 5)
                    self.pause[i] = self.rt.uniform(10, 30)
                else:
                    self.pos[i] += d / dist * step
        elif self.mob == 'event':
            for te, loc in self.events:
                if te <= t < te + dt:
                    near = np.hypot(*(self.pos - loc).T) < 200
                    sel = near & self.mobile
                    self.dest[sel] = loc + self.rt.normal(0, 15, (sel.sum(), 2))
                    self.speed[sel] = self.rt.uniform(2, 10, sel.sum())
                    self.pause[sel] = 60.0     # active movement window
            act = self.pause > 0
            for i in np.where(act)[0]:
                d = self.dest[i] - self.pos[i]
                dist = np.hypot(*d)
                step = self.speed[i] * dt
                self.pos[i] = self.dest[i] if step >= dist else self.pos[i] + d / max(dist, 1e-9) * step
                self.pause[i] -= dt

    # ------------------------------------------------------------ links
    def links(self):
        d = np.hypot(*(self.pos[:, None, :] - self.pos[None, :, :]).transpose(2, 0, 1))
        d = np.maximum(d, 1.0)
        fade = self.rt.normal(0, SIG_FADE, d.shape)
        snr = PT_DBM - (PL0 + 10 * NEXP * np.log10(d) + self.shadow + fade) - NOISE_DBM
        np.fill_diagonal(snr, -50)
        self.snr = snr
        self.prr_data = prr(snr, fragments(DATA_PAYLOAD)[0])
        self.prr_ack = prr(snr, 5)
        etx = 1.0 / np.maximum(self.prr_data * self.prr_ack.T, 1e-9)
        etx[etx > 5.0] = np.inf
        np.fill_diagonal(etx, np.inf)
        self.etx = etx
        self.sense = snr > -3.0            # carrier-sense / interference range

    # ------------------------------------------------------------ handshake
    def frame(self, i, j, nbytes, busy_i, pc_j):
        """one frame i->j with CSMA/CA and MAC retries.
        returns ok, elapsed time, energy at i, energy at j, transmissions"""
        rng = self.rm
        p = float(prr(self.snr[i, j], nbytes))
        pa = float(self.prr_ack[j, i])
        t = ei = ej = 0.0
        air = (nbytes + PHY_OH) * BYTE_T
        ack_air = ACK_BYTES * BYTE_T
        ntx = 0
        for attempt in range(MAX_RETRIES + 1):
            be, nb = 3, 0
            sent = False
            while True:
                t += rng.integers(0, 2 ** be) * UNIT_BO + CCA_T
                ei += CCA_T * P_RX
                if rng.random() < busy_i:
                    nb += 1
                    be = min(be + 1, 5)
                    if nb > MAX_BO:
                        break
                    continue
                sent = True
                break
            if not sent:
                continue                      # channel-access failure counts as an attempt
            ntx += 1
            t += air
            ei += air * P_TX
            ej += air * P_RX
            if rng.random() < p * (1 - pc_j):
                t += TURN_T + ack_air
                ei += (TURN_T + ack_air) * P_RX
                ej += ack_air * P_TX
                if rng.random() < pa:
                    return True, t, ei, ej, ntx
            else:
                t += ACK_WAIT
                ei += ACK_WAIT * P_RX
        return False, t, ei, ej, ntx

    def handshake(self, c, p, busy, pc):
        kem, ecdh = link_cfg(self.scheme, self.tier[c], self.tier[p])
        pc_c, pc_p = self.plat[self.tier[c]], self.plat[self.tier[p]]
        pre, post = hs_compute(self.plat, self.tier[c], kem, ecdh, 'child')
        mid, _ = hs_compute(self.plat, self.tier[p], kem, ecdh, 'parent')
        E = {c: (pre + post) / pc_c['f'] * pc_c['P'], p: mid / pc_p['f'] * pc_p['P']}
        cpu = {2: pre / pc_c['f'], 3: mid / pc_p['f'], 4: post / pc_c['f']}
        T = 0.0
        nfr = nbytes = 0
        for k, (who, size) in enumerate(hs_messages(kem, ecdh)):
            T += cpu.get(k, 0.0)
            s, r = (c, p) if who == 'c' else (p, c)
            frs = fragments(size)
            ok_msg = False
            for attempt in range(MSG_RETRIES):
                ok_all = True
                if self.rdc > 0:               # wait for the receiver's next channel check
                    T += self.rm.uniform(0, self.rdc)
                    E[s] += RDC_GUARD * P_TX
                for fb in frs:
                    ok, tf, ei, ej, ntx = self.frame(s, r, fb, busy[s], pc[r])
                    T += tf
                    E[s] += ei
                    E[r] += ej
                    nfr += ntx
                    nbytes += fb * ntx
                    if not ok:
                        ok_all = False
                        break
                if ok_all:
                    ok_msg = True
                    break
                T += REASM_TIMEOUT if len(frs) > 1 else 1.0
            if not ok_msg:
                return False, T, E, kem, nfr, nbytes
        return True, T, E, kem, nfr, nbytes

    # ------------------------------------------------------------ DODAG
    def node_pqc_cost(self):
        """per-node handshake latency/energy when acting as parent (OF inputs, Eqs. 6-8)"""
        lat = np.zeros(self.n)
        en = np.zeros(self.n)
        for i in range(self.n):
            kem, ec = link_cfg(self.scheme, 1, self.tier[i])
            mid, _ = hs_compute(self.plat, self.tier[i], kem, ec, 'parent')
            pl = self.plat[self.tier[i]]
            tx = sum(sum(fragments(s)) + PHY_OH * len(fragments(s)) for _, s in hs_messages(kem, ec)) * BYTE_T
            lat[i] = mid / pl['f'] + tx + 2.5 * self.rdc
            en[i] = 0.0 if self.tier[i] == 0 else mid / pl['f'] * pl['P']
        ln = (lat - lat.min()) / max(lat.max() - lat.min(), 1e-12)
        enn = (en - en.min()) / max(en.max() - en.min(), 1e-12)
        return ln, enn

    def dodag(self, parent, blacklist):
        n = self.n
        etx = self.etx.copy()
        for i in range(n):
            if blacklist[i]:
                etx[i, list(blacklist[i])] = np.inf
        if self.cfg['of'] == 'mrhof':
            cost = etx
            hyst = 1.5                         # RFC 6719 PARENT_SWITCH_THRESHOLD (ETX units)
            adv_min = 1.0
        else:
            w = self.w_of
            cost = w[0] * etx + w[1] * self.ln[None, :] + w[2] * self.enn[None, :] + w[3]
            hyst = w[0] * 1.5                  # same threshold expressed in OF units
            adv_min = w[0] + w[3]
        g = np.where(np.isfinite(cost), cost, 0.0)
        D = dijkstra(csr_matrix(g.T), directed=True, indices=0)
        Dadv = D.copy()
        Dadv[self.mal] = np.minimum(D[self.mal], adv_min)   # rank (sinkhole) attack
        tot = Dadv[None, :] + cost
        cand = np.isfinite(cost) & (Dadv[None, :] < D[:, None] - 1e-9)
        tot = np.where(cand, tot, np.inf)
        best = np.argmin(tot, axis=1)
        bestv = tot[np.arange(n), best]
        newp = np.where(np.isfinite(bestv), best, -1)
        cur = parent
        okc = cur >= 0
        curv = np.full(n, np.inf)
        curv[okc] = tot[np.where(okc)[0], cur[okc]]
        if self.cfg['of'] == 'pqc' and self.of_hyst_rel is not None:
            keep = okc & np.isfinite(curv) & (curv - bestv <= self.of_hyst_rel * curv)
        else:
            keep = okc & np.isfinite(curv) & (curv - bestv <= hyst)
        newp[keep] = cur[keep]
        newp[0] = -1
        self.depth = self._depth(newp)
        newp[self.depth < 0] = -1
        return newp

    @staticmethod
    def _depth(par):
        n = len(par)
        depth = np.zeros(n, int)
        cur = par.copy()
        alive = np.arange(n) != 0
        d = np.zeros(n, int)
        for step in range(1, n + 1):
            act = alive & (cur > 0)
            d[alive] += 1
            done = alive & (cur == 0)
            dead = alive & (cur < 0)
            depth[done] = d[done]
            depth[dead] = -1
            alive = act
            if not alive.any():
                break
            cur[alive] = par[cur[alive]]
        depth[alive] = -1          # loop
        depth[0] = 0
        return depth

    # ------------------------------------------------------------ run
    def run(self):
        n, dt = self.n, self.dt
        self.links()
        self.ln, self.enn = self.node_pqc_cost()
        parent = -np.ones(n, int)
        blacklist = [set() for _ in range(n)]
        anomaly = np.zeros(n, int)
        keys = [dict() for _ in range(n)]        # parent -> time established
        ready_at = np.zeros(n)                   # link key ready time
        hs_failed_until = np.zeros(n)
        energy = np.zeros(n)
        hs_log = []
        par_hs = np.zeros(n, int)
        gen = deliv = 0.0
        dsum = 0.0
        exp_pq = exp_cl = 0.0
        hs_bytes = data_bytes = 0.0
        sessions_cl = sessions_tot = 0
        nmeas = 0
        load_air = np.zeros(n)
        t = 0.0
        K = 8
        while t < self.T + self.W:
            if t > 0:
                self.move(t)
                self.links()
            # channel load from last epoch
            G = self.sense.astype(float) @ load_air
            busy = np.clip(G, 0, 0.9)
            pc = 1.0 - np.exp(-0.5 * G)
            parent = self.dodag(parent, blacklist)
            meas = t >= self.W
            # handshakes: new parent or expired key
            for i in range(1, n):
                p = parent[i]
                if p < 0 or self.mal[i]:
                    continue
                kt = keys[i].get(p)
                if kt is not None and t - kt < self.key_life:
                    continue
                if t < hs_failed_until[i]:
                    continue
                ok, T, E, kem, nfr, nb = self.handshake(i, p, busy, pc)
                for k, v in E.items():
                    if self.tier[k] != 0:
                        energy[k] += v if meas else 0.0
                if meas:
                    hs_bytes += nb
                if meas:
                    par_hs[p] += 1
                if self.record_hs and meas:
                    hs_log.append((self.tier[i], self.tier[p], kem, T, E[i], E[p], ok, nfr))
                if ok:
                    keys[i][p] = t + T
                    if kt is None:            # new parent: no usable key until done
                        ready_at[i] = t + T
                    if meas:
                        sessions_tot += 1
                        sessions_cl += int(kem == 0)
                else:
                    hs_failed_until[i] = t + T + 10.0
                    if kt is None:
                        ready_at[i] = t + T + 10.0
            # ---------------- data, flow level
            lam = np.full(n, self.load)
            lam[0] = 0.0
            lam[self.mal] = 0.0
            lam[parent < 0] = 0.0
            depth = self.depth
            order = np.argsort(-depth)
            frame_b = fragments(DATA_PAYLOAD)[0]
            air = (frame_b + PHY_OH) * BYTE_T
            hop_ok = np.zeros(n)
            hop_t = np.zeros(n)
            ntx = np.zeros(n)
            for i in range(1, n):
                p = parent[i]
                if p < 0:
                    continue
                q = self.prr_data[i, p] * (1 - pc[p]) * self.prr_ack[p, i]
                a = 1 - busy[i] ** (MAX_BO + 1)
                s1 = a * q
                hop_ok[i] = 1 - (1 - s1) ** (MAX_RETRIES + 1)
                et = (1 - (1 - s1) ** (MAX_RETRIES + 1)) / max(s1, 1e-9)
                ntx[i] = min(et, MAX_RETRIES + 1) * a
                bo = 0.5 * (2 ** 3 - 1) * UNIT_BO / max(1 - busy[i], 0.1) + CCA_T
                hop_t[i] = min(et, MAX_RETRIES + 1) * (bo + air + TURN_T + ACK_BYTES * BYTE_T + (1 - q) * ACK_WAIT) + self.rdc / 2
            lin = lam.copy()
            out = np.zeros(n)
            block = np.zeros(n)
            qdel = np.zeros(n)
            kdrop = np.zeros(n)
            kwait = np.zeros(n)
            for i in order:
                if i == 0 or parent[i] < 0:
                    continue
                li = lin[i]
                mu = 1.0 / max(hop_t[i], 1e-6)
                rho = li / mu
                if abs(rho - 1) < 1e-6:
                    rho += 1e-6
                pb = (1 - rho) * rho ** K / (1 - rho ** (K + 1)) if rho > 0 else 0.0
                block[i] = pb
                if rho > 0:
                    L = rho / (1 - rho) - (K + 1) * rho ** (K + 1) / (1 - rho ** (K + 1))
                    qdel[i] = L / max(li * (1 - pb), 1e-9)
                u = float(np.clip(ready_at[i] - t, 0, dt))
                if u > 0 and li > 0:
                    kdrop[i] = max(0.0, (li * u - K) / (li * dt))
                    kwait[i] = (u / 2.0) * (u / dt)
                fwd = li * (1 - pb) * (1 - kdrop[i]) * hop_ok[i]
                p = parent[i]
                if p > 0 and self.mal[p]:
                    fwd_to_p = fwd * (1 - self.mal_drop)
                    out[i] = fwd
                    lin[p] += fwd_to_p
                    lin[p] -= 0  # malicious nodes do not generate
                else:
                    out[i] = fwd
                    if p > 0:
                        lin[p] += fwd
                # radio energy for transmitting li packets
                if self.tier[i] != 0 and meas:
                    energy[i] += li * (1 - pb) * (ntx[i] * air + (RDC_GUARD if self.rdc > 0 else 0)) * P_TX * dt
                if p > 0 and self.tier[p] != 0 and meas:
                    energy[p] += li * (1 - pb) * ntx[i] * air * P_RX * dt
            load_air = lin * ntx.clip(1) * air
            # end-to-end success & delay & HNDL exposure via downward recursion
            S = np.zeros(n)
            Dl = np.zeros(n)
            PQ = np.zeros(n)          # 1 if path fully PQ-protected
            S[0] = 1.0
            PQ[0] = 1.0
            for i in np.argsort(depth):
                if i == 0 or parent[i] < 0 or depth[i] < 0:
                    continue
                p = parent[i]
                passp = 1.0 if p == 0 else (1 - (self.mal_drop if self.mal[p] else 0.0))
                S[i] = (1 - block[i]) * (1 - kdrop[i]) * hop_ok[i] * passp * S[p]
                # qdel is the M/M/1/K sojourn time (waiting + service); the service time hop_t is
                # not added again (corrected after the ns-3 cross-validation, Section 6.5)
                Dl[i] = (qdel[i] if qdel[i] > 0 else hop_t[i]) + kwait[i] + Dl[p]
                kem = link_kem(self.scheme, self.tier[i], self.tier[p])
                PQ[i] = (1.0 if kem else 0.0) * PQ[p]
            # detection (watchdog on parent's forwarding, Algorithm 4)
            if self.cfg['det']:
                for i in range(1, n):
                    p = parent[i]
                    if p <= 0:
                        continue
                    sent = self.rm.poisson(max(lin[i] * dt, 0))
                    if sent < 3:
                        continue
                    drop_true = self.mal_drop if self.mal[p] else (1 - hop_ok[p] * (1 - block[p]))
                    obs = self.rm.binomial(sent, min(1, drop_true)) / sent
                    if obs > 0.30:
                        anomaly[i] += 1
                        if anomaly[i] >= 3:
                            blacklist[i].add(p)
                            anomaly[i] = 0
                    else:
                        anomaly[i] = max(0, anomaly[i] - 1)
            if meas:
                g = lam[1:].sum() * dt
                dlv = (lam * S)[1:].sum() * dt
                gen += g
                deliv += dlv
                dsum += (lam * S * Dl)[1:].sum() * dt
                exp_cl += (lam * S * (1 - PQ))[1:].sum() * dt
                data_bytes += (lin * ntx.clip(1))[1:].sum() * (frame_b) * dt
                nmeas += 1
            t += dt
        # idle listening energy
        dur = self.T
        energy += IDLE_DUTY * P_RX * dur
        batt = np.where(self.tier == 1, 2500e-3 * 3600 * 3.0, np.where(self.tier == 2, 1000e-3 * 3600 * 3.0, np.inf))
        pw = energy / dur
        life_h = batt / pw / 3600.0
        honest = (self.tier != 0) & (~self.mal)
        honest[0] = False
        lh = np.sort(life_h[honest])
        cand = np.where(honest)[0]
        first = cand[np.argmin(life_h[cand])] if cand.size else -1
        self.first_node = dict(tier=int(self.tier[first]) if first >= 0 else -1,
                               hs_as_parent=int(par_hs[first]) if first >= 0 else 0,
                               children=int((parent == first).sum()) if first >= 0 else 0)
        hs = np.array(hs_log, dtype=float) if hs_log else np.zeros((0, 8))
        return dict(
            pdr=deliv / max(gen, 1e-9),
            delay_ms=1000 * dsum / max(deliv, 1e-9),
            thr=deliv / dur,
            hndl=exp_cl / max(deliv, 1e-9),
            sess_cl=sessions_cl / max(sessions_tot, 1),
            overhead=hs_bytes / max(hs_bytes + data_bytes, 1),
            life_first_h=lh[0] if lh.size else np.nan,
            life_p10_h=lh[int(0.1 * lh.size)] if lh.size else np.nan,
            energy_mean_J=energy[honest].mean(),
            n_hs=len(hs),
            hs=hs,
        )
