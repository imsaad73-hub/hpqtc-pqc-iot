"""Export a fixed-tree scenario from the HPQTC simulator to ns-3 and compute the
simulator's own predictions for the same scenario (no fading, radio always on).
"""
import sys, os
import numpy as np
sys.path.insert(0, '/home/claude/sim')
import hpqtc_sim as H

NS3_NOISE_OFFSET = 7.0   # dB: ns-3 lr-wpan noise floor is 7.0 dB below the model's -100 dBm (link calibration)


def build(scheme, seed, load=0.1, n=200, hs_window=(20.0, 620.0)):
    H.SIG_FADE = 0.0                                   # fixed link budgets for a fixed tree
    sim = H.Sim(n=n, scheme=scheme, mobility='static', seed=seed, load=load, rdc_wakeup=0.0)
    sim.links()
    sim.ln, sim.enn = sim.node_pqc_cost()
    parent = sim.dodag(-np.ones(n, int), [set() for _ in range(n)])
    d = np.hypot(*(sim.pos[:, None, :] - sim.pos[None, :, :]).transpose(2, 0, 1))
    d = np.maximum(d, 1.0)
    loss = H.PL0 + 10 * H.NEXP * np.log10(d) + sim.shadow          # model path loss (dB)
    rng = np.random.default_rng([seed, 99])
    hs = []
    for i in range(1, n):
        p = parent[i]
        if p < 0:
            continue
        kem, ecdh = H.link_cfg(scheme, sim.tier[i], sim.tier[p])
        pre, post = H.hs_compute(sim.plat, sim.tier[i], kem, ecdh, 'child')
        mid, _ = H.hs_compute(sim.plat, sim.tier[p], kem, ecdh, 'parent')
        fc, fp = sim.plat[sim.tier[i]]['f'], sim.plat[sim.tier[p]]['f']
        sizes = [s for _, s in H.hs_messages(kem, ecdh)]
        cpu = [0.0, 0.0, pre / fc, mid / fp, post / fc]
        hs.append(dict(child=i, parent=int(p), start=float(rng.uniform(*hs_window)), sizes=sizes, cpu=cpu,
                       kem=kem, ecdh=ecdh, tc=int(sim.tier[i]), tp=int(sim.tier[p])))
    return sim, parent, loss, hs


def write_scenario(path, sim, parent, loss, hs, load, sim_end=700.0, data_start=60.0, data_stop=660.0):
    n = sim.n
    with open(path, 'w') as f:
        f.write(f"{n} {load} {sim_end} {data_start} {data_stop} {len(hs)}\n")
        for i in range(n):
            f.write(f"{int(parent[i])} {sim.pos[i,0]:.3f} {sim.pos[i,1]:.3f}\n")
        iu = np.triu_indices(n, 1)
        f.write(' '.join(f"{v:.3f}" for v in (loss[iu] + NS3_NOISE_OFFSET)) + '\n')
        for h in hs:
            f.write(f"{h['child']} {h['parent']} {h['start']:.4f} " + ' '.join(str(s) for s in h['sizes']) + ' '
                    + ' '.join(f"{c:.6f}" for c in h['cpu']) + '\n')


def predict_data(sim, parent, load, iters=30):
    """the simulator's flow-level data model on a fixed tree, iterated to a fixed point of channel load"""
    n = sim.n
    depth = sim._depth(parent)
    order = np.argsort(-depth)
    frame_b = H.fragments(H.DATA_PAYLOAD)[0]
    air = (frame_b + H.PHY_OH) * H.BYTE_T
    K = 8
    load_air = np.zeros(n)
    for _ in range(iters):
        G = sim.sense.astype(float) @ load_air
        busy = np.clip(G, 0, 0.9)
        pc = 1.0 - np.exp(-0.5 * G)
        lam = np.full(n, load); lam[0] = 0; lam[parent < 0] = 0
        hop_ok = np.zeros(n); hop_t = np.zeros(n); ntx = np.zeros(n)
        for i in range(1, n):
            p = parent[i]
            if p < 0:
                continue
            q = sim.prr_data[i, p] * (1 - pc[p]) * sim.prr_ack[p, i]
            a = 1 - busy[i] ** (H.MAX_BO + 1)
            s1 = a * q
            hop_ok[i] = 1 - (1 - s1) ** (H.MAX_RETRIES + 1)
            et = (1 - (1 - s1) ** (H.MAX_RETRIES + 1)) / max(s1, 1e-9)
            ntx[i] = min(et, H.MAX_RETRIES + 1) * a
            bo = 0.5 * (2 ** 3 - 1) * H.UNIT_BO / max(1 - busy[i], 0.1) + H.CCA_T
            hop_t[i] = min(et, H.MAX_RETRIES + 1) * (bo + air + H.TURN_T + H.ACK_BYTES * H.BYTE_T + (1 - q) * H.ACK_WAIT)
        lin = lam.copy(); block = np.zeros(n); qdel = np.zeros(n)
        for i in order:
            if i == 0 or parent[i] < 0:
                continue
            li = lin[i]; mu = 1.0 / max(hop_t[i], 1e-6); rho = li / mu
            pb = (1 - rho) * rho ** K / (1 - rho ** (K + 1)) if rho > 0 else 0.0
            block[i] = pb
            if rho > 0:
                L = rho / (1 - rho) - (K + 1) * rho ** (K + 1) / (1 - rho ** (K + 1))
                qdel[i] = L / max(li * (1 - pb), 1e-9)
            fwd = li * (1 - pb) * hop_ok[i]
            if parent[i] > 0:
                lin[parent[i]] += fwd
        new = lin * ntx.clip(1) * air
        if np.allclose(new, load_air, rtol=1e-6, atol=1e-12):
            load_air = new
            break
        load_air = new
    S = np.zeros(n); Dl = np.zeros(n); S[0] = 1.0
    for i in np.argsort(depth):
        if i == 0 or parent[i] < 0 or depth[i] < 0:
            continue
        p = parent[i]
        S[i] = (1 - block[i]) * hop_ok[i] * S[p]
        Dl[i] = (qdel[i] if qdel[i] > 0 else hop_t[i]) + Dl[p]
    return dict(S=S, D=Dl, busy=busy, pc=pc, ntx=ntx, lin=lin, hop_t=hop_t, hop_ok=hop_ok, depth=depth)


def predict_hs(sim, hs, busy, pc, reps=200):
    out = []
    for h in hs:
        T = np.empty(reps); ok = np.empty(reps); fr = np.empty(reps)
        for r in range(reps):
            o, t, E, kem, nfr, nb = sim.handshake(h['child'], h['parent'], busy, pc)
            T[r] = t; ok[r] = o; fr[r] = nfr
        out.append(dict(m_ok=ok.mean(), m_lat=T[ok == 1].mean() if ok.any() else np.nan, m_lat_all=T.mean(),
                        m_frames=fr.mean()))
    return out
