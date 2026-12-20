"""Run the HPQTC evaluation grid. Usage: python run_experiments.py OUTDIR [EXP ...]"""
import sys, os, time, json, itertools, warnings
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hpqtc_sim as H

S = H.SCHEMES


def grid():
    jobs = []
    for n, mob in itertools.product((50, 200, 500), ('static', 'rwp', 'event')):
        seeds = range(1, 31) if n < 500 else range(1, 16)
        for sc, sd in itertools.product(S, seeds):
            jobs.append(('E1', dict(n=n, scheme=sc, mobility=mob, seed=sd)))
    for load, sc, sd in itertools.product((0.05, 0.1, 0.2, 0.3, 0.5), S, range(1, 16)):
        jobs.append(('E2', dict(n=200, scheme=sc, mobility='rwp', load=load, seed=sd)))
    for mf, sc, sd in itertools.product((0.0, 0.05, 0.10, 0.15, 0.20), S, range(1, 31)):
        jobs.append(('E3', dict(n=200, scheme=sc, mobility='static', mal_frac=mf, seed=sd)))
    for kl, sc, sd in itertools.product((60.0, 300.0, 900.0, 3600.0), S, range(1, 31)):
        jobs.append(('E4', dict(n=200, scheme=sc, mobility='static', key_life=kl, seed=sd)))
    for kk, sc, sd in itertools.product((0.5, 2.0), S, range(1, 16)):
        jobs.append(('E5', dict(n=200, scheme=sc, mobility='static', kappa_kem=kk, seed=sd)))
    for hr, sd in itertools.product((None, 0.10), range(1, 31)):
        jobs.append(('E6', dict(n=200, scheme='HPQTC', mobility='static', of_hyst_rel=hr, seed=sd)))
    for w1, sc, sd in itertools.product((0.2, 0.4, 0.6, 0.8), ('HPQTC', 'HPQTC-KEM', 'Hybrid+OF'), range(1, 31)):
        rest = 0.9 - w1
        jobs.append(('E7', dict(n=200, scheme=sc, mobility='static', of_w=(w1, 0.6 * rest, 0.4 * rest, 0.1), seed=sd)))
    for mob, sc, sd in itertools.product(('static', 'rwp'), S, range(1, 16)):
        jobs.append(('E8', dict(n=200, scheme=sc, mobility=mob, rdc_wakeup=0.0, seed=sd)))
    return jobs


def one(job):
    exp, kw = job
    t0 = time.time()
    sim = H.Sim(**kw)
    r = sim.run()
    hs = r.pop('hs')
    row = dict(exp=exp, **{k: kw.get(k) for k in ('n', 'scheme', 'mobility', 'seed')})
    row.update(load=kw.get('load', 0.1), mal_frac=kw.get('mal_frac', 0.0),
               key_life=kw.get('key_life', 900.0), kappa_kem=kw.get('kappa_kem', 1.0),
               of_hyst_rel=kw.get('of_hyst_rel'), rdc=kw.get('rdc_wakeup', H.RDC_WAKEUP),
               w1=kw.get('of_w', H.W_OF)[0])
    row.update(r)
    row.update({f'first_{k}': v for k, v in getattr(sim, 'first_node', {}).items()})
    if len(hs):
        T = hs[:, 3]
        row.update(hs_mean_ms=1e3 * T.mean(), hs_med_ms=1e3 * np.median(T),
                   hs_p90_ms=1e3 * np.quantile(T, 0.9), hs_fail=1 - hs[:, 6].mean(),
                   hs_frames=hs[:, 7].mean(), hs_E_mJ=1e3 * (hs[:, 4] + hs[:, 5]).mean())
        for t, nm in ((0, 'HIGH'), (1, 'MED'), (2, 'LOW')):
            m = hs[:, 0] == t
            if m.any():
                row[f'hs_mean_ms_{nm}'] = 1e3 * T[m].mean()
                row[f'hs_Ec_mJ_{nm}'] = 1e3 * hs[m, 4].mean()
    row['wall_s'] = time.time() - t0
    keep = hs.astype(np.float32) if (exp in ('E1', 'E8') and kw['n'] == 200) else None
    return row, keep


if __name__ == '__main__':
    out = sys.argv[1]
    want = set(sys.argv[2:]) or {'E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E8'}
    os.makedirs(out, exist_ok=True)
    jobs = [j for j in grid() if j[0] in want]
    # longest first for load balance
    jobs.sort(key=lambda j: -(j[1]['n'] * (3 if j[1].get('mobility', 'static') != 'static' else 1)))
    rows, hsd = [], {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 2, mp_context=mp.get_context('fork')) as ex:
        for k, (row, hs) in enumerate(ex.map(one, jobs, chunksize=2)):
            rows.append(row)
            if hs is not None:
                key = f"{row['exp']}|{row['scheme']}|{row['mobility']}"
                hsd.setdefault(key, []).append(hs)
            if k % 100 == 0:
                print(f"{k}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(os.path.join(out, 'runs_partial.csv'), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(out, 'runs.csv'), index=False)
    if hsd:
        np.savez_compressed(os.path.join(out, 'handshakes_n200.npz'),
                            **{k: np.vstack(v) for k, v in hsd.items()})
    print('done', len(rows), f'{time.time()-t0:.0f}s')
