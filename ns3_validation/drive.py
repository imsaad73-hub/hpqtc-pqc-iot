"""Run the ns-3 cross-validation grid and the HPQTC simulator's predictions for the same scenarios."""
import sys, os, subprocess, json, time
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, '/home/claude/ns3val'); import xval
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
GRID = [(sc, s, 0.1) for sc in ('ECDH', 'MLKEM512', 'StaticHybrid', 'HPQTC-KEM') for s in range(1, 6)] + \
       [(sc, s, 0.3) for sc in ('StaticHybrid', 'HPQTC-KEM') for s in range(1, 6)]
BIN = '/home/claude/ns3val/hpqtc_ns3'

def one(job):
    sc, seed, load = job
    tag = f"{sc}_s{seed}_l{load}"
    if all(os.path.exists(f'{OUT}/{tag}_{k}.csv') for k in ('data', 'hs', 'model_hs', 'model_data', 'sizes')):
        return tag, 'skip', 0
    sim, parent, loss, hs = xval.build(sc, seed, load)
    xval.write_scenario(f'{OUT}/{tag}.txt', sim, parent, loss, hs, load)
    t0 = time.time()
    p = subprocess.Popen([BIN, f'--scen={OUT}/{tag}.txt', f'--out={OUT}/{tag}', f'--seed={seed}'],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pdat = xval.predict_data(sim, parent, load)
    ph = pd.DataFrame(xval.predict_hs(sim, hs, pdat['busy'], pdat['pc'], reps=100))
    meta = pd.DataFrame(hs)[['child', 'parent', 'kem', 'ecdh', 'tc', 'tp']]
    meta['cpu_total'] = [sum(h['cpu']) for h in hs]
    pd.concat([meta, ph], axis=1).to_csv(f'{OUT}/{tag}_model_hs.csv', index=False)
    pd.DataFrame(dict(node=np.arange(sim.n), tier=sim.tier, parent=parent, depth=pdat['depth'], m_S=pdat['S'], m_D=pdat['D'],
                      m_ntx=pdat['ntx'], m_lin=pdat['lin'], m_busy=pdat['busy'], m_pc=pdat['pc'],
                      prr_link=[sim.prr_data[i, parent[i]] if parent[i] >= 0 else np.nan for i in range(sim.n)])).to_csv(
        f'{OUT}/{tag}_model_data.csv', index=False)
    p.wait()
    os.remove(f'{OUT}/{tag}.txt')
    return tag, p.returncode, round(time.time() - t0, 1)

with ThreadPoolExecutor(2) as ex:
    for r in ex.map(one, GRID):
        print(*r, flush=True)
print('done')
