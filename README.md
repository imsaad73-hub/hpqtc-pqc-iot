# HPQTC supplement: simulator, data, tables and figures

This archive holds everything needed to check or reproduce the results of the manuscript "Hybrid Post-Quantum Key Exchange with Adaptive Topology Control for Secure and Resilient IoT Networks" (revised version).

## Scheme names: paper vs code

The simulator's names predate the revision. The paper uses these names:

| Paper | Code (`scheme` column) | What it is |
|---|---|---|
| HPQTC | `HPQTC-KEM` | Recommended configuration: hybrid ECDH + ML-KEM on 32-bit links, ML-KEM-512 alone on links with an 8-bit (LOW) endpoint, PQC-aware objective function, watchdog |
| HPQTC-EC | `HPQTC` | Variant with ECDH-only (classical) LOW links |
| HPQTC-policy | `HPQTC-policy` | HPQTC-EC policy with MRHOF, no watchdog (ablation) |
| Hybrid+OF | `Hybrid+OF` | Static hybrid with the objective function and watchdog (ablation) |
| Hybrid+WD | `Hybrid+WD` | Static hybrid with MRHOF and the watchdog (baseline) |
| Static hybrid | `StaticHybrid` | ECDH + ML-KEM-512 on every link, MRHOF |
| ML-KEM-512 | `MLKEM512` | ML-KEM-512 on every link, MRHOF |
| ECDH | `ECDH` | P-256 on every link, MRHOF |

`code/analysis_lib.py` holds this mapping in `LABEL`.

## Contents

- `code/hpqtc_sim.py`: discrete-time simulator (radio, CSMA/CA, 6LoWPAN fragmentation, RPL with MRHOF or the PQC-aware objective function, frame-level handshakes, flow-level data, energy, attacks, watchdog, ContikiMAC-style duty cycling).
- `code/run_experiments.py`: experiment grid E1–E8 (5460 runs). Usage: `python run_experiments.py OUTDIR [E1 E2 ...]`. On two CPU cores the whole grid took about two hours.
- `code/analysis_lib.py`: confidence intervals, summaries and paired comparisons.
- `code/analysis_notebook.ipynb`: every analysis and figure cell of this study in order, including the ns-3 comparison. Cells from earlier rounds of the revision are in the notebook too.
- `data/runs.csv`: one row per run (all experiments). `delay_ms` comes from the corrected delay model for E1, E2, E6 and E8, which report delay; it is empty for E3, E4, E5 and E7, which were not rerun after the correction because the paper reports no delay for them (all other columns are unaffected by the correction and were checked to be identical). Key columns: `exp`, `n`, `scheme`, `mobility`, `seed`, `load`, `mal_frac`, `key_life`, `kappa_kem`, `of_hyst_rel`, `rdc` (0 = radio always on), `w1`, `pdr`, `delay_ms`, `hndl` (= exposure X, Eq. 13), `overhead`, `life_first_h`, `hs_mean_ms`, `hs_med_ms`, `hs_p90_ms`, `hs_fail`, `first_tier`, `first_children`.
- `data/handshakes_n200.npz`: every handshake of the 200-node E1 and E8 runs; keys `EXP|scheme|mobility`; columns: child tier, parent tier, KEM level, latency (s), child energy (J), parent energy (J), success flag, frames.
- `tables/`: summary tables per experiment (`table_v3_*` use the corrected delay model; `table_v2_E3/E4/E5/E7` hold the experiments without delay results — ignore their delay columns), paired comparisons of HPQTC with the baselines (`table_v2_paired_HPQTC.csv`; its delay rows predate the correction), Table 6 rows (`table_v3_T6.md`) and the handshake cost per configuration (`table_handshake_cost_by_config.csv`).
- `ns3_validation/`: the ns-3 cross-validation (Section 6.5). `hpqtc_ns3.cc` is the ns-3.44 scenario (lr-wpan + 6LoWPAN + IPv6/UDP; reads a scenario file), `calib.cc` the two-node link calibration (`calib_127.csv`), `xval.py` exports matched scenarios from the simulator and computes its predictions, `drive.py` runs the 30 cases. Results: `ns3_xval_handshakes.csv` (one row per handshake, ns-3 and simulator), `ns3_xval_model_draws.csv` (simulator draws), `ns3_xval_nodes.csv` (per-node delivery and transmissions), `ns3_xval_summary_by_run.csv`, `ns3_xval_delay_corrected.csv`. Build with ns-3.44 (e.g. the `ns3` Python wheel's headers and libraries): `g++ -std=c++20 -O2 hpqtc_ns3.cc -I<ns3>/include -L<ns3>/lib64 -lns3.44-*`.
- `figures/`: Figures 1–10 as in the manuscript, 400 dpi PNG.

## Experiments

| ID | Runs | Setting |
|---|---|---|
| E1 | 1800 | 8 schemes × 50/200/500 nodes × static, random waypoint, event-driven; 30 seeds (15 for 500 nodes) |
| E2 | 600 | Load 0.05–0.5 packets/s per node, 200 nodes, random waypoint, 15 seeds |
| E3 | 1200 | 0–20 % sinkhole nodes, 200 static nodes, 30 seeds |
| E4 | 960 | Key lifetime 60–3600 s, 200 static nodes, 30 seeds |
| E5 | 240 | AVR ML-KEM cost ×0.5 and ×2, 200 static nodes, 15 seeds |
| E6 | 60 | Hysteresis 1.5 w1 vs 10 % relative (HPQTC-EC), 200 static nodes, 30 seeds |
| E7 | 360 | ETX weight w1 0.2–0.8 for HPQTC, HPQTC-EC, Hybrid+OF, 200 static nodes, 30 seeds |
| E8 | 240 | Radio always on, 200 nodes, static and random waypoint, 15 seeds |

## Delay-model correction

The ns-3 comparison showed that the simulator added each hop's service time to the M/M/1/K sojourn time, which already contains it. `hpqtc_sim.py` now uses the sojourn time alone (`Dl[i] = qdel + kwait + Dl[parent]`). E1, E2, E6 and E8 were rerun; every other output was reproduced exactly.

## Changes from the first version

- Radio duty cycling (125 ms wake-up, 4 ms check) added; the earlier model kept radios listening 1 % of the time with no wake-up delay.
- AVR ML-KEM costs now come from the measured Kyber-512 total of Dong et al. (2026) (18.28 M cycles for KeyGen + Encaps + Decaps), split in Cortex-M4 proportions, instead of a factor of 23.2 on the Cortex-M4 counts.
- New schemes HPQTC-KEM (now the paper's HPQTC) and Hybrid+WD; new experiments E7 and E8.
