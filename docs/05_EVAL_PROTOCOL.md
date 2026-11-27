# 05 Evaluation protocol (frozen on 28 Nov; changes need all 3 members + full re-run)

## Run design
- Horizon: demand 0-3600 s; keep simulating until the network is empty (hard end 7200 s). `--time-to-teleport -1`.
- Measured vehicles: depart in [300, 3300] s. Throughput = arrivals in [300, 3300] s. All measured vehicles are followed to the end (unfinished ones are counted and reported).
- Seeds: train 0-8999 | validation 9000-9004 | test 100000-100009. Same route file and SUMO seed for every arm. `demand_gen.py` enforces the split.
- Scenarios: `normal_peak` (asymmetric rush + 3 ambulances), `tidal_surge` (direction reversal at 1800 s + 4 ambulances), `multi_emergency` (two ambulances on crossing corridors at ~900 s + 2 more), `oversat` (demand above capacity - calibrate!), OOD: `ood_heavy_turns`, `grid4x4`, fault variants.

## KPIs (all from `member1_sim_shield/sumo_env/metrics.py`)
| KPI | definition | note |
|---|---|---|
| avg_wait_s | mean tripinfo waitingTime | also person-weighted (assumed occupancy: car 1.5, bus 30, ambulance 3 - cite/replace) |
| p95_wait_s, max_wait_s | tail of per-vehicle wait | starvation/fairness |
| worst_approach_avg_wait_s | max over entry sides of mean wait | equity |
| avg_depart_delay_s | entry-queue delay | not in waitingTime |
| amb_timeloss_mean_s | ambulance timeLoss, fixed 2-junction corridors | primary EVP KPI; also stops-at-red |
| throughput_veh_h | arrivals in window | only informative when demand >= capacity; also report vehicles still in network at t=3600 |
| co2_g_per_veh_km | sum(CO2_abs)/1000 / route km | HBEFA3 classes; outcome only |
| n_unfinished | measured vehicles not arrived at end | must be ~0 unless gridlock |
| safety_violations | count from invariants log | must be 0 |

## Statistics
Per arm and scenario: mean over >=10 seeds; paired differences vs a reference arm with 95% bootstrap CI (10k resamples); report win-rate (fraction of seeds where arm beats reference). Report effect as "% change vs reference" only with its CI. Ambulance metrics pooled over seeds (>=30 trips). No dropping seeds; failed runs are re-run and logged.

## Ablation reporting
Always show A0, A1, A2, A3, A6 side by side. State plainly which differences are not significant. Report ideal-sensing and noisy-sensing columns. Fault study: A7 with tiers on vs off.

## Sanity gates before trusting any result
1. Fixed-arm numbers stable across re-runs with same seed (determinism check). 2. Invariants log empty. 3. n_unfinished small. 4. Throughput check: not identical across arms in oversat. 5. A second member reproduces one table.
