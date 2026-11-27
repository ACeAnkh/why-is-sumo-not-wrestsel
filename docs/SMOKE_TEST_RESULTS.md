# Smoke test (run while preparing v3) - NOT final results
SUMO 1.28, generated 2x2 net (2 lanes, 250 m, 2-phase static), `member1_sim_shield/sumo_env/demand_gen.py` seeds 100000-100002, 3 runs per cell, my demand calibration (not yours). Fixed = 30 s green/3 s yellow.

| scenario / arm | avg wait (s) | p95 wait (s) | amb. time-loss (s) | throughput (veh/h) | CO2 g/veh-km | wait vs fixed |
|---|---|---|---|---|---|---|
| normal_peak / fixed | 18.9 | 45 | 31.6 | 2468 | 334 | - |
| normal_peak / actuated | 7.9 | 25 | 29.8 | 2472 | 295 | -58% |
| normal_peak / MaxPressure | 12.3 | 38 | 26.0 | 2466 | 304 | -35% |
| oversat / fixed | 42.4 | 135 | 99.0 | 4033 | 453 | - |
| oversat / actuated | 30.0 | 89 | 77.6 | 4025 | 396 | -29% |
| oversat / MaxPressure | 26.2 | 76 | 79.8 | 4022 | 387 | -38% |

Lessons: (1) fixed-time is a weak baseline; (2) throughput does not separate controllers even at x1.35 demand - recalibrate `oversat`; (3) adaptive control barely helps ambulance time-loss, so EVP is the ambulance lever; (4) SUMO runs a 1-hour scenario in about 0.5 s of CPU, so evaluation compute is not the bottleneck - integration and writing are.
Only 3 seeds: treat as direction, not evidence.
