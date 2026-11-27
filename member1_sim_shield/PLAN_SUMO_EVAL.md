# 01 SUMO, evaluation harness and shield - Member 1

Starters in `member1_sim_shield/sumo_env/` (tested with SUMO 1.28): `make_net.sh`, `vtypes.add.xml`, `demand_gen.py`, `run_baseline.py`, `metrics.py`.

## Tasks (in order) with acceptance tests
1. **Env + network (Day 1).** `make net` builds `grid2x2`, `grid2x2_actuated`, `grid4x4`. Accept: loads without errors; junctions A0 A1 B0 B1; 2-phase static program (NS/EW), 3 s yellow. Protected-left 4-phase net = Could.
2. **Calibrate demand (Day 1-2).** Tune `base` in demand_gen.py so normal_peak has fixed-time v/c ~0.7-0.85 and `oversat` is truly over capacity (check: vehicles still in network at t=3600 > 5% for A0; my first oversat at x1.35 did NOT separate controllers on throughput). Check bus share, turning ratios, that ambulance corridors cross 2 junctions.
3. **Baselines (Day 1-2).** A0 Fixed - tune the green time on validation seeds and report the tuned value; A1 actuated; A2 MaxPressure (given). Accept: 10 seeds x 4 scenarios x 3 arms via `make baseline` in parallel -> `results/tables/baselines.csv`.
4. **Metrics (Day 1).** `metrics.py` is the only KPI source. Add: per-approach and per-mode breakdown (equity table), vehicles remaining at t=3600, paired bootstrap CI helper (10k resamples).
5. **Sensing model `member1_sim_shield/shield/sensing.py` (Day 3-4).** Features from lane-area detectors on the last 80 m before each stop line (SUMO E2). Noise: per-vehicle miss 5%, count noise on queue, 1-step latency; ambulance classification probability 0.9 within 100 m, 0.5 at 100-150 m, false positives 0.2%/min/approach. Parameters live in `configs/params.yaml`. Report every table with noise off (ideal) and on.
6. **Fault injector `member1_sim_shield/shield/faults.py`.** dropout (reads 0), freeze (stale), bias (+-30%), full camera loss on k approaches, controller crash (no action for N s), link loss (disables dispatch-feed EVP). Scenario files `faults/*.yaml` (time, junction, type).
7. **EVP + tier supervisor + invariants** per docs/06. pytest: no conflicting greens; yellow always precedes red; EVP cap respected; two crossing ambulances serialised; recovery to normal control within N s; no tier flapping.
8. **Eval harness.** `make eval ARMS="A0 A1 .." SCEN=".." SEEDS=10`: parallel, resumable, writes `results/runs/...` + invariants logs; `make tables` -> CSV + markdown tables with mean, 95% CI, paired deltas, win-rate.
9. **Replay recorder (with M3).** `replay.json.gz` per run, schema in `shared/telemetry_schema.json`, 1 Hz frames; also export `shared/network_geometry.json`.
10. **4x4 + OOD (Day 6-7).** Same code, `grid4x4.net.xml`.

## Gotchas
- `--time-to-teleport -1`; run until network empty (hard end 7200 s). Measure vehicles *departing* in [300, 3300] s; throughput counts arrivals in the window.
- `waitingTime` excludes entry-queue delay (`departDelay`): report both.
- Ambulance KPI = time-loss on fixed 2-junction corridors, >=30 ambulance trips per arm (pooled over seeds); also stops-at-red. Pick ONE baseline-ambulance policy (default: stops at red like others), use it in all arms, and show the bluelight-device variant in the appendix so the baseline cannot be called rigged.
- `libsumo` is faster but cannot host two simulations in one process; use `traci` with labelled connections if live mode needs two.
- sumo-rl yellow phases have no all-red interval; state this as a simplification in the paper.
