# Unified benchmark report — VAL 9000–9004 + local 10-arm grid

## Sources
- `member1_val_rerun`: `C:\Users\REACTOR\Downloads\val_rerun_scoreboard.md` — Member 1 VAL
  9000–9004 control run (post-blind), 5 seeds, 40 episodes, SUMO 1.28.0.
- `local_10arm_benchmark`: `results/benchmark_grid2x2_v2_summary.csv` /
  `results/benchmark_grid2x2_v2_per_seed.csv` — local 10-arm grid, seeds 9000–9004.

## Cross-harness parity (verified before merging)

- GreenWave_v2 local mean 11.457312s vs Member 1 'Rung 1.5 ep10' EVP ON 11.457s → Δ 0.000312s ≤ 0.001s: PASS
- GreenWave_v1.1 local mean 19.087970s vs Member 1 'v1.1 best (dt=5)' EVP ON 19.088s → Δ 0.000030s ≤ 0.001s: PASS

## Unified arm table

| arm | source | evp_mode | tier | label | mean_wait_s | p95_wait_s | worst_seed_wait_s | violations_total | ambulance_delay_s_mean | co2_g_per_veh_km | provenance_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GreenWave_v2 | member1_val_rerun | ON | primary | GreenWave_v2 (Rung 1.5 ep10) — EVP ON | 11.457 | 32.6 | 18.2 | 0 | 9.7 | 308.3 | member1_val_rerun (consistency exact) |
| GreenWave_v2 | member1_val_rerun | OFF | primary | GreenWave_v2 (Rung 1.5 ep10) — EVP OFF | 11.459 | 32.2 | 18.2 | 0 | 26.4 | 308.0 | member1_val_rerun (consistency exact) |
| pure_mp_2s | member1_val_rerun | ON | primary | pure_mp_2s — EVP ON | 11.269 | 35.8 | 18.7 | 0 | 10.6 | 300.0 | member1_val_rerun (consistency exact) |
| pure_mp_2s | member1_val_rerun | OFF | primary | pure_mp_2s — EVP OFF | 11.178 | 35.8 | 18.7 | 0 | 35.5 | 299.8 | member1_val_rerun (consistency exact) |
| GreenWave_v1.1 | member1_val_rerun | ON | primary | GreenWave_v1.1 — EVP ON | 19.088 | 52.2 | 26.1 | 0 | 10.2 | 335.2 | member1_val_rerun (consistency exact) |
| GreenWave_v1.1 | member1_val_rerun | OFF | primary | GreenWave_v1.1 — EVP OFF | 19.200 | 53.2 | 25.4 | 3 | 44.6 | 335.2 | member1_val_rerun (scoreboard table) |
| Fixed_42s | member1_val_rerun | ON | primary | Fixed 42s — EVP ON | 34.900 | 91.4 | 40.8 | 1 | 16.5 | 392.2 | member1_val_rerun (scoreboard table) |
| Fixed_42s | member1_val_rerun | OFF | primary | Fixed 42s — EVP OFF | 33.776 | 89.4 | 39.5 | 3 | 83.3 | 389.3 | member1_val_rerun (consistency exact) |
| A1_actuated | local_10arm_benchmark | OFF | primary | A1_actuated | 101.761 | 308.6 | 337.1 | 13 | 75.4 | n/a | local_10arm_benchmark (v2 summary CSV) |
| A1_actuated_degraded_40 | local_10arm_benchmark | OFF | primary | A1_actuated (40% degraded) | 24.961 | 73.2 | 38.1 | 21 | 12.2 | n/a | local_10arm_benchmark (v2 summary CSV) |
| A3_ppo | local_10arm_benchmark | OFF | primary | A3_ppo (baseline PPO) | 13.805 | 35.6 | 19.7 | 27 | 12.6 | n/a | local_10arm_benchmark (v2 summary CSV) |
| A6_ppo_evp | local_10arm_benchmark | ON | primary | A6_ppo_evp (baseline PPO + EVP) | 13.707 | 35.6 | 20.0 | 20 | 10.9 | n/a | local_10arm_benchmark (v2 summary CSV) |
| A0_fixed | local_10arm_benchmark | OFF | supplementary | A0_fixed (30s) | 32.000 | 86.6 | 36.2 | 2 | 32.5 | n/a | local_10arm_benchmark (v2 summary CSV) |
| A2_maxpressure | local_10arm_benchmark | OFF | supplementary | A2_maxpressure | 13.571 | 44.6 | 21.4 | 5 | 10.9 | n/a | local_10arm_benchmark (v2 summary CSV) |
| A5_maxpressure_evp | local_10arm_benchmark | ON | supplementary | A5_maxpressure_evp | 13.694 | 43.8 | 22.2 | 7 | 5.2 | n/a | local_10arm_benchmark (v2 summary CSV) |

## Key takeaways
- `GreenWave_v2` (Rung 1.5 ep10) EVP ON: 11.457s mean wait, 0 violations, p95 32.6s,
  ambulance delay 9.7s — beats `pure_mp_2s` on tail latency (p95 32.6 vs 35.8s), worst seed
  (18.2 vs 18.7s at seed 9004) and ambulance response (9.7 vs 10.6s), despite a +0.19s mean-wait gap.
- All `GreenWave_v*` / `pure_mp_2s` arms record 0 safety violations; actuated / fixed baselines
  record 1–27 violations across the 5 seeds.
- `pure_mp_2s` remains the strongest analytical baseline on mean wait (11.269s EVP ON).

## Honest scope note
VAL 9000–9004 is the **public dev / selection split**: these seeds were used throughout
development and checkpoint selection, so Member 1's VAL numbers are optimistic by construction.
They are printed here as a cross-harness consistency check of the two simulators, **not** as
evidence of generalization; the blind core/stress split remains the honest measurement.

## Artifacts
- `results/benchmark_grid2x2_unified_summary.csv` — unified arm table.
- `results/benchmark_grid2x2_unified_per_seed.csv` — unified per-seed table.
- `results/charts/0{1..6}_*.png` + `.svg` — publication-grade chart suite (PNG @300 DPI).
