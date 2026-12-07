# grid2x2 Discovery Inventory — GreenWave Edge WFEO 2027 Challenge 3

Inventory of baseline arms (A*) and grid2x2 traffic/demand scenarios in the repo
plus Member 1's locked validation bundle. Produced for the unified benchmark runner
`scripts/benchmark_grid2x2_all.py` (Suite A = Member 1 locked `val_9000`–`val_9004`).

## Member 1 bundle (READ-ONLY)
`C:\Users\REACTOR\Downloads\greenwave-v1.1-s4b-ep10`

### SUMO assets (Suite A network + locked validation routes)
| File | SHA256 | Notes |
|---|---|---|
| `sumo_assets/grid2x2.net.xml` | 2df7a081b3fcd33235af4b8a99c8f08ebfffa36ac1cdbd295b0f302852fb7fd7 | 2x2 grid; TLS ids `A0 A1 B0 B1`; phases NS-green(42s)/NS-yellow(3s)/EW-green(42s)/EW-yellow(3s) |
| `sumo_assets/routes/val_9000.rou.xml` | d9e57af6a7f7cda2734c2ba392aec4674f193fb9ad2faf030904d529bccd65d0 | locked validation route, seed 9000 |
| `sumo_assets/routes/val_9001.rou.xml` | 2bf9ef0f29c0d89d1e6198caaac64f6ef4c7e8ac7863f8f3d2c8cd81734aee8e | locked validation route, seed 9001 |
| `sumo_assets/routes/val_9002.rou.xml` | 53be7676332206441015550cb1b12ebb1b1c01e8cb3f67dce4ac763cc3eb8b49 | locked validation route, seed 9002 |
| `sumo_assets/routes/val_9003.rou.xml` | e6b1781526a46b09a2f2ada17991368f1ea59eb9e9ad5657cd23f5e2bf8177b0 | locked validation route, seed 9003 |
| `sumo_assets/routes/val_9004.rou.xml` | 2d5764723d7b876956886a1cbde3f46d1f4be0585edfcb7f8c26288faf364f79 | locked validation route, seed 9004 |

### Model + runtime
- `model/best.pt` — sha256 `917503936622d957fd1f0af980a70a30169b728e10876b5873511f2a6b1d5722`, 29027 bytes, `n_feat=28`, `n_act=2`, `hidden=64`, episode 10
- `manifest.json` — release `greenwave-v1.1-s4b-ep10`, schema `greenwave/deploy.v1`
- `runtime/` — sealed 28D inference runtime: `greenwave_controller.py` (`GreenWaveController`), `policy.py` (`ActorCritic`/`GreedyPolicy`/`load_policy`), plus bundled `core/` (M1 `shield/`, `sumo_env/metrics.py`, M2 `rl_engine/env_wrapper.py`, `shared/config.py|provenance.py`)
- Loaded via `sys.path` insertion of the bundle `runtime/` dir; **nothing inside the bundle is edited**

### Member 1 reference values (manifest.json, `reference_5seed` / `per_seed`, EVP condition)
| seed | avg_wait_s | p95_wait_s | amb_timeloss_mean_s | amb_n | switches | safety_violations |
|---|---|---|---|---|---|---|
| 9000 | 17.557 | 46.0 | 10.04 | 1 | 502 | 0 |
| 9001 | 15.92 | 46.0 | null | 0 | 506 | 0 |
| 9002 | 16.709 | 47.0 | null | 0 | 480 | 0 |
| 9003 | 19.14 | 53.0 | 10.4 | 1 | 470 | 0 |
| 9004 | 26.114 | 69.0 | null | 0 | 477 | 0 |
| 5-seed evp avg_wait_s | 19.088 | — | — | — | — | 0 |

Parity check performed: `GreenWaveController(seed=9000, mode="rl-evp").run()` → `avg_wait_s=17.5566`, `p95_wait_s=46.0`, `safety_violations=0`, `n_collisions=0` — matches Member 1's seed-9000 reference.

---

## Suite A — Member 1 locked validation routes (`val_9000`–`val_9004`)
Network: Member 1's `sumo_assets/grid2x2.net.xml` (above).
Routes: `sumo_assets/routes/val_XXXX.rou.xml` (above). Seeds 9000–9004.
These are the sealed validation set; seed range `val: [9000, 9004]` per `configs/params.yaml` and manifest `protocol.val_seeds`.

## Suite B — repo extra `grid2x2` scenarios
**None found.** The repo's `demand_gen.py` can generate scenarios (`normal_peak`, `tidal_surge`, `multi_emergency`, `oversat`, `ood_heavy_turns`, `train`) but every generated route file in `results/routes/` is built on the repo's *own* `member1_sim_shield/sumo_env/organic/organic2x2.net.xml` (SHA `46cc54bf...`), which is a **different network** from Member 1's `grid2x2.net.xml` (SHA `2df7a081...`). There are no repo-generated route files for Member 1's `grid2x2.net.xml`, and no separate `grid2x2` scenario suite exists in `results/routes/`. Suite B is therefore empty for this benchmark; only Suite A (Member 1 locked val routes on Member 1's grid2x2.net.xml) is runnable.

Note: `results/routes/val_9000.rou.xml`…`val_9004.rou.xml` exist in the repo but have **different SHA256** than Member 1's locked routes (e.g. repo val_9000 = `631f3724...` vs Member 1 = `d9e57af6...`), so they are **not** the locked Suite A routes and are not used.

---

## Discovered baseline arms (A*) implemented in this repo

Sources: `member1_sim_shield/sumo_env/run_baseline.py`, `run_all_baselines.py` (ARMS list), `member2_rl/rl_engine/` (RL arms), `member2_rl/rl_engine/models/`.

| Arm | Controller (run_baseline.py `--controller`) | Implemented? | Runnable on grid2x2? | Notes |
|---|---|---|---|---|
| `A0_fixed` | `fixed` | Yes | Yes | Fixed-time, green held `fixed_green_s` (runner uses 42 s to match Member 1's fixed arm / `eval.fixed_green_s`) |
| `A1_actuated` | `actuated` | Yes | Yes | Gap-out actuated; min_green 10 s, max_green 60 s, yellow 3 s, decisions every 5 s |
| `A2_maxpressure` | `maxpressure` | Yes | Yes | Max-pressure phase selection; min/max green, yellow via shield |
| `A1_actuated_degraded_40` | `actuated_degraded_40` | Yes | Yes | Actuated with 40% induction-loop sensor accuracy (fault injection) |
| `A3_ppo` | (RL policy `ppo.PPO`) | Yes (member2_rl) | **No** | `models/best.pt` is `n_feat=20`; the grid2x2 env produces a wider observation (28-D comm / 24-D base + neighbours + pressure), so `evaluate.py` aborts on observation-dimension mismatch. Excluded from the runnable set; would require re-export/training on grid2x2. |
| `A6_ppo_evp` | (RL policy `ppo.PPO`) | Yes (member2_rl) | **No** | Same observation-dimension incompatibility as `A3_ppo`. |

### Arms named in interfaces/plans but NOT implemented in this repo
`A4_fixed_evp`, `A5_maxpressure_evp`, `A7_faults_tiers_on`, `A7_faults_tiers_off` appear as directory/run names in `shared/INTERFACES.md` and `member1_sim_shield/PROMPT.md`, but there is **no runnable implementation** for them in `run_baseline.py`/`run_all_baselines.py`. They are planned M1 arms, not part of the discovered runnable set.

## Runnable arm set for `benchmark_grid2x2_all.py --arms all`
`A0_fixed`, `A1_actuated`, `A2_maxpressure`, `A1_actuated_degraded_40`, `GreenWave_v1.1` (Member 1 sealed champion, `rl-evp` mode).

## Common run constraints enforced by the runner (identical across every arm)
- SUMO binary: `sumo.exe` resolved via `sumolib.checkBinary` / `SUMO_BIN` (same exe for all arms)
- Network: Member 1's `sumo_assets/grid2x2.net.xml`
- Route: Suite A `sumo_assets/routes/val_<seed>.rou.xml`
- Horizon: 3600 s (hard end 7200 s)
- Random seed: passed via `--seed` to SUMO
- Collision flags: `--collision.action warn --collision.check-junctions true --collision.mingap-factor 0.3`
- Shield invariants I1–I8 active for every arm (real per-second TraCI collision counts are measured, never hardcoded to 0)
- KPIs from `metrics.py` only; safety invariants from `shield/invariants.py` (`check_run`)

## Python / SUMO environment used
- Executable: `C:\Users\REACTOR\Downloads\wfeo-traffic-agent-kit-v4\wfeo-traffic-agent-kit-v4\.venv\Scripts\python.exe`
- Packages: torch 2.15.0+cpu, sumolib 1.28.0, traci, numpy, pyyaml
- SUMO: `C:\Program Files (x86)\SUMO\bin\sumo.exe` (sumo 1.28.0 via sumolib)
