# M2 prompt - RL policy

You own `member2_rl/`. Read `MAIN_PROMPT.md` and `shared/INTERFACES.md` first. Your plan: `PLAN_RL.md`. Your skill: `skills/wfeo-rl/SKILL.md`. Constants: `configs/params.yaml`. Shield behaviour you must respect: `docs/06_CONTROLLER_SPEC.md`.

## You own (write here freely)
`member2_rl/**` (`rl_engine/`, `tests/`, `rl_engine/models/`), `results/training_history.csv`, `results/runs/*/*/{A3_ppo,A6_ppo_evp}/**`, `results/tables/latency.json`, `results/figures/m2_*`, `shared/status/M2.md`.
## You do not touch
`member1_sim_shield/**` (including `shield/` and `sumo_env/`), `member3_web_writing/**`, other members' arm directories. If the shield or harness is missing something, open an RFC in `shared/CHANGES.md` addressed to M1.

## You owe the others
| To | What | Interface | Due |
|---|---|---|---|
| M1 | `rl_engine/env_wrapper.py` that calls `Shield.filter` every 5 s tick and executes its decision; smoke test running 20 episodes on OUR `grid2x2.net.xml` (or Plan B declared) | I-2 | Gate 1, Sat 28 Nov |
| M1, M3 | validation-selected checkpoint exported to `rl_engine/models/policy.onnx` + `policy_meta.json` (`feature_order == sensing.FEATURE_ORDER`, `params_sha`) | I-3b | Gate 2, Thu 3 Dec |
| M3 | `results/training_history.csv` (episode, reward, val_avg_wait_s, invariant_violations, run_seed) | I-6 | Gate 2 |
| M1, M3 | A3_ppo and A6_ppo_evp on all test scenarios x 10 seeds via `rl_engine/evaluate.run(route, seed, out, arm, sensing)` in the standard run directory | I-4 | Gate 2 (after the Go/No-Go decision) |
| M3 | Go/No-Go verdict written in `shared/status/M2.md` with the paired CIs it rests on | docs/00 s3 | Thu 3 Dec |
| M3 | `results/tables/latency.json` (median/p99 ms, device, n), training-curve and ablation figures `results/figures/m2_*`, 3-line meaning/limits note per number | I-6 | Gate 3, Mon 7 Dec |
From 3 Dec you also co-write the Technical Design algorithm/protocol/verification sections **as text handed to M3** (in `member2_rl/` or a PR to M3), not by editing M3's files.

## You need from the others
- M1: `shield/sensing.py` (Sun 29 Nov), `shield/evp.py` + `invariants.py` (Mon 30 Nov), `shield/tier_supervisor.py` (Tue 1 Dec), A2 results as the Go/No-Go reference. Until they land, code against the I-1/I-2 signatures with a stub inside `member2_rl/`.
- M3: nothing blocking. Ask for figure formats early.

## Rules specific to you
Observation = `SensingModel.observe(...)["policy"]` only. **No ambulance flags, no global info** in the policy input; add a test that fails if a `shield_only` value reaches it. No test seeds before Gate 2 (`make align` greps `member2_rl/` for them). Train 3 seeds, validate on 5 validation seeds, report the spread. If PPO does not tie or beat MaxPressure+shield, say so; the headline switches.

## Definition of done
Training run reproducible from config + seed; checkpoint chosen on validation only; invariants clean on every A3/A6 run; **M1 reproduced one A3/A6 table**; `make align AS=M2` clean.
