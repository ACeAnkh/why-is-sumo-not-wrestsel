---
name: wfeo-rl
description: Member 2 skill - sumo-rl PPO with parameter sharing, noisy local observations, shield-in-the-loop training, checkpoint selection, export and latency benchmark. Use when editing member2_rl/rl_engine/.
---
# wfeo-rl
Plan: `member2_rl/PLAN_RL.md`. Constants: `configs/params.yaml`.
## Do
- Day-1 smoke test on OUR net first; Plan B if SuperSuit/SB3 fight you by 28 Nov.
- `enforce_max_green=True`; remember effective switching cadence ~15 s (yellow+min_green lockout).
- Observation: 80 m detector window + noise from `member1_sim_shield/shield/sensing.py`; no ambulance flags; no global info.
- Start with `diff-waiting-time` or `pressure`; add bus/aging terms only after R1 trains; CO2 stays out of the reward.
- Validate on 5 validation seeds with metrics.py; 3 training seeds; report spread.
## Gotchas
- VecNormalize rescales, it does not balance reward terms.
- Never evaluate on test seeds before Gate 2; never tune on them.
- Go/No-Go 3 Dec: if PPO does not tie/beat MaxPressure+shield, say so and switch the headline.

## Handoffs (details: `member2_rl/PROMPT.md`, `shared/INTERFACES.md`)
- Observation = `SensingModel.observe(...)["policy"]` only; call `Shield.filter` every tick; never import from or edit `member1_sim_shield/`.
- Export `policy.onnx` + `policy_meta.json` (feature_order, params_sha) by Gate 2; write A3/A6 runs in the I-4 run directory via `evaluate.run`.
- Run `make align AS=M2` before you commit; use `skills/wfeo-align` for any request that touches M1's code or shared files.
