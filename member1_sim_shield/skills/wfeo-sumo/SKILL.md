---
name: wfeo-sumo
description: Member 1 skill - SUMO networks, seeded demand, baselines (fixed/actuated/MaxPressure), KPI extraction, eval harness, sensing/fault models, EVP, tier supervisor, invariants. Use when editing member1_sim_shield/sumo_env/ or member1_sim_shield/shield/.
---
# wfeo-sumo
Plan: `member1_sim_shield/PLAN_SUMO_EVAL.md`, `docs/05_EVAL_PROTOCOL.md`, `docs/06_CONTROLLER_SPEC.md`.
## Do
- Generate networks with `make net` (netgenerate); never hand-edit .net.xml.
- Generate routes only with `demand_gen.py --split {train,val,test}`; it refuses seed/split mismatches.
- Compute KPIs only with `metrics.py` (includes unfinished trips, depart delay, arrivals-in-window throughput, CO2 g/veh-km).
- Keep `--time-to-teleport -1`; keep headless `sumo`.
- Write pytest tests for every invariant before writing EVP/tier code.
## Gotchas
- waitingTime excludes departDelay; ambulance KPI = timeLoss on 2-junction corridors.
- Fixed-time green must be tuned on validation seeds; record it in params.yaml.
- `oversat` must truly exceed capacity - verify with vehicles remaining at t=3600.
- Tier triggers are input-health based, not KPI based (docs/06).

## Handoffs (details: `member1_sim_shield/PROMPT.md`, `shared/INTERFACES.md`)
- Every run directory follows I-4 (kpis.json with `params_sha`/`git_hash`/`sensing`, `invariants.json`, `audit.log`); arm dirs use the canonical ids in `shared/contracts.yaml`.
- `sensing.FEATURE_ORDER` is yours; M2 consumes it. Never give `shield_only` data to the policy.
- Run `make align AS=M1` before you commit; use `skills/wfeo-align` for any change to params, metrics, protocol or schema.
