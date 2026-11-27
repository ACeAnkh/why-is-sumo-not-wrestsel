# 02 RL policy - Member 2

Goal: a small PPO policy (shared across junctions) competitive with MaxPressure, trained with the shield in the loop. "Does not beat MaxPressure" is a legitimate, reportable outcome (see Go/No-Go).

## Day-1 smoke test (blocking)
Pin versions in `requirements.txt`; train 20 episodes with sumo-rl (PettingZoo parallel + SuperSuit + SB3 PPO, following sumo-rl's own PPO example) on OUR `grid2x2.net.xml`. If not working by end of **Sat 28 Nov**, switch to **Plan B**: one PPO agent controlling all 4 junctions (MultiDiscrete action, shared per-junction encoder). Plan B weakens 4x4 transfer (H5) - then tile the same encoder or drop H5.

## Environment wrapper (`member2_rl/rl_engine/env_wrapper.py`)
- `SumoEnvironment(use_gui=False, delta_time=5, yellow_time=3, min_green=10, max_green=60, enforce_max_green=True, time_to_teleport=-1)`.
  Verified in sumo-rl source: phase changes are ignored until yellow_time + min_green (13 s) have elapsed, so effective cadence is ~15 s; `enforce_max_green` defaults to False.
- Observation via custom `observation_class` (supported by sumo-rl): one-hot phase, min-green flag, time-in-phase/60, per-approach queue + occupancy from the **80 m detector window** with noise from `member1_sim_shield/shield/sensing.py`. **No ambulance flags** (shield owns emergencies). Local signals only.
- The shield vetoes illegal switches; the env executes the shield's decision and logs `shield_override`.
- Train with EVP active in ~40% of episodes (0-3 ambulances) so recovery after preemption is learned.
- Reward: **R1** = sumo-rl `diff-waiting-time` (or `pressure`). **R2** = R1 + 0.5 x bus-weighted wait (bus weight 5, clipped) + aging term clipped at 5x. CO2 NOT in the reward (outcome only). Keep the simpler of R1/R2 if validation is equal.
- Randomisation: `demand_gen.py --scenario train` (seeds 0-8999), noise level in [0, 2x], driver sigma/tau jitter.

## Training (`member2_rl/rl_engine/train_ppo.py`)
PPO, MLP [64,64], ent_coef 0.01, gamma 0.99, 4 parallel envs; `VecNormalize` only for observation/return scaling (it does not balance reward terms). Measure wall-time per episode on Day 1 (SUMO simulates an hour in <1 s; TraCI/Python overhead dominates) and set the budget from it. Validate every 10 episodes on 5 validation seeds using `metrics.py`; keep best checkpoint, patience 5. Log `results/training_history.csv` (episode, reward, validation avg_wait_s, invariant violations). Train 3 seeds; report the spread.

## Evaluation
`member2_rl/rl_engine/evaluate.py` calls the same harness as M1 (same CLI and output schema) for A3/A6/A7. No test-seed access before Gate 2.

## Export + edge benchmark (Should)
Export to ONNX/TorchScript; measure single-thread CPU inference latency (median/p99) on a laptop and, if you can borrow one, a Raspberry-Pi-class board. Real feasibility evidence for the paper.

## Go/No-Go (Thu 3 Dec)
RL is the headline only if, vs MaxPressure+shield (paired CIs), it wins or ties on mean person-wait, p95 and worst-approach wait in tidal_surge and OOD. Otherwise use the fallback story (docs/00 s3).

## After 3 Dec
Co-write Technical Design (algorithm, protocol, results, limitations) and verification; produce training-curve and ablation figures.
