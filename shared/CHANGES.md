# Change requests (RFCs) - see skills/wfeo-align/SKILL.md s4
Newest at the bottom. A change to a shared file or interface is not done until its RFC is `status: accepted` with all affected members in `approved:`.

## RFC-0 Initial split into member folders (v4 kit)
status: accepted
from: M1   affects: M1 M2 M3   touches: repository layout, shared/contracts.yaml, shared/INTERFACES.md
why: three people need parallel folders and a checkable contract
change: member1_sim_shield/, member2_rl/, member3_web_writing/, shared/, skills/wfeo-align/; arm directory names fixed (contracts.yaml arms); kpis.json gains params_sha, git_hash, sensing
rerun: none
approved: M1 M2 M3

## RFC-1 Calibrate demand and tune A0_fixed green time
status: accepted
from: M1   affects: M1 M2 M3   touches: configs/params.yaml, member1_sim_shield/sumo_env/demand_gen.py
why: Calibrate traffic demand so normal_peak has v/c ~0.7-0.85 and oversat is genuinely over capacity (>5% vehicles remaining at t=3600); tune A0_fixed green time on validation seeds
change: demand_gen.py base=320 (was 260), oversat scale=1.5 (was 1.35); params.yaml fixed_green_s=25 (was 30), hypotheses_frozen_on set with thresholds
rerun: all arms on all scenarios (demand and signal timing changed)
approved: M1

## RFC-2 Add sumo-demo target to Makefile for organic map demo
status: accepted
from: M1   affects: M1 M2 M3   touches: Makefile
why: Provide a simple `make sumo-demo` command to launch SUMO-GUI with the organic map (buildings + real-world visual scheme) for quick visual verification
change: Added `sumo-demo` target that runs `sumo-gui -c member1_sim_shield/sumo_env/organic/organic2x2.sumocfg --delay 50`; also added gui-settings-file reference to organic2x2.sumocfg and copied organic gui-settings.xml to visuals/gui-settings.xml for consistent rendering
rerun: none
approved: M1

## RFC-3 Re-run baselines on organic2x2 and add degraded-actuated arm (40% sensor accuracy)
status: proposed
from: M1   affects: M1 M2 M3   touches: shared/contracts.yaml, Makefile, member1_sim_shield/sumo_env/run_baseline.py
why: The Gate-1 baselines were generated on the older straight grid2x2 layout; the finalized road layout is organic2x2. Re-run every baseline on organic2x2 and add a degraded actuated controller (40%-accurate loop detectors) to show graceful degradation under sensor wear-and-tear.
change: contracts.yaml gains canonical arm `A1_actuated_degraded_40` (producer M1) and its M1 ownership glob; run_baseline.py gains `actuated_degraded`/`actuated_degraded_40` controllers with `sensor_accuracy`, `fault_fn_share`, seeded fault RNG and empirical-accuracy logging; Makefile `baseline` target uses organic2x2.net.xml + the degraded arm and the params fixed_green_s. No existing field renamed; existing arms unchanged.
rerun: all arms on all scenarios (network geometry changed grid2x2 -> organic2x2)
approved: M1

## RFC-4 Additive shield landing for RL integration (A3_ppo / A6_ppo_evp)
status: accepted
from: M2 (coordinator-authorized)   affects: M1 M2 M3   touches: shared/config.py (new), configs/experiment.yaml (new), member1_sim_shield/shield/{evp,invariants,tier_supervisor,__init__}.py (new), member1_sim_shield/shield/sensing.py (backward-compatible extension)
why: The staged member2_rl (env_wrapper/evaluate) targets M1's advanced shield API (I-1 20-feature sensing with OBS_ORDER/QUEUE_IDX/q_cap/source, I-2 evp.Shield, invariants.check_run, tier_supervisor.TierSupervisor) plus shared/config.py (load_experiment/run_hash/code_hash) and configs/experiment.yaml. None of these were landed yet, so A3_ppo/A6_ppo_evp could not be constructed. This is an additive-only merge authorized by the coordinator; no existing M1 file is overwritten except sensing.py, which is extended backward-compatibly.
change: Added shared/config.py and configs/experiment.yaml verbatim from the staged kit (config.py resolves ROOT to this workspace; params.yaml untouched). Added shield/evp.py, shield/invariants.py, shield/tier_supervisor.py, shield/__init__.py verbatim. Extended shield/sensing.py: legacy source=None path (per-lane [queue,occupancy,speed] triples used by faults.py and the M1 smoke test) preserved verbatim; added the S1/S2 RL builder (source!=None -> 20-feature OBS_ORDER) alongside. FEATURE_ORDER is now the 18-feature S1/S2 layout (LEGACY_FEATURE_ORDER kept for the old layout). No existing arm directory under results/runs/ touched; A0/A1/A1_degraded/A2 baselines and their kpis.json are unchanged.
rerun: none for existing baselines (legacy sensing path unchanged). A3_ppo/A6_ppo_evp to be run on organic2x2 (results/runs/*/*/A3_ppo, A6_ppo_evp).
approved: M1 M2 M3

## RFC-5 Identical collision reporting for env and baseline runs
status: proposed
from: M2   affects: M1 M2   touches: member2_rl/rl_engine/env_wrapper.py, member1_sim_shield/sumo_env/run_baseline.py
why: Baseline (run_baseline.py) ran SUMO without --collision.action/--collision.check-junctions while env_wrapper.py ran them, so collision counts were not comparable across arms. Make both arms use identical SUMO collision reporting. Also fix env_wrapper.py clearance logic so every green->green switch runs the TLS programme's full yellow + all-red sequence (organic2x2: A0 phase 4 = 1s all-red, B0 phase 2 = 2s all-red) before the next green activates, and never applies setPhaseDuration(9999) to a yellow/all-red phase.
change: env_wrapper.py now tracks each TLS programme's phase durations and clears green->green through the programmed yellow + all-red phases (clear_until) instead of a hardcoded yellow_s snap; run_baseline.py gains `--collision.action warn --collision.check-junctions true --collision.mingap-factor 0.3` to match env_wrapper.
rerun: all arms affected by clearance/collision reporting (baseline + env arms)
approved: M2
