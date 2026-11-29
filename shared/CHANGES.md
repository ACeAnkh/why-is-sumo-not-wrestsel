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
