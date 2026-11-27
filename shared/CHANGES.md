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
