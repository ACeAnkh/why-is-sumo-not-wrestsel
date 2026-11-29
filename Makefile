SHELL := /bin/bash
SUMO_HOME ?= $(shell python3 -c "import sumo;print(sumo.SUMO_HOME)")
export SUMO_HOME
# member1_sim_shield exposes `shield.*`; member2_rl exposes `rl_engine.*`
export PYTHONPATH := $(CURDIR)/shared:$(CURDIR)/member1_sim_shield:$(CURDIR)/member2_rl:$(SUMO_HOME)/tools:$(PYTHONPATH)
SCEN  ?= normal_peak tidal_surge multi_emergency oversat
SEEDS ?= $(shell seq 100000 100009)
JOBS  ?= 4
R := results
S := member1_sim_shield/sumo_env

# ---- M1 -------------------------------------------------------------------
net: ; bash $(S)/make_net.sh
demand: ; mkdir -p $(R)/routes; for sc in $(SCEN); do for s in $(SEEDS); do python3 $(S)/demand_gen.py --scenario $$sc --seed $$s --split test --out $(R)/routes/$${sc}_$$s.rou.xml || exit 1; done; done
baseline: demand
	@rm -f $(R)/jobs.txt; for sc in $(SCEN); do for s in $(SEEDS); do b=$(R)/runs/$$sc/$$s; \
	 echo "python3 $(S)/run_baseline.py --net $(S)/organic/organic2x2.net.xml --route $(R)/routes/$${sc}_$$s.rou.xml --controller fixed --seed $$s --out $$b/A0_fixed" >> $(R)/jobs.txt; \
	 echo "python3 $(S)/run_baseline.py --net $(S)/organic/organic2x2.net.xml --route $(R)/routes/$${sc}_$$s.rou.xml --controller actuated --seed $$s --out $$b/A1_actuated" >> $(R)/jobs.txt; \
	 echo "python3 $(S)/run_baseline.py --net $(S)/organic/organic2x2.net.xml --route $(R)/routes/$${sc}_$$s.rou.xml --controller actuated_degraded_40 --seed $$s --out $$b/A1_actuated_degraded_40" >> $(R)/jobs.txt; \
	 echo "python3 $(S)/run_baseline.py --net $(S)/organic/organic2x2.net.xml --route $(R)/routes/$${sc}_$$s.rou.xml --controller maxpressure --seed $$s --out $$b/A2_maxpressure" >> $(R)/jobs.txt; done; done
	xargs -P $(JOBS) -I{} sh -c "{} >/dev/null" < $(R)/jobs.txt
tables: ; python3 $(S)/make_tables.py A0_fixed
test: ; python3 -m pytest -q; rc=$$?; if [ $$rc -eq 5 ]; then echo "no tests collected yet (expected before M1/M2 add theirs)"; exit 0; fi; exit $$rc

# sumo-demo: launch SUMO-GUI with the organic map (buildings + real-world scheme)
sumo-demo:
	sumo-gui -c $(S)/organic/organic2x2.sumocfg --delay 50

# ---- ALL: integration check (see skills/wfeo-align/SKILL.md) ---------------
# Usage: make align            -> report only, exit 0 unless a due artifact is broken
#        make align AS=M2      -> also check M2 did not edit files it does not own (needs git)
#        make align-strict     -> exit 1 on any WARN/MISSING/INVALID (use at Gate 3 and Freeze)
#        make lock             -> record KPI/params/schema hashes in shared/LOCK.json (28 Nov freeze)
# NOTE: AS is a built-in make variable (the assembler), so only honour it when given on the command line.
WHO := $(if $(filter command line,$(origin AS)),$(AS),)
align: ; python3 skills/wfeo-align/scripts/align_check.py $(if $(WHO),--as $(WHO),)
align-strict: ; python3 skills/wfeo-align/scripts/align_check.py --strict $(if $(WHO),--as $(WHO),)
lock: ; python3 skills/wfeo-align/scripts/align_check.py --write-lock

.PHONY: net demand baseline tables test align align-strict lock
