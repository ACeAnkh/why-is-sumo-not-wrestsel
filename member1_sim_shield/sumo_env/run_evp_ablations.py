#!/usr/bin/env python3
"""Run EVP ablation arms: A4_fixed_evp (Fixed-time + EVP shield) and A5_maxpressure_evp (MaxPressure + EVP shield).

Resumable, PID-locked, logs to results/evp_ablations.log.
Uses ProcessPoolExecutor(max_workers=2) for parallel execution.
Skips any valid completed cell (has kpis.json + invariants.json with violations=0).
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["MPLBACKEND"] = "Agg"

import argparse
import concurrent.futures
import glob
import json
import os
import shutil
import signal
import sys
import time
import yaml

# Add paths
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
S = os.path.join(ROOT, "member1_sim_shield", "sumo_env")
SHIELD = os.path.join(ROOT, "member1_sim_shield", "shield")
for p in (os.path.join(ROOT, "shared"), os.path.join(ROOT, "member1_sim_shield"), S, SHIELD):
    if p not in sys.path:
        sys.path.insert(0, p)

import traci
from metrics import kpis
from provenance import params_sha, git_hash
from replay_recorder import ReplayRecorder
from shield.evp import Shield
from shield.sensing import SensingModel, QUEUE_IDX

# Load params from configs/params.yaml
PARAMS_PATH = os.path.join(ROOT, "configs", "params.yaml")
with open(PARAMS_PATH) as f:
    PARAMS = yaml.safe_load(f)

FIXED_GREEN_S = PARAMS["signal"]["fixed_green_s"]
HORIZON_S = PARAMS["sim"]["horizon_s"]
HARD_END_S = PARAMS["sim"]["hard_end_s"]
MEASURE_FROM_S = PARAMS["sim"]["measure_from_s"]
MEASURE_TO_S = PARAMS["sim"]["measure_to_s"]
TELEPORT = PARAMS["sim"]["teleport"]
TEST_SEEDS = list(range(PARAMS["seeds"]["test"][0], PARAMS["seeds"]["test"][1] + 1))
SCENARIOS = ["normal_peak", "tidal_surge", "multi_emergency", "oversat"]

NET2X2 = os.path.join(S, "organic", "organic2x2.net.xml")
RESULTS = os.path.join(ROOT, "results")
LOG = os.path.join(RESULTS, "evp_ablations.log")
LOCK = os.path.join(RESULTS, ".evp_ablations.lock")

YELLOW = 3
MIN_G = 10
MAX_G = 60
DT = 5


class _SubSource:
    """Sensing source fed by one TraCI subscription per step."""
    def __init__(self, env):
        self.env = env

    def lanes(self, tl_id):
        return self.env._lanes_by_tl[tl_id]

    def lane_vehicles(self, lane):
        return int(self.env._sub.get(lane, {}).get(traci.constants.LAST_STEP_VEHICLE_NUMBER, 0))

    def lane_occupancy(self, lane):
        return float(self.env._sub.get(lane, {}).get(traci.constants.LAST_STEP_OCCUPANCY, 0.0)) / 100.0

    def lane_speed(self, lane):
        return float(self.env._sub.get(lane, {}).get(traci.constants.LAST_STEP_MEAN_SPEED, 0.0))

    def phase(self, tl_id):
        return int(self.env.cur[tl_id])

    def phase_elapsed(self, tl_id):
        return float(self.env.t - self.env._phase_t0.get(tl_id, 0))

    def sim_time(self):
        return float(self.env.t)

    def emergency_vehicles(self):
        return self.env.emergency_vehicles()


class FixedController:
    """Fixed-time controller with given green duration."""
    def __init__(self, tl, green_s):
        self.tl = tl
        self.green_s = green_s
        logic = traci.trafficlight.getAllProgramLogics(tl)[0]
        self.states = [p.state for p in logic.phases]
        self.green = [i for i, s in enumerate(self.states) if "G" in s or "g" in s]
        self.cur = self.green[0]
        self.t_phase = 0
        self.yellow_until = None
        self.next_g = None
        traci.trafficlight.setPhase(tl, self.cur)
        traci.trafficlight.setPhaseDuration(tl, 9999)

    def step(self, t):
        if self.yellow_until is not None:
            if t >= self.yellow_until:
                self.cur = self.next_g
                self.t_phase = 0
                self.yellow_until = None
                traci.trafficlight.setPhase(self.tl, self.cur)
                traci.trafficlight.setPhaseDuration(self.tl, 9999)
            return
        self.t_phase += 1
        if self.t_phase < self.green_s:
            return
        # switch to next green
        others = [g for g in self.green if g != self.cur]
        self.next_g = others[0] if others else self.cur
        if self.next_g == self.cur:
            return
        self.yellow_until = t + YELLOW
        traci.trafficlight.setPhase(self.tl, self.cur + 1)
        traci.trafficlight.setPhaseDuration(self.tl, YELLOW)

    def proposed_phase(self):
        """Return the green phase the controller would like to be in."""
        return self.cur


class MaxPressureController:
    """MaxPressure controller."""
    def __init__(self, tl):
        self.tl = tl
        logic = traci.trafficlight.getAllProgramLogics(tl)[0]
        self.states = [p.state for p in logic.phases]
        self.green = [i for i, s in enumerate(self.states) if "G" in s or "g" in s]
        self.links = traci.trafficlight.getControlledLinks(tl)
        self.cur = self.green[0]
        self.t_phase = 0
        self.yellow_until = None
        self.next_g = None
        traci.trafficlight.setPhase(tl, self.cur)
        traci.trafficlight.setPhaseDuration(tl, 9999)

    def pressure(self, gi):
        s = self.states[gi]
        p = 0
        for k, ch in enumerate(s):
            if ch in "Gg" and self.links[k]:
                i, o, _ = self.links[k][0]
                p += traci.lane.getLastStepVehicleNumber(i) - traci.lane.getLastStepVehicleNumber(o)
        return p

    def step(self, t):
        if self.yellow_until is not None:
            if t >= self.yellow_until:
                self.cur = self.next_g
                self.t_phase = 0
                self.yellow_until = None
                traci.trafficlight.setPhase(self.tl, self.cur)
                traci.trafficlight.setPhaseDuration(self.tl, 9999)
            return
        self.t_phase += 1
        if t % DT or self.t_phase < MIN_G:
            return
        best = max(self.green, key=self.pressure)
        if (best != self.cur and self.pressure(best) > self.pressure(self.cur) + 1) or self.t_phase >= MAX_G:
            if best == self.cur:
                best = [g for g in self.green if g != self.cur][0] if len(self.green) > 1 else self.cur
            if best != self.cur:
                self.next_g = best
                self.yellow_until = t + YELLOW
                traci.trafficlight.setPhase(self.tl, self.cur + 1)
                traci.trafficlight.setPhaseDuration(self.tl, YELLOW)

    def proposed_phase(self):
        """Return the green phase the controller would like to be in."""
        return self.cur


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def acquire_lock():
    if os.path.exists(LOCK):
        try:
            pid = int(open(LOCK).read().strip())
            r = subprocess.run(["tasklist", "/FI", "PID eq %d" % pid], capture_output=True, text=True)
            if str(pid) in r.stdout:
                log("Another instance running (PID %d). Exiting." % pid)
                sys.exit(0)
        except Exception:
            pass
    with open(LOCK, "w") as f:
        f.write(str(os.getpid()))


def release_lock():
    try:
        os.remove(LOCK)
    except OSError:
        pass


def run_one(scenario, seed, arm, record_replay=False):
    """Run a single (scenario, seed, arm) combination."""
    routes = glob.glob(os.path.join(RESULTS, "routes", "%s_%d.rou.xml" % (scenario, seed)))
    if not routes:
        routes = glob.glob(os.path.join(RESULTS, "routes", "*_%d.rou.xml" % seed))
    if not routes:
        return (scenario, seed, arm, "no route")
    route = routes[0]
    out = os.path.join(RESULTS, "runs", scenario, str(seed), arm)
    kpis_path = os.path.join(out, "kpis.json")
    invs_path = os.path.join(out, "invariants.json")
    if os.path.exists(kpis_path) and os.path.exists(invs_path):
        try:
            with open(invs_path) as f:
                inv = json.load(f)
            if inv.get("violations", 0) == 0:
                return (scenario, seed, arm, "skip (already valid)")
        except Exception:
            pass
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)

    # Determine controller type
    if arm == "A4_fixed_evp":
        controller_type = "fixed"
    elif arm == "A5_maxpressure_evp":
        controller_type = "maxpressure"
    else:
        return (scenario, seed, arm, "unknown arm")

    cmd = ["sumo", "-n", NET2X2, "-r", route, "--seed", str(seed), "--time-to-teleport", str(TELEPORT),
           "--device.emissions.probability", "1", "--tripinfo-output", os.path.join(out, "tripinfo.xml"),
           "--tripinfo-output.write-unfinished", "true", "--no-step-log", "true", "--no-warnings", "true", "--begin", "0"]
    traci.start(cmd)

    recorder = None
    if record_replay:
        recorder = ReplayRecorder(
            scenario=scenario, seed=seed, arm=arm,
            net="organic2x2",
            median_seed_of=None,
            measure_from=MEASURE_FROM_S, measure_to=MEASURE_TO_S
        )

    try:
            tls = [t for t in sorted(traci.trafficlight.getIDList()) if t[0] in "AB" and len(t) == 2]
            if not tls:
                raise RuntimeError("no A*/B* traffic lights in " + NET2X2)

            # Mutable time holder for sensing source
            class TimeHolder:
                def __init__(self):
                    self.t = 0
            time_holder = TimeHolder()

            # Initialize controllers and shields
            controllers = {}
            shields = {}
            cur_phase = {}
            phase_t0 = {}
            green_t0 = {}
            lane_phase = {}
            logic = {}
            yellow_of = {}
            sensing_models = {}
            audit_logs = {tl: [] for tl in tls}

            for tl in tls:
                phases = traci.trafficlight.getAllProgramLogics(tl)[0].phases
                states = [p.state for p in phases]
                green_phases = [i for i, s in enumerate(states) if "G" in s or "g" in s]
                links = traci.trafficlight.getControlledLinks(tl)

                # Controller
                if controller_type == "fixed":
                    controllers[tl] = FixedController(tl, FIXED_GREEN_S)
                else:
                    controllers[tl] = MaxPressureController(tl)

                cur_phase[tl] = green_phases[0]
                phase_t0[tl] = 0
                green_t0[tl] = 0

                # Lane -> phase mapping for shield
                lp = {}
                for gi in green_phases:
                    for k, ch in enumerate(states[gi]):
                        if ch in "Gg" and k < len(links) and links[k]:
                            lp.setdefault(links[k][0][0], gi)
                lane_phase[tl] = lp

                yof = {g: (g + 1 if g + 1 < len(states) and "G" not in states[g + 1] and "g" not in states[g + 1] else g)
                       for g in green_phases}
                yellow_of[tl] = yof

                logic[tl] = {"n_phases": len(states), "green_phases": green_phases,
                             "yellow_of": yof, "lane_phase": lp}

                # Sensing model
                for lane in dict.fromkeys(l for ls in [traci.trafficlight.getControlledLanes(tl) for tl in tls] for l in ls):
                    traci.lane.subscribe(lane, (traci.constants.VAR_WAITING_TIME,
                                                 traci.constants.LAST_STEP_VEHICLE_NUMBER,
                                                 traci.constants.LAST_STEP_OCCUPANCY,
                                                 traci.constants.LAST_STEP_MEAN_SPEED))
                sub = traci.lane.getAllSubscriptionResults() or {}

                class _Src:
                    def __init__(self, tl_id, time_holder, phase_t0_dict):
                        self.tl_id = tl_id
                        self.time_holder = time_holder
                        self.phase_t0_dict = phase_t0_dict
                    def lanes(self, tl_id):
                        return traci.trafficlight.getControlledLanes(tl_id)
                    def lane_vehicles(self, lane):
                        return int(sub.get(lane, {}).get(traci.constants.LAST_STEP_VEHICLE_NUMBER, 0))
                    def lane_occupancy(self, lane):
                        return float(sub.get(lane, {}).get(traci.constants.LAST_STEP_OCCUPANCY, 0.0)) / 100.0
                    def lane_speed(self, lane):
                        return float(sub.get(lane, {}).get(traci.constants.LAST_STEP_MEAN_SPEED, 0.0))
                    def phase(self, tl_id):
                        return int(cur_phase[tl_id])
                    def phase_elapsed(self, tl_id):
                        return float(self.time_holder.t - self.phase_t0_dict.get(tl_id, 0))
                    def sim_time(self):
                        return float(self.time_holder.t)
                    def emergency_vehicles(self):
                        out = []
                        for vid in traci.vehicle.getIDList():
                            if "amb" in vid.lower() or "emerg" in traci.vehicle.getTypeID(vid).lower():
                                lane = traci.vehicle.getLaneID(vid)
                                pos = float(traci.vehicle.getLanePosition(vid))
                                out.append({"id": vid, "lane": lane,
                                            "distance_m": max(0.0, float(traci.lane.getLength(lane)) - pos),
                                            "speed_mps": float(traci.vehicle.getSpeed(vid))})
                        return out

                src = _Src(tl, time_holder, phase_t0)
                sensing_models[tl] = SensingModel(PARAMS["sensing"], seed=seed, noise_scale=1.0, source=src)
                shields[tl] = Shield(PARAMS, sensing_models[tl], evp=True, seed=seed, logic=logic)

                # Initial filter call at t=0
                shields[tl].filter(tl, 0, cur_phase[tl])

            traci.simulationStep()
            time_holder.t = 1
            sub = traci.lane.getAllSubscriptionResults() or {}

            overrides = 0
            grants = 0

            while time_holder.t < HARD_END_S and (time_holder.t < HORIZON_S or traci.simulation.getMinExpectedNumber() > 0):
                traci.simulationStep()
                sub = traci.lane.getAllSubscriptionResults() or {}

                # Update sensing models' subscriptions
                for tl in tls:
                    src = shields[tl].sensing.source
                    if hasattr(src, '_sub'):
                        src._sub = sub

                for tl in tls:
                    # Get proposed phase from controller
                    ctrl = controllers[tl]
                    ctrl.step(time_holder.t)
                    proposed = ctrl.proposed_phase()

                    # Filter through shield
                    decision = shields[tl].filter(tl, time_holder.t, proposed)

                    if decision.phase != cur_phase[tl]:
                        cur_phase[tl] = decision.phase
                        phase_t0[tl] = time_holder.t
                        if decision.phase in logic[tl]["green_phases"]:
                            green_t0[tl] = time_holder.t
                        traci.trafficlight.setPhase(tl, decision.phase)
                        traci.trafficlight.setPhaseDuration(tl, 9999)

                    for line in decision.log_lines:
                        audit_logs[tl].append((time_holder.t, tl, line))

                    if decision.source != "policy":
                        overrides += 1
                    if decision.evp_active:
                        grants += 1

                if recorder and time_holder.t % 1 == 0:
                    recorder.capture_traci(time_holder.t)

                time_holder.t += 1

            t = time_holder.t

    finally:
        # Write audit.log
        with open(os.path.join(out, "audit.log"), "w", encoding="utf-8") as f:
            for tl in tls:
                if tl in shields:
                    for rec in shields[tl].audit:
                        f.write(json.dumps(rec) + "\n")
        traci.close()

    # Write results
    net_sha = hashlib.sha256(open(NET2X2, "rb").read()).hexdigest()
    tripinfo = os.path.join(out, "tripinfo.xml")
    k = kpis(tripinfo)
    k.update(controller=arm, route=os.path.basename(route), seed=seed, sim_end_s=t,
             params_sha=params_sha(), git_hash=git_hash(), sensing="noisy",
             net=os.path.basename(NET2X2), net_sha256=net_sha,
             shield_override=overrides, evp_grants=grants)
    with open(os.path.join(out, "kpis.json"), "w") as f:
        json.dump(k, f, indent=2)

    # Write invariants.json
    from shield.invariants import check_run
    inv = check_run(out)
    with open(os.path.join(out, "invariants.json"), "w") as f:
        json.dump(inv, f, indent=2)
    k["safety_violations"] = inv.get("violations", 0)

    if recorder:
        replay_path = recorder.write(out)
        from replay_recorder import make_index_entry, update_replay_index
        entry = make_index_entry(scenario, arm, seed, "base",
                                 os.path.relpath(replay_path, ROOT), [])
        update_replay_index(os.path.join(RESULTS, "replays", "index.json"), entry)

    return (scenario, seed, arm, "done (violations=%d)" % inv.get("violations", 0))


import hashlib
import subprocess


def smoke_check():
    """Run a single-seed smoke check for A4_fixed_evp and A5_maxpressure_evp."""
    log("=== SMOKE CHECK ===")
    seed = TEST_SEEDS[0]
    scenario = "multi_emergency"
    for arm in ["A4_fixed_evp", "A5_maxpressure_evp"]:
        log("Smoke: %s/%s/%s" % (scenario, seed, arm))
        res = run_one(scenario, seed, arm, record_replay=False)
        log("  -> %s" % res[3])
        # Check violations
        out = os.path.join(RESULTS, "runs", scenario, str(seed), arm)
        invs = os.path.join(out, "invariants.json")
        if os.path.exists(invs):
            with open(invs) as f:
                inv = json.load(f)
            viol = inv.get("violations", 0)
            if viol > 0:
                log("SMOKE FAIL: %s has %d violations" % (arm, viol))
                return False
        else:
            log("SMOKE FAIL: %s missing invariants.json" % arm)
            return False

    # Compare with unshielded baselines
    log("Comparing with unshielded baselines...")
    for arm_base, arm_evp in [("A0_fixed", "A4_fixed_evp"), ("A2_maxpressure", "A5_maxpressure_evp")]:
        base_out = os.path.join(RESULTS, "runs", scenario, str(seed), arm_base)
        evp_out = os.path.join(RESULTS, "runs", scenario, str(seed), arm_evp)
        if os.path.exists(os.path.join(base_out, "kpis.json")) and os.path.exists(os.path.join(evp_out, "kpis.json")):
            with open(os.path.join(base_out, "kpis.json")) as f:
                base_k = json.load(f)
            with open(os.path.join(evp_out, "kpis.json")) as f:
                evp_k = json.load(f)
            base_amb_wait = base_k.get("amb_wait_s", base_k.get("avg_wait_s", 999))
            evp_amb_wait = evp_k.get("amb_wait_s", evp_k.get("avg_wait_s", 999))
            log("  %s vs %s: base amb_wait=%.1f evp amb_wait=%.1f" % (arm_base, arm_evp, base_amb_wait, evp_amb_wait))
            if evp_amb_wait >= base_amb_wait:
                log("  WARNING: EVP did not improve ambulance wait time")

    log("Smoke check passed")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--max-workers", type=int, default=2)
    args = ap.parse_args()

    acquire_lock()
    try:
        log("EVP Ablations pipeline start")
        log("Scenarios: %s" % SCENARIOS)
        log("Seeds: %s" % TEST_SEEDS)
        log("Arms: A4_fixed_evp, A5_maxpressure_evp")
        log("Total cells: %d" % (len(SCENARIOS) * len(TEST_SEEDS) * 2))

        if not smoke_check():
            log("Smoke check failed, exiting")
            release_lock()
            sys.exit(1)

        if args.smoke_only:
            log("smoke-only done")
            release_lock()
            return

        log("Full evaluation start")
        tasks = [(s, sd, a) for s in SCENARIOS for sd in TEST_SEEDS for a in ["A4_fixed_evp", "A5_maxpressure_evp"]]
        log("Total tasks: %d" % len(tasks))

        with concurrent.futures.ProcessPoolExecutor(max_workers=args.max_workers) as ex:
            futures = {ex.submit(run_one, s, sd, a): (s, sd, a) for s, sd, a in tasks}
            for fut in concurrent.futures.as_completed(futures):
                s, sd, a = futures[fut]
                try:
                    res = fut.result()
                    log("CELL: %s/%s/%s -> %s" % (s, sd, a, res[3]))
                except Exception as e:
                    log("CELL ERROR: %s/%s/%s -> %s" % (s, sd, a, e))

        log("Full evaluation complete")
        log("Generating tables...")
        run_cmd([sys.executable, os.path.join(S, "make_tables.py")], timeout=300)
        log("Running align check...")
        run_cmd([sys.executable, os.path.join(ROOT, "skills", "wfeo-align", "scripts", "align_check.py"), "--as", "M1"], timeout=120)
        log("EVP Ablations pipeline complete")

    finally:
        release_lock()


def run_cmd(cmd, timeout=1200):
    log("RUN: " + " ".join(cmd))
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        if r.stdout:
            log(r.stdout[-2000:])
        if r.stderr:
            log("STDERR: " + r.stderr[-2000:])
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        log("TIMEOUT: " + str(e))
        return -1, "", str(e)


if __name__ == "__main__":
    main()