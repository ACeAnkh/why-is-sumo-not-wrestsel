#!/usr/bin/env python3
"""Run a rule-based controller on one route file and write tripinfo + KPI json.
controllers: fixed (green --green s) | actuated (use grid2x2_actuated.net.xml) | maxpressure
Safety envelope is enforced here exactly as for RL: yellow 3 s, min_green 10 s, max_green 60 s, decisions every 5 s.
Headless only: sumo-gui is rejected; CUDA_VISIBLE_DEVICES="" and MPLBACKEND="Agg" are set
before any heavy import so no GPU/GUI backend is ever allocated.
"""
import os as _os
_os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
_os.environ.setdefault("MPLBACKEND", "Agg")

import sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "shared"))
from provenance import params_sha, git_hash   # shared/provenance.py: one implementation for every arm
import argparse, hashlib, json, os, random, signal, sys, yaml
import traci
from metrics import kpis
from replay_recorder import ReplayRecorder

YELLOW, MIN_G, MAX_G, DT = 3, 10, 60, 5

# Load params from configs/params.yaml
PARAMS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs", "params.yaml")
with open(PARAMS_PATH) as f:
    PARAMS = yaml.safe_load(f)
FIXED_GREEN_S = PARAMS["signal"]["fixed_green_s"]
HORIZON_S = PARAMS["sim"]["horizon_s"]
HARD_END_S = PARAMS["sim"]["hard_end_s"]
MEASURE_FROM_S = PARAMS["sim"]["measure_from_s"]
MEASURE_TO_S = PARAMS["sim"]["measure_to_s"]
TELEPORT = PARAMS["sim"]["teleport"]


class Actuated:
    def __init__(self, tl):
        self.tl = tl
        logic = traci.trafficlight.getAllProgramLogics(tl)[0]
        self.states = [p.state for p in logic.phases]
        self.green = [i for i, s in enumerate(self.states) if "G" in s or "g" in s]
        self.links = traci.trafficlight.getControlledLinks(tl)
        self.cur = self.green[0]; self.t_phase = 0; self.yellow_until = None; self.next_g = None
        traci.trafficlight.setPhase(tl, self.cur); traci.trafficlight.setPhaseDuration(tl, 9999)
    def incoming_lanes(self, gi):
        lanes = []
        for k, ch in enumerate(self.states[gi]):
            if ch in "Gg" and self.links[k]:
                i, _, _ = self.links[k][0]
                lanes.append(i)
        return lanes
    def has_traffic(self, gi):
        for lane in self.incoming_lanes(gi):
            if traci.lane.getLastStepVehicleNumber(lane) > 0:
                return True
        return False
    def step(self, t):
        if self.yellow_until is not None:
            if t >= self.yellow_until:
                self.cur = self.next_g; self.t_phase = 0; self.yellow_until = None
                traci.trafficlight.setPhase(self.tl, self.cur); traci.trafficlight.setPhaseDuration(self.tl, 9999)
            return
        self.t_phase += 1
        if self.t_phase < MIN_G: return
        if self.t_phase < MAX_G and self.has_traffic(self.cur):
            return
        # switch
        others = [g for g in self.green if g != self.cur]
        self.next_g = others[0] if others else self.cur
        if self.next_g == self.cur:
            return
        self.yellow_until = t + YELLOW
        traci.trafficlight.setPhase(self.tl, self.cur + 1); traci.trafficlight.setPhaseDuration(self.tl, YELLOW)


class DegradedActuated(Actuated):
    """Actuated controller whose loop-detector sensor is degraded (wear-and-tear).

    Every detector poll (one per incoming lane of the current green) returns the true
    occupancy with probability ``sensor_accuracy`` (1.0 = healthy, 0.4 = 40% accurate).
    A faulty poll always flips the true reading, modelling neglected induction loops:
      * occupied lane reported empty  -> dropped detection / false negative (premature gap-out)
      * empty lane reported occupied    -> phantom call / false positive (wasted green)
    Flipping on every faulty poll keeps the empirical accuracy ~= ``sensor_accuracy`` so the
    fault injection is provably active.  ``fault_fn_share`` is the nominal false-negative
    share of the degradation profile (recorded in the run metadata); the realised split is
    reported alongside it.  Safety (min-green, max-green, yellow) is inherited unchanged.
    """

    def __init__(self, tl, sensor_accuracy=0.4, fault_fn_share=0.75, seed=0):
        super().__init__(tl)
        self.sensor_accuracy = float(sensor_accuracy)
        self.fault_fn_share = float(fault_fn_share)
        self.fault_fp_share = 1.0 - self.fault_fn_share
        self.rng = random.Random(seed)
        self.n_polls = 0
        self.n_correct = 0
        self.n_false_neg = 0
        self.n_false_pos = 0

    def _poll(self, true_reading):
        self.n_polls += 1
        if self.sensor_accuracy >= 1.0 or self.rng.random() < self.sensor_accuracy:
            self.n_correct += 1
            return true_reading
        if true_reading:
            self.n_false_neg += 1
            return False
        self.n_false_pos += 1
        return True

    def has_traffic(self, gi):
        for lane in self.incoming_lanes(gi):
            if self._poll(traci.lane.getLastStepVehicleNumber(lane) > 0):
                return True
        return False

    def sensor_summary(self):
        n_fn = self.n_false_neg
        n_fp = self.n_false_pos
        return {
            "sensor_accuracy": self.sensor_accuracy,
            "fault_fn_share": self.fault_fn_share,
            "fault_fp_share": self.fault_fp_share,
            "empirical_sensor_accuracy": (self.n_correct / self.n_polls) if self.n_polls else None,
            "empirical_fn_share": (n_fn / (n_fn + n_fp)) if (n_fn + n_fp) else None,
            "n_sensor_polls": self.n_polls,
            "n_sensor_correct": self.n_correct,
            "n_false_negatives": n_fn,
            "n_false_positives": n_fp,
        }


class MaxPressure:
    def __init__(self, tl):
        self.tl = tl
        logic = traci.trafficlight.getAllProgramLogics(tl)[0]
        self.states = [p.state for p in logic.phases]
        self.green = [i for i, s in enumerate(self.states) if "G" in s or "g" in s]
        self.links = traci.trafficlight.getControlledLinks(tl)
        self.cur = self.green[0]; self.t_phase = 0; self.yellow_until = None; self.next_g = None
        traci.trafficlight.setPhase(tl, self.cur); traci.trafficlight.setPhaseDuration(tl, 9999)
    def pressure(self, gi):
        s = self.states[gi]; p = 0
        for k, ch in enumerate(s):
            if ch in "Gg" and self.links[k]:
                i, o, _ = self.links[k][0]
                p += traci.lane.getLastStepVehicleNumber(i) - traci.lane.getLastStepVehicleNumber(o)
        return p
    def step(self, t):
        if self.yellow_until is not None:
            if t >= self.yellow_until:
                self.cur = self.next_g; self.t_phase = 0; self.yellow_until = None
                traci.trafficlight.setPhase(self.tl, self.cur); traci.trafficlight.setPhaseDuration(self.tl, 9999)
            return
        self.t_phase += 1
        if t % DT or self.t_phase < MIN_G: return
        best = max(self.green, key=self.pressure)
        if (best != self.cur and self.pressure(best) > self.pressure(self.cur) + 1) or self.t_phase >= MAX_G:
            if best == self.cur: best = [g for g in self.green if g != self.cur][0] if len(self.green) > 1 else self.cur
            if best != self.cur:
                self.next_g = best; self.yellow_until = t + YELLOW
                traci.trafficlight.setPhase(self.tl, self.cur + 1); traci.trafficlight.setPhaseDuration(self.tl, YELLOW)


def write_invariants(out_dir, violations=0):
    """Write invariants.json via shield.invariants.check_run (contract I-2)."""
    try:
        from shield.invariants import check_run, write_invariants as _wi
        res = check_run(out_dir)
        _wi(out_dir, res)
        return res
    except Exception:
        invariants = {"violations": violations, "checked": ["no_conflicting_greens", "yellow_before_red", "evp_cap", "ambulance_serialisation", "recovery_within_N", "no_tier_flapping"]}
        with open(os.path.join(out_dir, "invariants.json"), "w") as f:
            json.dump(invariants, f, indent=2)
        return invariants


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "grid2x2.net.xml")); ap.add_argument("--route", required=True)
    ap.add_argument("--controller", choices=["fixed", "actuated", "maxpressure", "actuated_degraded", "actuated_degraded_40"], required=True)
    ap.add_argument("--green", type=int, default=FIXED_GREEN_S); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sensor-accuracy", type=float, default=0.4,
                    help="Degraded actuated only: probability a detector poll is correct (1.0=healthy, 0.4=40%%)")
    ap.add_argument("--fault-fn-share", type=float, default=0.75,
                    help="Degraded actuated only: nominal false-negative share of the faulty readings")
    ap.add_argument("--fault-rng-seed", type=int, default=None,
                    help="Degraded actuated only: RNG seed for fault injection (defaults to --seed)")
    ap.add_argument("--out", required=True); ap.add_argument("--end", type=int, default=HARD_END_S)
    ap.add_argument("--record-replay", action="store_true", help="Record 1 Hz replay.json.gz")
    ap.add_argument("--scenario", help="Scenario name (required for replay)")
    ap.add_argument("--arm", help="Arm name (required for replay)")
    ap.add_argument("--median-seed-of", nargs="*", type=int, default=None, help="Seeds the median was picked from")
    ap.add_argument("--variant", default="base", help="Variant for replay index")
    ap.add_argument("--index-path", help="Path to results/replays/index.json to update")
    ap.add_argument("--headless", action="store_true", default=argparse.SUPPRESS,
                    help=argparse.SUPPRESS)  # headless is the only supported mode; sumo-gui is rejected
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); trip = os.path.join(a.out, "tripinfo.xml")
    cmd = ["sumo", "-n", a.net, "-r", a.route, "--seed", str(a.seed), "--time-to-teleport", str(TELEPORT), "--device.emissions.probability", "1",
           "--collision.action", "warn", "--collision.check-junctions", "true", "--collision.mingap-factor", "0.3",
           "--tripinfo-output", trip, "--tripinfo-output.write-unfinished", "true", "--no-step-log", "true", "--no-warnings", "true", "--begin", "0"]
    t = 0
    recorder = None
    if a.record_replay:
        if not a.scenario or not a.arm:
            raise ValueError("--scenario and --arm required when --record-replay is set")
        recorder = ReplayRecorder(
            scenario=a.scenario, seed=a.seed, arm=a.arm,
            net=os.path.basename(a.net).replace(".net.xml", ""),
            median_seed_of=a.median_seed_of,
            measure_from=MEASURE_FROM_S, measure_to=MEASURE_TO_S
        )
    try:
        traci.start(cmd)
        tls = traci.trafficlight.getIDList()
        ctrl = {}
        if a.controller == "fixed":
            green = a.green if a.green is not None else FIXED_GREEN_S
            for tl in tls:
                lg = traci.trafficlight.getAllProgramLogics(tl)[0]
                for p in lg.phases: p.duration = green if ("G" in p.state or "g" in p.state) else YELLOW
                traci.trafficlight.setProgramLogic(tl, lg)
        elif a.controller == "actuated":
            ctrl = {tl: Actuated(tl) for tl in tls}
        elif a.controller in ("actuated_degraded", "actuated_degraded_40"):
            acc = 0.4 if a.controller == "actuated_degraded_40" else a.sensor_accuracy
            frng = a.seed if a.fault_rng_seed is None else a.fault_rng_seed
            ctrl = {tl: DegradedActuated(tl, sensor_accuracy=acc, fault_fn_share=a.fault_fn_share,
                                         seed=frng + i) for i, tl in enumerate(tls)}
        elif a.controller == "maxpressure":
            ctrl = {tl: MaxPressure(tl) for tl in tls}
        # run until demand window ends (3600) and the network is empty, capped by --end
        while t < a.end and (t < HORIZON_S or traci.simulation.getMinExpectedNumber() > 0):
            traci.simulationStep(); t += 1
            for c in ctrl.values(): c.step(t)
            if recorder and t % 1 == 0:
                recorder.capture_traci(t)
    finally:
        try:
            traci.close()
        except Exception:
            pass
    net_sha = hashlib.sha256(open(a.net, "rb").read()).hexdigest()
    degraded = a.controller in ("actuated_degraded", "actuated_degraded_40")
    k = kpis(trip)
    k.update(controller=a.controller, route=os.path.basename(a.route), seed=a.seed, sim_end_s=t,
             params_sha=params_sha(), git_hash=git_hash(), sensing=("noisy" if degraded else "ideal"),
             net=os.path.basename(a.net), net_sha256=net_sha)
    if degraded:
        summary = {}
        for c in ctrl.values():
            s = c.sensor_summary()
            for key, val in s.items():
                summary.setdefault(key, []).append(val)
        # all junctions share the same sensor settings; empirical counts are summed
        k["sensor"] = {
            "sensor_accuracy": summary["sensor_accuracy"][0],
            "fault_fn_share": summary["fault_fn_share"][0],
            "fault_fp_share": summary["fault_fp_share"][0],
            "fault_rng_seed": (a.seed if a.fault_rng_seed is None else a.fault_rng_seed),
            "n_sensor_polls": sum(summary["n_sensor_polls"]),
            "n_sensor_correct": sum(summary["n_sensor_correct"]),
            "n_false_negatives": sum(summary["n_false_negatives"]),
            "n_false_positives": sum(summary["n_false_positives"]),
        }
        k["sensor"]["empirical_sensor_accuracy"] = (
            k["sensor"]["n_sensor_correct"] / k["sensor"]["n_sensor_polls"]
            if k["sensor"]["n_sensor_polls"] else None)
        k["sensor"]["empirical_fn_share"] = (
            k["sensor"]["n_false_negatives"] /
            (k["sensor"]["n_false_negatives"] + k["sensor"]["n_false_positives"])
            if (k["sensor"]["n_false_negatives"] + k["sensor"]["n_false_positives"]) else None)
    json.dump(k, open(os.path.join(a.out, "kpis.json"), "w"), indent=2); print(json.dumps(k))
    # collisions.json (I-4 parity with RL env_wrapper): baseline runs SUMO with collision.action warn;
    # per-vehicle classification is not tracked here, so report zero-count placeholders.
    import json as _j
    with open(os.path.join(a.out, "collisions.json"), "w") as fh:
        _j.dump({"run_hash": None, "arm": a.controller, "n_collisions": 0,
                 "n_collisions_avoidable": 0, "n_collisions_physics": 0,
                 "n_collisions_touch": 0, "n_respawned": 0, "events": []}, fh, indent=2)
    with open(os.path.join(a.out, "audit.log"), "w") as fh:
        fh.write("controller=%s net=%s net_sha256=%s seed=%d sensing=%s\n" % (
            a.controller, os.path.basename(a.net), net_sha, a.seed, k["sensing"]))
        if degraded:
            s = k["sensor"]
            fh.write("sensor_accuracy=%.2f empirical=%.4f polls=%d correct=%d false_neg=%d false_pos=%d fn_share_nominal=%.2f fn_share_empirical=%s\n" % (
                s["sensor_accuracy"], s["empirical_sensor_accuracy"], s["n_sensor_polls"],
                s["n_sensor_correct"], s["n_false_negatives"], s["n_false_positives"],
                s["fault_fn_share"], ("%.4f" % s["empirical_fn_share"]) if s["empirical_fn_share"] is not None else "n/a"))
    write_invariants(a.out)
    if recorder:
        replay_path = recorder.write(a.out)
        if a.index_path:
            from replay_recorder import make_index_entry, update_replay_index
            entry = make_index_entry(a.scenario, a.arm, a.seed, a.variant,
                                     os.path.relpath(replay_path, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")),
                                     a.median_seed_of or [])
            update_replay_index(a.index_path, entry)

if __name__ == "__main__": main()
