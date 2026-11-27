#!/usr/bin/env python3
"""Run a rule-based controller on one route file and write tripinfo + KPI json.
controllers: fixed (green --green s) | actuated (use grid2x2_actuated.net.xml) | maxpressure
Safety envelope is enforced here exactly as for RL: yellow 3 s, min_green 10 s, max_green 60 s, decisions every 5 s.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "shared"))
from provenance import params_sha, git_hash   # shared/provenance.py: one implementation for every arm
import argparse, json, os, sys
import traci
from metrics import kpis

YELLOW, MIN_G, MAX_G, DT = 3, 10, 60, 5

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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "grid2x2.net.xml")); ap.add_argument("--route", required=True)
    ap.add_argument("--controller", choices=["fixed", "actuated", "maxpressure"], required=True)
    ap.add_argument("--green", type=int, default=30); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True); ap.add_argument("--end", type=int, default=7200)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); trip = os.path.join(a.out, "tripinfo.xml")
    cmd = ["sumo", "-n", a.net, "-r", a.route, "--seed", str(a.seed), "--time-to-teleport", "-1", "--device.emissions.probability", "1",
           "--tripinfo-output", trip, "--tripinfo-output.write-unfinished", "true", "--no-step-log", "true", "--no-warnings", "true", "--begin", "0"]
    traci.start(cmd)
    tls = traci.trafficlight.getIDList()
    ctrl = {}
    if a.controller == "fixed":
        for tl in tls:
            lg = traci.trafficlight.getAllProgramLogics(tl)[0]
            for p in lg.phases: p.duration = a.green if ("G" in p.state or "g" in p.state) else YELLOW
            traci.trafficlight.setProgramLogic(tl, lg)
    elif a.controller == "maxpressure":
        ctrl = {tl: MaxPressure(tl) for tl in tls}
    t = 0
    # run until demand window ends (3600) and the network is empty, capped by --end
    while t < a.end and (t < 3600 or traci.simulation.getMinExpectedNumber() > 0):
        traci.simulationStep(); t += 1
        for c in ctrl.values(): c.step(t)
    traci.close()
    k = kpis(trip); k.update(controller=a.controller, route=os.path.basename(a.route), seed=a.seed, sim_end_s=t, params_sha=params_sha(), git_hash=git_hash(), sensing="ideal")
    json.dump(k, open(os.path.join(a.out, "kpis.json"), "w"), indent=2); print(json.dumps(k))

if __name__ == "__main__": main()
