#!/usr/bin/env python3
"""KPIs from SUMO tripinfo (single source of truth for ALL controllers). Includes unfinished trips (no survivorship bias).
Measured window: vehicles that DEPART in [t_from, t_to]. Warm-up/cool-down departures are excluded; every measured vehicle is followed until the end of the run.
"""
import json, sys, re
import xml.etree.ElementTree as ET
from collections import defaultdict

PERSONS = {"passenger": 1.5, "bus": 30.0, "ambulance": 3.0}   # ASSUMPTIONS - cite or replace with local survey data

def kpis(tripinfo, t_from=300, t_to=3300, run_end=None):
    rows = []; arrived_in_window = 0
    for ti in ET.parse(tripinfo).getroot().iter("tripinfo"):
        d = float(ti.get("depart"))
        a_t = float(ti.get("arrival")) if ti.get("arrival") not in (None, "") else -1
        if a_t >= 0 and t_from <= a_t <= t_to: arrived_in_window += 1      # throughput counts ALL arrivals in the window
        if not (t_from <= d <= t_to): continue
        em = ti.find("emissions")
        arrived = float(ti.get("arrival")) >= 0 if ti.get("arrival") not in (None, "") else False
        rows.append(dict(id=ti.get("id"), vt=ti.get("vType"), wait=float(ti.get("waitingTime")), loss=float(ti.get("timeLoss")),
                         dur=float(ti.get("duration")), ddelay=float(ti.get("departDelay", 0)), route=float(ti.get("routeLength")), arrived=arrived,
                         co2=float(em.get("CO2_abs")) if em is not None else 0.0, origin=ti.get("departLane", "")[:-2]))
    if not rows: return {}
    n = len(rows); done = [r for r in rows if r["arrived"]]
    waits = sorted(r["wait"] for r in rows)
    pw = sum(r["wait"] * PERSONS.get(r["vt"], 1.5) for r in rows) / sum(PERSONS.get(r["vt"], 1.5) for r in rows)
    amb = [r for r in rows if r["vt"] == "ambulance"]
    km = sum(r["route"] for r in rows) / 1000.0
    by_origin = defaultdict(list)
    for r in rows: by_origin[re.sub(r"\d+[A-Z]\d+$", "", r["origin"])].append(r["wait"])
    return {
        "n_measured": n, "n_unfinished": n - len(done),
        "avg_wait_s": sum(r["wait"] for r in rows) / n,
        "person_wait_s": pw,
        "avg_timeloss_s": sum(r["loss"] for r in rows) / n,
        "p95_wait_s": waits[int(0.95 * (n - 1))], "max_wait_s": waits[-1],
        "amb_n": len(amb), "amb_travel_mean_s": (sum(r["dur"] for r in amb) / len(amb)) if amb else None,
        "amb_travel_max_s": max((r["dur"] for r in amb), default=None),
        "amb_wait_mean_s": (sum(r["wait"] for r in amb) / len(amb)) if amb else None,
        "avg_depart_delay_s": sum(r["ddelay"] for r in rows) / n,     # entry-queue delay: waitingTime does NOT include it -> report it
        "amb_timeloss_mean_s": (sum(r["loss"] for r in amb) / len(amb)) if amb else None,   # delay vs free-flow; use this, not raw travel time
        "throughput_veh_h": arrived_in_window / ((t_to - t_from) / 3600.0),   # arrivals inside the window; only discriminates when demand ~ capacity
        "co2_g_per_veh_km": (sum(r["co2"] for r in rows) / 1000.0) / km if km else None,   # CO2_abs is in mg
        "worst_approach_avg_wait_s": max(sum(v) / len(v) for v in by_origin.values()),
    }

if __name__ == "__main__":
    print(json.dumps(kpis(sys.argv[1]), indent=2))
