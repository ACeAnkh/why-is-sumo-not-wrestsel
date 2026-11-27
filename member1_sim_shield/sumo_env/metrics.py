#!/usr/bin/env python3
"""KPIs from SUMO tripinfo - the single source of truth for every controller (contract I-4).

Measurement window (docs/05_EVAL_PROTOCOL.md)
  * measured vehicles: DEPART in [t_from, t_to] = [300, 3300] s
  * throughput: ARRIVALS in [t_from, t_to] s (all vehicles, including warm-up departures)
  * every measured vehicle is followed to the end of the run; unfinished vehicles are counted,
    never dropped (no survivorship bias)
  * snapshot: vehicles still in the network at t=3600 s, i.e. departed <= 3600 s and either
    unfinished or arriving after 3600 s

Both ``waitingTime`` (time stopped *inside* the network) and ``departDelay`` (entry-queue
delay, which waitingTime does NOT include) are reported.  Equity breakdowns are produced per
entry approach (side) and per vehicle mode.  Ambulance KPIs use the fixed 2-junction corridors
(entry and exit on opposite sides of the 2x2 grid) and report both time loss and stops.

Only this module may compute a KPI.  ``results/runs/<scenario>/<seed>/<arm>/kpis.json`` is
written from :func:`kpis`; ``make_tables.py`` only aggregates those numbers.
"""
import json
import os
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

# Assumed occupancies used ONLY for the person-weighted KPI (docs/05_EVAL_PROTOCOL.md).
# Cite or replace with local survey data in the paper.
PERSONS = {"passenger": 1.5, "bus": 30.0, "ambulance": 3.0}

OPPOSITE = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}

_LANE_SUFFIX = re.compile(r"_\d+$")
_SIDE_PREFIX = re.compile(r"^(left|right|top|bottom)")


# --------------------------------------------------------------------------- helpers
def _as_float(value, default=None):
    """Parse a SUMO attribute that may be missing/empty/'-1'."""
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _mean(values):
    values = [v for v in values if v is not None]
    return (sum(values) / len(values)) if values else None


def _percentile(sorted_values, q):
    """Nearest-rank percentile (same convention as the original metrics.py: p95 of 3409 trips
    is the 3237th sorted value).  Kept stable so already-published kpis.json stay comparable."""
    n = len(sorted_values)
    if not n:
        return None
    return sorted_values[min(n - 1, max(0, int(q * (n - 1))))]


def _quantile(sorted_values, q):
    """Linear-interpolation quantile, used for bootstrap CI bounds."""
    n = len(sorted_values)
    if not n:
        return None
    if n == 1:
        return sorted_values[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _edge_of(lane_id):
    """'bottom0A0_0' -> 'bottom0A0'."""
    return _LANE_SUFFIX.sub("", lane_id or "")


def _side_of(edge_id):
    """Entry/exit side of a border edge id ('bottom0A0' -> 'bottom')."""
    m = _SIDE_PREFIX.match(edge_id or "")
    return m.group(1) if m else "other"


def _is_2j_corridor(row):
    """True when the trip enters and leaves on opposite sides of the 2x2 grid.

    demand_gen.py builds every ambulance exactly that way; in a 2x2 grid any opposite-side
    pair crosses exactly two signalised junctions, i.e. the fixed 2-junction corridor.
    """
    return row.get("arr_side") in OPPOSITE and row["arr_side"] == OPPOSITE.get(row.get("side"))


# --------------------------------------------------------------------------- loading
def load_tripinfo(tripinfo):
    """Parse tripinfo.xml (write-unfinished=true) into normalised per-vehicle rows.

    ``tripinfo`` may be a path or an already-parsed iterable of rows (handy for tests).
    """
    if not isinstance(tripinfo, (str, bytes, os.PathLike)):
        rows = []
        for r in tripinfo:
            r = dict(r)
            r.setdefault("vt", "passenger")
            r.setdefault("origin", _edge_of(r.get("departLane", "")))
            r.setdefault("arrival_edge", _edge_of(r.get("arrivalLane", "")))
            r.setdefault("side", _side_of(r.get("origin", "")))
            r.setdefault("arr_side", _side_of(r.get("arrival_edge", "")))
            r.setdefault("arrived", r.get("arrival") is not None)
            r.setdefault("waiting_count", None)
            r.setdefault("co2", 0.0)
            r.setdefault("route", 0.0)
            r.setdefault("wait", 0.0)
            r.setdefault("loss", 0.0)
            r.setdefault("dur", 0.0)
            r.setdefault("ddelay", 0.0)
            rows.append(r)
        return rows

    rows = []
    for ti in ET.parse(tripinfo).getroot().iter("tripinfo"):
        depart = _as_float(ti.get("depart"))
        if depart is None or depart < 0:
            continue
        arrival = _as_float(ti.get("arrival"))
        if arrival is not None and arrival < 0:
            arrival = None
        em = ti.find("emissions")
        co2 = _as_float(em.get("CO2_abs"), 0.0) if em is not None else 0.0
        depart_lane = ti.get("departLane") or ""
        arrival_lane = ti.get("arrivalLane") or ""
        origin = _edge_of(depart_lane)
        arrival_edge = _edge_of(arrival_lane)
        waiting_count = _as_float(ti.get("waitingCount"))
        rows.append(dict(
            id=ti.get("id"),
            vt=ti.get("vType") or "passenger",
            depart=depart,
            arrival=arrival,
            wait=_as_float(ti.get("waitingTime"), 0.0),
            loss=_as_float(ti.get("timeLoss"), 0.0),
            dur=_as_float(ti.get("duration"), 0.0),
            ddelay=_as_float(ti.get("departDelay"), 0.0),
            route=_as_float(ti.get("routeLength"), 0.0),
            co2=co2,
            origin=origin,
            arrival_edge=arrival_edge,
            side=_side_of(origin),
            arr_side=_side_of(arrival_edge),
            arrived=arrival is not None,
            waiting_count=int(waiting_count) if waiting_count is not None else None,
        ))
    return rows


# --------------------------------------------------------------------------- breakdowns
def _group_stats(rows):
    """Aggregate one equity group.  ``sum_wait_s`` lets make_tables.py pool seeds exactly."""
    waits = sorted(r["wait"] for r in rows)
    return {
        "n": len(rows),
        "sum_wait_s": sum(r["wait"] for r in rows),
        "avg_wait_s": _mean(r["wait"] for r in rows),
        "p95_wait_s": _percentile(waits, 0.95),
        "max_wait_s": waits[-1] if waits else None,
        "avg_depart_delay_s": _mean(r["ddelay"] for r in rows),
        "avg_timeloss_s": _mean(r["loss"] for r in rows),
        "avg_travel_s": _mean(r["dur"] for r in rows),
    }


def _breakdown(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r.get(key) or "other"].append(r)
    return {g: _group_stats(rs) for g, rs in sorted(groups.items())}


def equity_rows(k):
    """Flatten ``kpis()["by_approach"]``/``["by_mode"]`` into table rows for equity.md."""
    out = []
    for scope, field in (("approach", "by_approach"), ("mode", "by_mode")):
        for group, stats in sorted(k.get(field, {}).items()):
            row = {"scope": scope, "group": group}
            row.update(stats)
            out.append(row)
    return out


# --------------------------------------------------------------------------- KPIs
def kpis(tripinfo, t_from=300.0, t_to=3300.0, run_end=None, snapshot_t=3600.0,
         persons=None, corridor_length_m=None, corridor_tol=0.15, amb_red_stops=None):
    """Compute every KPI from one tripinfo file (path) or list of parsed rows.

    Parameters
    ----------
    tripinfo : path or iterable of dict rows
    t_from, t_to : measurement window (departures), seconds
    run_end : accepted for API compatibility (the run's hard end); unused in the maths
    snapshot_t : instant for "still in the network" (default 3600 s)
    persons : occupancy override, default :data:`PERSONS`
    corridor_length_m, corridor_tol : optional extra filter on ambulance route length
    amb_red_stops : optional ``{vehicle_id: stops_at_red}`` from the replay analyser
                    (``replay_recorder.detect_stops_at_red``).  Without it the red-stop KPI is
                    ``None``; total stops from tripinfo ``waitingCount`` are still reported.
    """
    persons = dict(PERSONS if persons is None else persons)
    rows = load_tripinfo(tripinfo)

    departed = [r for r in rows if r.get("depart") is not None and r["depart"] >= 0]
    measured = [r for r in departed if t_from <= r["depart"] <= t_to]
    arrived_window = [r for r in departed
                      if r.get("arrival") is not None and t_from <= r["arrival"] <= t_to]
    unfinished = [r for r in measured if r.get("arrival") is None]
    by_snapshot = [r for r in departed if r["depart"] <= snapshot_t]
    remaining = [r for r in by_snapshot
                 if r.get("arrival") is None or r["arrival"] > snapshot_t]

    n = len(measured)
    waits = sorted(r["wait"] for r in measured)

    person_num = sum(r["wait"] * persons.get(r["vt"], 1.5) for r in measured)
    person_den = sum(persons.get(r["vt"], 1.5) for r in measured)
    co2_g = sum(r["co2"] for r in measured) / 1000.0          # CO2_abs is in mg
    route_km = sum(r["route"] for r in measured) / 1000.0
    window_h = (t_to - t_from) / 3600.0 if t_to > t_from else 0.0

    by_approach = _breakdown(measured, "side")
    by_mode = _breakdown(measured, "vt")

    # ---- ambulances: fixed 2-junction corridors (opposite-side entry/exit) --------------
    amb = [r for r in measured if r["vt"] == "ambulance"]
    corridor = [r for r in amb if _is_2j_corridor(r)]
    if corridor_length_m is not None:
        corridor = [r for r in corridor if r["route"]
                    and abs(r["route"] - corridor_length_m) <= corridor_tol * corridor_length_m]

    corridor_routes = sorted(r["route"] for r in corridor if r["route"])
    corridor_len = corridor_routes[len(corridor_routes) // 2] if corridor_routes else None

    amb_stops = [r["waiting_count"] for r in amb if r.get("waiting_count") is not None]
    cor_stops = [r["waiting_count"] for r in corridor if r.get("waiting_count") is not None]

    if amb_red_stops is not None:
        red_all = [int(amb_red_stops.get(r["id"], 0)) for r in amb]
        red_cor = [int(amb_red_stops.get(r["id"], 0)) for r in corridor]
        red_total = sum(red_all)
        red_mean = (red_total / len(amb)) if amb else None
        red_cor_total = sum(red_cor)
        red_cor_mean = (red_cor_total / len(corridor)) if corridor else None
    else:
        red_total = red_mean = red_cor_total = red_cor_mean = None

    return {
        # ---- measurement / flow ---------------------------------------------------------
        "n_measured": n,
        "n_unfinished": len(unfinished),
        "n_departed_window": n,
        "n_arrived_window": len(arrived_window),
        "n_remaining_at_3600": len(remaining),
        "pct_remaining_at_3600": (100.0 * len(remaining) / len(by_snapshot)) if by_snapshot else 0.0,
        "throughput_veh_h": (len(arrived_window) / window_h) if window_h else None,
        # ---- delay ----------------------------------------------------------------------
        "avg_wait_s": _mean(r["wait"] for r in measured),
        "person_wait_s": (person_num / person_den) if person_den else None,
        "avg_timeloss_s": _mean(r["loss"] for r in measured),
        "p95_wait_s": _percentile(waits, 0.95),
        "max_wait_s": waits[-1] if waits else None,
        "avg_depart_delay_s": _mean(r["ddelay"] for r in measured),
        "worst_approach_avg_wait_s": max((g["avg_wait_s"] for g in by_approach.values()
                                          if g["avg_wait_s"] is not None), default=None),
        # ---- environment ----------------------------------------------------------------
        "co2_g_per_veh_km": (co2_g / route_km) if route_km else None,
        # ---- ambulances -----------------------------------------------------------------
        "amb_n": len(amb),
        "amb_travel_mean_s": _mean(r["dur"] for r in amb),
        "amb_travel_max_s": max((r["dur"] for r in amb), default=None),
        "amb_wait_mean_s": _mean(r["wait"] for r in amb),
        "amb_timeloss_mean_s": _mean(r["loss"] for r in amb),
        "amb_corridor_n": len(corridor),
        "amb_corridor_length_m": corridor_len,
        "amb_corridor_timeloss_mean_s": _mean(r["loss"] for r in corridor),
        "amb_corridor_wait_mean_s": _mean(r["wait"] for r in corridor),
        "amb_stops_mean": _mean(amb_stops),
        "amb_stops_total": (sum(amb_stops) if amb_stops else None),
        "amb_corridor_stops_mean": _mean(cor_stops),
        "amb_corridor_stops_total": (sum(cor_stops) if cor_stops else None),
        "amb_stops_at_red_mean": red_mean,
        "amb_stops_at_red_total": red_total,
        "amb_corridor_stops_at_red_mean": red_cor_mean,
        "amb_corridor_stops_at_red_total": red_cor_total,
        # ---- equity ---------------------------------------------------------------------
        "by_approach": by_approach,
        "by_mode": by_mode,
    }


# --------------------------------------------------------------------------- statistics
def paired_bootstrap_ci(arm, ref, n_resamples=10000, alpha=0.05, seed=0, relative=True):
    """Paired bootstrap 95% CI for ``arm`` vs ``ref`` over matched seeds (contract: 10k resamples).

    ``arm`` and ``ref`` are aligned per-seed sequences (same order).  With ``relative=True``
    the statistic is the % change of the mean per-seed value, ``100*(arm-ref)/ref``.  Lower is
    better for every KPI reported here, so ``win_rate`` is the fraction of seeds with
    ``arm < ref``.

    Returns ``{"point", "lo", "hi", "win_rate", "n", "n_resamples", "relative"}``.
    Deterministic for a fixed ``seed``.
    """
    arm = list(arm)
    ref = list(ref)
    if len(arm) != len(ref):
        raise ValueError("paired bootstrap needs equal-length arm/ref sequences "
                         "(%d != %d)" % (len(arm), len(ref)))
    diffs = []
    for a, r in zip(arm, ref):
        if a is None or r is None:
            continue
        if relative:
            diffs.append(100.0 * (a - r) / r if r else 0.0)
        else:
            diffs.append(a - r)
    n = len(diffs)
    if not n:
        return {"point": None, "lo": None, "hi": None, "win_rate": None,
                "n": 0, "n_resamples": n_resamples, "relative": relative}

    rnd = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += diffs[rnd.randrange(n)]
        means.append(total / n)
    means.sort()
    return {
        "point": sum(diffs) / n,
        "lo": _quantile(means, alpha / 2.0),
        "hi": _quantile(means, 1.0 - alpha / 2.0),
        "win_rate": sum(1 for d in diffs if d < 0) / n,
        "n": n,
        "n_resamples": n_resamples,
        "relative": relative,
    }


def paired_bootstrap_from_runs(arm_runs, ref_runs, key="avg_wait_s", seeds=None, **kwargs):
    """Convenience wrapper: dicts ``{seed: kpis.json}`` -> :func:`paired_bootstrap_ci`."""
    seeds = sorted(set(arm_runs) & set(ref_runs)) if seeds is None else list(seeds)
    pairs = [(arm_runs[s].get(key), ref_runs[s].get(key)) for s in seeds
             if s in arm_runs and s in ref_runs]
    out = paired_bootstrap_ci([a for a, _ in pairs], [r for _, r in pairs], **kwargs)
    out["seeds"] = [s for s in seeds if s in arm_runs and s in ref_runs]
    return out


# --------------------------------------------------------------------------- CLI
def _main(argv):
    import argparse
    ap = argparse.ArgumentParser(description="KPIs from one SUMO tripinfo.xml (single KPI source).")
    ap.add_argument("tripinfo")
    ap.add_argument("--t-from", type=float, default=300.0)
    ap.add_argument("--t-to", type=float, default=3300.0)
    ap.add_argument("--snapshot", type=float, default=3600.0)
    ap.add_argument("--equity", action="store_true", help="print only the equity rows")
    a = ap.parse_args(argv)
    k = kpis(a.tripinfo, t_from=a.t_from, t_to=a.t_to, snapshot_t=a.snapshot)
    print(json.dumps(equity_rows(k) if a.equity else k, indent=2))


if __name__ == "__main__":
    _main(sys.argv[1:])
