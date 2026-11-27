#!/usr/bin/env python3
"""1 Hz replay recorder + network-geometry exporter (contract I-5, M1 -> M3).

Outputs
-------
``results/runs/<scenario>/<seed>/<arm>/replay.json.gz``
    header + 1 Hz frames, validated by ``shared/telemetry_schema.json``.
``results/replays/index.json``
    the ONLY way the viewer finds replays (``shared/replay_index.schema.json``).
``shared/network_geometry.json``
    ``{net, bounds, junctions, edges}`` exported from a .net.xml
    (``shared/network_geometry.schema.json``).

Everything in a replay is SIMULATED: the header always carries ``label: "SIMULATION"``.

CLI
---
    python replay_recorder.py geometry --net grid2x2.net.xml --out shared/network_geometry.json
    python replay_recorder.py record   --net grid2x2.net.xml --route r.rou.xml --scenario normal_peak \
                                       --seed 100000 --arm A0_fixed --out results/runs/normal_peak/100000/A0_fixed \
                                       --index results/replays/index.json
    python replay_recorder.py index    --index results/replays/index.json --scenario normal_peak \
                                       --seed 100000 --arm A0_fixed --path results/runs/.../replay.json.gz
    python replay_recorder.py stops    --replay results/runs/.../replay.json.gz --net grid2x2.net.xml
"""
import argparse
import gzip
import json
import math
import os
import re
import sys
import tempfile
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

try:  # package import (pytest: member1_sim_shield on pythonpath)
    from .metrics import PERSONS, _edge_of, _percentile, _side_of
except ImportError:  # script import
    from metrics import PERSONS, _edge_of, _percentile, _side_of

TYPE_CODES = {"passenger": 0, "bus": 1, "ambulance": 2}
ARM_RE = re.compile(r"^A[0-7]_[a-z0-9_]+$")
REPLAY_SCHEMA_VERSION = 2
INDEX_VERSION = 1
LABEL = "SIMULATION"
DEFAULT_NET = os.path.join(HERE, "grid2x2.net.xml")
DEFAULT_GEOMETRY = os.path.join(REPO_ROOT, "shared", "network_geometry.json")
DEFAULT_INDEX = os.path.join(REPO_ROOT, "results", "replays", "index.json")


# --------------------------------------------------------------------------- helpers
def _sumo_binary():
    """Locate the SUMO executable (PATH first, then the pip package's bin/)."""
    import shutil
    exe = shutil.which("sumo")
    if exe:
        return exe
    home = os.environ.get("SUMO_HOME", "")
    if not home:
        try:
            import sumo
            home = getattr(sumo, "SUMO_HOME", "")
        except ImportError:
            home = ""
    if home:
        cand = os.path.join(home, "bin", "sumo.exe" if os.name == "nt" else "sumo")
        if os.path.isfile(cand):
            return cand
    return "sumo"


def _float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _net_stem(net_path):
    name = os.path.basename(net_path)
    if name.endswith(".net.xml"):
        return name[:-8]
    if name.endswith(".xml"):
        return name[:-4]
    return name


def _posix(path):
    return str(path).replace("\\", "/")


# --------------------------------------------------------------------------- KPI tracking
class KpiTracker:
    """Running 1 Hz KPI snapshot over vehicles observed during the measured window.

    The values are the same definitions as :func:`metrics.kpis` (single KPI source), computed
    incrementally from live observations.  Arrived vehicles keep their last observed values so
    they stay in the denominator (no survivorship bias).
    """

    def __init__(self, measure_from=300.0, measure_to=3300.0, persons=None):
        self.measure_from = float(measure_from)
        self.measure_to = float(measure_to)
        self.persons = dict(PERSONS if persons is None else persons)
        self.rows = {}

    def observe(self, vid, vtype, wait=0.0, loss=0.0, co2_mg=0.0, route=0.0,
                origin="", depart=None, arrived=False):
        row = self.rows.get(vid)
        if row is None:
            row = {"vt": "passenger", "wait": 0.0, "loss": 0.0, "co2_mg": 0.0,
                   "route": 0.0, "origin": "", "side": "other", "depart": None,
                   "arrived": False}
            self.rows[vid] = row
        if vtype:
            row["vt"] = vtype
        # accumulated values are monotone; never let a later read lower them
        row["wait"] = max(row["wait"], _float(wait))
        row["loss"] = max(row["loss"], _float(loss))
        row["co2_mg"] = max(row["co2_mg"], _float(co2_mg))
        row["route"] = max(row["route"], _float(route))
        if depart is not None:
            row["depart"] = _float(depart)
        if origin:
            row["origin"] = origin
            row["side"] = _side_of(origin)
        if arrived:
            row["arrived"] = True

    def mark_arrived(self, vid):
        if vid in self.rows:
            self.rows[vid]["arrived"] = True

    def type_of(self, vid):
        row = self.rows.get(vid)
        return row["vt"] if row else "passenger"

    def snapshot(self):
        rows = [r for r in self.rows.values()
                if r["depart"] is not None
                and self.measure_from <= r["depart"] <= self.measure_to]
        if not rows:
            return {"avg_wait_s": 0.0, "person_wait_s": 0.0, "amb_timeloss_s": None,
                    "co2_g_per_veh_km": None, "p95_wait_s": 0.0,
                    "worst_approach_wait_s": 0.0}
        waits = sorted(r["wait"] for r in rows)
        person_num = sum(r["wait"] * self.persons.get(r["vt"], 1.5) for r in rows)
        person_den = sum(self.persons.get(r["vt"], 1.5) for r in rows)
        groups = {}
        for r in rows:
            groups.setdefault(r["side"], []).append(r["wait"])
        worst = max((sum(v) / len(v) for v in groups.values()), default=0.0)
        amb = [r["loss"] for r in rows if r["vt"] == "ambulance"]
        co2_g = sum(r["co2_mg"] for r in rows) / 1000.0
        route_km = sum(r["route"] for r in rows) / 1000.0
        return {
            "avg_wait_s": sum(r["wait"] for r in rows) / len(rows),
            "person_wait_s": (person_num / person_den) if person_den else 0.0,
            "amb_timeloss_s": (sum(amb) / len(amb)) if amb else None,
            "co2_g_per_veh_km": (co2_g / route_km) if route_km else None,
            "p95_wait_s": _percentile(waits, 0.95),
            "worst_approach_wait_s": worst,
        }


# --------------------------------------------------------------------------- recorder
class ReplayRecorder:
    """Collect 1 Hz frames and write one schema-valid ``replay.json.gz``."""

    def __init__(self, scenario, seed, arm, net="grid2x2", median_seed_of=None,
                 label=LABEL, dt_s=1, measure_from=300.0, measure_to=3300.0, persons=None):
        if not ARM_RE.match(str(arm)):
            raise ValueError("arm %r does not match ^A[0-7]_[a-z0-9_]+$ (shared/contracts.yaml)" % (arm,))
        if int(dt_s) != 1:
            raise ValueError("replay frames are 1 Hz (dt_s must be 1)")
        self.scenario = str(scenario)
        self.seed = int(seed)
        self.arm = str(arm)
        self.net = str(net)
        self.dt_s = 1
        self.label = label
        self.median_seed_of = ([int(s) for s in median_seed_of]
                               if median_seed_of is not None else None)
        self.frames = []
        self.vehicle_ids = []
        self._vid_index = {}
        self._co2_mg = {}
        self.tracker = KpiTracker(measure_from, measure_to, persons)

    # -- ids -----------------------------------------------------------------
    def _index_of(self, vid):
        idx = self._vid_index.get(vid)
        if idx is None:
            idx = len(self.vehicle_ids)
            self._vid_index[vid] = idx
            self.vehicle_ids.append(str(vid))
        return idx

    # -- frames --------------------------------------------------------------
    def add_frame(self, t, tls=None, veh=None, kpi=None, events=None, tier=None, evp=None):
        """Append one frame.

        ``tls``  : {tl_id: {"state","phase","t_in_phase"}} (or a raw state string)
        ``veh``  : list of dicts (id/type/x/y/angle/speed + optional wait/loss/co2_mg/route/
                   origin/depart/arrived) or raw ``[id_index, type_code, x, y, angle, speed]``.
        ``kpi``  : optional explicit KPI dict; defaults to :meth:`KpiTracker.snapshot`.
        """
        tls_out = {}
        for tid, state in (tls or {}).items():
            if isinstance(state, dict):
                entry = {"state": str(state.get("state", ""))}
                if "phase" in state:
                    entry["phase"] = int(state["phase"])
                if "t_in_phase" in state:
                    entry["t_in_phase"] = float(state["t_in_phase"])
            else:
                entry = {"state": str(state)}
            tls_out[str(tid)] = entry

        veh_out = []
        for v in (veh or []):
            if isinstance(v, dict):
                vid = v.get("id", "veh_%d" % len(veh_out))
                vtype = v.get("type", "passenger")
                code = TYPE_CODES.get(vtype, v.get("type_code", 0))
                veh_out.append([self._index_of(vid), int(code),
                                _float(v.get("x")), _float(v.get("y")),
                                _float(v.get("angle")), _float(v.get("speed"))])
                self.tracker.observe(vid, vtype, v.get("wait", 0.0), v.get("loss", 0.0),
                                     v.get("co2_mg", v.get("co2", 0.0)), v.get("route", 0.0),
                                     v.get("origin", ""), v.get("depart"),
                                     bool(v.get("arrived", False)))
            else:
                raw_id, raw_type = v[0], v[1]
                idx = self._index_of(raw_id) if isinstance(raw_id, str) else int(raw_id)
                code = TYPE_CODES.get(raw_type, raw_type) if isinstance(raw_type, str) else int(raw_type)
                veh_out.append([idx, int(code), _float(v[2]), _float(v[3]),
                                _float(v[4]), _float(v[5])])

        frame = {"t": float(t), "tls": tls_out, "veh": veh_out,
                 "kpi": kpi if kpi is not None else self.tracker.snapshot()}
        if tier is not None:
            frame["tier"] = str(tier)
        if evp is not None:
            frame["evp"] = [str(x) for x in evp]
        if events:
            frame["events"] = [str(e) for e in events]
        self.frames.append(frame)
        return frame

    # -- live SUMO -----------------------------------------------------------
    def capture_traci(self, t, events=None, tier=None, evp=None):
        """Capture the current SUMO state through traci (must be called after simulationStep)."""
        import traci
        tls = {}
        for tl in traci.trafficlight.getIDList():
            try:
                tls[tl] = {"state": traci.trafficlight.getRedYellowGreenState(tl),
                           "phase": int(traci.trafficlight.getPhase(tl)),
                           "t_in_phase": float(traci.trafficlight.getSpentDuration(tl))}
            except Exception:
                continue
        veh = []
        for vid in traci.vehicle.getIDList():
            try:
                x, y = traci.vehicle.getPosition(vid)
                route = traci.vehicle.getRoute(vid)
                co2_rate = max(0.0, float(traci.vehicle.getCO2Emission(vid)))  # mg/s
                self._co2_mg[vid] = self._co2_mg.get(vid, 0.0) + co2_rate * self.dt_s
                veh.append({
                    "id": vid,
                    "type": traci.vehicle.getTypeID(vid),
                    "x": x, "y": y,
                    "angle": traci.vehicle.getAngle(vid),
                    "speed": traci.vehicle.getSpeed(vid),
                    "wait": traci.vehicle.getAccumulatedWaitingTime(vid),
                    "loss": traci.vehicle.getTimeLoss(vid),
                    "co2_mg": self._co2_mg[vid],
                    "route": traci.vehicle.getDistance(vid),
                    "origin": _edge_of(route[0]) if route else "",
                    "depart": traci.vehicle.getDeparture(vid),
                })
            except Exception:
                continue
        for vid in traci.simulation.getArrivedIDList():
            self.tracker.mark_arrived(vid)
        return self.add_frame(t, tls=tls, veh=veh, events=events, tier=tier, evp=evp)

    # -- serialisation -------------------------------------------------------
    def header(self):
        h = {
            "version": REPLAY_SCHEMA_VERSION,
            "scenario": self.scenario,
            "seed": self.seed,
            "arm": self.arm,
            "net": self.net,
            "dt_s": 1,
            "type_codes": {"0": "passenger", "1": "bus", "2": "ambulance"},
            "label": self.label,
        }
        if self.median_seed_of is not None:
            h["median_seed_of"] = list(self.median_seed_of)
        return h

    def payload(self):
        return {"header": self.header(), "frames": self.frames,
                "vehicle_ids": list(self.vehicle_ids)}

    def write(self, path):
        """Write ``replay.json.gz``.  ``path`` may be a directory or a .json.gz file."""
        if os.path.isdir(path) or not str(path).lower().endswith((".gz", ".json.gz")):
            path = os.path.join(path, "replay.json.gz")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        blob = json.dumps(self.payload(), separators=(",", ":")).encode("utf-8")
        # mtime=0 keeps the gzip byte-for-byte reproducible for a given recording
        with open(path, "wb") as fh:
            with gzip.GzipFile(fileobj=fh, mode="wb", mtime=0) as gz:
                gz.write(blob)
        return os.path.abspath(path)


# --------------------------------------------------------------------------- index
def make_index_entry(scenario, arm, seed, variant, path, median_seed_of):
    if not ARM_RE.match(str(arm)):
        raise ValueError("arm %r does not match ^A[0-7]_[a-z0-9_]+$" % (arm,))
    entry = {
        "scenario": str(scenario),
        "arm": str(arm),
        "seed": int(seed),
        "variant": str(variant or "base"),
        "path": _posix(path),
        "median_seed_of": [int(s) for s in (median_seed_of or [])],
    }
    return entry


def load_replay_index(path):
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        data = {"version": INDEX_VERSION, "entries": []}
    data.setdefault("version", INDEX_VERSION)
    data.setdefault("entries", [])
    return data


def update_replay_index(index_path, entry):
    """Upsert one entry (key: scenario+arm+seed+variant) and write the index atomically."""
    required = ("scenario", "arm", "seed", "variant", "path", "median_seed_of")
    missing = [k for k in required if k not in entry]
    if missing:
        raise ValueError("index entry lacks %s" % ",".join(missing))
    data = load_replay_index(index_path)
    key = (entry["scenario"], entry["arm"], int(entry["seed"]), entry["variant"])
    entries = [e for e in data["entries"]
               if (e.get("scenario"), e.get("arm"), e.get("seed"), e.get("variant")) != key]
    entries.append({k: entry[k] for k in required})
    entries.sort(key=lambda e: (e["scenario"], e["arm"], int(e["seed"]), e["variant"]))
    data = {"version": INDEX_VERSION, "entries": entries}
    directory = os.path.dirname(os.path.abspath(index_path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".index-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, index_path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return data


def pick_median_seed(scores, key=None):
    """Pick the median-seed run from ``{seed: kpis.json or number}`` (lower is better).

    Returns ``(seed, sorted_seeds)``.  The viewer prints ``median_seed_of`` on screen.
    """
    def value(seed):
        v = scores[seed]
        return v.get(key) if isinstance(v, dict) and key else v
    pairs = [(value(s), int(s)) for s in scores if value(s) is not None]
    pairs.sort()
    seeds = sorted(int(s) for s in scores)
    if not pairs:
        return None, seeds
    return pairs[len(pairs) // 2][1], seeds


# --------------------------------------------------------------------------- geometry
def export_network_geometry(net_path=DEFAULT_NET, out_path=None):
    """Export ``network_geometry.json`` from a .net.xml (contract I-5).

    Includes real junctions (ids without ``:``) and real edges with their shape and lane count.
    ``bounds`` is the net's ``convBoundary`` as ``[xmin, ymin, xmax, ymax]``.
    """
    root = ET.parse(net_path).getroot()

    junctions = {}
    for j in root.findall("junction"):
        jid = j.get("id")
        if not jid or jid.startswith(":"):
            continue
        junctions[jid] = [float(j.get("x", 0.0)), float(j.get("y", 0.0))]

    edges = {}
    for e in root.findall("edge"):
        eid = e.get("id")
        if not eid or eid.startswith(":"):
            continue
        lanes = e.findall("lane")
        lane_shapes = []
        for ln in lanes:
            pts = []
            for pair in (ln.get("shape") or "").split():
                xy = pair.split(",")
                if len(xy) >= 2:
                    pts.append([float(xy[0]), float(xy[1])])
            lane_shapes.append(pts)

        explicit = e.get("shape")
        if explicit:
            points = []
            for pair in explicit.split():
                xy = pair.split(",")
                if len(xy) >= 2:
                    points.append([float(xy[0]), float(xy[1])])
        elif lane_shapes and all(len(p) == len(lane_shapes[0]) for p in lane_shapes):
            # centreline = mean of the lane shapes (edges carry no shape of their own)
            n = len(lane_shapes[0])
            points = [[sum(p[i][0] for p in lane_shapes) / len(lane_shapes),
                       sum(p[i][1] for p in lane_shapes) / len(lane_shapes)]
                      for i in range(n)]
        elif lane_shapes:
            points = lane_shapes[0]
        else:
            points = []
        edges[eid] = {"shape": points, "lanes": len(lanes)}

    loc = root.find("location")
    conv = loc.get("convBoundary") if loc is not None else None
    if conv:
        bounds = [float(v) for v in conv.split(",")[:4]]
    else:
        xs, ys = [], []
        for pts in [junctions.values()] + [e["shape"] for e in edges.values()]:
            for p in pts:
                xs.append(p[0])
                ys.append(p[1])
        bounds = [min(xs), min(ys), max(xs), max(ys)]

    data = {"net": _net_stem(net_path), "bounds": bounds,
            "junctions": junctions, "edges": edges}
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
    return data


# --------------------------------------------------------------------------- stops at red
def _parse_net_lanes(net_path):
    """Return (lanes, connections) for stop-at-red detection.

    lanes: lane_id -> {"edge", "index", "end": (x, y)}
    connections: (from_edge, from_lane_index) -> (tl_id, link_index)
    """
    root = ET.parse(net_path).getroot()
    lanes = {}
    for e in root.findall("edge"):
        eid = e.get("id")
        if not eid or eid.startswith(":"):
            continue
        for ln in e.findall("lane"):
            pts = []
            for pair in (ln.get("shape") or "").split():
                xy = pair.split(",")
                if len(xy) >= 2:
                    pts.append((float(xy[0]), float(xy[1])))
            lanes[ln.get("id")] = {"edge": eid, "index": int(ln.get("index", 0)),
                                   "end": pts[-1] if pts else None}
    conns = {}
    for c in root.findall("connection"):
        tl = c.get("tl")
        if not tl:
            continue
        conns[(c.get("from"), int(c.get("fromLane", 0)))] = (tl, int(c.get("linkIndex", 0)))
    return lanes, conns


def detect_stops_at_red(frames, vehicle_ids, net_path=DEFAULT_NET, stop_distance_m=80.0,
                        speed_thresh=0.5, type_code=2, debounce_s=2.0):
    """Count stops-at-red per ambulance from replay frames (1 Hz).

    A stop is counted when an ambulance (type_code 2) is slower than ``speed_thresh`` within
    ``stop_distance_m`` upstream of a signalised lane end whose current signal is red for that
    lane's link.  Consecutive frames at the same junction count once (``debounce_s``).

    Returns ``{"per_vehicle", "total", "n_ambulances", "mean", "by_junction"}``.
    """
    lanes, conns = _parse_net_lanes(net_path)
    per_vehicle = {}
    by_junction = {}
    last = {}
    amb_seen = set()
    limit2 = stop_distance_m * stop_distance_m

    for frame in frames:
        t = float(frame.get("t", 0.0))
        states = {tid: st.get("state", "") for tid, st in (frame.get("tls") or {}).items()}
        for row in frame.get("veh") or []:
            if len(row) < 6:
                continue
            idx, code = int(row[0]), int(row[1])
            if code != type_code:
                continue
            vid = vehicle_ids[idx] if idx < len(vehicle_ids) else str(idx)
            amb_seen.add(vid)
            if float(row[5]) > speed_thresh:
                continue
            x, y, angle = float(row[2]), float(row[3]), float(row[4])
            hx = math.sin(math.radians(angle))
            hy = math.cos(math.radians(angle))
            best = None
            for lane in lanes.values():
                end = lane["end"]
                if end is None:
                    continue
                dx, dy = end[0] - x, end[1] - y
                d2 = dx * dx + dy * dy
                if d2 == 0.0 or d2 > limit2:
                    continue
                d = math.sqrt(d2)
                if (dx * hx + dy * hy) / d < 0.3:      # must be ahead of the vehicle
                    continue
                if best is None or d < best[0]:
                    best = (d, lane)
            if best is None:
                continue
            lane = best[1]
            conn = conns.get((lane["edge"], lane["index"]))
            if not conn:
                continue
            tl, link = conn
            state = states.get(tl, "")
            if link >= len(state) or state[link].lower() != "r":
                continue
            key = (vid, tl)
            if key in last and t - last[key] < debounce_s:
                continue
            last[key] = t
            per_vehicle[vid] = per_vehicle.get(vid, 0) + 1
            by_junction[tl] = by_junction.get(tl, 0) + 1

    total = sum(per_vehicle.values())
    n_amb = len(amb_seen)
    return {"per_vehicle": per_vehicle, "total": total, "n_ambulances": n_amb,
            "mean": (total / n_amb) if n_amb else 0.0, "by_junction": by_junction}


# --------------------------------------------------------------------------- live run
def record_run(net, route, seed, arm, scenario, out_dir, end=7200, horizon=3600,
               median_seed_of=None, variant="base", index_path=None, controller="fixed",
               green=30, extra_sumo_args=None, tier=None, evp=None):
    """Run SUMO once and record a 1 Hz replay; optionally upsert ``results/replays/index.json``."""
    import traci
    recorder = ReplayRecorder(scenario, seed, arm, net=_net_stem(net),
                              median_seed_of=median_seed_of)
    cmd = [_sumo_binary(), "-n", net, "-r", route, "--seed", str(seed),
           "--time-to-teleport", "-1", "--device.emissions.probability", "1",
           "--no-step-log", "true", "--no-warnings", "true", "--begin", "0"]
    cmd += list(extra_sumo_args or [])
    traci.start(cmd)
    t = 0
    try:
        if controller == "fixed":
            for tl in traci.trafficlight.getIDList():
                logic = traci.trafficlight.getAllProgramLogics(tl)[0]
                for phase in logic.phases:
                    phase.duration = green if ("G" in phase.state or "g" in phase.state) else 3
                traci.trafficlight.setProgramLogic(tl, logic)
        while t < end and (t < horizon or traci.simulation.getMinExpectedNumber() > 0):
            traci.simulationStep()
            t += 1
            if t % recorder.dt_s == 0:
                recorder.capture_traci(t, tier=tier, evp=evp)
    finally:
        traci.close()

    path = recorder.write(out_dir)
    if index_path:
        entry = make_index_entry(scenario, arm, seed, variant,
                                 os.path.relpath(path, REPO_ROOT), median_seed_of or [])
        update_replay_index(index_path, entry)
    return path


# --------------------------------------------------------------------------- CLI
def _main(argv):
    ap = argparse.ArgumentParser(description="1 Hz replay recorder and geometry exporter (I-5).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("geometry", help="export shared/network_geometry.json from a .net.xml")
    g.add_argument("--net", default=DEFAULT_NET)
    g.add_argument("--out", default=DEFAULT_GEOMETRY)

    r = sub.add_parser("record", help="run SUMO once and write replay.json.gz")
    r.add_argument("--net", default=DEFAULT_NET)
    r.add_argument("--route", required=True)
    r.add_argument("--scenario", required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--arm", required=True)
    r.add_argument("--out", required=True, help="run directory (replay.json.gz is written inside)")
    r.add_argument("--index", default=None, help="results/replays/index.json to update")
    r.add_argument("--variant", default="base")
    r.add_argument("--median-seed-of", nargs="*", type=int, default=None)
    r.add_argument("--controller", choices=["fixed", "none"], default="fixed")
    r.add_argument("--green", type=int, default=30)
    r.add_argument("--horizon", type=int, default=3600)
    r.add_argument("--end", type=int, default=7200)

    i = sub.add_parser("index", help="upsert one entry into results/replays/index.json")
    i.add_argument("--index", default=DEFAULT_INDEX)
    i.add_argument("--scenario", required=True)
    i.add_argument("--arm", required=True)
    i.add_argument("--seed", type=int, required=True)
    i.add_argument("--variant", default="base")
    i.add_argument("--path", required=True)
    i.add_argument("--median-seed-of", nargs="*", type=int, default=None)

    s = sub.add_parser("stops", help="count ambulance stops-at-red in a replay")
    s.add_argument("--replay", required=True)
    s.add_argument("--net", default=DEFAULT_NET)

    a = ap.parse_args(argv)
    if a.cmd == "geometry":
        data = export_network_geometry(a.net, a.out)
        print("wrote %s (%d junctions, %d edges)" % (a.out, len(data["junctions"]), len(data["edges"])))
    elif a.cmd == "record":
        path = record_run(a.net, a.route, a.seed, a.arm, a.scenario, a.out,
                          end=a.end, horizon=a.horizon, median_seed_of=a.median_seed_of,
                          variant=a.variant, index_path=a.index, controller=a.controller,
                          green=a.green)
        print(path)
    elif a.cmd == "index":
        entry = make_index_entry(a.scenario, a.arm, a.seed, a.variant, a.path, a.median_seed_of)
        data = update_replay_index(a.index, entry)
        print("index now has %d entries" % len(data["entries"]))
    elif a.cmd == "stops":
        with gzip.open(a.replay, "rt", encoding="utf-8") as fh:
            replay = json.load(fh)
        result = detect_stops_at_red(replay.get("frames", []), replay.get("vehicle_ids", []), a.net)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    _main(sys.argv[1:])
