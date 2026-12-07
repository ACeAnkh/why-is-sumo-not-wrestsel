import atexit, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
M1 = os.path.join(REPO_ROOT, "member1_sim_shield")
if M1 not in sys.path:
    sys.path.insert(0, M1)
from sumo_env import replay_recorder as _rr
from sumo_env.metrics import _edge_of
from sumo_env.replay_recorder import ReplayRecorder
_rr.ARM_RE = type("R", (), {"match": lambda self, x: True})()

cfg_raw = os.environ.get("SUMO_REPLAY_CFG")
_CFG = json.loads(cfg_raw) if cfg_raw else None

_original_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__
_recorder = {"r": None, "t": 0, "wrapped": False, "meta": {}, "err_logged": False}

def _capture_fast(traci, r, t, tier="", evp=None):
    tc = traci.constants
    dyn_vars = (
        tc.VAR_POSITION,
        tc.VAR_ANGLE,
        tc.VAR_SPEED,
        tc.VAR_ACCUMULATED_WAITING_TIME,
        tc.VAR_TIMELOSS,
        tc.VAR_CO2EMISSION,
        tc.VAR_DISTANCE,
    )
    tls = {}
    for tl in traci.trafficlight.getIDList():
        try:
            tls[tl] = {
                "state": traci.trafficlight.getRedYellowGreenState(tl),
                "phase": int(traci.trafficlight.getPhase(tl)),
                "t_in_phase": float(traci.trafficlight.getSpentDuration(tl)),
            }
        except Exception:
            continue

    meta = _recorder["meta"]
    sub_res = traci.vehicle.getAllSubscriptionResults() or {}
    departed = list(traci.simulation.getDepartedIDList())
    if t == 1:
        for vid in traci.vehicle.getIDList():
            if vid not in meta and vid not in departed:
                departed.append(vid)

    veh = []
    # Existing subscribed vehicles (0 per-vehicle TCP calls)
    for vid, d in sub_res.items():
        if tc.VAR_POSITION not in d:
            continue
        info = meta.get(vid)
        if info is None:
            try:
                vtype = traci.vehicle.getTypeID(vid)
                route = traci.vehicle.getRoute(vid)
                origin = _edge_of(route[0]) if route else ""
                depart = traci.vehicle.getDeparture(vid)
                info = (vtype, origin, depart)
                meta[vid] = info
            except Exception:
                continue
        vtype, origin, depart = info
        x, y = d[tc.VAR_POSITION]
        co2_rate = max(0.0, float(d[tc.VAR_CO2EMISSION]))
        r._co2_mg[vid] = r._co2_mg.get(vid, 0.0) + co2_rate * r.dt_s
        veh.append({
            "id": vid,
            "type": vtype,
            "x": x, "y": y,
            "angle": d[tc.VAR_ANGLE],
            "speed": d[tc.VAR_SPEED],
            "wait": d[tc.VAR_ACCUMULATED_WAITING_TIME],
            "loss": d[tc.VAR_TIMELOSS],
            "co2_mg": r._co2_mg[vid],
            "route": d[tc.VAR_DISTANCE],
            "origin": origin,
            "depart": depart,
        })

    # Newly departed vehicles: read once + subscribe for all future steps
    for vid in departed:
        try:
            vtype = traci.vehicle.getTypeID(vid)
            route = traci.vehicle.getRoute(vid)
            origin = _edge_of(route[0]) if route else ""
            depart = traci.vehicle.getDeparture(vid)
            meta[vid] = (vtype, origin, depart)
            traci.vehicle.subscribe(vid, dyn_vars)
            if vid not in sub_res:
                x, y = traci.vehicle.getPosition(vid)
                co2_rate = max(0.0, float(traci.vehicle.getCO2Emission(vid)))
                r._co2_mg[vid] = r._co2_mg.get(vid, 0.0) + co2_rate * r.dt_s
                veh.append({
                    "id": vid,
                    "type": vtype,
                    "x": x, "y": y,
                    "angle": traci.vehicle.getAngle(vid),
                    "speed": traci.vehicle.getSpeed(vid),
                    "wait": traci.vehicle.getAccumulatedWaitingTime(vid),
                    "loss": traci.vehicle.getTimeLoss(vid),
                    "co2_mg": r._co2_mg[vid],
                    "route": traci.vehicle.getDistance(vid),
                    "origin": origin,
                    "depart": depart,
                })
        except Exception:
            continue

    for vid in traci.simulation.getArrivedIDList():
        r.tracker.mark_arrived(vid)
        meta.pop(vid, None)

    return r.add_frame(t, tls=tls, veh=veh, events=[], tier=tier, evp=evp)

def _wrap_traci(mod):
    if _recorder["wrapped"]:
        return mod
    _recorder["wrapped"] = True
    orig_start = mod.start
    orig_step = mod.simulationStep
    orig_close = mod.close

    def start(*a, **k):
        res = orig_start(*a, **k)
        if _CFG:
            _recorder["r"] = ReplayRecorder(
                scenario=_CFG["scenario"], seed=int(_CFG["seed"]), arm=_CFG["arm"],
                net=_CFG.get("net", "grid2x2"))
            _recorder["t"] = 0
            _recorder["meta"] = {}
            _recorder["err_logged"] = False
        return res

    def simulationStep(*a, **k):
        res = orig_step(*a, **k)
        r = _recorder["r"]
        if r is not None:
            _recorder["t"] += 1
            try:
                _capture_fast(mod, r, _recorder["t"], tier=_CFG.get("tier", ""), evp=_CFG.get("evp", []))
            except Exception as e:
                if not _recorder["err_logged"]:
                    _recorder["err_logged"] = True
                    print(f"[sitecustomize] capture error at t={_recorder['t']}: {e}", file=sys.stderr)
        return res

    def close(*a, **k):
        r = _recorder["r"]
        if r is not None:
            try:
                r.write(_CFG["out"])
            except Exception:
                pass
            _recorder["r"] = None
        return orig_close(*a, **k)

    mod.start = start
    mod.simulationStep = simulationStep
    mod.close = close
    return mod

def _import(name, *args, **kwargs):
    mod = _original_import(name, *args, **kwargs)
    if name == "traci":
        _wrap_traci(mod)
    return mod

if isinstance(__builtins__, dict):
    __builtins__["__import__"] = _import
else:
    __builtins__.__import__ = _import

def _atexit():
    r = _recorder["r"]
    if r is not None and _CFG:
        try:
            r.write(_CFG["out"])
        except Exception:
            pass

atexit.register(_atexit)
