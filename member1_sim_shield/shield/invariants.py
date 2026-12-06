"""Invariant checker for the shield audit trail (docs/06 I1-I7).

Audit format - ``<run_dir>/audit.log``, JSONL, one object per decision tick::

    {"t": int,            # simulation time of the decision (seconds)
     "tl": str,           # junction / traffic-light id
     "phase": int,        # phase executed from this tick on
     "prev_phase": int,   # phase executed at the previous tick
     "source": str,       # "policy" | "veto_min_green" | "veto_max_green" | "evp"
     "evp_active": bool,  # an EVP grant is being served
     "green_s": float,    # seconds the current phase has been green (its green started)
     "yellow_s": float,   # yellow clearance applied (0.0 for a green phase)
     "kind": str}         # optional: "green" | "yellow"  (written by Shield)

``kind`` is the only optional key. Without it the checker falls back to inferring
yellow phases (a run no longer than ``yellow_s + decision_dt_s``), which is exact for
logs produced by ``Shield`` but cannot separate a 5 s green (min-green violation) from
a 5 s yellow - so logs written by hand should carry ``kind``.

Thresholds are the docs/06 constants (module level, overridable for experiments).
"""
from __future__ import annotations

import json
import os

YELLOW_S = 3.0
MIN_GREEN_S = 10.0
MAX_GREEN_S = 60.0
DECISION_DT_S = 5.0
EVP_HOLD_MAX_S = 30.0
STARVATION_CAP_S = 120.0

RULES = ["I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8"]


def _read(path: str) -> list[dict]:
    recs = []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if isinstance(r, dict) and "t" in r and "tl" in r and "phase" in r:
                    recs.append(r)
    except OSError:
        return []
    return recs


def _runs(recs: list[dict]) -> list[dict]:
    """Group one junction's tick records into phase runs."""
    runs: list[dict] = []
    for r in recs:
        t, ph = int(r["t"]), int(r["phase"])
        if runs and runs[-1]["phase"] == ph and t == runs[-1]["end"] + DECISION_DT_S:
            run = runs[-1]
            run["end"] = t
            run["evp"] = run["evp"] or bool(r.get("evp_active"))
            run["kind"] = run["kind"] or r.get("kind")
            continue
        runs.append({"phase": ph, "start": t, "end": t,
                     "evp": bool(r.get("evp_active")), "kind": r.get("kind")})
    for i, run in enumerate(runs):
        run["dur"] = (runs[i + 1]["start"] - run["start"]) if i + 1 < len(runs) else None
    for run in runs:
        if not run["kind"]:
            # fallback: a real green cannot be shorter than min_green, a yellow can
            run["kind"] = "yellow" if (run["dur"] is not None and run["dur"] <= YELLOW_S + DECISION_DT_S) else "green"
    return runs


def _check_collisions(res: dict, run_dir: str) -> None:
    """I8: no collision the controller could have prevented (S0 physical layer).

    Physics-unavoidable events (closing speed > emergency_decel*tau) are reported but do not
    count: no signal plan can absorb them. A missing collisions.json means the run predates the
    physical layer, so the rule is reported as not checked rather than as a pass.
    """
    path = os.path.join(str(run_dir), "collisions.json")
    try:
        with open(path) as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        res.setdefault("not_checked", []).append("I8")   # predates the physical layer: not a pass
        res["checked"] = [r for r in res.get("checked", []) if r != "I8"]
        return
    def bad(rule, msg):
        res["by_rule"][rule] = res["by_rule"].get(rule, 0) + 1
        res["violations"] += 1
        if len(res["details"]) < 20:
            res["details"].append("%s: %s" % (rule, msg))

    avoid = int(doc.get("n_collisions_avoidable", 0) or 0)
    if "I8" not in res["checked"]:
        res["checked"].append("I8")
    res["collision_detail"] = {"n_collisions": int(doc.get("n_collisions", 0) or 0),
                               "avoidable": avoid,
                               "touch": int(doc.get("n_collisions_touch", 0) or 0),
                               "physics": int(doc.get("n_collisions_physics", 0) or 0),
                               "n_respawned": int(doc.get("n_respawned", 0) or 0)}
    n = 0
    for ev in (doc.get("events") or []):     # count every avoidable impact; details stay capped
        if str(ev.get("class")) == "avoidable" and ev.get("kind") != "touch":
            n += 1
            bad("I8", "collision at t=%s %s/%s dv=%s m/s (avoidable)" %
                (ev.get("t"), ev.get("ego"), ev.get("other"), ev.get("dv")))
    if avoid != n:                     # the counter and the event list disagree -> say so
        res["collision_detail"]["count_mismatch"] = {"header": avoid, "events": n}


def check_run(run_dir: str) -> dict:
    """Check I1-I7 over ``<run_dir>/audit.log``. Never raises."""
    res = {"violations": 0, "checked": [], "by_rule": {r: 0 for r in RULES}, "details": []}
    path = os.path.join(str(run_dir), "audit.log")
    recs = _read(path)
    if not recs:
        res["checked"] = []
        res["note"] = f"no audit records in {path} - nothing to check (0 violations by convention)"
        _check_collisions(res, run_dir)
        return res
    res["checked"] = list(RULES)
    if not any("kind" in r for r in recs):
        res["note"] = "records carry no 'kind'; yellow phases inferred from run length"

    def bad(rule: str, msg: str) -> None:
        res["by_rule"][rule] += 1
        res["violations"] += 1
        if len(res["details"]) < 20:
            res["details"].append(f"{rule}: {msg}")

    by_tl: dict[str, list[dict]] = {}
    for r in recs:
        by_tl.setdefault(str(r["tl"]), []).append(r)

    for tl, rows in sorted(by_tl.items()):
        rows.sort(key=lambda r: int(r["t"]))
        # I5 decisions only on decision ticks, no tick skipped/duplicated
        seen = set()
        for i, r in enumerate(rows):
            t = int(r["t"])
            if t % DECISION_DT_S != 0:
                bad("I5", f"{tl} decision at t={t} is not on a {DECISION_DT_S:.0f}s tick")
            if t in seen:
                bad("I5", f"{tl} two decisions at t={t}")
            seen.add(t)
            if i and t - int(rows[i - 1]["t"]) != DECISION_DT_S:
                bad("I5", f"{tl} tick gap {rows[i-1]['t']}->{t}")
        # I1 no conflicting greens. The log carries one phase per junction per tick, so a
        # conflict can only arrive through the optional "greens" key (network-aware writer);
        # the shield rules conflict out by construction (one target, always through yellow).
        for r in rows:
            greens = r.get("greens")
            if isinstance(greens, list) and len(set(greens)) > 1:
                bad("I1", f"{tl} conflicting greens {sorted(set(greens))} at t={r['t']}")

        runs = _runs(rows)
        eps: list[dict] = []
        for i, run in enumerate(runs):
            nxt = runs[i + 1] if i + 1 < len(runs) else None
            dur = run["dur"]
            is_green = run["kind"] != "yellow"
            changed = nxt is not None and nxt["phase"] != run["phase"]
            # I2 a green may only end through a yellow of full length
            if changed and is_green and nxt["kind"] != "yellow":
                bad("I2", f"{tl} green {run['phase']} -> {nxt['phase']} at t={nxt['start']} without yellow")
            if run["kind"] == "yellow" and dur is not None and dur < YELLOW_S:
                bad("I2", f"{tl} yellow {run['phase']} only {dur:.0f}s (< {YELLOW_S:.0f}s) at t={run['start']}")
            # I6 a new green may only be entered from a yellow, never directly from a green
            if changed and run["kind"] != "yellow" and nxt["kind"] != "yellow":
                bad("I6", f"{tl} phase change {run['phase']} -> {nxt['phase']} at t={nxt['start']} not via yellow")
            if dur is None:      # last run is truncated by the end of the log
                continue
            # I3 min green
            if is_green and dur < MIN_GREEN_S:
                bad("I3", f"{tl} green {run['phase']} only {dur:.0f}s at t={run['start']} (< min_green {MIN_GREEN_S:.0f}s)")
            # I4 max green, EVP excepted
            if is_green and dur > MAX_GREEN_S and not run["evp"]:
                bad("I4", f"{tl} green {run['phase']} {dur:.0f}s at t={run['start']} (> max_green {MAX_GREEN_S:.0f}s, no EVP)")

        # I7 EVP hold cap (measured on the evp_active span, not on the green run) and starvation
        greens = sorted({r["phase"] for r in runs if r["kind"] != "yellow"})
        ep = None
        for r in rows:
            if r.get("evp_active"):
                if ep is not None and int(r["t"]) == ep["end"] + DECISION_DT_S:
                    ep["end"] = int(r["t"])
                else:
                    ep = {"start": int(r["t"]), "end": int(r["t"])}
                    eps.append(ep)
            else:
                ep = None
        for ep in eps:
            held = ep["end"] + DECISION_DT_S - ep["start"]
            if held > EVP_HOLD_MAX_S:
                bad("I7", f"{tl} EVP hold {held:.0f}s from t={ep['start']} (> {EVP_HOLD_MAX_S:.0f}s)")
        last_green: dict[int, int] = {}
        for run in runs:
            if run["kind"] != "yellow":
                if run["evp"]:
                    for g in greens:
                        if g != run["phase"] and g in last_green and run["start"] - last_green[g] > STARVATION_CAP_S:
                            bad("I7", f"{tl} phase {g} starved {run['start'] - last_green[g]}s at t={run['start']} while EVP granted")
                last_green[run["phase"]] = run["start"]
    _check_collisions(res, run_dir)
    return res


def write_invariants(run_dir: str, result: dict) -> None:
    os.makedirs(str(run_dir), exist_ok=True)
    with open(os.path.join(str(run_dir), "invariants.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)


__all__ = ["check_run", "write_invariants", "RULES"]
