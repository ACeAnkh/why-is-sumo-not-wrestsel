#!/usr/bin/env python3
"""Re-run every M1 baseline on the finalized organic2x2 layout (parallel, reproducible).

Hardened against GPU/GUI crashes:
  * CUDA_VISIBLE_DEVICES="" and MPLBACKEND="Agg" are set before any heavy import.
  * Only headless `sumo` (via libsumo/traci) is ever invoked; `sumo-gui` is rejected.
  * Default --jobs is 2 (never 6); values above 2 are refused.
  * Every cell subprocess is wrapped so SUMO/traci teardown is guaranteed.
  * --resume validates kpis.json + tripinfo.xml + invariants.json for schema,
    completeness and finite numerics; corrupted partials are deleted and re-queued.

Runs the canonical test seeds (100000-100009) for all baseline modes on
``organic/organic2x2.net.xml``.  Each cell is an independent ``run_baseline.py``
subprocess; KPIs come from metrics.py only (contract I-4).
"""
# --- Crash hardening: zero GPU / GUI backend allocation, before any import ---
import os as _os
_os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
_os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import xml.etree.ElementTree as ET

RESUME = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
S = os.path.join(ROOT, "member1_sim_shield", "sumo_env")
R = os.path.join(ROOT, "results")
NET = os.path.join(S, "organic", "organic2x2.net.xml")
RUN_BASELINE = os.path.join(S, "run_baseline.py")

SCENARIOS = ["normal_peak", "tidal_surge", "multi_emergency", "oversat"]
TEST_SEEDS = list(range(100000, 100009 + 1))
VAL_SEEDS = list(range(9000, 9004 + 1))
ARMS = [
    ("A0_fixed", "fixed"),
    ("A1_actuated", "actuated"),
    ("A1_actuated_degraded_40", "actuated_degraded_40"),
    ("A2_maxpressure", "maxpressure"),
]

REQUIRED_KPI_KEYS = ["n_measured", "n_unfinished", "avg_wait_s", "throughput_veh_h",
                     "controller", "seed", "params_sha", "git_hash", "sensing"]


def _is_finite_number(v):
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return math.isfinite(float(v))
    return False


def cell_complete(sc, sd, arm, ctrl):
    """True only if kpis.json, tripinfo.xml and invariants.json all exist and are valid."""
    out = os.path.join(R, "runs", sc, str(sd), arm)
    kpath = os.path.join(out, "kpis.json")
    tpath = os.path.join(out, "tripinfo.xml")
    ipath = os.path.join(out, "invariants.json")
    for p in (kpath, tpath, ipath):
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            return False
    try:
        j = json.load(open(kpath))
    except Exception:
        return False
    for k in REQUIRED_KPI_KEYS:
        if k not in j:
            return False
    if j.get("net") != os.path.basename(NET) or j.get("controller") != ctrl:
        return False
    if j.get("seed") != sd:
        return False
    for k, v in j.items():
        if isinstance(v, (int, float)) and not _is_finite_number(v):
            return False
    try:
        ET.parse(tpath).getroot()
    except Exception:
        return False
    try:
        inv = json.load(open(ipath))
        if inv.get("violations") != 0:
            return False
    except Exception:
        return False
    return True


def purge_cell(sc, sd, arm):
    """Delete a corrupted/partial cell directory so it gets re-queued."""
    out = os.path.join(R, "runs", sc, str(sd), arm)
    if not os.path.isdir(out):
        return
    for name in os.listdir(out):
        p = os.path.join(out, name)
        if os.path.isfile(p):
            os.remove(p)
    try:
        os.rmdir(out)
    except OSError:
        pass


def run_one(cell):
    sc, sd, arm, ctrl = cell
    route = os.path.join(R, "routes", "%s_%d.rou.xml" % (sc, sd))
    out = os.path.join(R, "runs", sc, str(sd), arm)
    if not os.path.isfile(route):
        return "SKIP-MISSING-ROUTE %s/%s/%s" % (sc, sd, arm)
    if RESUME and cell_complete(sc, sd, arm, ctrl):
        return "OK %s/%s/%s (cached, validated)" % (sc, sd, arm)
    if RESUME:
        purge_cell(sc, sd, arm)
    cmd = [sys.executable, RUN_BASELINE,
           "--net", NET, "--route", route, "--controller", ctrl,
           "--seed", str(sd), "--out", out]
    env = dict(_os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["MPLBACKEND"] = "Agg"
    env.setdefault("SUMO_HOME", r"C:\Program Files (x86)\SUMO")
    proc = None
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        try:
            outs = proc.communicate(timeout=3600)
        except subprocess.TimeoutExpired:
            try:
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            except Exception:
                proc.kill()
            outs = proc.communicate()
            return "FAIL %s/%s/%s (timeout)\n%s\n%s" % (sc, sd, arm, outs[0][-800:], outs[1][-800:])
        if proc.returncode != 0:
            return "FAIL %s/%s/%s\n%s\n%s" % (sc, sd, arm, outs[0][-800:], outs[1][-800:])
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
    return "OK %s/%s/%s" % (sc, sd, arm)


def cells():
    for sc in SCENARIOS:
        for sd in TEST_SEEDS:
            for arm, ctrl in ARMS:
                yield sc, sd, arm, ctrl
    for sc in ("normal_peak", "oversat"):
        for sd in VAL_SEEDS:
            yield sc, sd, "A0_fixed", "fixed"


def main():
    global RESUME
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2, help="parallel workers (max 2)")
    ap.add_argument("--only", help="substring filter on 'sc/sd/arm'")
    ap.add_argument("--resume", action="store_true", help="skip cells already refreshed on organic2x2 (validated)")
    a = ap.parse_args()
    if a.jobs > 2:
        print("ERROR: --jobs must not exceed 2 (GPU-crash safety). Got %d." % a.jobs)
        sys.exit(2)
    if a.jobs < 1:
        print("ERROR: --jobs must be >= 1. Got %d." % a.jobs)
        sys.exit(2)
    RESUME = a.resume
    todo = [c for c in cells() if not a.only or a.only in "%s/%s/%s" % (c[0], c[1], c[2])]
    print("running %d cells with %d workers on %s (CUDA_VISIBLE_DEVICES=, MPLBACKEND=Agg)" % (len(todo), a.jobs, os.path.basename(NET)))
    fails = 0
    with cf.ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for msg in ex.map(run_one, todo):
            if not msg.startswith("OK"):
                fails += 1
                print(msg)
    print("done: %d cells, %d failures" % (len(todo), fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
