import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["MPLBACKEND"] = "Agg"

import argparse
import concurrent.futures
import glob
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
RL = os.path.join(ROOT, "member2_rl", "rl_engine")
MODELS = os.path.join(RL, "models")
RESULTS = os.path.join(ROOT, "results")
LOG = os.path.join(RESULTS, "rl_pipeline.log")
LOCK = os.path.join(RESULTS, ".rl_pipeline.lock")
NET2X2 = os.path.join(ROOT, "member1_sim_shield", "sumo_env", "organic", "organic2x2.net.xml")

# Load seed ranges from params.yaml (single source of truth)
import yaml
with open(os.path.join(ROOT, "configs", "params.yaml")) as f:
    _PARAMS = yaml.safe_load(f)
TEST_SEEDS = list(range(_PARAMS["seeds"]["test"][0], _PARAMS["seeds"]["test"][1] + 1))
VAL_SEEDS = list(range(_PARAMS["seeds"]["validation"][0], _PARAMS["seeds"]["validation"][1] + 1))
TRAIN_SEEDS = list(range(_PARAMS["seeds"]["train"][0], _PARAMS["seeds"]["train"][1] + 1))
SMOKE_SEED = _PARAMS["seeds"]["test"][0]  # first test seed for smoke


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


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


def smoke(arm, model):
    files = [f for f in glob.glob(os.path.join(RESULTS, "routes", "*_%d.rou.xml" % SMOKE_SEED)) if "normal_peak" in os.path.basename(f)]
    if not files:
        files = glob.glob(os.path.join(RESULTS, "routes", "*_%d.rou.xml" % SMOKE_SEED))
    route = files[0]
    seed = SMOKE_SEED
    out = os.path.join(RESULTS, "runs", "normal_peak", str(seed), arm)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    cmd = [PY, os.path.join(RL, "evaluate.py"), "--routes", route, "--arm", arm, "--model", model, "--net", NET2X2, "--replay", "0"]
    rc, so, se = run_cmd(cmd, timeout=600)
    kpis_path = os.path.join(out, "kpis.json")
    inv_path = os.path.join(out, "invariants.json")
    if not (os.path.exists(kpis_path) and os.path.exists(inv_path)):
        return None, None
    with open(kpis_path) as f:
        k = json.load(f)
    with open(inv_path) as f:
        inv = json.load(f)
    return k, inv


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


def _cell(task):
    scen, seed, arm, active_model = task
    routes = glob.glob(os.path.join(RESULTS, "routes", "%s_%d.rou.xml" % (scen, seed)))
    if not routes:
        routes = glob.glob(os.path.join(RESULTS, "routes", "*_%d.rou.xml" % seed))
    if not routes:
        return (scen, seed, arm, "no route")
    route = routes[0]
    out = os.path.join(RESULTS, "runs", scen, str(seed), arm)
    kpis = os.path.join(out, "kpis.json")
    invs = os.path.join(out, "invariants.json")
    if os.path.exists(kpis) and os.path.exists(invs):
        try:
            with open(invs) as f:
                inv = json.load(f)
            if inv.get("violations", inv.get("safety_violations", 0)) == 0:
                return (scen, seed, arm, "skip")
        except Exception:
            pass
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    cmd = [PY, os.path.join(RL, "evaluate.py"), "--routes", route, "--arm", arm, "--model", active_model,
           "--net", NET2X2, "--replay", "0"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    return (scen, seed, arm, "done rc=%d" % r.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()

    acquire_lock()
    try:
        log("Pipeline start")
        log("Stage 1: zero-shot smoke gate")
        ok = True
        for arm in ["A3_ppo", "A6_ppo_evp"]:
            k, inv = smoke(arm, os.path.join(MODELS, "best.pt"))
            if k is None:
                log("Smoke %s: missing outputs" % arm); ok = False; continue
            viol = inv.get("violations", inv.get("safety_violations", 0))
            wait = k.get("avg_wait_s", 999)
            log("Smoke %s: violations=%s avg_wait_s=%s" % (arm, viol, wait))
            if not (viol == 0 and wait <= 25.0):
                ok = False
        if not ok:
            log("Smoke gate failed -> purging smoke dirs and fine-tuning")
            for arm in ["A3_ppo", "A6_ppo_evp"]:
                d = os.path.join(RESULTS, "runs", "normal_peak", str(SMOKE_SEED), arm)
                if os.path.exists(d):
                    shutil.rmtree(d)
            log("Stage 2: warm-start fine-tuning")
            out_dir = os.path.join(MODELS, "organic2x2_finetune")
            os.makedirs(out_dir, exist_ok=True)
            val_seed_str = ",".join(str(s) for s in VAL_SEEDS)
            cmd = [PY, os.path.join(RL, "train_ppo.py"), "--episodes", "25", "--seed", "0",
                   "--routes", os.path.join(RESULTS, "routes"), "--init", os.path.join(MODELS, "best.pt"),
                   "--out", out_dir, "--val-seeds", val_seed_str,
                   "--history", os.path.join(RESULTS, "training_history_organic2x2.csv")]
            rc, so, se = run_cmd(cmd, timeout=1200)
            best_src = os.path.join(out_dir, "best.pt")
            target = os.path.join(MODELS, "organic2x2_best.pt")
            src = best_src if os.path.exists(best_src) else os.path.join(out_dir, "latest.pt")
            if os.path.exists(src):
                shutil.copy2(src, target)
                log("Saved fine-tuned weights to %s" % target)
            log("Re-smoke with organic2x2_best.pt")
            for arm in ["A3_ppo", "A6_ppo_evp"]:
                if not os.path.exists(target):
                    break
                k, inv = smoke(arm, target)
                if k is None:
                    log("Re-smoke %s missing outputs" % arm); continue
                viol = inv.get("violations", inv.get("safety_violations", 0))
                log("Re-smoke %s: violations=%s" % (arm, viol))
                if viol and viol > 0:
                    log("Hard gate failed: violations present. Exiting.")
                    release_lock()
                    sys.exit(0)
        else:
            log("Smoke gate passed -> using best.pt")

        if args.smoke_only:
            log("smoke-only done")
            release_lock()
            return

        active_model = os.path.join(MODELS, "organic2x2_best.pt") if os.path.exists(os.path.join(MODELS, "organic2x2_best.pt")) else os.path.join(MODELS, "best.pt")
        log("Active model: %s" % active_model)

        log("Stage 3: full evaluation")
        scenarios = ["normal_peak", "tidal_surge", "multi_emergency", "oversat"]
        seeds = TEST_SEEDS
        arms = ["A3_ppo", "A6_ppo_evp"]
        tasks = [(s, sd, a, active_model) for s in scenarios for sd in seeds for a in arms]
        with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
            for res in ex.map(_cell, tasks):
                log("CELL: %s" % (res,))

        log("Stage 4: tables + align + report")
        run_cmd([PY, os.path.join(ROOT, "member1_sim_shield", "sumo_env", "make_tables.py")], timeout=300)
        align = os.path.join(ROOT, "skills", "wfeo-align", "scripts", "align_check.py")
        if os.path.exists(align):
            run_cmd([PY, align, "--as", "M1"], timeout=120)
            run_cmd([PY, align, "--as", "M2"], timeout=120)
        report = os.path.join(RESULTS, "tables", "rl_pipeline_report.md")
        os.makedirs(os.path.dirname(report), exist_ok=True)
        with open(report, "w") as f:
            f.write("# RL Pipeline Report\n\nCompleted unattended run.\n")
        log("Pipeline complete")
    finally:
        release_lock()


if __name__ == "__main__":
    main()
