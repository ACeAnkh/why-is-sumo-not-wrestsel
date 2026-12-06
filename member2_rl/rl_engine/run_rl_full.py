#!/usr/bin/env python3
"""Full RL pipeline: fine-tune on organic2x2, export ONNX, evaluate 80 cells, align."""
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
LOG = os.path.join(RESULTS, "rl_eval.log")
NET2X2 = os.path.join(ROOT, "member1_sim_shield", "sumo_env", "organic", "organic2x2.net.xml")

import yaml
with open(os.path.join(ROOT, "configs", "params.yaml")) as f:
    _PARAMS = yaml.safe_load(f)
TEST_SEEDS = list(range(_PARAMS["seeds"]["test"][0], _PARAMS["seeds"]["test"][1] + 1))
VAL_SEEDS = list(range(_PARAMS["seeds"]["validation"][0], _PARAMS["seeds"]["validation"][1] + 1))


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def run_cmd(cmd, timeout=3600):
    log("RUN: " + " ".join(cmd))
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        if r.stdout:
            log(r.stdout[-3000:])
        if r.stderr:
            log("STDERR: " + r.stderr[-3000:])
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        log("TIMEOUT: " + str(e))
        return -1, "", str(e)


def stage1_finetune():
    log("=== Stage 1: Fine-tune on organic2x2.net.xml ===")
    out_dir = os.path.join(MODELS, "organic2x2_finetune")
    os.makedirs(out_dir, exist_ok=True)
    val_seed_str = ",".join(str(s) for s in VAL_SEEDS)
    init_model = os.path.join(MODELS, "best.pt")
    if not os.path.exists(init_model):
        log("ERROR: init model %s not found" % init_model)
        return False
    cmd = [PY, os.path.join(RL, "train_ppo.py"),
           "--episodes", "25",
           "--seed", "0",
           "--routes", os.path.join(RESULTS, "routes"),
           "--net", NET2X2,
           "--init", init_model,
           "--out", out_dir,
           "--val-seeds", val_seed_str,
           "--history", os.path.join(RESULTS, "training_history.csv")]
    rc, so, se = run_cmd(cmd, timeout=7200)
    if rc != 0:
        log("ERROR: train_ppo.py exited with code %d" % rc)
        return False
    best_src = os.path.join(out_dir, "best.pt")
    target = os.path.join(MODELS, "organic2x2_best.pt")
    if not os.path.exists(best_src):
        latest_src = os.path.join(out_dir, "latest.pt")
        if os.path.exists(latest_src):
            shutil.copy2(latest_src, target)
            log("Copied latest.pt to %s" % target)
        else:
            log("ERROR: neither best.pt nor latest.pt found in %s" % out_dir)
            return False
    else:
        shutil.copy2(best_src, target)
        log("Copied best.pt to %s" % target)
    if not os.path.exists(target):
        log("ERROR: organic2x2_best.pt not created")
        return False
    log("Stage 1 complete: fine-tuned model at %s" % target)
    return True


def stage2_export_and_gate():
    log("=== Stage 2: Export ONNX + Full-Episode Gate (seed 100000) ===")
    model = os.path.join(MODELS, "organic2x2_best.pt")
    if not os.path.exists(model):
        log("ERROR: model %s not found" % model)
        return False
    rc, so, se = run_cmd([PY, os.path.join(RL, "export_policy.py"), model], timeout=300)
    if rc != 0:
        log("ERROR: export_policy.py failed")
        return False
    onnx_path = os.path.join(MODELS, "policy.onnx")
    if not os.path.exists(onnx_path):
        log("ERROR: policy.onnx not created")
        return False
    log("Exported ONNX to %s" % onnx_path)
    normal_peak_routes = glob.glob(os.path.join(RESULTS, "routes", "normal_peak_100000.rou.xml"))
    if not normal_peak_routes:
        normal_peak_routes = glob.glob(os.path.join(RESULTS, "routes", "*_100000.rou.xml"))
    if not normal_peak_routes:
        log("ERROR: normal_peak seed 100000 route not found")
        return False
    route = normal_peak_routes[0]
    for arm in ["A3_ppo", "A6_ppo_evp"]:
        out = os.path.join(RESULTS, "runs", "normal_peak", "100000", arm)
        if os.path.exists(out):
            shutil.rmtree(out)
        os.makedirs(out, exist_ok=True)
        cmd = [PY, os.path.join(RL, "evaluate.py"),
               "--routes", route,
               "--arm", arm,
               "--model", model,
               "--net", NET2X2,
               "--replay", "0"]
        rc, so, se = run_cmd(cmd, timeout=1200)
        if rc != 0:
            log("ERROR: evaluate.py %s failed rc=%d" % (arm, rc))
            return False
        kpis_path = os.path.join(out, "kpis.json")
        inv_path = os.path.join(out, "invariants.json")
        if not (os.path.exists(kpis_path) and os.path.exists(inv_path)):
            log("ERROR: missing outputs for %s" % arm)
            return False
        with open(inv_path) as f:
            inv = json.load(f)
        viol = inv.get("violations", inv.get("safety_violations", 0))
        with open(kpis_path) as f:
            kpis = json.load(f)
        wait = kpis.get("avg_wait_s", float("nan"))
        log("Gate %s: violations=%s avg_wait_s=%.2f" % (arm, viol, wait))
        if viol > 0:
            log("HARD FAIL: %s has violations=%d on seed 100000" % (arm, viol))
            return False
    log("Stage 2 complete: both arms pass gate with zero violations")
    return True


def _eval_cell(task):
    scen, seed, arm, model = task
    routes = glob.glob(os.path.join(RESULTS, "routes", "%s_%d.rou.xml" % (scen, seed)))
    if not routes:
        routes = glob.glob(os.path.join(RESULTS, "routes", "*_%d.rou.xml" % seed))
    if not routes:
        return (scen, seed, arm, "no route", None, None)
    route = routes[0]
    out = os.path.join(RESULTS, "runs", scen, str(seed), arm)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    cmd = [PY, os.path.join(RL, "evaluate.py"),
           "--routes", route,
           "--arm", arm,
           "--model", model,
           "--net", NET2X2,
           "--replay", "0"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    kpis_path = os.path.join(out, "kpis.json")
    inv_path = os.path.join(out, "invariants.json")
    wait = None
    viol = None
    if os.path.exists(kpis_path) and os.path.exists(inv_path):
        with open(kpis_path) as f:
            k = json.load(f)
        with open(inv_path) as f:
            inv = json.load(f)
        wait = k.get("avg_wait_s", None)
        viol = inv.get("violations", inv.get("safety_violations", 0))
    return (scen, seed, arm, "done rc=%d" % r.returncode, wait, viol)


def stage3_80cell():
    log("=== Stage 3: 80-Cell Evaluation (max_workers=4) ===")
    model = os.path.join(MODELS, "organic2x2_best.pt")
    if not os.path.exists(model):
        log("ERROR: model %s not found" % model)
        return False
    scenarios = ["normal_peak", "tidal_surge", "multi_emergency", "oversat"]
    arms = ["A3_ppo", "A6_ppo_evp"]
    tasks = [(s, sd, a, model) for s in scenarios for sd in TEST_SEEDS for a in arms]
    log("Total cells: %d" % len(tasks))
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_eval_cell, tasks):
            scen, seed, arm, status, wait, viol = res
            log("CELL: scen=%s seed=%d arm=%s status=%s wait=%s viol=%s" %
                (scen, seed, arm, status, wait, viol))
    log("Stage 3 complete: 80 cells evaluated")
    return True


def stage4_tables_and_align():
    log("=== Stage 4: Tables + Alignment Check ===")
    rc, so, se = run_cmd([PY, os.path.join(ROOT, "member1_sim_shield", "sumo_env", "make_tables.py")], timeout=300)
    if rc != 0:
        log("WARNING: make_tables.py exited with code %d" % rc)
    align = os.path.join(ROOT, "skills", "wfeo-align", "scripts", "align_check.py")
    if os.path.exists(align):
        run_cmd([PY, align, "--as", "M1"], timeout=120)
        run_cmd([PY, align, "--as", "M2"], timeout=120)
    else:
        log("WARNING: align_check.py not found at %s" % align)
    log("Stage 4 complete")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=0, help="Run specific stage (1-4), 0 = all")
    args = parser.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    # Try to remove old log, but don't fail if locked
    try:
        if os.path.exists(LOG):
            os.remove(LOG)
    except PermissionError:
        pass
    log("Pipeline start (PID=%d)" % os.getpid())

    stages = {
        1: ("Fine-tune", stage1_finetune),
        2: ("Export & Gate", stage2_export_and_gate),
        3: ("80-Cell Eval", stage3_80cell),
        4: ("Tables & Align", stage4_tables_and_align),
    }

    if args.stage == 0:
        for n in [1, 2, 3, 4]:
            name, fn = stages[n]
            log("Starting stage %d: %s" % (n, name))
            if not fn():
                log("Stage %d FAILED -> aborting pipeline" % n)
                sys.exit(1)
            log("Stage %d PASSED" % n)
    else:
        if args.stage not in stages:
            log("Invalid stage %d" % args.stage)
            sys.exit(1)
        name, fn = stages[args.stage]
        log("Running single stage %d: %s" % (args.stage, name))
        if not fn():
            sys.exit(1)

    log("Pipeline complete")


if __name__ == "__main__":
    main()