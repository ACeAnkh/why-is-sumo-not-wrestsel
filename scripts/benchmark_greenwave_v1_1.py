#!/usr/bin/env python3
"""Benchmark GreenWave v1.1 (Member 1's model) on organic2x2 against baselines.

Runs A0_fixed, A1_actuated, A2_maxpressure, A4_fixed_evp, and GreenWave_v1.1
on the same organic2x2 scenario with identical SUMO collision flags.
"""
import os
import sys
import json
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "member1_sim_shield" / "sumo_env"))
sys.path.insert(0, str(ROOT / "shared"))

# Import Member 1's policy loader
sys.path.insert(0, str(Path("C:/Users/REACTOR/Downloads/greenwave-v1.1-s4b-ep10/runtime")))
from policy import load_policy

# Import our patched env wrapper
from scripts.env_wrapper_greenwave_v1_1 import SumoSignalEnv, local_wait_reward


MEMBER1_BUNDLE = Path("C:/Users/REACTOR/Downloads/greenwave-v1.1-s4b-ep10")
MODEL_PATH = MEMBER1_BUNDLE / "model" / "best.pt"
MANIFEST_PATH = MEMBER1_BUNDLE / "manifest.json"

ORGANIC_NET = ROOT / "member1_sim_shield" / "sumo_env" / "organic" / "organic2x2.net.xml"
ORGANIC_ROUTES = ROOT / "member1_sim_shield" / "sumo_env" / "organic" / "organic2x2_routes.rou.xml"
# For single-seed test, we need a specific seed route. Let's check what's available.
# The organic2x2_routes.rou.xml appears to be for seed 9000 (normal_peak)
# We'll use that for seed 9000 test.

RESULTS_DIR = ROOT / "results" / "benchmark_organic2x2_greenwave_v1_1"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_manifest():
    with open(MANIFEST_PATH) as f:
        return json.load(f)


def run_greenwave_v11(seed, net_path, route_path, out_dir, horizon=3600, evp=True):
    """Run GreenWave v1.1 model on given network/route."""
    manifest = load_manifest()
    meta = manifest["model"]
    
    # Load policy
    policy = load_policy(MODEL_PATH)
    
    # Build cfg_override from manifest (like greenwave_controller.py does)
    SHIELD_V11 = {"pre_alert_m": 240.0, "pre_alert_hold_max_s": 20.0,
                  "clearance_hold": 1, "clearance_max_s": 10.0,
                  "clearance_budget_s": 15.0}
    ov = dict(SHIELD_V11)
    for k in ("switch_hold_s", "action_mask"):
        if k in meta:
            ov[k] = meta[k]
    if meta.get("residual_mp"):
        ov["mp_beta"] = float(meta.get("mp_beta", 0.0))
        ov["mp_aging"] = float(meta.get("mp_aging", 0.5))
        ov["mp_margin"] = float(meta.get("mp_margin", 0.0))
    comm = int(bool(meta.get("comm", int(meta.get("n_feat", 24)) == 28)))
    ov["comm"] = comm
    ov["coop_rew"] = int(bool(meta.get("coop_rew", comm)))
    
    # Create env with our patched wrapper
    env = SumoSignalEnv(
        str(route_path), seed=seed, net=str(net_path),
        evp=evp, noise_scale=1.0, horizon=horizon, hard_end=7200,
        params=None, out=str(out_dir), replay_until=None,
        arm="A6_ppo_evp" if evp else "A6_ppo", sensing_mode="noisy",
        evp_mode="preemption" if evp else None, cfg_override=ov,
        supervisor=False, measure_co2=True
    )
    
    try:
        obs = env.reset()
        done = False
        while not done:
            # Get action from policy with residual MP prior
            prior = env.mp_prior(obs)
            prior_beta = env.mp_beta_eff(obs)
            action = policy.act(obs, prior=prior, prior_beta=prior_beta)
            obs, reward, done, info = env.step(action)
        kpis = env.finish()
        return kpis
    finally:
        try:
            env.close()
        except Exception:
            pass


def run_baseline(controller, seed, net_path, route_path, out_dir, horizon=3600, evp=False):
    """Run a baseline controller using run_baseline.py."""
    # Map our arm names to run_baseline controller names
    ctrl_map = {
        "A0_fixed": "fixed",
        "A1_actuated": "actuated",
        "A2_maxpressure": "maxpressure",
        "A4_fixed_evp": "fixed",  # A4 is fixed with EVP - we'll handle EVP via evp_mode
    }
    ctrl = ctrl_map.get(controller, "fixed")
    
    # For A4_fixed_evp, we need to run with EVP enabled
    # The baseline runner doesn't directly support EVP, so we'll use our env wrapper
    # with a fixed-timer policy
    if controller == "A4_fixed_evp":
        return run_fixed_evp(seed, net_path, route_path, out_dir, horizon)
    
    cmd = [
        sys.executable,
        str(ROOT / "member1_sim_shield" / "sumo_env" / "run_baseline.py"),
        "--net", str(net_path),
        "--route", str(route_path),
        "--controller", ctrl,
        "--seed", str(seed),
        "--out", str(out_dir),
        "--end", str(7200),
    ]
    
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["MPLBACKEND"] = "Agg"
    env.setdefault("SUMO_HOME", r"C:\Program Files (x86)\SUMO")
    
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=3600)
    if result.returncode != 0:
        print(f"Baseline {controller} failed:")
        print(result.stdout[-2000:])
        print(result.stderr[-2000:])
        return None
    
    # Read kpis.json
    kpi_path = Path(out_dir) / "kpis.json"
    if kpi_path.exists():
        with open(kpi_path) as f:
            return json.load(f)
    return None


def run_fixed_evp(seed, net_path, route_path, out_dir, horizon=3600):
    """Run fixed-time controller with EVP using our env wrapper."""
    from config import load_experiment, load_params
    
    params = load_params()
    cfg = load_experiment()
    
    # Fixed timer with EVP - use the same approach as greenwave_controller.FixedTimer
    class FixedTimerEVP:
        def __init__(self, env, green_s=42.0):
            self.green_s = float(green_s)
            self.next_g = {tl: {g: env.green[tl][(i + 1) % len(env.green[tl])]
                                for i, g in enumerate(env.green[tl])} for tl in env.tls}
    
        def __call__(self, env, obs):
            act = []
            for tl in env.tls:
                gs = env.green[tl]
                cur = env.cur[tl]
                idx = gs.index(cur) if cur in gs else next((i for i, g in enumerate(gs) if g > cur), 0)
                age = env.t - env._phase_t0.get(tl, 0)
                act.append(idx if age < self.green_s else gs.index(self.next_g[tl][cur]))
            return np.asarray(act)
    
    ov = {"evp_mode": "preemption"}
    env = SumoSignalEnv(
        str(route_path), seed=seed, net=str(net_path),
        evp=True, noise_scale=1.0, horizon=horizon, hard_end=7200,
        params=params, out=str(out_dir), replay_until=None,
        arm="A4_fixed_evp", sensing_mode="noisy",
        evp_mode="preemption", cfg_override=ov,
        supervisor=False, measure_co2=True
    )
    
    try:
        obs = env.reset()
        runner = FixedTimerEVP(env, cfg.get("eval", {}).get("fixed_green_s", 42))
        done = False
        while not done:
            action = runner(env, obs)
            obs, reward, done, info = env.step(action)
        kpis = env.finish()
        return kpis
    finally:
        try:
            env.close()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(description="Benchmark GreenWave v1.1 on organic2x2")
    parser.add_argument("--seed", type=int, default=9000, help="Seed to test (default: 9000)")
    parser.add_argument("--horizon", type=int, default=3600, help="Simulation horizon (default: 3600)")
    parser.add_argument("--evp", action="store_true", default=True, help="Enable EVP")
    parser.add_argument("--no-evp", dest="evp", action="store_false", help="Disable EVP")
    parser.add_argument("--arms", nargs="+", 
                        default=["A0_fixed", "A1_actuated", "A2_maxpressure", "A4_fixed_evp", "GreenWave_v1.1"],
                        help="Arms to run")
    parser.add_argument("--output-csv", default=str(RESULTS_DIR / "benchmark_organic2x2_greenwave_v1_1.csv"),
                        help="Output CSV path")
    args = parser.parse_args()
    
    seed = args.seed
    horizon = args.horizon
    evp = args.evp
    
    # For seed 9000, use the organic2x2_routes.rou.xml (which is for normal_peak seed 9000)
    route_path = ORGANIC_ROUTES
    
    if not route_path.exists():
        print(f"Route file not found: {route_path}")
        return 1
    
    if not ORGANIC_NET.exists():
        print(f"Network file not found: {ORGANIC_NET}")
        return 1
    
    if not MODEL_PATH.exists():
        print(f"Model file not found: {MODEL_PATH}")
        return 1
    
    print(f"Benchmarking on organic2x2.net.xml with seed {seed}, horizon {horizon}s, EVP={evp}")
    print(f"Network: {ORGANIC_NET}")
    print(f"Route: {route_path}")
    print(f"Model: {MODEL_PATH}")
    print()
    
    results = []
    
    for arm in args.arms:
        print(f"Running {arm}...")
        out_dir = RESULTS_DIR / f"{arm}_seed{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            if arm == "GreenWave_v1.1":
                kpis = run_greenwave_v11(seed, ORGANIC_NET, route_path, out_dir, horizon, evp)
            else:
                kpis = run_baseline(arm, seed, ORGANIC_NET, route_path, out_dir, horizon, evp)
            
            if kpis:
                kpis["arm"] = arm
                kpis["seed"] = seed
                kpis["net"] = "organic2x2"
                results.append(kpis)
                print(f"  avg_wait_s: {kpis.get('avg_wait_s', 'N/A'):.2f}")
                print(f"  p95_wait_s: {kpis.get('p95_wait_s', 'N/A')}")
                print(f"  throughput_veh_h: {kpis.get('throughput_veh_h', 'N/A')}")
                print(f"  n_unfinished: {kpis.get('n_unfinished', 'N/A')}")
                print(f"  ev_delay_s: {kpis.get('amb_timeloss_mean_s', kpis.get('ev_delay_s', 'N/A'))}")
                print(f"  collisions_avoidable: {kpis.get('n_collisions_avoidable', 'N/A')}")
                print(f"  collisions_total: {kpis.get('n_collisions', 'N/A')}")
                print(f"  safety_violations: {kpis.get('safety_violations', 'N/A')}")
            else:
                print(f"  FAILED")
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
    
    # Write CSV
    if results:
        import csv
        fieldnames = ["arm", "seed", "net", "avg_wait_s", "p95_wait_s", "throughput_veh_h", 
                      "n_unfinished", "ev_delay_s", "n_collisions", "n_collisions_avoidable",
                      "n_collisions_physics", "n_collisions_touch", "safety_violations",
                      "switches", "co2_g_per_veh_km"]
        with open(args.output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                row = {k: r.get(k, "") for k in fieldnames}
                # Handle ev_delay_s
                if "ev_delay_s" not in r and "amb_timeloss_mean_s" in r:
                    row["ev_delay_s"] = r["amb_timeloss_mean_s"]
                writer.writerow(row)
        print(f"\nResults written to {args.output_csv}")
        
        # Print markdown table
        print("\n## Benchmark Results (organic2x2, seed=9000, 3600s)")
        print()
        print("| Arm | avg_wait_s | p95_wait_s | throughput_veh_h | n_unfinished | ev_delay_s | collisions_total | collisions_avoidable | safety_violations |")
        print("|-----|------------|------------|------------------|--------------|------------|------------------|---------------------|-------------------|")
        for r in results:
            ev_delay = r.get('ev_delay_s', r.get('amb_timeloss_mean_s', 'N/A'))
            print(f"| {r['arm']} | {r.get('avg_wait_s', 'N/A'):.2f} | {r.get('p95_wait_s', 'N/A')} | {r.get('throughput_veh_h', 'N/A'):.1f} | {r.get('n_unfinished', 'N/A')} | {ev_delay} | {r.get('n_collisions', 'N/A')} | {r.get('n_collisions_avoidable', 'N/A')} | {r.get('safety_violations', 'N/A')} |")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())