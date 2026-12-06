#!/usr/bin/env python3
"""Unified grid2x2 benchmark runner: repo baseline arms + Member 1 GreenWave_v1.1.

Runs every discovered repo baseline arm (A0_fixed, A1_actuated, A2_maxpressure,
A1_actuated_degraded_40) and Member 1's sealed GreenWave_v1.1 champion on Member 1's
locked grid2x2.net.xml + val_XXXX.rou.xml with IDENTICAL inputs across arms:

  same SUMO binary, same grid2x2.net.xml, same .rou.xml, 3600 s horizon, same seed,
  collision flags --collision.action warn --collision.check-junctions true
  --collision.mingap-factor 0.3.

Each arm runs in its own subprocess so Member 1's sealed bundle runtime (model/best.pt,
manifest.json, bundled 28D runtime, bundle configs) is never contaminated by the repo's
config/modules (and vice versa). Real per-second TraCI collision counts and shield
invariants (I2, I4, I6, I8) are measured for EVERY arm - never hardcoded to 0.
KPIs come from metrics.py only.

Member 1's bundle is loaded read-only via sys.path; nothing inside the bundle is edited.

CLI:
  python scripts/benchmark_grid2x2_all.py --suite val --seeds 9000 --arms all \
      --out-prefix results/grid2x2_smoke_seed9000
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MEMBER1 = Path(os.environ.get("MEMBER1_BUNDLE",
    r"C:\Users\REACTOR\Downloads\greenwave-v1.1-s4b-ep10"))

NET = str(MEMBER1 / "sumo_assets" / "grid2x2.net.xml")
ROUTES_DIR = MEMBER1 / "sumo_assets" / "routes"
MANIFEST_PATH = MEMBER1 / "manifest.json"
MODEL_PATH = MEMBER1 / "model" / "best.pt"

HORIZON = 3600
HARD_END = 7200
GREEN_S = 42.0  # matches experiment.yaml eval.fixed_green_s and Member 1's fixed arm

ALL_ARMS = ["A0_fixed", "A1_actuated", "A2_maxpressure",
            "A1_actuated_degraded_40", "GreenWave_v1.1"]

FIELDNAMES = ["suite", "scenario", "seed", "arm", "avg_wait_s", "p95_wait_s",
              "throughput_veh_h", "n_unfinished", "ev_delay_s",
              "collisions_total", "collisions_avoidable", "collisions_physics",
              "collisions_touch", "I2_viol", "I4_viol", "I6_viol", "I8_viol",
              "safety_violations_total", "runtime_s"]

SCRIPT = Path(__file__).resolve()


# --------------------------------------------------------------------------- helpers
def _resolve_sumo():
    try:
        import sumolib  # noqa: F401
        exe = sumolib.checkBinary("sumo")
    except Exception:
        from shutil import which
        exe = which("sumo")
    if exe and os.path.exists(exe):
        os.environ["SUMO_BIN_sumo"] = exe
    return exe or "sumo"


def _read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _route_for(suite, seed):
    if suite in ("val", "all"):
        p = ROUTES_DIR / ("val_%d.rou.xml" % int(seed))
        return p, "val"
    return None, None


# --------------------------------------------------------------------------- single-arm worker (runs in a fresh subprocess)
def run_single(arm, seed, route, net, out_dir, horizon):
    """Run ONE arm in isolation; return the result dict (plus kpis/invariants paths)."""
    if arm == "GreenWave_v1.1":
        return _run_greenwave(seed, route, out_dir, horizon)
    return _run_rule(arm, seed, route, net, out_dir, horizon)


def _run_rule(arm, seed, route, net, out_dir, horizon):
    import numpy as np
    import traci.constants as tc
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))
    from env_wrapper_greenwave_v1_1 import SumoSignalEnv  # noqa: E402

    def _incoming_lanes(env, tl, gi):
        lanes = []
        for k, ch in enumerate(env.logic[tl][gi]):
            if ch in "Gg" and k < len(env._links.get(tl, [])) and env._links[tl][k]:
                lanes.append(env._links[tl][k][0][0])
        return lanes

    def _lane_has_veh(env, lane):
        return int(env._sub.get(lane, {}).get(tc.LAST_STEP_VEHICLE_NUMBER, 0)) > 0

    class FixedPolicy:
        def __init__(self, env, green_s=GREEN_S):
            self.green_s = float(green_s)
            self.next_g = {tl: {g: env.green[tl][(i + 1) % len(env.green[tl])]
                                for i, g in enumerate(env.green[tl])} for tl in env.tls}
        def __call__(self, env, obs):
            act = []
            for tl in env.tls:
                gs = env.green[tl]; cur = env.cur[tl]
                idx = gs.index(cur) if cur in gs else 0
                age = env.t - env._phase_t0.get(tl, 0)
                act.append(idx if age < self.green_s else gs.index(self.next_g[tl][cur]))
            return np.asarray(act)

    class ActuatedPolicy:
        def __call__(self, env, obs):
            min_g = int(env.params["signal"]["min_green_s"])
            act = []
            for tl in env.tls:
                gs = env.green[tl]; cur = env.cur[tl]
                cur_idx = gs.index(cur) if cur in gs else 0
                age = env.t - env._phase_t0.get(tl, 0)
                inc = _incoming_lanes(env, tl, cur_idx)
                has = any(_lane_has_veh(env, l) for l in inc) if inc else False
                if age >= min_g and not has:
                    nxt = None
                    for g in gs:
                        if g == cur_idx:
                            continue
                        inc2 = _incoming_lanes(env, tl, g)
                        if any(_lane_has_veh(env, l) for l in inc2) if inc2 else False:
                            nxt = g; break
                    if nxt is None:
                        nxt = (cur_idx + 1) % len(gs)
                    act.append(nxt)
                else:
                    act.append(cur_idx)
            return np.asarray(act)

    class MaxPressurePolicy:
        def __call__(self, env, obs):
            return env._mp_action(obs)

    class DegradedActuatedPolicy:
        def __init__(self, seed=0):
            self.seed = int(seed); self.rngs = {}
        def _poll(self, tl, true_reading):
            rng = self.rngs.setdefault(tl, __import__("random").Random(self.seed))
            if rng.random() < 0.4:
                return true_reading
            return not true_reading
        def __call__(self, env, obs):
            min_g = int(env.params["signal"]["min_green_s"])
            act = []
            for tl in env.tls:
                gs = env.green[tl]; cur = env.cur[tl]
                cur_idx = gs.index(cur) if cur in gs else 0
                age = env.t - env._phase_t0.get(tl, 0)
                inc = _incoming_lanes(env, tl, cur_idx)
                true_has = any(_lane_has_veh(env, l) for l in inc) if inc else False
                if age >= min_g and not self._poll(tl, true_has):
                    nxt = None
                    for g in gs:
                        if g == cur_idx:
                            continue
                        inc2 = _incoming_lanes(env, tl, g)
                        t2 = any(_lane_has_veh(env, l) for l in inc2) if inc2 else False
                        if self._poll(tl, t2):
                            nxt = g; break
                    if nxt is None:
                        nxt = (cur_idx + 1) % len(gs)
                    act.append(nxt)
                else:
                    act.append(cur_idx)
            return np.asarray(act)

    policies = {
        "A0_fixed": lambda e: FixedPolicy(e, GREEN_S),
        "A1_actuated": lambda e: ActuatedPolicy(),
        "A2_maxpressure": lambda e: MaxPressurePolicy(),
        "A1_actuated_degraded_40": lambda e: DegradedActuatedPolicy(),
    }
    env = SumoSignalEnv(str(route), seed=int(seed), net=str(net), evp=False,
                        noise_scale=1.0, horizon=int(horizon), hard_end=HARD_END,
                        params=None, out=str(out_dir), arm=arm, sensing_mode="noisy",
                        evp_mode=None, cfg_override=None, supervisor=False,
                        measure_co2=True)
    obs = env.reset()
    policy = policies[arm](env)
    t0 = time.time()
    done = False
    try:
        while not done:
            action = policy(env, obs)
            obs, _reward, done, _info = env.step(action)
        runtime_s = time.time() - t0
        k = env.finish()
    finally:
        if env._started:
            try:
                env.close()
            except Exception:
                pass
    inv = _read_json(os.path.join(out_dir, "invariants.json"))
    by_rule = (inv or {}).get("by_rule", {}) or {}
    return {
        "avg_wait_s": k.get("avg_wait_s"),
        "p95_wait_s": k.get("p95_wait_s"),
        "throughput_veh_h": k.get("throughput_veh_h"),
        "n_unfinished": k.get("n_unfinished"),
        "ev_delay_s": k.get("amb_timeloss_mean_s"),
        "collisions_total": k.get("n_collisions"),
        "collisions_avoidable": k.get("n_collisions_avoidable"),
        "collisions_physics": k.get("n_collisions_physics"),
        "collisions_touch": k.get("n_collisions_touch"),
        "I2_viol": int(by_rule.get("I2", 0) or 0),
        "I4_viol": int(by_rule.get("I4", 0) or 0),
        "I6_viol": int(by_rule.get("I6", 0) or 0),
        "I8_viol": int(by_rule.get("I8", 0) or 0),
        "safety_violations_total": int((inv or {}).get("violations",
                                                       k.get("safety_violations", 0)) or 0),
        "runtime_s": runtime_s,
    }


def _run_greenwave(seed, route, out_dir, horizon):
    sys.path.insert(0, str(MEMBER1))
    sys.path.insert(0, str(MEMBER1 / "runtime"))
    from runtime.greenwave_controller import GreenWaveController  # noqa: E402
    ctl = GreenWaveController(seed=int(seed), mode="rl-evp", horizon=int(horizon),
                              route=str(route), out=str(out_dir))
    t0 = time.time()
    k = ctl.run()
    runtime_s = time.time() - t0
    try:
        ctl.close()
    except Exception:
        pass
    inv = _read_json(os.path.join(out_dir, "invariants.json"))
    by_rule = (inv or {}).get("by_rule", {}) or {}
    return {
        "avg_wait_s": k.get("avg_wait_s"),
        "p95_wait_s": k.get("p95_wait_s"),
        "throughput_veh_h": k.get("throughput_veh_h"),
        "n_unfinished": k.get("n_unfinished"),
        "ev_delay_s": k.get("amb_timeloss_mean_s"),
        "collisions_total": k.get("n_collisions"),
        "collisions_avoidable": k.get("n_collisions_avoidable"),
        "collisions_physics": k.get("n_collisions_physics"),
        "collisions_touch": k.get("n_collisions_touch"),
        "I2_viol": int(by_rule.get("I2", 0) or 0),
        "I4_viol": int(by_rule.get("I4", 0) or 0),
        "I6_viol": int(by_rule.get("I6", 0) or 0),
        "I8_viol": int(by_rule.get("I8", 0) or 0),
        "safety_violations_total": int((inv or {}).get("violations",
                                                       k.get("safety_violations", 0)) or 0),
        "runtime_s": runtime_s,
    }


# --------------------------------------------------------------------------- main
def parse_arms(value):
    value = value.strip().lower()
    if value == "all":
        return list(ALL_ARMS)
    out = [a.strip() for a in value.split(",") if a.strip()]
    unknown = [a for a in out if a not in ALL_ARMS]
    if unknown:
        raise SystemExit("unknown --arms: %s (known: %s)" % (", ".join(unknown),
                                                             ", ".join(ALL_ARMS)))
    return out


def parse_seeds(value):
    return [int(s.strip()) for s in value.split(",") if s.strip()]


def main():
    ap = argparse.ArgumentParser(description="Unified grid2x2 benchmark: repo baselines + GreenWave_v1.1")
    ap.add_argument("--suite", choices=["val", "scenarios", "all"], default="val")
    ap.add_argument("--seeds", default=None, help="comma-separated seeds")
    ap.add_argument("--arms", default="all", help="comma-separated arms or 'all'")
    ap.add_argument("--out-prefix", default=None, help="output CSV prefix (no .csv)")
    ap.add_argument("--single-arm", nargs=5, default=None,
                    help=argparse.SUPPRESS)  # arm seed route net out_dir (subprocess worker)
    args = ap.parse_args()

    if args.single_arm:
        arm, seed, route, net, out_dir = args.single_arm
        os.makedirs(out_dir, exist_ok=True)
        res = run_single(arm, int(seed), route, net, out_dir, HORIZON)
        print(json.dumps(res))
        return 0

    if not args.seeds or not args.out_prefix:
        ap.error("--seeds and --out-prefix are required (unless --single-arm is used)")

    sumo_exe = _resolve_sumo()
    seeds = parse_seeds(args.seeds)
    arms = parse_arms(args.arms)

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = str(out_prefix) + (".csv" if str(out_prefix).lower().endswith(".csv")
                                  else ".csv")

    manifest = _read_json(MANIFEST_PATH, {})
    print("SUMO binary:", sumo_exe)
    print("Network:", NET)
    print("Manifest release:", manifest.get("release"), "| model:", MODEL_PATH)
    print("Arms:", ", ".join(arms))
    print("Seeds:", seeds, "| suite:", args.suite)

    results = []
    for seed in seeds:
        route, scenario = _route_for(args.suite, seed)
        if route is None or not Path(route).is_file():
            print("SKIP suite=%s seed=%s: no route file" % (args.suite, seed))
            continue
        print("Route:", route, "| scenario:", scenario, "| seed:", seed)
        for arm in arms:
            run_dir = ROOT / "results" / "grid2x2_runs" / scenario / str(seed) / arm
            run_dir.mkdir(parents=True, exist_ok=True)
            print("  arm=%s ..." % arm, end=" ", flush=True)
            try:
                cmd = [sys.executable, str(SCRIPT), "--single-arm", arm, str(seed),
                       str(route), NET, str(run_dir)]
                env = dict(os.environ)
                proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                                      timeout=3600)
                if proc.returncode != 0:
                    print("FAILED (rc=%d)" % proc.returncode, flush=True)
                    print(proc.stdout[-1500:])
                    print(proc.stderr[-2000:])
                    continue
                res = json.loads(proc.stdout.strip().splitlines()[-1])
            except Exception as exc:
                print("FAILED: %r" % (exc,), flush=True)
                import traceback
                traceback.print_exc()
                continue
            row = {"suite": args.suite, "scenario": scenario, "seed": seed, "arm": arm}
            row.update(res)
            results.append(row)
            print("OK wait=%.3f viol=%d coll=%d rt=%.1fs" % (
                row["avg_wait_s"] if row["avg_wait_s"] is not None else float("nan"),
                row["safety_violations_total"], row["collisions_total"] or 0,
                row["runtime_s"]), flush=True)

    for r in results:
        if r.get("ev_delay_s") is None:
            r["ev_delay_s"] = 0.0

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in FIELDNAMES})
    print("\nWrote %d row(s) to %s" % (len(results), csv_path))

    print("\n## grid2x2 benchmark (suite=%s, seeds=%s)" % (args.suite, ",".join(map(str, seeds))))
    print()
    print("| Arm | avg_wait_s | p95_wait_s | throughput_veh_h | n_unfinished | ev_delay_s | coll_tot | coll_avoid | coll_phys | coll_touch | I2 | I4 | I6 | I8 | viol_total | runtime_s |")
    print("|-----|------------|------------|------------------|--------------|------------|----------|------------|-----------|------------|----|----|----|----|------------|-----------|")
    for r in results:
        def f(k, fmt="{:.3f}"):
            v = r.get(k)
            return fmt.format(v) if isinstance(v, (int, float)) else str(v)
        print("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["arm"], f("avg_wait_s"), f("p95_wait_s"), f("throughput_veh_h"),
            f("n_unfinished", "{}"), f("ev_delay_s"), f("collisions_total", "{}"),
            f("collisions_avoidable", "{}"), f("collisions_physics", "{}"),
            f("collisions_touch", "{}"), f("I2_viol", "{}"), f("I4_viol", "{}"),
            f("I6_viol", "{}"), f("I8_viol", "{}"), f("safety_violations_total", "{}"),
            f("runtime_s", "{:.1f}")))

    gw = [r for r in results if r["arm"] == "GreenWave_v1.1" and r["seed"] == 9000]
    if gw:
        g = gw[0]
        ref_wait = 17.557
        print("\nParity gate (GreenWave_v1.1, seed 9000 vs Member 1 reference):")
        print("  avg_wait_s = %.4f (reference 17.557, delta %.4f)" % (g["avg_wait_s"],
                                                                     g["avg_wait_s"] - ref_wait))
        print("  safety_violations_total = %d (reference 0)" % g["safety_violations_total"])
        ok_wait = abs((g["avg_wait_s"] or 0) - ref_wait) <= 0.05
        ok_viol = int(g["safety_violations_total"] or 0) == 0
        print("  PARITY %s" % ("PASS" if (ok_wait and ok_viol) else "FAIL"))
        if not (ok_wait and ok_viol):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
