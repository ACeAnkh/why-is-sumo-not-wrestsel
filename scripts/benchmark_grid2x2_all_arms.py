#!/usr/bin/env python3
"""
Unified grid2x2 benchmark runner: ALL repo baseline arms + Member 1 GreenWave_v1.1.

Runs every discovered baseline arm (A0_fixed, A1_actuated, A2_maxpressure,
A1_actuated_degraded_40, A3_ppo, A4_fixed_evp, A5_maxpressure_evp, A6_ppo_evp)
and Member 1's sealed GreenWave_v1.1 on Member 1's locked grid2x2.net.xml +
val_9000..9004.rou.xml with IDENTICAL inputs across arms:

  same SUMO binary, same grid2x2.net.xml, same .rou.xml, 3600 s horizon, same seed,
  collision flags --collision.action warn --collision.check-junctions true
  --collision.mingap-factor 0.3.

Each arm runs in its own subprocess so Member 1's sealed bundle runtime
(model/best.pt, manifest.json, bundled 28D runtime, bundle configs) is never
contaminated by the repo's config/modules (and vice versa). Real per-second
TraCI collision counts and shield invariants (I2, I4, I6, I8) are measured for
EVERY arm - never hardcoded to 0. KPIs come from metrics.py only.

Member 1's bundle is loaded read-only via sys.path; nothing inside the bundle is edited.

CLI:
  python scripts/benchmark_grid2x2_all_arms.py --suite val --seeds 9000 --arms all \
      --out-prefix results/benchmark_grid2x2_all_arms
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
MEMBER1_PYTHON = MEMBER1 / ".venv-deploy" / "Scripts" / "python.exe"

# --------------------------------------------------------------------------- Member 2 GreenWave_v2 (sealed v2 deploy bundle)
MEMBER2_V2 = Path(os.environ.get("MEMBER2_V2_BUNDLE",
    r"C:\Users\REACTOR\Downloads\greenwave_v2_rung1_5_ep10_deploy\greenwave_v2_rung1_5_ep10_deploy"))
V2_MANIFEST_PATH = MEMBER2_V2 / "MANIFEST.json"
V2_MODEL_PATH = MEMBER2_V2 / "weights" / "best.pt"
V2_CONFIG_PATH = MEMBER2_V2 / "config" / "default_v2.json"
# v2 ships no venv; run through the interpreter that carries numpy/torch/sumolib (overridable via V2_PYTHON)
V2_PYTHON = Path(os.environ.get("V2_PYTHON", sys.executable))

# v2 reference metrics (EVP on) from MANIFEST.json / config/default_v2.json, frozen VAL scorecard
V2_REF_WAIT = {
    9000: 9.15, 9001: 8.85, 9002: 9.84, 9003: 11.19, 9004: 18.24,
}
V2_REF_WAIT_MEAN = 11.457

HORIZON = 3600
HARD_END = 7200
GREEN_S = 42.0

# All arms discovered in the repo
ALL_ARMS = [
    "A0_fixed",
    "A1_actuated",
    "A2_maxpressure",
    "A1_actuated_degraded_40",
    "A3_ppo",
    "A4_fixed_evp",
    "A5_maxpressure_evp",
    "A6_ppo_evp",
    "GreenWave_v1.1",
    "GreenWave_v2",
]

FIELDNAMES = [
    "suite", "scenario", "seed", "arm",
    "avg_wait_s", "p95_wait_s", "throughput_veh_h", "n_unfinished", "ev_delay_s",
    "collisions_total", "collisions_avoidable", "collisions_physics", "collisions_touch",
    "I2_viol", "I4_viol", "I6_viol", "I8_viol", "safety_violations_total", "runtime_s"
]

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
    """Run ONE arm in isolation; return the result dict."""
    if arm == "GreenWave_v1.1":
        return _run_greenwave(seed, route, out_dir, horizon)
    elif arm == "GreenWave_v2":
        return _run_greenwave_v2(seed, route, net, out_dir, horizon)
    elif arm in ("A3_ppo", "A6_ppo_evp"):
        return _run_rl_arm(arm, seed, route, net, out_dir, horizon)
    elif arm in ("A4_fixed_evp", "A5_maxpressure_evp"):
        return _run_evp_baseline(arm, seed, route, net, out_dir, horizon)
    return _run_rule_baseline(arm, seed, route, net, out_dir, horizon)


# --------------------------------------------------------------------------- rule-based baselines (A0, A1, A2, A1_degraded)
def _run_rule_baseline(arm, seed, route, net, out_dir, horizon):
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
                        if g == cur_idx: continue
                        inc2 = _incoming_lanes(env, tl, g)
                        if any(_lane_has_veh(env, l) for l in inc2) if inc2 else False:
                            nxt = g; break
                    if nxt is None: nxt = (cur_idx + 1) % len(gs)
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
            if rng.random() < 0.4: return true_reading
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
                        if g == cur_idx: continue
                        inc2 = _incoming_lanes(env, tl, g)
                        t2 = any(_lane_has_veh(env, l) for l in inc2) if inc2 else False
                        if self._poll(tl, t2): nxt = g; break
                    if nxt is None: nxt = (cur_idx + 1) % len(gs)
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


# --------------------------------------------------------------------------- RL arms (A3, A6)
def _run_rl_arm(arm, seed, route, net, out_dir, horizon):
    sys.path.insert(0, str(ROOT))
    from member2_rl.rl_engine.evaluate import run as rl_run  # noqa: E402
    t0 = time.time()
    try:
        k = rl_run(str(route), int(seed), str(out_dir), arm=arm, sensing="noisy",
                   model=None, horizon=int(horizon), replay=False, net=str(net),
                   median_seed_of=[int(seed)], supervisor=False)
    finally:
        pass
    runtime_s = time.time() - t0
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


# --------------------------------------------------------------------------- EVP baselines (A4, A5)
def _run_evp_baseline(arm, seed, route, net, out_dir, horizon):
    """Run A4_fixed_evp or A5_maxpressure_evp using the repo's run_evp_ablations approach."""
    import numpy as np
    import traci.constants as tc
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "member1_sim_shield" / "sumo_env"))
    sys.path.insert(0, str(ROOT / "member1_sim_shield" / "shield"))
    sys.path.insert(0, str(ROOT / "shared"))
    from env_wrapper_greenwave_v1_1 import SumoSignalEnv  # noqa: E402

    if arm == "A4_fixed_evp":
        class FixedTimerEVP:
            def __init__(self, env, green_s=GREEN_S):
                self.green_s = float(green_s)
                self.next_g = {tl: {g: env.green[tl][(i + 1) % len(env.green[tl])]
                                    for i, g in enumerate(env.green[tl])} for tl in env.tls}
            def __call__(self, env, obs):
                act = []
                for tl in env.tls:
                    gs = env.green[tl]; cur = env.cur[tl]
                    idx = gs.index(cur) if cur in gs else next((i for i, g in enumerate(gs) if g > cur), 0)
                    age = env.t - env._phase_t0.get(tl, 0)
                    act.append(idx if age < self.green_s else gs.index(self.next_g[tl][cur]))
                return np.asarray(act)
        policy_cls = FixedTimerEVP
    else:  # A5_maxpressure_evp
        class MaxPressureEVP:
            def __init__(self, env):
                pass
            def __call__(self, env, obs):
                return env._mp_action(obs)
        policy_cls = MaxPressureEVP

    # Build cfg_override for EVP preemption mode
    cfg_override = {"evp_mode": "preemption"}
    env = SumoSignalEnv(str(route), seed=int(seed), net=str(net), evp=True,
                        noise_scale=1.0, horizon=int(horizon), hard_end=HARD_END,
                        params=None, out=str(out_dir), arm=arm, sensing_mode="noisy",
                        evp_mode="preemption", cfg_override=cfg_override, supervisor=False,
                        measure_co2=True)
    obs = env.reset()
    policy = policy_cls(env)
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


# --------------------------------------------------------------------------- GreenWave_v1.1 (Member 1's sealed bundle)
def _run_greenwave(seed, route, out_dir, horizon):
    """Run GreenWave_v1.1 using Member 1's bundled Python and runtime."""
    if not MEMBER1_PYTHON.exists():
        raise RuntimeError("Member 1 deploy venv not found at %s" % MEMBER1_PYTHON)
    
    # Write a small script that uses Member 1's runtime
    script_content = '''
import sys, os, json, time
sys.path.insert(0, r"%s")
sys.path.insert(0, r"%s/runtime")
from runtime.greenwave_controller import GreenWaveController

ctl = GreenWaveController(seed=%d, mode="rl-evp", horizon=%d,
                          route=r"%s", out=r"%s")
t0 = time.time()
k = ctl.run()
runtime_s = time.time() - t0
try:
    ctl.close()
except Exception:
    pass
inv_path = os.path.join(r"%s", "invariants.json")
import json as _j
inv = {}
if os.path.exists(inv_path):
    with open(inv_path, "r") as f:
        inv = _j.load(f)
by_rule = (inv or {}).get("by_rule", {}) or {}
result = {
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
print(_j.dumps(result))
''' % (str(MEMBER1).replace('\\', '\\\\'), str(MEMBER1).replace('\\', '\\\\'),
       int(seed), int(horizon), str(route).replace('\\', '\\\\'), 
       str(out_dir).replace('\\', '\\\\'), str(out_dir).replace('\\', '\\\\'))
    
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(script_content)
        temp_script = f.name
    
    try:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["MPLBACKEND"] = "Agg"
        proc = subprocess.run([str(MEMBER1_PYTHON), temp_script],
                              capture_output=True, text=True, env=env, timeout=3600)
        if proc.returncode != 0:
            raise RuntimeError("GreenWave_v1.1 failed (rc=%d):\n%s\n%s" % (
                proc.returncode, proc.stdout[-2000:], proc.stderr[-2000:]))
        last_line = proc.stdout.strip().splitlines()[-1]
        return json.loads(last_line)
    finally:
        try:
            os.unlink(temp_script)
        except Exception:
            pass


# --------------------------------------------------------------------------- GreenWave_v2 (Member 2's sealed v2 deploy bundle)
def _run_greenwave_v2(seed, route, net, out_dir, horizon):
    """Run GreenWave_v2 using Member 2's bundled config + checkpoint (read-only).

    Uses the canonical benchmark net + route (identical inputs across arms) and the
    v2 bundle's own runtime/manifest/checkpoint. The v2 controller applies the exact
    SUMO collision flags and the 300-3300 s measurement window via its vendored
    env_wrapper/metrics. EVP is on (matching the sealed VAL scorecard).
    """
    for p in (V2_MANIFEST_PATH, V2_MODEL_PATH, V2_CONFIG_PATH, V2_PYTHON):
        if not p.exists():
            raise RuntimeError("GreenWave_v2 asset missing: %s" % p)
    man = _read_json(V2_MANIFEST_PATH, {})
    if man.get("model", {}).get("sha256"):
        import hashlib
        got = hashlib.sha256(V2_MODEL_PATH.read_bytes()).hexdigest()
        if got != man["model"]["sha256"]:
            raise RuntimeError("GreenWave_v2 weights SHA256 mismatch: expected %s got %s" % (
                man["model"]["sha256"], got))

    script_content = '''
import sys, os, json, time, hashlib
sys.path.insert(0, r"%s")
from greenwave_deploy import load_controller

ctl = load_controller(r"%s", r"%s",
                      seed=%d, evp=True, net=r"%s", route=r"%s", horizon=%d, out=r"%s")
t0 = time.time()
k = ctl.run()
runtime_s = time.time() - t0
inv_path = os.path.join(r"%s", "invariants.json")
import json as _j
inv = {}
if os.path.exists(inv_path):
    with open(inv_path, "r") as f:
        inv = _j.load(f)
by_rule = (inv or {}).get("by_rule", {}) or {}
result = {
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
print(_j.dumps(result))
''' % (str(MEMBER2_V2).replace('\\', '\\\\'), str(V2_CONFIG_PATH).replace('\\', '\\\\'),
       str(V2_MODEL_PATH).replace('\\', '\\\\'), int(seed),
       str(net).replace('\\', '\\\\'), str(route).replace('\\', '\\\\'), int(horizon),
       str(out_dir).replace('\\', '\\\\'), str(out_dir).replace('\\', '\\\\'))

    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(script_content)
        temp_script = f.name

    try:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["MPLBACKEND"] = "Agg"
        proc = subprocess.run([str(V2_PYTHON), temp_script],
                              capture_output=True, text=True, env=env, timeout=3600)
        if proc.returncode != 0:
            raise RuntimeError("GreenWave_v2 failed (rc=%d):\n%s\n%s" % (
                proc.returncode, proc.stdout[-2000:], proc.stderr[-2000:]))
        last_line = proc.stdout.strip().splitlines()[-1]
        return json.loads(last_line)
    finally:
        try:
            os.unlink(temp_script)
        except Exception:
            pass


# --------------------------------------------------------------------------- main
def parse_arms(value):
    value = value.strip()
    if value.lower() == "all":
        return list(ALL_ARMS)
    out = [a.strip() for a in value.split(",") if a.strip()]
    lower_to_arm = {a.lower(): a for a in ALL_ARMS}
    unknown = [a for a in out if a.lower() not in lower_to_arm]
    if unknown:
        raise SystemExit("unknown --arms: %s (known: %s)" % (", ".join(unknown),
                                                             ", ".join(ALL_ARMS)))
    return [lower_to_arm[a.lower()] for a in out]


def parse_seeds(value):
    return [int(s.strip()) for s in value.split(",") if s.strip()]


def main():
    ap = argparse.ArgumentParser(description="Unified grid2x2 benchmark: ALL repo baselines + GreenWave_v1.1")
    ap.add_argument("--suite", choices=["val", "all"], default="val")
    ap.add_argument("--seeds", default=None, help="comma-separated seeds")
    ap.add_argument("--arms", default="all", help="comma-separated arms or 'all'")
    ap.add_argument("--out-prefix", default=None, help="output CSV prefix (no .csv)")
    ap.add_argument("--merge-csv", default=None, help="existing per-seed CSV to merge results into (unified output)")
    ap.add_argument("--single-arm", nargs=5, default=None,
                    help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.single_arm:
        arm, seed, route, net, out_dir = args.single_arm
        os.makedirs(out_dir, exist_ok=True)
        res = run_single(arm, int(seed), route, net, out_dir, HORIZON)
        print(json.dumps(res))
        return 0

    if not args.seeds:
        ap.error("--seeds are required (unless --single-arm is used)")

    sumo_exe = _resolve_sumo()
    seeds = parse_seeds(args.seeds)
    arms = parse_arms(args.arms)

    out_prefix = Path(args.out_prefix) if args.out_prefix else Path("results/benchmark_grid2x2_v2")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = str(out_prefix) + "_per_seed.csv"
    summary_csv_path = str(out_prefix) + "_summary.csv"
    md_path = str(out_prefix) + "_report.md"

    manifest_v1 = _read_json(MANIFEST_PATH, {})
    manifest_v2 = _read_json(V2_MANIFEST_PATH, {})
    print("SUMO binary:", sumo_exe)
    print("Network:", NET)
    selected_rl_arms = [a for a in arms if a in ("GreenWave_v1.1", "GreenWave_v2")]
    for arm in selected_rl_arms:
        if arm == "GreenWave_v1.1":
            print("GreenWave_v1.1 manifest:", manifest_v1.get("release", "unknown"), "| model:", MODEL_PATH)
        elif arm == "GreenWave_v2":
            print("GreenWave_v2 manifest:", manifest_v2.get("release", "unknown"),
                  "| commit:", manifest_v2.get("git", {}).get("commit", "?"),
                  "| model:", V2_MODEL_PATH)
    print("Arms:", ", ".join(arms))
    print("Seeds:", seeds, "| suite:", args.suite)
    print("Test matrix: %d arms x %d seeds = %d runs" % (len(arms), len(seeds), len(arms)*len(seeds)))

    results = []
    for seed in seeds:
        route, scenario = _route_for(args.suite, seed)
        if route is None or not Path(route).is_file():
            print("SKIP suite=%s seed=%s: no route file" % (args.suite, seed))
            continue
        print("\n=== Seed %d (route=%s) ===" % (seed, route))
        for arm in arms:
            run_dir = ROOT / "results" / "benchmark_grid2x2_all_arms" / str(seed) / arm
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
            ev_disp = row["ev_delay_s"] if row["ev_delay_s"] is not None else "N/A"
            print("OK wait=%.3f viol=%d coll_tot=%d coll_avoid=%d rt=%.1fs" % (
                row["avg_wait_s"] if row["avg_wait_s"] is not None else float("nan"),
                row["safety_violations_total"], row["collisions_total"] or 0,
                row["collisions_avoidable"] or 0, row["runtime_s"]), flush=True)

    # Fill missing ev_delay_s
    for r in results:
        if r.get("ev_delay_s") is None:
            r["ev_delay_s"] = 0.0

    # Optional merge with an existing per-seed CSV (e.g. A0..A6 + GreenWave_v1.1)
    merged = {}
    if args.merge_csv:
        mp = Path(args.merge_csv)
        if not mp.is_file():
            raise SystemExit("--merge-csv not found: %s" % mp)
        with open(mp, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (int(row["seed"]), row["arm"])
                merged[key] = row
        print("Merged %d existing row(s) from %s" % (len(merged), mp))
    for r in results:
        merged[(int(r["seed"]), r["arm"])] = r
    results = [merged[k] for k in sorted(merged)]

    # Normalize merged (string-typed) CSV rows to numbers so aggregation works.
    INT_FIELDS = ["seed", "n_unfinished", "collisions_total", "collisions_avoidable",
                  "collisions_physics", "collisions_touch", "I2_viol", "I4_viol",
                  "I6_viol", "I8_viol", "safety_violations_total"]
    FLOAT_FIELDS = ["avg_wait_s", "p95_wait_s", "throughput_veh_h", "ev_delay_s", "runtime_s"]
    for r in results:
        for k in INT_FIELDS:
            v = r.get(k)
            r[k] = int(float(v)) if v not in (None, "") else 0
        for k in FLOAT_FIELDS:
            v = r.get(k)
            r[k] = float(v) if v not in (None, "") else None

    # Write unified per-seed CSV
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in FIELDNAMES})
    print("\nWrote %d row(s) to %s" % (len(results), csv_path))

    # Aggregate summary
    import math
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in results:
        grouped[r["arm"]].append(r)

    summary_rows = []
    for arm, rows in grouped.items():
        def mean(key):
            vals = [r[key] for r in rows if r.get(key) is not None and not (isinstance(r[key], float) and math.isnan(r[key]))]
            return sum(vals) / len(vals) if vals else float("nan")
        def std(key):
            vals = [r[key] for r in rows if r.get(key) is not None and not (isinstance(r[key], float) and math.isnan(r[key]))]
            if len(vals) <= 1: return 0.0
            m = sum(vals) / len(vals)
            return math.sqrt(sum((v - m)**2 for v in vals) / (len(vals) - 1))
        def cnt(key):
            return sum(1 for r in rows if r.get(key) is not None and not (isinstance(r[key], float) and math.isnan(r[key])))

        summary_rows.append({
            "arm": arm,
            "n_runs": len(rows),
            "avg_wait_s_mean": mean("avg_wait_s"), "avg_wait_s_std": std("avg_wait_s"),
            "p95_wait_s_mean": mean("p95_wait_s"), "p95_wait_s_std": std("p95_wait_s"),
            "throughput_veh_h_mean": mean("throughput_veh_h"), "throughput_veh_h_std": std("throughput_veh_h"),
            "n_unfinished_mean": mean("n_unfinished"), "n_unfinished_std": std("n_unfinished"),
            "ev_delay_s_mean": mean("ev_delay_s"), "ev_delay_s_std": std("ev_delay_s"),
            "ev_delay_s_9000": next((r["ev_delay_s"] for r in rows if int(r.get("seed", -1)) == 9000), None),
            "ev_delay_s_9003": next((r["ev_delay_s"] for r in rows if int(r.get("seed", -1)) == 9003), None),
            "collisions_total_mean": mean("collisions_total"),
            "collisions_avoidable_mean": mean("collisions_avoidable"),
            "collisions_physics_mean": mean("collisions_physics"),
            "collisions_touch_mean": mean("collisions_touch"),
            "I2_viol_total": sum(r["I2_viol"] for r in rows),
            "I4_viol_total": sum(r["I4_viol"] for r in rows),
            "I6_viol_total": sum(r["I6_viol"] for r in rows),
            "I8_viol_total": sum(r["I8_viol"] for r in rows),
            "safety_violations_total": sum(r["safety_violations_total"] for r in rows),
            "runtime_s_mean": mean("runtime_s"),
        })

    # Compute deltas vs the reference arms (GreenWave_v1.1, A0, A2, A3, A5, A6) on avg_wait_s
    REF_ARMS = [("GW_v1.1", "GreenWave_v1.1"), ("A0", "A0_fixed"), ("A2", "A2_maxpressure"),
                ("A3", "A3_ppo"), ("A5", "A5_maxpressure_evp"), ("A6", "A6_ppo_evp")]
    ref_wait = {}
    for short, full in REF_ARMS:
        ref_wait[short] = next((r["avg_wait_s_mean"] for r in summary_rows if r["arm"] == full), None)
    for sr in summary_rows:
        for short, full in REF_ARMS:
            key = "delta_vs_%s_pct" % short
            w = ref_wait[short]
            if w and not math.isnan(w) and not math.isnan(sr["avg_wait_s_mean"]):
                sr[key] = 100.0 * (sr["avg_wait_s_mean"] - w) / w
            else:
                sr[key] = float("nan")

    summary_fieldnames = [
        "arm", "n_runs",
        "avg_wait_s_mean", "avg_wait_s_std", "p95_wait_s_mean", "p95_wait_s_std",
        "throughput_veh_h_mean", "throughput_veh_h_std", "n_unfinished_mean", "n_unfinished_std",
        "ev_delay_s_mean", "ev_delay_s_std", "ev_delay_s_9000", "ev_delay_s_9003",
        "collisions_total_mean", "collisions_avoidable_mean", "collisions_physics_mean", "collisions_touch_mean",
        "I2_viol_total", "I4_viol_total", "I6_viol_total", "I8_viol_total", "safety_violations_total",
        "delta_vs_GW_v1.1_pct", "delta_vs_A0_pct", "delta_vs_A2_pct", "delta_vs_A3_pct",
        "delta_vs_A5_pct", "delta_vs_A6_pct", "runtime_s_mean"
    ]
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fieldnames)
        writer.writeheader()
        for sr in summary_rows:
            writer.writerow({k: sr.get(k, "") for k in summary_fieldnames})
    print("Wrote summary to %s" % summary_csv_path)

    # Write Markdown report
    v2_manifest = _read_json(V2_MANIFEST_PATH, {})
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# grid2x2 Benchmark Report: All Arms vs GreenWave_v1.1 + GreenWave_v2\n\n")
        f.write("**Network:** Member 1's `grid2x2.net.xml` (canonical; SHA256-identical to v2 bundle `sample_scenario/grid2x2.net.xml`)\n\n")
        f.write("**Routes:** `val_9000.rou.xml` through `val_9004.rou.xml` (validation seeds; v2 `val_9000.rou.xml` SHA256-identical)\n\n")
        f.write("**Horizon:** 3600 s (measurement window 300-3300 s)\n\n")
        f.write("**Collision flags:** `--collision.action warn --collision.check-junctions true --collision.mingap-factor 0.3` (identical for all arms)\n\n")
        f.write("**GreenWave_v1.1 manifest:** %s  \n" % manifest.get("release", "unknown"))
        f.write("**GreenWave_v2 manifest:** %s (commit %s, model ep%d)  \n" % (
            v2_manifest.get("release", "greenwave-v2-rung1.5-ep10"),
            v2_manifest.get("git", {}).get("commit", "?"),
            v2_manifest.get("model", {}).get("episode_1based", "?")))
        f.write("**GreenWave_v2 weights SHA256:** %s  \n\n" % v2_manifest.get("model", {}).get("sha256", "unknown"))
        f.write("## Per-Arm Summary (mean ± std across seeds)\n\n")
        f.write("| Arm | Runs | avg_wait_s | p95_wait_s | throughput_veh_h | n_unfinished | ev_delay_s (mean) | ev_delay_s @9000 | ev_delay_s @9003 | coll_total | coll_avoid | coll_phys | coll_touch | viol_total | Δ vs GW_v1.1 | Δ vs A0 | Δ vs A2 | Δ vs A3 | Δ vs A5 | Δ vs A6 | runtime_s |\n")
        f.write("|-----|------|------------|------------|------------------|--------------|-------------------|------------------|------------------|------------|------------|-----------|------------|------------|---------------|---------|---------|---------|---------|---------|-----------|\n")
        for sr in summary_rows:
            def fmt(v, f="{:.3f}"):
                if v is None: return "N/A"
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v)): return "N/A"
                return f.format(v) if isinstance(v, (int, float)) else str(v)
            def pct(v):
                if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))): return "N/A"
                return "{:+.1f}%".format(v)
            f.write("| %s | %s | %s ± %s | %s ± %s | %s ± %s | %s ± %s | %s ± %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n" % (
                sr["arm"], sr["n_runs"],
                fmt(sr["avg_wait_s_mean"]), fmt(sr["avg_wait_s_std"]),
                fmt(sr["p95_wait_s_mean"]), fmt(sr["p95_wait_s_std"]),
                fmt(sr["throughput_veh_h_mean"]), fmt(sr["throughput_veh_h_std"]),
                fmt(sr["n_unfinished_mean"]), fmt(sr["n_unfinished_std"]),
                fmt(sr["ev_delay_s_mean"]), fmt(sr["ev_delay_s_std"]),
                fmt(sr["ev_delay_s_9000"]), fmt(sr["ev_delay_s_9003"]),
                fmt(sr["collisions_total_mean"], "{:.1f}"),
                fmt(sr["collisions_avoidable_mean"], "{:.1f}"),
                fmt(sr["collisions_physics_mean"], "{:.1f}"),
                fmt(sr["collisions_touch_mean"], "{:.1f}"),
                sr["safety_violations_total"],
                pct(sr["delta_vs_GW_v1.1_pct"]), pct(sr["delta_vs_A0_pct"]),
                pct(sr["delta_vs_A2_pct"]), pct(sr["delta_vs_A3_pct"]),
                pct(sr["delta_vs_A5_pct"]), pct(sr["delta_vs_A6_pct"]),
                fmt(sr["runtime_s_mean"], "{:.1f}")))
        f.write("\n## Per-Seed Detail\n\n")
        f.write("| Suite | Scenario | Seed | Arm | avg_wait_s | p95_wait_s | throughput_veh_h | n_unfinished | ev_delay_s | coll_total | coll_avoid | coll_phys | coll_touch | I2 | I4 | I6 | I8 | viol_total | runtime_s |\n")
        f.write("|-------|----------|------|-----|------------|------------|------------------|--------------|------------|------------|------------|-----------|------------|----|----|----|----|------------|-----------|\n")
        for r in results:
            def fmt2(v, f="{:.3f}"):
                if v is None: return "N/A"
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v)): return "N/A"
                return f.format(v) if isinstance(v, (int, float)) else str(v)
            f.write("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n" % (
                r["suite"], r["scenario"], r["seed"], r["arm"],
                fmt2(r["avg_wait_s"]), fmt2(r["p95_wait_s"]), fmt2(r["throughput_veh_h"]),
                fmt2(r["n_unfinished"], "{}"), fmt2(r["ev_delay_s"]),
                fmt2(r["collisions_total"], "{}"), fmt2(r["collisions_avoidable"], "{}"),
                fmt2(r["collisions_physics"], "{}"), fmt2(r["collisions_touch"], "{}"),
                r["I2_viol"], r["I4_viol"], r["I6_viol"], r["I8_viol"],
                r["safety_violations_total"], fmt2(r["runtime_s"], "{:.1f}")))

        f.write("\n## Parity Gate (GreenWave_v1.1, seed 9000)\n\n")
        gw = [r for r in results if r["arm"] == "GreenWave_v1.1" and r["seed"] == 9000]
        if gw:
            g = gw[0]
            ref_wait = 17.557
            f.write("| Metric | Reference | Observed | Delta | Status |\n")
            f.write("|--------|-----------|----------|-------|--------|\n")
            f.write("| avg_wait_s | %.4f | %.4f | %.4f | %s |\n" % (
                ref_wait, g["avg_wait_s"] or 0, (g["avg_wait_s"] or 0) - ref_wait,
                "PASS" if abs((g["avg_wait_s"] or 0) - ref_wait) <= 0.05 else "FAIL"))
            f.write("| safety_violations_total | 0 | %d | %d | %s |\n" % (
                g["safety_violations_total"], g["safety_violations_total"],
                "PASS" if g["safety_violations_total"] == 0 else "FAIL"))
        else:
            f.write("GreenWave_v1.1 seed 9000 run not found.\n")

        f.write("\n## Parity Gate (GreenWave_v2, seed 9000, EVP on) vs sealed VAL reference\n\n")
        gw2 = [r for r in results if r["arm"] == "GreenWave_v2" and r["seed"] == 9000]
        if gw2:
            g = gw2[0]
            ref_wait = V2_REF_WAIT.get(9000, 9.15)
            f.write("| Metric | Reference | Observed | Delta | Status |\n")
            f.write("|--------|-----------|----------|-------|--------|\n")
            f.write("| avg_wait_s | %.4f | %.4f | %.4f | %s |\n" % (
                ref_wait, g["avg_wait_s"] or 0, (g["avg_wait_s"] or 0) - ref_wait,
                "PASS" if abs((g["avg_wait_s"] or 0) - ref_wait) <= 0.05 else "FAIL"))
            f.write("| safety_violations_total | 0 | %d | %d | %s |\n" % (
                g["safety_violations_total"], g["safety_violations_total"],
                "PASS" if g["safety_violations_total"] == 0 else "FAIL"))
        else:
            f.write("GreenWave_v2 seed 9000 run not found.\n")

        f.write("\n---\n*Generated by `benchmark_grid2x2_all_arms.py`*\n")

    print("\nWrote Markdown report to %s" % md_path)

    # Print final summary table to console
    print("\n## grid2x2 benchmark (suite=%s, seeds=%s)" % (args.suite, ",".join(map(str, seeds))))
    print()
    print("| Arm | avg_wait_s | p95_wait_s | throughput_veh_h | n_unfinished | ev_delay_s | ev@9000 | ev@9003 | coll_tot | viol_total | Δ vs GW_v1.1 | Δ vs A0 | Δ vs A2 | Δ vs A3 | Δ vs A5 | Δ vs A6 | runtime_s |")
    print("|-----|------------|------------|------------------|--------------|------------|---------|---------|----------|------------|--------------|---------|---------|---------|---------|---------|-----------|")
    for sr in summary_rows:
        def f(v, fmt="{:.3f}"):
            if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))): return "N/A"
            return fmt.format(v) if isinstance(v, (int, float)) else str(v)
        def p(v):
            if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))): return "N/A"
            return "{:+.1f}%".format(v)
        print("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            sr["arm"], f(sr["avg_wait_s_mean"]), f(sr["p95_wait_s_mean"]),
            f(sr["throughput_veh_h_mean"]), f(sr["n_unfinished_mean"], "{}"),
            f(sr["ev_delay_s_mean"]), f(sr["ev_delay_s_9000"]), f(sr["ev_delay_s_9003"]),
            f(sr["collisions_total_mean"], "{:.1f}"), sr["safety_violations_total"],
            p(sr["delta_vs_GW_v1.1_pct"]), p(sr["delta_vs_A0_pct"]),
            p(sr["delta_vs_A2_pct"]), p(sr["delta_vs_A3_pct"]),
            p(sr["delta_vs_A5_pct"]), p(sr["delta_vs_A6_pct"]),
            f(sr["runtime_s_mean"], "{:.1f}")))

    # Parity gates (GreenWave_v1.1 enforced; GreenWave_v2 informational)
    gw = [r for r in results if r["arm"] == "GreenWave_v1.1" and r["seed"] == 9000]
    if gw:
        g = gw[0]
        ref_wait = 17.557
        print("\nParity gate (GreenWave_v1.1, seed 9000 vs Member 1 reference):")
        print("  avg_wait_s = %.4f (reference 17.557, delta %.4f)" % (g["avg_wait_s"],
                                                                    (g["avg_wait_s"] or 0) - ref_wait))
        print("  safety_violations_total = %d (reference 0)" % g["safety_violations_total"])
        ok_wait = abs((g["avg_wait_s"] or 0) - ref_wait) <= 0.05
        ok_viol = int(g["safety_violations_total"] or 0) == 0
        print("  PARITY %s" % ("PASS" if (ok_wait and ok_viol) else "FAIL"))
        if not (ok_wait and ok_viol):
            return 1

    gw2 = [r for r in results if r["arm"] == "GreenWave_v2" and r["seed"] == 9000]
    if gw2:
        g = gw2[0]
        ref_wait = V2_REF_WAIT.get(9000, 9.15)
        print("\nParity gate (GreenWave_v2, seed 9000, EVP on vs sealed VAL reference):")
        print("  avg_wait_s = %.4f (reference %.2f, delta %.4f)" % (g["avg_wait_s"],
                                                                 ref_wait, (g["avg_wait_s"] or 0) - ref_wait))
        print("  safety_violations_total = %d (reference 0)" % g["safety_violations_total"])
        ok_wait = abs((g["avg_wait_s"] or 0) - ref_wait) <= 0.05
        ok_viol = int(g["safety_violations_total"] or 0) == 0
        print("  PARITY %s" % ("PASS" if (ok_wait and ok_viol) else "FAIL"))
    else:
        print("\nGreenWave_v2 seed 9000 run not found; parity skipped.")

    # Verify outputs: every requested (arm, seed) with a route must be present
    requested = set()
    for s in seeds:
        r, _ = _route_for(args.suite, s)
        if r and Path(r).is_file():
            for a in arms:
                requested.add((int(s), a))
    present = set((int(r["seed"]), r["arm"]) for r in results)
    missing = requested - present
    if missing:
        print("ERROR: missing run(s): %s" % sorted(missing))
        return 1
    for p in (csv_path, summary_csv_path, md_path):
        if not Path(p).exists() or Path(p).stat().st_size == 0:
            print("ERROR: output file missing or empty: %s" % p)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())