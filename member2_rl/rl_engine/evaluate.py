#!/usr/bin/env python3
"""Run one arm (A3_ppo / A6_ppo_evp) into the standard run directory (I-4).

    ./.venv/Scripts/python.exe member2_rl/rl_engine/evaluate.py --routes "results/routes/*_1000*.rou.xml" --arm A6_ppo_evp

Writes tripinfo.xml, kpis.json, audit.log, invariants.json and (with --replay) replay.json.gz.
M1's harness calls run() for A3/A6; nothing else in this file computes a KPI (metrics.py does).
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env_wrapper import ROOT, NET2X2, SumoSignalEnv, load_params  # noqa: E402
from ppo import PPO  # noqa: E402

MODELS = os.path.join(ROOT, "member2_rl", "rl_engine", "models")


def scenario_of(route):
    return os.path.basename(route).rsplit("_", 1)[0]


def run(route, seed, out, arm="A6_ppo_evp", sensing="noisy", model=None, horizon=3600, replay=True,
        replay_until=1200, params=None, median_seed_of=None, supervisor=True, net=None):
    """I-4: same layout as every other arm. Returns the kpis dict."""
    params = params or load_params()
    ppo, meta = PPO.load(model or os.path.join(MODELS, "best.pt"))
    # A5 (the baseline this arm is compared with) serves ambulances by preemption; running the
    # policy arm in "priority" mode made the EVP ablation a 20 s handicap, not a comparison.
    # Both policy arms therefore share the shield's EVP logic; the phase choice is what differs.
    env = SumoSignalEnv(route, seed=seed, net=net or NET2X2, evp=arm.endswith("_evp"), params=params, out=out, arm=arm,
                        sensing_mode=sensing, noise_scale=1.0 if sensing == "noisy" else 0.0,
                        horizon=horizon, replay_until=replay_until if replay else None,
                        evp_mode="preemption" if arm.endswith("_evp") else None,
                        supervisor=supervisor)
    # Disable post-collision respawn during evaluation so counts match A0-A2 baseline semantics.
    env.cfg.setdefault("collisions", {})["respawn"] = False
    obs = env.reset()
    n_feat = getattr(ppo.net.enc[0], "in_features", None)
    if n_feat is not None and n_feat != obs.shape[1]:
        env.close()
        sys.exit("model expects %d features but the env produces %d (observation changed in S1): "
                 "retrain with train_ppo.py, then export_policy.py" % (n_feat, obs.shape[1]))
    done = False
    while not done:
        act, _, _ = ppo.act(obs, greedy=True)
        obs, _, done, _ = env.step(act)
    k = env.finish()
    if replay:
        env.save_replay(scenario_of(route), arm, median_seed_of)
        _index_entry(scenario_of(route), arm, seed, out, median_seed_of or [seed], run_hash=k.get("run_hash"))
    return k


def _index_entry(scenario, arm, seed, out, seeds, run_hash=None):
    """I-5: the viewer finds replays only through results/replays/index.json."""
    runs_root = os.path.join(ROOT, "results", "runs")
    if os.path.abspath(out).startswith(os.path.abspath(ROOT)) is False:
        return                              # a temp/scratch run must not enter the canonical index
    if os.path.abspath(out).startswith(os.path.abspath(runs_root)) is False:
        return
    p = os.path.join(ROOT, "results", "replays", "index.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    idx = {"version": 1, "entries": []}
    if os.path.exists(p):
        with open(p) as f:
            idx = json.load(f)
    rel = os.path.relpath(os.path.join(out, "replay.json.gz"), ROOT).replace(os.sep, "/")
    idx["entries"] = [e for e in idx["entries"]
                      if not (e["scenario"] == scenario and e["arm"] == arm and e["seed"] == seed)]
    idx["entries"].append({"scenario": scenario, "arm": arm, "seed": seed, "variant": "base",
                           "path": rel, "median_seed_of": list(seeds), "run_hash": run_hash})
    with open(p, "w") as f:
        json.dump(idx, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", required=True, help="glob of route files")
    ap.add_argument("--arm", default="A6_ppo_evp", choices=["A3_ppo", "A6_ppo_evp"])
    ap.add_argument("--sensing", default="noisy", choices=["noisy", "ideal"])
    ap.add_argument("--model", default=None, help="default: best val_score across models/**/best.pt")
    ap.add_argument("--horizon", type=int, default=3600)
    ap.add_argument("--replay", type=int, default=1)
    ap.add_argument("--net", default=os.path.join(ROOT, "member1_sim_shield", "sumo_env", "organic", "organic2x2.net.xml"),
                    help="network file (default: organic2x2.net.xml, the finalized layout)")
    a = ap.parse_args()
    if a.model is None:                      # never silently pick a stale/absent global checkpoint
        from export_policy import best_model
        a.model = best_model()
        print("model:", a.model, flush=True)
    files = sorted(glob.glob(a.routes))
    if not files:
        sys.exit("no routes match " + a.routes)
    seeds = [int(os.path.basename(f).rsplit("_", 1)[1].split(".")[0]) for f in files]
    for f in files:
        seed = int(os.path.basename(f).rsplit("_", 1)[1].split(".")[0])
        out = os.path.join(ROOT, "results", "runs", scenario_of(f), str(seed), a.arm)
        k = run(f, seed, out, a.arm, a.sensing, a.model, a.horizon, bool(a.replay), net=a.net, median_seed_of=seeds)
        print("%-16s %-18s seed %6d  wait %6.2f  p95 %5.1f  amb %7s  coll %d (avoid %d)  viol %d  "
              "sup %3d lvl %.2f  %s" %
              (scenario_of(f), a.arm, seed, k.get("avg_wait_s", -1), k.get("p95_wait_s", -1),
               k.get("amb_timeloss_mean_s"), k.get("n_collisions", 0), k.get("n_collisions_avoidable", 0),
               k.get("safety_violations", 0), k.get("supervisor_ticks", 0),
               k.get("supervisor_level_max", 0.0), k.get("run_hash")), flush=True)


if __name__ == "__main__":
    main()
