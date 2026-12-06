#!/usr/bin/env python3
"""Train the GreenWave Edge PPO policy on the 2x2 grid (PLAN_RL.md).

    ./.venv/Scripts/python.exe member2_rl/rl_engine/train_ppo.py --episodes 60 --seed 0

Checkpoint selection is validation-only (seeds 9000-9004) and the test seeds are never touched
(MAIN_PROMPT s3.1): the trainer refuses any route whose name is not a train/val seed.
Writes results/training_history.csv (I-6) and member2_rl/rl_engine/models/.
"""
import argparse
import csv
import glob
import json
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "shared"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import load_experiment  # noqa: E402
from env_wrapper import SumoSignalEnv, load_params  # noqa: E402
from ppo import PPO  # noqa: E402
from provenance import git_hash, params_sha  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MODELS = os.path.join(ROOT, "member2_rl", "rl_engine", "models")
HISTORY = os.path.join(ROOT, "results", "training_history.csv")
VAL_CACHE = os.path.join(ROOT, "results", ".cache", "val")
NET2X2 = os.path.join(ROOT, "member1_sim_shield", "sumo_env", "organic", "organic2x2.net.xml")


def seed_of(route):
    return int(os.path.basename(route).rsplit("_", 1)[1].split(".")[0])


def ledger_guard(paths):
    """Leak guard: training may only see train (0-8999) and validation (9000-9004) seeds."""
    bad = [p for p in paths if not (0 <= seed_of(p) <= 8999 or 9000 <= seed_of(p) <= 9004)]
    if bad:
        sys.exit("refusing to train on non-train seed routes: %s" % bad)


def validate(ppo, routes, params, horizon, noise_scale, seeds, evp=False, cache_dir=None, net=NET2X2):
    # per-process cache: two trainers sharing VAL_CACHE race on the same tripinfo.xml
    cache = cache_dir or VAL_CACHE
    waits = []
    for route, seed in zip(routes, seeds):
        env = SumoSignalEnv(route, seed=seed, params=params, out=cache, horizon=horizon,
                            noise_scale=noise_scale, arm="A6_ppo_evp" if evp else "A3_ppo", evp=evp,
                            evp_mode="preemption" if evp else None, net=net)
        env.cfg.setdefault("evp", {})["collision_pen"] = 0.5
        obs, done = env.reset(), False
        while not done:
            a, _, _ = ppo.act(obs, greedy=True)
            obs, _, done, _ = env.step(a)
        k = env.finish()
        waits.append(k.get("avg_wait_s", float("nan")))
    return float(np.mean(waits)), waits


def main():
    ap = argparse.ArgumentParser()
    cfg = (load_experiment().get("training") or {})
    ap.add_argument("--episodes", type=int, default=int(cfg.get("episodes", 60)))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--routes", default=os.path.join(ROOT, "results", "routes"))
    ap.add_argument("--net", default=NET2X2, help="SUMO network file (default: organic2x2.net.xml)")
    ap.add_argument("--horizon", type=int, default=3600)
    ap.add_argument("--noise", type=float, default=1.0, help="sensing noise scale (0 = ideal)")
    evp_cfg = load_experiment().get("evp") or {}      # RFC-8: the knob lives under evp:, not training:
    ap.add_argument("--evp-prob", type=float,
                    default=float(evp_cfg.get("train_prob", cfg.get("train_prob", 0.4))))
    ap.add_argument("--val-every", type=int, default=int(cfg.get("val_every", 10)))
    ap.add_argument("--val-seeds", default="9000,9001,9002,9003,9004")
    ap.add_argument("--out", default=None, help="default member2_rl/rl_engine/models/seed<seed> (two seeds must not share best.pt)")
    ap.add_argument("--history", default=None, help="default results/training_history.csv; use one file per seed when running seeds in parallel")
    ap.add_argument("--init", default=None, help="continue from a checkpoint (./.../seed0/best.pt) so a Colab disconnect costs one val interval")
    ap.add_argument("--lr", type=float, default=float(cfg.get("lr", 3e-4)))
    ap.add_argument("--hidden", type=int, default=int(cfg.get("hidden", 64)))
    ap.add_argument("--save-every-steps", type=int, default=int(cfg.get("save_every_steps", 2000)),
                    help="write ckpt.pt (net+opt+episode+rng) every N env steps: a Colab disconnect costs at most this")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/ckpt.pt (episode, optimiser and RNG state)")
    ap.add_argument("--val-evp", choices=["none", "both"], default="both",
                    help="both = checkpoint is selected on evp=0 AND evp=1 (A6 was previously picked on evp=0 only)")
    a = ap.parse_args()

    params = load_params()
    a.out = a.out or os.path.join(MODELS, "seed%d" % a.seed)
    rng = random.Random(a.seed)
    train = sorted(glob.glob(os.path.join(a.routes, "train_*.rou.xml")))
    val = [os.path.join(a.routes, "val_%d.rou.xml" % s) for s in map(int, a.val_seeds.split(","))]
    # a val route must exist for every validation seed, otherwise the pair is out of contract
    val = [(p, int(p.rsplit("_", 1)[1].split(".")[0])) for p in val if os.path.exists(p)]
    ledger_guard(train + [p for p, _ in val])
    if not train:
        sys.exit("no train_*.rou.xml in %s - run demand_gen.py first" % a.routes)

    history = a.history or HISTORY
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.dirname(history) or ".", exist_ok=True)
    row_exists = os.path.exists(history)
    hist = open(history, "a", newline="")
    writer = csv.writer(hist)
    if not row_exists:
        writer.writerow(["episode", "reward", "val_avg_wait_s", "invariant_violations", "run_seed"])

    env = SumoSignalEnv(train[0], seed=seed_of(train[0]), params=params, horizon=a.horizon,
                        noise_scale=a.noise, evp=False, arm="A3_ppo", net=a.net,
                        evp_mode="preemption")   # RFC-8: same shield EVP semantics as A6 in evaluate.py
    env.cfg.setdefault("evp", {})["collision_pen"] = 0.5
    obs = env.reset()
    ppo = PPO(obs.shape[1], max(len(env.green[t]) for t in env.tls), seed=a.seed, lr=a.lr, hidden=a.hidden)
    if a.init:
        loaded, meta = PPO.load(a.init)
        ppo.net.load_state_dict(loaded.net.state_dict())
        print("init from %s (meta val_score %s, episode %s)" % (a.init, meta.get("val_score"), meta.get("episode")), flush=True)
    best, best_ep, t0 = float("inf"), -1, time.time()
    log, steps_total, start_ep = [], 0, 0
    ck = os.path.join(a.out, "ckpt.pt")
    if a.resume and not os.path.exists(ck):
        print("resume requested but %s is missing - restarting from episode 1 (weights only if latest.pt exists)" % ck, flush=True)
        latest = os.path.join(a.out, "latest.pt")
        if os.path.exists(latest):
            ppo.net.load_state_dict(PPO.load(latest)[0].net.state_dict())
    if a.resume and os.path.exists(ck):
        import torch
        st = torch.load(ck, map_location="cpu", weights_only=False)
        ppo.net.load_state_dict(st["net"])
        ppo.opt.load_state_dict(st["opt"])
        start_ep, steps_total = int(st.get("episode", 0)), int(st.get("steps", 0))
        best, best_ep = float(st.get("best", best)), int(st.get("best_ep", best_ep))
        rng.setstate(st["rng"])             # episode order must survive the disconnect
        log = list(st.get("log", []))
        print("resume from %s: episode %d, %d steps, best %.2f" % (ck, start_ep, steps_total, best), flush=True)

    for ep in range(start_ep, a.episodes):
        route = rng.choice(train)
        evp = rng.random() < a.evp_prob
        obs = env.reset(route=route, seed=seed_of(route), evp=evp)
        O, A, L, R, D, V = [], [], [], [], [], []
        done, ep_ret = False, 0.0
        while not done:
            act, logp, v_est = ppo.act(obs)
            nobs, rew, done, _ = env.step(act)
            O.append(obs); A.append(act); L.append(logp); R.append(rew); D.append(done); V.append(v_est)
            obs, ep_ret = nobs, ep_ret + rew
        stats = ppo.update(np.asarray(O), np.asarray(A), np.asarray(L), np.asarray(R, dtype=np.float32),
                           np.asarray(D), np.asarray(V, dtype=np.float32))
        env.close()

        val_wait = ""
        if val and ((ep + 1) % a.val_every == 0 or ep == a.episodes - 1):
            val_wait, per_seed = validate(ppo, [p for p, _ in val], params, a.horizon, a.noise, [s for _, s in val],
                                          cache_dir=os.path.join(ROOT, "results", ".cache", "val", "seed%s" % a.seed),
                                          net=a.net)
            if a.val_evp == "both":        # A6 deploys with EVP: pick the checkpoint on both conditions
                v_evp, per_evp = validate(ppo, [p for p, _ in val], params, a.horizon, a.noise,
                                          [s for _, s in val], evp=True,
                                          cache_dir=os.path.join(ROOT, "results", ".cache", "val", "seed%s_evp" % a.seed),
                                          net=a.net)
                val_wait, per_seed = float((val_wait + v_evp) / 2.0), [round(x, 2) for x in per_seed + per_evp]
            if val_wait < best:
                best, best_ep = val_wait, ep + 1
                ppo.save(os.path.join(a.out, "best.pt"), {"n_feat": obs.shape[1], "n_act": ppo.net.pi.out_features,
                                                          "hidden": a.hidden, "val_score": best, "episode": ep + 1,
                                                          "val_seeds": [s for _, s in val], "val_waits": per_seed,
                                                          "reward": "R1", "params_sha": params_sha(), "git_hash": git_hash(),
                                                          "train_seed": a.seed, "sensing_noise": a.noise,
                                                          "val_evp": a.val_evp})
            print("val ep %d avg_wait %.2f s (best %.2f)" % (ep + 1, val_wait, best), flush=True)

        steps_total += len(R)
        if a.save_every_steps and steps_total - int(log[-1].get("saved_at", 0) if log else 0) >= a.save_every_steps:
            import torch
            torch.save({"net": ppo.net.state_dict(), "opt": ppo.opt.state_dict(), "episode": ep + 1,
                        "steps": steps_total, "best": best, "best_ep": best_ep, "rng": rng.getstate(),
                        "log": log, "hidden": a.hidden, "lr": a.lr, "params_sha": params_sha()}, ck)
            if log:
                log[-1]["saved_at"] = steps_total
        writer.writerow([ep + 1, round(ep_ret, 3), val_wait if val_wait != "" else "", 0, a.seed])
        hist.flush()
        log.append({"episode": ep + 1, "return": ep_ret, "steps": len(R), "val": val_wait,
                    "saved_at": (log[-1].get("saved_at") if log else 0), **stats})
        print("ep %3d/%d ret %.2f steps %d pi %.4f v %.3f ent %.3f  %.0fs" %
              (ep + 1, a.episodes, ep_ret, len(R), stats["pi"], stats["v"], stats["ent"], time.time() - t0), flush=True)

    ppo.save(os.path.join(a.out, "latest.pt"), {"n_feat": obs.shape[1], "n_act": ppo.net.pi.out_features,
                                                "hidden": a.hidden, "val_score": best, "episode": a.episodes,
                                                "reward": "R1", "params_sha": params_sha(), "git_hash": git_hash(),
                                                "train_seed": a.seed, "sensing_noise": a.noise})
    hist.close()
    import torch
    torch.save({"net": ppo.net.state_dict(), "opt": ppo.opt.state_dict(), "episode": a.episodes,
                "steps": steps_total, "best": best, "best_ep": best_ep, "rng": rng.getstate(),
                "log": log, "hidden": a.hidden, "lr": a.lr, "params_sha": params_sha()}, ck)
    with open(os.path.join(a.out, "train_log.json"), "w") as f:
        json.dump({"episodes": a.episodes, "best_val": best, "best_episode": best_ep, "wall_s": time.time() - t0,
                   "runs": log}, f, indent=1)
    print("done: best val avg_wait %.2f s at episode %d, %.0f s wall, model %s" %
          (best, best_ep, time.time() - t0, os.path.join(a.out, "best.pt")))


if __name__ == "__main__":
    main()
