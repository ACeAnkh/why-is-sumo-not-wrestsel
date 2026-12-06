#!/usr/bin/env python3
"""Export the validation-selected checkpoint (I-3b) and benchmark edge inference latency.

    ./.venv/Scripts/python.exe member2_rl/rl_engine/export_policy.py

policy.onnx input "obs" float32 [N, J, F] (J = junctions, dynamic), outputs "logits" [N, J, A]
and "value" [N]. One shared encoder per junction is why a 2x2 policy runs on 4x4 unchanged.
"""
import datetime
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env_wrapper import ROOT  # noqa: E402
from ppo import PPO  # noqa: E402
from provenance import git_hash, params_sha  # noqa: E402
from shield.sensing import OBS_ORDER  # noqa: E402

MODELS = os.path.join(ROOT, "member2_rl", "rl_engine", "models")


def best_model(models_dir=None):
    """The checkpoint with the lowest validation avg_wait across seeds (never a shared path)."""
    import glob
    best, score = None, float("inf")
    for p in glob.glob(os.path.join(models_dir or MODELS, "**", "best.pt"), recursive=True):
        try:
            m = torch.load(p, map_location="cpu", weights_only=False)["meta"]
            if float(m.get("val_score", float("inf"))) < score:
                best, score = p, float(m["val_score"])
        except Exception:
            continue
    return best


def main(model=None, runs=2000):
    model = model or best_model() or os.path.join(MODELS, "best.pt")
    ppo, meta = PPO.load(model)
    onnx_path = os.path.join(MODELS, "policy.onnx")
    ppo.export_onnx(onnx_path, len(OBS_ORDER))

    x = np.zeros((4, len(OBS_ORDER)), dtype=np.float32)   # 2x2 network = 4 junctions
    lat = []
    for _ in range(runs):
        t0 = time.perf_counter()
        ppo.act(x, greedy=True)
        lat.append((time.perf_counter() - t0) * 1000.0)
    lat.sort()
    bench = {"device": "laptop CPU (this machine), single thread", "n": runs,
             "median_ms": round(statistics.median(lat), 3), "p99_ms": round(lat[int(0.99 * (runs - 1))], 3),
             "junctions": 4, "obs_dim": len(OBS_ORDER), "note": "torch eager, batch 1, simulated obs"}
    os.makedirs(os.path.join(ROOT, "results", "tables"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "tables", "latency.json"), "w") as f:
        json.dump(bench, f, indent=2)

    pm = {"obs_dim": len(OBS_ORDER), "n_phases": int(meta["n_act"]), "feature_order": list(OBS_ORDER),
          "params_sha": params_sha(), "train_seeds": [meta.get("train_seed")],
          "val_score": meta.get("val_score"), "reward": "R1", "created_utc": datetime.datetime.utcnow().isoformat() + "Z",
          "git_hash": git_hash(), "input_layout": "per_junction [N, junctions, obs_dim]",
          "sensing_noise": meta.get("sensing_noise"), "val_seeds": meta.get("val_seeds"),
          "notes": "one shared MLP encoder per junction; logits are green-phase choices, yellow is the shield's job"}
    with open(os.path.join(MODELS, "policy_meta.json"), "w") as f:
        json.dump(pm, f, indent=2)
    print(json.dumps({"onnx": onnx_path, "meta": os.path.join(MODELS, "policy_meta.json"), "latency": bench}, indent=2))


if __name__ == "__main__":
    main()
