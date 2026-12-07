#!/usr/bin/env python3
import argparse, csv, json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "handoff_grid2x2_replays"

PAIRS = {
    9000: ["A0_fixed", "GreenWave_v2"],
    9003: ["A1_actuated", "GreenWave_v1.1", "GreenWave_v2"],
    9004: ["A1_actuated", "A3_ppo", "GreenWave_v2"],
}

def run_one(seed, arm, smoke=False, force=False):
    dest = OUT / "replays" / "grid2x2" / str(seed) / arm
    dest_replay = dest / "replay.json.gz"
    if not force and dest_replay.exists() and dest_replay.stat().st_size > 100_000:
        print(f"SKIP existing: seed={seed} arm={arm} ({dest_replay.stat().st_size} bytes)")
        return

    tmp = ROOT / "results" / "_replay_tmp" / str(seed) / arm
    tmp.mkdir(parents=True, exist_ok=True)
    cfg = {"scenario": "grid2x2", "seed": seed, "arm": arm, "out": str(tmp), "net": "grid2x2",
           "tier": "", "evp": []}
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "scripts" / "_traci_replay") + os.pathsep + env.get("PYTHONPATH", "")
    env["SUMO_REPLAY_CFG"] = json.dumps(cfg)
    cmd = [sys.executable, str(ROOT / "scripts" / "benchmark_grid2x2_all_arms.py"),
           "--suite", "val", "--seeds", str(seed), "--arms", arm,
           "--out-prefix", str(ROOT / "results" / "_replay_bench")]
    subprocess.run(cmd, env=env, timeout=600)

    src_replay = tmp / "replay.json.gz"
    if not src_replay.exists() or src_replay.stat().st_size < 100_000:
        raise RuntimeError(f"Replay missing or empty for seed={seed} arm={arm}: {src_replay}")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_replay, dest_replay)
    print(f"SAVED: {dest_replay} ({dest_replay.stat().st_size} bytes)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    pairs = {9000: ["GreenWave_v2"]} if args.smoke else PAIRS
    for seed, arms in pairs.items():
        for arm in arms:
            run_one(seed, arm, smoke=args.smoke, force=args.force)

    OUT.mkdir(parents=True, exist_ok=True)
    net_src = Path(r"C:\Users\REACTOR\Downloads\greenwave-v1.1-s4b-ep10") / "sumo_assets" / "grid2x2.net.xml"
    if net_src.exists():
        shutil.copy2(net_src, OUT / "grid2x2.net.xml")

    for f in ["benchmark_grid2x2_v2_per_seed.csv", "benchmark_grid2x2_v2_summary.csv"]:
        p = ROOT / "results" / f
        if p.exists():
            shutil.copy2(p, OUT / f)

    charts = ROOT / "results" / "charts"
    if charts.exists():
        dst = OUT / "charts"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(charts, dst)

    idx = {"version": 1, "entries": []}
    csvp = ROOT / "results" / "benchmark_grid2x2_v2_per_seed.csv"
    metrics = {}
    if csvp.exists():
        with open(csvp) as fh:
            for row in csv.DictReader(fh):
                metrics[(row.get("seed"), row.get("arm"))] = row
    for seed, arms in pairs.items():
        for arm in arms:
            rel = f"replays/grid2x2/{seed}/{arm}/replay.json.gz"
            row = metrics.get((str(seed), arm), {})
            entry = {"scenario": "grid2x2", "arm": arm, "seed": int(seed), "variant": "base",
                     "path": rel, "median_seed_of": [int(seed)]}
            if row:
                entry["metrics"] = {k: row[k] for k in row if k not in ("seed", "arm")}
            idx["entries"].append(entry)
    with open(OUT / "index.json", "w") as fh:
        json.dump(idx, fh, indent=2)
    print(f"Wrote {OUT / 'index.json'} ({len(idx['entries'])} entries)")

if __name__ == "__main__":
    main()
