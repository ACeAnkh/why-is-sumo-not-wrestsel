#!/usr/bin/env python3
"""
GreenWave website showcase video batch renderer.

Renders 5 side-by-side comparison clips from grid2x2 validation seeds,
generates poster thumbnails, and writes showcase_manifest.json with real metrics.

Clips:
  01_ev_corridor_seed9000:     A0_fixed vs GreenWave_v2 (EV depart ±30s window)
  02_rush_hour_ev_seed9003:    A1_actuated vs GreenWave_v2 (360s around EV + congestion)
  03_extreme_peak_safety_seed9004: A3_ppo vs GreenWave_v2 (400s peak, 25 vs 0 collisions)
  04_gridlock_recovery_seed9004: A1_actuated vs GreenWave_v2 (400s gridlock recovery)
  05_model_evolution_seed9003: GreenWave_v1.1 vs GreenWave_v2 (360s, -40% wait reduction)

Usage:
  python scripts/export_website_showcase.py --smoke          # 60s of clip #1 only
  python scripts/export_website_showcase.py                  # Full 5-clip batch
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

# Output directory
OUTPUT_DIR = ROOT / "website_assets" / "videos"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Benchmark CSV path
BENCHMARK_CSV = ROOT / "results" / "benchmark_grid2x2_v2_per_seed.csv"

# Default render settings
FPS = 20
CRF = 23
PRESET = "medium"
SCALE_WIDTH = 1600


def _read_benchmark_csv():
    """Read benchmark CSV and return dict keyed by (seed, arm)."""
    if not BENCHMARK_CSV.exists():
        raise FileNotFoundError(f"Benchmark CSV not found: {BENCHMARK_CSV}")
    
    data = {}
    with open(BENCHMARK_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (int(row["seed"]), row["arm"])
            data[key] = row
    return data


def _ev_depart_time(route_path):
    """Parse .rou.xml and return the first ambulance depart time (float seconds), or None."""
    try:
        import xml.etree.ElementTree as ET
        tree = ET.parse(route_path)
        root = tree.getroot()
        # Check <vehicle> elements
        for veh in root.findall(".//vehicle"):
            vtype = veh.get("type", "")
            if "ambulance" in vtype.lower() or "emergency" in vtype.lower():
                depart = veh.get("depart")
                if depart is not None:
                    return float(depart)
        # Check <trip> elements
        for trip in root.findall(".//trip"):
            vtype = trip.get("type", "")
            if "ambulance" in vtype.lower() or "emergency" in vtype.lower():
                depart = trip.get("depart")
                if depart is not None:
                    return float(depart)
        # Check <flow> elements with ambulance type
        for flow in root.findall(".//flow"):
            vtype = flow.get("type", "")
            if "ambulance" in vtype.lower() or "emergency" in vtype.lower():
                begin = flow.get("begin")
                if begin is not None:
                    return float(begin)
        # Fallback: any vehicle/trip with depart
        for elem in root.findall(".//vehicle") + root.findall(".//trip"):
            depart = elem.get("depart")
            if depart is not None:
                return float(depart)
    except Exception as e:
        print(f"Warning: Could not parse EV depart from {route_path}: {e}", file=sys.stderr)
    return None


def _get_clip_configs(smoke=False):
    """Return list of clip configurations."""
    configs = [
        {
            "slug": "01_ev_corridor_seed9000",
            "title": "EV Corridor (seed 9000)",
            "left_arm": "A0_fixed",
            "right_arm": "GreenWave_v2",
            "seed": 9000,
            "window_mode": "ev_centered",
            "ev_margin_s": 30,
            "duration_s": 360 if not smoke else 60,
            "description": "Fixed-time vs GreenWave_v2: EV preemption corridor. Window = [EV_depart-30s .. EV_depart+330s]",
        },
        {
            "slug": "02_rush_hour_ev_seed9003",
            "title": "Rush Hour + EV (seed 9003)",
            "left_arm": "A1_actuated",
            "right_arm": "GreenWave_v2",
            "seed": 9003,
            "window_mode": "ev_centered",
            "ev_margin_s": 30,
            "duration_s": 360 if not smoke else 60,
            "description": "Actuated vs GreenWave_v2: Rush hour congestion with EV. 360s window around EV depart.",
        },
        {
            "slug": "03_extreme_peak_safety_seed9004",
            "title": "Extreme Peak Safety (seed 9004)",
            "left_arm": "A3_ppo",
            "right_arm": "GreenWave_v2",
            "seed": 9004,
            "window_mode": "fixed",
            "start_s": 1000,
            "duration_s": 400 if not smoke else 60,
            "description": "PPO vs GreenWave_v2: Extreme peak (A3_ppo 25 collisions vs GreenWave_v2 0). 400s window.",
        },
        {
            "slug": "04_gridlock_recovery_seed9004",
            "title": "Gridlock Recovery (seed 9004)",
            "left_arm": "A1_actuated",
            "right_arm": "GreenWave_v2",
            "seed": 9004,
            "window_mode": "fixed",
            "start_s": 1800,
            "duration_s": 400 if not smoke else 60,
            "description": "Actuated vs GreenWave_v2: Gridlock recovery (A1_actuated 314 unfinished vs GreenWave_v2 smooth).",
        },
        {
            "slug": "05_model_evolution_seed9003",
            "title": "Model Evolution (seed 9003)",
            "left_arm": "GreenWave_v1.1",
            "right_arm": "GreenWave_v2",
            "seed": 9003,
            "window_mode": "ev_centered",
            "ev_margin_s": 30,
            "duration_s": 360 if not smoke else 60,
            "description": "GreenWave_v1.1 vs GreenWave_v2: -40% wait reduction from v1.1 to v2. 360s window.",
        },
    ]
    
    if smoke:
        # Only first clip: 30s window around the ambulance on seed 9000
        # (start_s=2140, end_s=2170; ambulance departs at 2154s in val_9000.rou.xml)
        configs = [configs[0]]
        configs[0]["duration_s"] = 30
        configs[0]["window_mode"] = "fixed"
        configs[0]["start_s"] = 2140
        configs[0]["slug"] += "_smoke"
        configs[0]["description"] = ("Fixed-time vs GreenWave_v2: 30s window around the "
                                     "ambulance (departs 2154s) on seed 9000.")
    
    return configs


def _compute_window(cfg, route_path):
    """Compute (start_s, duration_s) for a clip config."""
    if cfg["window_mode"] == "ev_centered":
        ev_depart = _ev_depart_time(route_path)
        if ev_depart is not None:
            margin = cfg.get("ev_margin_s", 30)
            start_s = max(0, ev_depart - margin)
            return start_s, cfg["duration_s"]
        else:
            # Fallback to fixed window
            print(f"Warning: No EV depart found in {route_path}, using fixed window", file=sys.stderr)
            return 0, cfg["duration_s"]
    else:
        return cfg.get("start_s", 0), cfg["duration_s"]


def _run_export_sumo_mp4(left_arm, right_arm, seed, route, net, out_mp4, start_s, dur_s, fps, crf, preset, scale_width, log_file):
    """Run export_sumo_mp4.py as a subprocess."""
    script = ROOT / "scripts" / "export_sumo_mp4.py"
    cmd = [
        sys.executable, str(script),
        "--left", left_arm,
        "--right", right_arm,
        "--seed", str(seed),
        "--route", route,
        "--net", net,
        "--out", out_mp4,
        "--start-s", str(start_s),
        "--dur-s", str(dur_s),
        "--fps", str(fps),
        "--crf", str(crf),
        "--preset", preset,
        "--scale-width", str(scale_width),
    ]
    
    print(f"  Running: {' '.join(cmd)}")
    with open(log_file, "a", encoding="utf-8") as log:
        log.write(f"\n=== {' '.join(cmd)} ===\n")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        log.write(result.stdout)
        log.write(result.stderr)
        if result.returncode != 0:
            log.write(f"\nFAILED (rc={result.returncode})\n")
            print(f"  FAILED (rc={result.returncode})")
            print(result.stdout[-2000:])
            print(result.stderr[-2000:])
            return False
        log.write(f"\nOK\n")
    print(f"  OK")
    return True


def _verify_outputs(mp4_path, jpg_path):
    """Verify MP4 and JPG exist and are valid."""
    if not Path(mp4_path).exists():
        return False, "MP4 missing"
    if not Path(jpg_path).exists():
        return False, "JPG missing"
    
    mp4_size = Path(mp4_path).stat().st_size
    jpg_size = Path(jpg_path).stat().st_size
    
    if mp4_size < 50 * 1024:
        return False, f"MP4 too small: {mp4_size} bytes"
    if jpg_size < 50 * 1024:
        return False, f"JPG too small: {jpg_size} bytes"
    
    # Verify MP4 is H.264 yuv420p using ffprobe
    try:
        result = subprocess.run([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,pix_fmt",
            "-of", "csv=p=0", str(mp4_path)
        ], capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            out = result.stdout.strip()
            if "h264" not in out.lower() or "yuv420p" not in out.lower():
                return False, f"MP4 not H.264 yuv420p: {out}"
    except Exception:
        pass  # ffprobe not available, skip check
    
    return True, "OK"


def _build_manifest(clips, benchmark_data, output_dir):
    """Build showcase_manifest.json with real metrics from benchmark CSV."""
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_benchmark": str(BENCHMARK_CSV),
        "clips": []
    }
    
    for clip in clips:
        seed = clip["seed"]
        left_arm = clip["left_arm"]
        right_arm = clip["right_arm"]
        
        left_key = (seed, left_arm)
        right_key = (seed, right_arm)
        
        left_metrics = benchmark_data.get(left_key, {})
        right_metrics = benchmark_data.get(right_key, {})
        
        clip_entry = {
            "slug": clip["slug"],
            "title": clip["title"],
            "description": clip["description"],
            "seed": seed,
            "left_arm": left_arm,
            "right_arm": right_arm,
            "video": f"{clip['slug']}.mp4",
            "poster": f"{clip['slug']}_poster.jpg",
            "metrics": {
                "left": {
                    "avg_wait_s": float(left_metrics.get("avg_wait_s", 0)) if left_metrics.get("avg_wait_s") else None,
                    "p95_wait_s": float(left_metrics.get("p95_wait_s", 0)) if left_metrics.get("p95_wait_s") else None,
                    "throughput_veh_h": float(left_metrics.get("throughput_veh_h", 0)) if left_metrics.get("throughput_veh_h") else None,
                    "n_unfinished": int(left_metrics.get("n_unfinished", 0)) if left_metrics.get("n_unfinished") else None,
                    "ev_delay_s": float(left_metrics.get("ev_delay_s", 0)) if left_metrics.get("ev_delay_s") else None,
                    "collisions_total": int(left_metrics.get("collisions_total", 0)) if left_metrics.get("collisions_total") else None,
                    "collisions_avoidable": int(left_metrics.get("collisions_avoidable", 0)) if left_metrics.get("collisions_avoidable") else None,
                    "safety_violations_total": int(left_metrics.get("safety_violations_total", 0)) if left_metrics.get("safety_violations_total") else None,
                },
                "right": {
                    "avg_wait_s": float(right_metrics.get("avg_wait_s", 0)) if right_metrics.get("avg_wait_s") else None,
                    "p95_wait_s": float(right_metrics.get("p95_wait_s", 0)) if right_metrics.get("p95_wait_s") else None,
                    "throughput_veh_h": float(right_metrics.get("throughput_veh_h", 0)) if right_metrics.get("throughput_veh_h") else None,
                    "n_unfinished": int(right_metrics.get("n_unfinished", 0)) if right_metrics.get("n_unfinished") else None,
                    "ev_delay_s": float(right_metrics.get("ev_delay_s", 0)) if right_metrics.get("ev_delay_s") else None,
                    "collisions_total": int(right_metrics.get("collisions_total", 0)) if right_metrics.get("collisions_total") else None,
                    "collisions_avoidable": int(right_metrics.get("collisions_avoidable", 0)) if right_metrics.get("collisions_avoidable") else None,
                    "safety_violations_total": int(right_metrics.get("safety_violations_total", 0)) if right_metrics.get("safety_violations_total") else None,
                }
            }
        }
        
        # Compute deltas
        if left_metrics.get("avg_wait_s") and right_metrics.get("avg_wait_s"):
            lw = float(left_metrics["avg_wait_s"])
            rw = float(right_metrics["avg_wait_s"])
            if lw > 0:
                clip_entry["metrics"]["wait_reduction_pct"] = round(100.0 * (lw - rw) / lw, 1)
        
        manifest["clips"].append(clip_entry)
    
    manifest_path = output_dir / "showcase_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    
    print(f"Manifest written to {manifest_path}")
    return manifest_path


def main():
    ap = argparse.ArgumentParser(description="Batch render GreenWave website showcase videos")
    ap.add_argument("--smoke", action="store_true", help="Render only 60s of clip #1 (smoke test)")
    ap.add_argument("--fps", type=int, default=FPS, help="Output video FPS")
    ap.add_argument("--crf", type=int, default=CRF, help="FFmpeg CRF quality")
    ap.add_argument("--preset", default=PRESET, help="FFmpeg preset")
    ap.add_argument("--scale-width", type=int, default=SCALE_WIDTH, help="Max output width")
    ap.add_argument("--log-file", default=str(ROOT / "results" / "video_smoke.log"), help="Log file path")
    args = ap.parse_args()
    
    # Setup
    log_file = Path(args.log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    if log_file.exists():
        log_file.unlink()
    
    # Read benchmark data
    print(f"Reading benchmark data from {BENCHMARK_CSV}...")
    benchmark_data = _read_benchmark_csv()
    print(f"  Loaded {len(benchmark_data)} rows")
    
    # Get clip configs
    clips = _get_clip_configs(smoke=args.smoke)
    print(f"\n{'SMOKE TEST' if args.smoke else 'FULL BATCH'}: {len(clips)} clip(s)")
    
    # Net path (canonical from Member 1 bundle)
    net = str(Path(os.environ.get("MEMBER1_BUNDLE", r"C:\Users\REACTOR\Downloads\greenwave-v1.1-s4b-ep10")) / "sumo_assets" / "grid2x2.net.xml")
    
    results = []
    
    for clip in clips:
        seed = clip["seed"]
        route = str(Path(os.environ.get("MEMBER1_BUNDLE", r"C:\Users\REACTOR\Downloads\greenwave-v1.1-s4b-ep10")) / "sumo_assets" / "routes" / f"val_{seed}.rou.xml")
        
        if not Path(route).exists():
            print(f"ERROR: Route not found: {route}")
            results.append({"clip": clip["slug"], "status": "FAILED", "reason": "Route missing"})
            continue
        
        # Compute window
        start_s, dur_s = _compute_window(clip, route)
        clip["computed_start_s"] = start_s
        clip["computed_dur_s"] = dur_s
        
        print(f"\n--- {clip['slug']} ---")
        print(f"  {clip['title']}")
        print(f"  {clip['left_arm']} vs {clip['right_arm']}")
        print(f"  Seed: {seed}, Window: {start_s}s .. {start_s + dur_s}s ({dur_s}s)")
        
        # Output paths
        mp4_path = OUTPUT_DIR / f"{clip['slug']}.mp4"
        jpg_path = OUTPUT_DIR / f"{clip['slug']}_poster.jpg"
        
        # Run export
        ok = _run_export_sumo_mp4(
            clip["left_arm"], clip["right_arm"], seed, route, net,
            str(mp4_path), start_s, dur_s,
            args.fps, args.crf, args.preset, args.scale_width,
            str(log_file)
        )
        
        if ok:
            # Verify outputs
            verified, reason = _verify_outputs(str(mp4_path), str(jpg_path))
            if verified:
                mp4_size = Path(mp4_path).stat().st_size
                jpg_size = Path(jpg_path).stat().st_size
                print(f"  Verified: MP4 {mp4_size/1024:.1f} KB, JPG {jpg_size/1024:.1f} KB")
                results.append({"clip": clip["slug"], "status": "OK", "mp4": str(mp4_path), "jpg": str(jpg_path)})
            else:
                print(f"  Verification FAILED: {reason}")
                results.append({"clip": clip["slug"], "status": "FAILED", "reason": reason})
        else:
            results.append({"clip": clip["slug"], "status": "FAILED", "reason": "Export failed"})
    
    # Build manifest (only for successful clips)
    successful_clips = [c for c in clips if any(r["clip"] == c["slug"] and r["status"] == "OK" for r in results)]
    if successful_clips:
        _build_manifest(successful_clips, benchmark_data, OUTPUT_DIR)
    
    # Summary
    print("\n=== SUMMARY ===")
    for r in results:
        status = r["status"]
        if status == "OK":
            print(f"  ✓ {r['clip']}")
        else:
            print(f"  ✗ {r['clip']}: {r.get('reason', 'unknown')}")
    
    if args.smoke:
        smoke_result = results[0] if results else {"status": "FAILED"}
        if smoke_result["status"] == "OK":
            print("\n✓ SMOKE TEST PASSED")
            print(f"  MP4: {smoke_result['mp4']}")
            print(f"  JPG: {smoke_result['jpg']}")
            return 0
        else:
            print("\n✗ SMOKE TEST FAILED")
            return 1
    
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)