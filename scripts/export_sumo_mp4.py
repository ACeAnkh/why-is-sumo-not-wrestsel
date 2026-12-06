#!/usr/bin/env python3
"""
SUMO-GUI video exporter for GreenWave showcase clips.

Renders side-by-side comparison videos for ANY arm
(A0_fixed, A1_actuated, A2_maxpressure, A3_ppo, A4_fixed_evp,
A5_maxpressure_evp, A6_ppo_evp, GreenWave_v1.1, GreenWave_v2) by driving the
already-working scripts/benchmark_grid2x2_all_arms.py through a lightweight
PYTHONPATH traci capture hook (scripts/_traci_capture/sitecustomize.py). ZERO
edits to the read-only Member 1 / Member 2 bundles.

The capture hook rewrites traci.start to launch sumo-gui (--start, no --delay,
--quit-on-end, --window-size), grabs one screenshot per simulated second inside
[--start-s, --start-s + --dur-s] plus a JSONL meta log, then os._exit(0) so the
unused remainder of the 3600 s episode is skipped.

Screenshots get a Pillow HUD bar, are stitched side-by-side, and encoded via
FFmpeg (CPU libx264, yuv420p, +faststart).

Usage:
  python scripts/export_sumo_mp4.py --left A0_fixed --right GreenWave_v2 \
      --seed 9000 --route val_9000.rou.xml --out website_assets/videos/01.mp4 \
      --start-s 2140 --dur-s 30 --fps 20
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    print("Pillow not installed. Install with: pip install Pillow", file=sys.stderr)
    sys.exit(1)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BENCHMARK = ROOT / "scripts" / "benchmark_grid2x2_all_arms.py"
CAPTURE_DIR = ROOT / "scripts" / "_traci_capture"

MEMBER1 = Path(os.environ.get("MEMBER1_BUNDLE",
    r"C:\Users\REACTOR\Downloads\greenwave-v1.1-s4b-ep10"))
NET_DEFAULT = str(MEMBER1 / "sumo_assets" / "grid2x2.net.xml")
ROUTES_DIR = MEMBER1 / "sumo_assets" / "routes"

ALL_ARMS = ("A0_fixed", "A1_actuated", "A2_maxpressure", "A3_ppo",
            "A4_fixed_evp", "A5_maxpressure_evp", "A6_ppo_evp",
            "GreenWave_v1.1", "GreenWave_v2")

CAPTURE_STRIDE = 1  # one captured frame per simulated second
WINDOW_SIZE = [1280, 720]


def _resolve_sumo_gui():
    try:
        import sumolib
        exe = sumolib.checkBinary("sumo-gui")
    except Exception:
        from shutil import which
        exe = which("sumo-gui")
    if exe and os.path.exists(exe):
        os.environ["SUMO_BIN_sumo-gui"] = exe
    return exe or "sumo-gui"


def _read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _route_for(seed):
    p = ROUTES_DIR / ("val_%d.rou.xml" % int(seed))
    return str(p) if p.exists() else None


def _net_bounds(net_path):
    try:
        import xml.etree.ElementTree as ET
        loc = ET.parse(net_path).getroot().find("location")
        if loc is not None:
            cb = [float(v) for v in loc.get("convBoundary", "").split(",")]
            if len(cb) == 4:
                pad = 0.05 * max(1.0, (cb[2] - cb[0]))
                return [cb[0] - pad, cb[1] - pad, cb[2] + pad, cb[3] + pad]
    except Exception:
        pass
    return [0.0, 0.0, 750.0, 750.0]


def _kill_sumo_gui():
    try:
        subprocess.run(["taskkill", "/F", "/T", "/IM", "sumo-gui.exe"],
                       capture_output=True)
    except Exception:
        pass


def _capture_arm(arm, seed, route, net, work_dir, start_s, dur_s, sumo_gui_bin):
    """Run ONE arm via benchmark_grid2x2_all_arms.py + traci capture hook.

    Returns (frames, meta): frames = list of (png_path, sim_time) sorted by
    sim time; meta = dict sim_time -> capture record.
    """
    if arm not in ALL_ARMS:
        raise ValueError("unknown arm: %s (known: %s)" % (arm, ", ".join(ALL_ARMS)))

    end_s = start_s + dur_s
    screenshots_dir = Path(work_dir) / ("frames_" + arm)
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    meta_path = Path(work_dir) / ("meta_" + arm + ".jsonl")
    if meta_path.exists():
        meta_path.unlink()

    cfg = {
        "out_dir": str(screenshots_dir),
        "meta_path": str(meta_path),
        "start_s": float(start_s),
        "end_s": float(end_s),
        "stride": CAPTURE_STRIDE,
        "bounds": _net_bounds(net),
        "window_size": list(WINDOW_SIZE),
        "sumo_gui_bin": sumo_gui_bin,
    }
    cfg_path = Path(work_dir) / ("capture_" + arm + ".json")
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(CAPTURE_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    env["SUMO_CAPTURE_CFG"] = str(cfg_path)

    run_dir = Path(work_dir) / ("run_" + arm)
    run_dir.mkdir(parents=True, exist_ok=True)
    out_prefix = Path(work_dir) / ("benchmark_" + arm)

    cmd = [sys.executable, str(BENCHMARK), "--suite", "val", "--seeds", str(seed),
           "--arms", arm, "--out-prefix", str(out_prefix)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
    except subprocess.TimeoutExpired:
        _kill_sumo_gui()
        raise RuntimeError("capture timed out (>180s) for arm=%s seed=%s" % (arm, seed))
    _kill_sumo_gui()
    if proc.returncode != 0:
        raise RuntimeError("benchmark arm=%s seed=%s failed (rc=%d):\n%s\n%s" % (
            arm, seed, proc.returncode, proc.stdout[-2000:], proc.stderr[-2000:]))

    meta = {}
    if meta_path.exists():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            meta[float(rec["t"])] = rec

    frames = []
    for png in screenshots_dir.glob("cap_*.png"):
        try:
            key = int(png.stem.rsplit("_", 1)[-1])
        except ValueError:
            continue
        t = float(start_s) + float(key)
        frames.append((str(png), t, meta.get(t, meta.get(round(t, 6), {}))))
    frames.sort(key=lambda f: f[1])
    return frames, meta


# --------------------------------------------------------------------------- HUD overlay

def _add_hud_bar(image_path, hud_info, sim_time, arm_name, collisions=0, ev_active=False, active_veh=0):
    """Add a compact HUD bar at the bottom of the screenshot."""
    try:
        img = Image.open(image_path)
        draw = ImageDraw.Draw(img)
        width, height = img.size

        hud_h = 36
        overlay = Image.new('RGBA', (width, hud_h), (0, 0, 0, 180))
        img.paste(overlay, (0, height - hud_h), overlay)

        try:
            font = ImageFont.truetype("arial.ttf", 14)
            font_bold = ImageFont.truetype("arialbd.ttf", 14)
        except Exception:
            font = ImageFont.load_default()
            font_bold = font

        y = height - hud_h + 8
        x = 10
        color = (255, 255, 255)

        draw.text((x, y), "Arm: %s" % arm_name, fill=color, font=font_bold)
        x += 180
        draw.text((x, y), "Seed: %s" % hud_info.get("seed", "?"), fill=color, font=font)
        x += 130
        draw.text((x, y), "Sim: %.0fs" % sim_time, fill=color, font=font)
        x += 130
        draw.text((x, y), "Veh: %d" % int(active_veh), fill=color, font=font)
        x += 110
        col_color = (255, 100, 100) if int(collisions) > 0 else color
        draw.text((x, y), "Coll: %d" % int(collisions), fill=col_color, font=font)
        x += 110
        ev_color = (100, 255, 100) if bool(ev_active) else (150, 150, 150)
        draw.text((x, y), "EV: %s" % ("ON" if bool(ev_active) else "OFF"), fill=ev_color, font=font)

        img.save(image_path)
    except Exception as e:
        print("Warning: Failed to add HUD to %s: %s" % (image_path, e), file=sys.stderr)


# --------------------------------------------------------------------------- Side-by-side composition

def _compose_side_by_side(left_frames, right_frames, output_dir, clip_name, fps):
    """
    Compose left and right frames side-by-side with HUD, then encode to MP4.
    left_frames/right_frames: lists of (png_path, sim_time)
    """
    if not left_frames or not right_frames:
        raise ValueError("No frames to compose")

    n_frames = min(len(left_frames), len(right_frames))
    left_frames = left_frames[:n_frames]
    right_frames = right_frames[:n_frames]

    composed_dir = Path(output_dir) / ("_composed_" + clip_name)
    composed_dir.mkdir(parents=True, exist_ok=True)

    left_img = Image.open(left_frames[0][0])
    right_img = Image.open(right_frames[0][0])

    target_h = min(left_img.height, right_img.height)
    if left_img.height != target_h:
        left_img = left_img.resize((int(left_img.width * target_h / left_img.height), target_h), Image.LANCZOS)
    if right_img.height != target_h:
        right_img = right_img.resize((int(right_img.width * target_h / right_img.height), target_h), Image.LANCZOS)

    composed_width = left_img.width + right_img.width
    composed_height = target_h

    for i, ((left_path, left_time), (right_path, right_time)) in enumerate(zip(left_frames, right_frames)):
        left_img = Image.open(left_path)
        right_img = Image.open(right_path)

        if left_img.height != target_h:
            left_img = left_img.resize((int(left_img.width * target_h / left_img.height), target_h), Image.LANCZOS)
        if right_img.height != target_h:
            right_img = right_img.resize((int(right_img.width * target_h / right_img.height), target_h), Image.LANCZOS)

        composed = Image.new('RGB', (composed_width, composed_height))
        composed.paste(left_img, (0, 0))
        composed.paste(right_img, (left_img.width, 0))

        draw = ImageDraw.Draw(composed)
        try:
            font = ImageFont.truetype("arialbd.ttf", 18)
        except Exception:
            font = ImageFont.load_default()
        draw.text((10, 10), clip_name, fill=(255, 255, 255), font=font)
        draw.text((composed_width - 200, 10), "t=%.0fs" % left_time, fill=(255, 255, 255), font=font)

        out_path = composed_dir / ("frame_%06d.png" % i)
        composed.save(out_path)

    return str(composed_dir)


# --------------------------------------------------------------------------- FFmpeg encoding

def _encode_mp4(frames_dir, output_mp4, fps, crf=23, preset="medium", scale_width=1600):
    """Encode PNG frames to MP4 using FFmpeg."""
    ffmpeg = "ffmpeg"
    try:
        subprocess.run([ffmpeg, "-version"], capture_output=True, check=True)
    except Exception:
        raise RuntimeError("ffmpeg not found in PATH")

    input_pattern = os.path.join(frames_dir, "frame_%06d.png")

    vf = "scale='min(%d,iw):-2'" % scale_width

    cmd = [
        ffmpeg, "-y",
        "-framerate", str(fps),
        "-i", input_pattern,
        "-c:v", "libx264",
        "-profile:v", "main",
        "-pix_fmt", "yuv420p",
        "-crf", str(crf),
        "-preset", preset,
        "-movflags", "+faststart",
        "-an",
        "-vf", vf,
        output_mp4,
    ]

    print("Encoding: %s" % " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if result.returncode != 0:
        raise RuntimeError("FFmpeg failed (rc=%d):\n%s" % (result.returncode, result.stderr))

    if not Path(output_mp4).exists() or Path(output_mp4).stat().st_size < 1024:
        raise RuntimeError("Output MP4 missing or too small: %s" % output_mp4)

    return output_mp4


# --------------------------------------------------------------------------- Poster

def _extract_poster(frames_dir, output_jpg, percentile=0.3):
    """Extract a poster frame at the given percentile."""
    frames = sorted(Path(frames_dir).glob("frame_*.png"))
    if not frames:
        raise ValueError("No frames to extract poster from")
    idx = int(len(frames) * percentile)
    idx = min(idx, len(frames) - 1)

    img = Image.open(frames[idx])
    img.save(output_jpg, "JPEG", quality=85)
    return output_jpg


# --------------------------------------------------------------------------- Main

def main():
    ap = argparse.ArgumentParser(description="Export side-by-side SUMO-GUI comparison video")
    ap.add_argument("--left", required=True, help="Left arm name (e.g., A0_fixed)")
    ap.add_argument("--right", required=True, help="Right arm name (e.g., GreenWave_v2)")
    ap.add_argument("--seed", type=int, required=True, help="Seed (e.g., 9000)")
    ap.add_argument("--route", default=None, help="Route file (default: val_<seed>.rou.xml)")
    ap.add_argument("--net", default=NET_DEFAULT, help="Network file")
    ap.add_argument("--out", required=True, help="Output MP4 path")
    ap.add_argument("--start-s", type=float, default=0.0, help="Start time in simulation seconds")
    ap.add_argument("--dur-s", type=float, required=True, help="Duration in simulation seconds")
    ap.add_argument("--fps", type=int, default=20, help="Output video FPS")
    ap.add_argument("--crf", type=int, default=23, help="FFmpeg CRF quality")
    ap.add_argument("--preset", default="medium", help="FFmpeg preset")
    ap.add_argument("--scale-width", type=int, default=1600, help="Max output width")
    args = ap.parse_args()

    if args.route is None:
        args.route = _route_for(args.seed)
        if not args.route:
            raise SystemExit("No route file for seed %d" % args.seed)

    if args.left not in ALL_ARMS:
        raise SystemExit("unknown --left arm: %s (known: %s)" % (args.left, ", ".join(ALL_ARMS)))
    if args.right not in ALL_ARMS:
        raise SystemExit("unknown --right arm: %s (known: %s)" % (args.right, ", ".join(ALL_ARMS)))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clip_name = out_path.stem
    work_dir = out_path.parent / ("_work_" + clip_name)
    work_dir.mkdir(parents=True, exist_ok=True)

    sumo_gui_bin = _resolve_sumo_gui()
    hud_info = {"seed": args.seed}

    print("=== Rendering %s ===" % clip_name)
    print("  Left:  %s" % args.left)
    print("  Right: %s" % args.right)
    print("  Seed:  %d" % args.seed)
    print("  Route: %s" % args.route)
    print("  Window: %ss .. %ss" % (args.start_s, args.start_s + args.dur_s))
    print("  FPS:   %d" % args.fps)
    print("  SUMO-GUI: %s" % sumo_gui_bin)

    sides = {}
    for side, arm in (("left", args.left), ("right", args.right)):
        print("\nRendering %s arm (%s)..." % (side, arm))
        frames, _meta = _capture_arm(arm, args.seed, args.route, args.net,
                                     str(work_dir), args.start_s, args.dur_s,
                                     sumo_gui_bin)
        print("  Captured %d frames" % len(frames))

        hud_dir = work_dir / ("hud_" + arm)
        hud_dir.mkdir(parents=True, exist_ok=True)
        hud_frames = []
        for png_path, t, rec in frames:
            hud_png = str(hud_dir / Path(png_path).name)
            shutil.copyfile(png_path, hud_png)
            _add_hud_bar(hud_png, hud_info, sim_time=t, arm_name=arm,
                         collisions=int(rec.get("collisions_cum", 0) or 0),
                         ev_active=bool(rec.get("ev_active", False)),
                         active_veh=int(rec.get("active_veh", 0) or 0))
            hud_frames.append((hud_png, t))
        sides[side] = hud_frames

    n_frames = min(len(sides["left"]), len(sides["right"]))
    left_frames = sides["left"][:n_frames]
    right_frames = sides["right"][:n_frames]

    print("\nComposing side-by-side frames...")
    composed_dir = _compose_side_by_side(left_frames, right_frames, str(work_dir), clip_name, args.fps)

    print("\nEncoding MP4...")
    _encode_mp4(composed_dir, str(out_path), args.fps, args.crf, args.preset, args.scale_width)

    poster_path = out_path.with_name(out_path.stem + "_poster.jpg")
    print("\nExtracting poster at 30%%...")
    _extract_poster(composed_dir, str(poster_path), 0.3)

    mp4_size = out_path.stat().st_size
    jpg_size = Path(poster_path).stat().st_size
    print("\n=== Done ===")
    print("MP4:  %s (%.1f KB)" % (out_path, mp4_size / 1024.0))
    print("JPG:  %s (%.1f KB)" % (poster_path, jpg_size / 1024.0))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR: %s" % e, file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
