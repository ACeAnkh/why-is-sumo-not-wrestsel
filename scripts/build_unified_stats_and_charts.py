#!/usr/bin/env python3
"""Merge Member 1 VAL 9000-9004 rerun scoreboard with the local 10-arm
benchmark CSVs into a unified dataset, and render a publication-grade
chart suite (PNG @300 DPI + SVG) into results/charts/.

Source data (read-only, never modified):
  - Downloads/val_rerun_scoreboard.md              (Member 1 VAL rerun)
  - results/benchmark_grid2x2_v2_summary.csv       (local 10-arm)
  - results/benchmark_grid2x2_v2_per_seed.csv      (local 10-arm)

Outputs (new files only):
  - results/benchmark_grid2x2_unified_summary.csv
  - results/benchmark_grid2x2_unified_per_seed.csv
  - results/benchmark_grid2x2_unified_report.md
  - results/charts/0{1..6}_*.png  (+ matching .svg)
"""
import re
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCOREBOARD = r"C:\Users\REACTOR\Downloads\val_rerun_scoreboard.md"
LOCAL_SUMMARY = os.path.join(ROOT, "results", "benchmark_grid2x2_v2_summary.csv")
LOCAL_PER_SEED = os.path.join(ROOT, "results", "benchmark_grid2x2_v2_per_seed.csv")
CHARTS_DIR = os.path.join(ROOT, "results", "charts")
UNIFIED_SUMMARY = os.path.join(ROOT, "results", "benchmark_grid2x2_unified_summary.csv")
UNIFIED_PER_SEED = os.path.join(ROOT, "results", "benchmark_grid2x2_unified_per_seed.csv")
UNIFIED_REPORT = os.path.join(ROOT, "results", "benchmark_grid2x2_unified_report.md")

SEEDS = [9000, 9001, 9002, 9003, 9004]
PARITY_TOL = 0.001

ACCENT = "#10b981"   # emerald - GreenWave_v2
TEAL = "#5eead4"     # GreenWave_v1.1
AMBER = "#f59e0b"    # pure_mp_2s comparator
BLUE = "#60a5fa"     # Fixed 42s
GRAY = "#94a3b8"     # neutral baselines
RED = "#ef4444"      # A1_actuated stress
PURPLE = "#a855f7"   # pure_mp_2s per-seed line
LIGHT_THEME = dict(bg="white", fg="#111827", grid="#e5e7eb", bar=GRAY)

ARM_ORDER_SUMMARY = [
    "GreenWave_v2", "pure_mp_2s", "GreenWave_v1.1", "Fixed_42s",
    "A1_actuated_degraded_40", "A1_actuated", "A3_ppo", "A6_ppo_evp",
    "A0_fixed", "A2_maxpressure", "A5_maxpressure_evp",
]

LABEL_MAP = {
    ("GreenWave_v2", "ON"): "GreenWave_v2 (Rung 1.5 ep10)",
    ("GreenWave_v2", "OFF"): "GreenWave_v2 (Rung 1.5 ep10)",
    ("pure_mp_2s", "ON"): "pure_mp_2s",
    ("pure_mp_2s", "OFF"): "pure_mp_2s",
    ("GreenWave_v1.1", "ON"): "GreenWave_v1.1",
    ("GreenWave_v1.1", "OFF"): "GreenWave_v1.1",
    ("Fixed_42s", "ON"): "Fixed 42s",
    ("Fixed_42s", "OFF"): "Fixed 42s",
    "A1_actuated": "A1_actuated",
    "A1_actuated_degraded_40": "A1_actuated (40% degraded)",
    "A3_ppo": "A3_ppo (baseline PPO)",
    "A6_ppo_evp": "A6_ppo_evp (baseline PPO + EVP)",
    "A0_fixed": "A0_fixed (30s)",
    "A2_maxpressure": "A2_maxpressure",
    "A5_maxpressure_evp": "A5_maxpressure_evp",
}

LOCAL_TARGETS = ["A1_actuated", "A1_actuated_degraded_40", "A3_ppo", "A6_ppo_evp",
                 "A0_fixed", "A2_maxpressure", "A5_maxpressure_evp"]
LOCAL_SUPPLEMENTARY = {"A0_fixed", "A2_maxpressure", "A5_maxpressure_evp"}
LOCAL_EVP_ON = {"A6_ppo_evp", "A5_maxpressure_evp"}


def label_of(arm, mode):
    key = (arm, mode)
    return LABEL_MAP[key] if key in LABEL_MAP else LABEL_MAP[arm]

SUMMARY_COLS = ["arm", "source", "evp_mode", "tier", "label", "n_runs",
                "mean_wait_s", "p95_wait_s", "worst_seed_wait_s",
                "throughput_veh_h", "co2_g_per_veh_km", "violations_total",
                "avoidable_conflicts", "ambulance_delay_s_mean", "ambulance_n",
                "provenance_mean"]
PER_SEED_COLS = ["seed", "arm", "source", "evp_mode", "tier", "label",
                 "mean_wait_s", "p95_wait_s", "ev_delay_s",
                 "safety_violations_total", "throughput_veh_h"]


def block_between(text, start_marker, end_marker):
    i = text.find(start_marker)
    if i == -1:
        raise ValueError(f"section marker not found: {start_marker!r}")
    j = text.find(end_marker, i + len(start_marker))
    return text[i:j] if j != -1 else text[i:]


def parse_number(cell):
    return float(cell.replace(",", "").strip())


def parse_scoreboard(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    tables = {}
    for section_no, mode in ((1, "OFF"), (2, "ON")):
        header = f"## {section_no}. Scoreboard — EVP {mode} (5 VAL seeds)"
        block = block_between(text, header, "## ")
        rows = {}
        for line in block.splitlines():
            line = line.strip()
            if not line.startswith("|") or "---" in line or "臂" in line:
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) < 9:
                continue
            name, mean, worst, p95, ambulance, throughput, co2, viol, avoidable = cells[:9]
            name = name.strip("* ").strip()
            name_key = {
                "Fixed 42 s": "Fixed_42s",
                "v1.1 best (dt=5)": "GreenWave_v1.1",
                "pure_mp_2s": "pure_mp_2s",
                "Rung 1.5 ep10": "GreenWave_v2",
            }.get(name)
            if name_key is None:
                continue
            amb_val, amb_n = re.match(r"^\s*([\d.]+)\s*\((\d+)\)\s*$", ambulance).groups()
            rows[name_key] = dict(
                mean_wait=parse_number(mean),
                worst_seed=parse_number(worst),
                p95=parse_number(p95),
                ambulance_delay=parse_number(amb_val),
                ambulance_n=int(amb_n),
                throughput=parse_number(throughput),
                co2=parse_number(co2),
                violations=int(viol),
                avoidable_conflicts=int(avoidable),
            )
        tables[mode] = rows

    # Exact mean waits from the consistency table (section 4).
    consistency_block = block_between(text, "## 4. Consistency against the frozen references", "## 5.")
    consistency_map = {}
    for line in consistency_block.splitlines():
        m = re.match(r"\|\s*([^,|]+?),\s*EVP (ON|OFF)\s*\|\s*([\d.]+)\s*s\s*\|", line.strip())
        if m:
            tag, mode, value = m.group(1).strip(), m.group(2), float(m.group(3))
            tag_map = {"Fixed 42 s": "Fixed_42s", "pure_mp_2s": "pure_mp_2s",
                       "ep10": "GreenWave_v2", "v1.1": "GreenWave_v1.1"}
            arm = tag_map.get(tag)
            if arm is not None:
                consistency_map[(arm, mode)] = value

    # Per-seed mean wait tables (section 5).
    per_seed_block = block_between(text, "## 5. Per-seed mean wait (s)", "## 6. Safety")
    per_seed = {"OFF": {}, "ON": {}}
    for mode in ("OFF", "ON"):
        sub = block_between(per_seed_block, f"### EVP {mode}", "### EVP " if mode == "OFF" else "## 6.")
        for line in sub.splitlines():
            m = re.match(r"\|\s*(\d{4})\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|",
                         line.strip())
            if m:
                seed, fixed, v11, pure, ep10 = (m.group(1),) + tuple(float(m.group(k)) for k in range(2, 6))
                per_seed[mode][int(seed)] = {
                    "Fixed_42s": fixed, "GreenWave_v1.1": v11, "pure_mp_2s": pure,
                    "GreenWave_v2": ep10,
                }

    # Safety cross-check (section 6).
    safety_block = block_between(text, "## 6. Safety", "## 7. Artifacts")
    safety = {}
    for line in safety_block.splitlines():
        m = re.match(r"\|\s*([a-z0-9_]+)\s*\|\s*(off|on)\s*\|\s*(\d+)\s*\|", line.strip())
        if m:
            arm_tag, mode, viol = m.group(1), m.group(2), int(m.group(3))
            smap = {"fixed": "Fixed_42s", "v11": "GreenWave_v1.1", "mp": "pure_mp_2s", "ep10": "GreenWave_v2"}
            arm = smap.get(arm_tag)
            if arm is not None:
                safety[(arm, mode.upper())] = viol

    return tables, consistency_map, per_seed, safety


def build_unified_rows(tables, consistency_map, per_seed, local_summary, local_per_seed):
    rows = []
    local_index = local_summary.set_index("arm")
    per_seed_index = local_per_seed.set_index(["arm", "seed"])

    # --- Member 1 VAL rerun arms ---
    for arm in ("GreenWave_v2", "pure_mp_2s", "GreenWave_v1.1", "Fixed_42s"):
        for mode in ("ON", "OFF"):
            t = tables[mode][arm]
            mean_wait = consistency_map.get((arm, mode), t["mean_wait"])
            prov = ("member1_val_rerun (consistency exact)" if (arm, mode) in consistency_map
                    else "member1_val_rerun (scoreboard table)")
            rows.append(dict(
                arm=arm, source="member1_val_rerun", evp_mode=mode, tier="primary",
                label=f'{LABEL_MAP[(arm, mode)]} — EVP {mode}', n_runs=5,
                mean_wait_s=mean_wait, p95_wait_s=t["p95"],
                worst_seed_wait_s=t["worst_seed"],
                throughput_veh_h=t["throughput"], co2_g_per_veh_km=t["co2"],
                violations_total=t["violations"],
                avoidable_conflicts=t["avoidable_conflicts"],
                ambulance_delay_s_mean=t["ambulance_delay"], ambulance_n=t["ambulance_n"],
                provenance_mean=prov,
            ))

    # --- Local 10-arm benchmark arms ---
    for arm in LOCAL_TARGETS:
        r = local_index.loc[arm]
        evp_mode = "ON" if arm in LOCAL_EVP_ON else "OFF"
        tier = "supplementary" if arm in LOCAL_SUPPLEMENTARY else "primary"
        worst_seed = float(local_per_seed[(local_per_seed.arm == arm)].avg_wait_s.max())
        rows.append(dict(
            arm=arm, source="local_10arm_benchmark", evp_mode=evp_mode, tier=tier,
            label=LABEL_MAP[arm], n_runs=int(r["n_runs"]),
            mean_wait_s=float(r["avg_wait_s_mean"]), p95_wait_s=float(r["p95_wait_s_mean"]),
            worst_seed_wait_s=worst_seed,
            throughput_veh_h=float(r["throughput_veh_h_mean"]),
            co2_g_per_veh_km=np.nan,  # not measured by local harness
            violations_total=int(r["safety_violations_total"]),
            avoidable_conflicts=float(r["collisions_avoidable_mean"]),
            ambulance_delay_s_mean=float(r["ev_delay_s_mean"]), ambulance_n=np.nan,
            provenance_mean="local_10arm_benchmark (v2 summary CSV)",
        ))
    return pd.DataFrame(rows, columns=SUMMARY_COLS)


safety_lookup = None  # filled after parse; kept for cross-check clarity


def build_per_seed_rows(tables, per_seed, local_per_seed):
    rows = []
    for mode in ("ON", "OFF"):
        for seed in SEEDS:
            for arm, value in per_seed[mode][seed].items():
                rows.append(dict(
                    seed=seed, arm=arm, source="member1_val_rerun", evp_mode=mode,
                    tier="primary", label=f'{LABEL_MAP[(arm, mode)]} — EVP {mode}',
                    mean_wait_s=float(value), p95_wait_s=np.nan, ev_delay_s=np.nan,
                    safety_violations_total=np.nan, throughput_veh_h=np.nan,
                ))
    for _, r in local_per_seed.iterrows():
        arm = r["arm"]
        if arm not in LOCAL_TARGETS:
            continue
        evp_mode = "ON" if arm in LOCAL_EVP_ON else "OFF"
        tier = "supplementary" if arm in LOCAL_SUPPLEMENTARY else "primary"
        rows.append(dict(
            seed=int(r["seed"]), arm=arm, source="local_10arm_benchmark", evp_mode=evp_mode,
            tier=tier, label=LABEL_MAP[arm],
            mean_wait_s=float(r["avg_wait_s"]), p95_wait_s=float(r["p95_wait_s"]),
            ev_delay_s=float(r["ev_delay_s"]),
            safety_violations_total=float(r["safety_violations_total"]),
            throughput_veh_h=float(r["throughput_veh_h"]),
        ))
    return pd.DataFrame(rows, columns=PER_SEED_COLS).sort_values(["seed", "arm", "evp_mode"]).reset_index(drop=True)


# --------------------------------------------------------------------------- charts
def theme():
    plt.rcParams.update({
        "figure.facecolor": LIGHT_THEME["bg"],
        "axes.facecolor": LIGHT_THEME["bg"],
        "axes.edgecolor": LIGHT_THEME["fg"],
        "axes.labelcolor": LIGHT_THEME["fg"],
        "text.color": LIGHT_THEME["fg"],
        "xtick.color": LIGHT_THEME["fg"],
        "ytick.color": LIGHT_THEME["fg"],
        "grid.color": LIGHT_THEME["grid"],
        "savefig.facecolor": LIGHT_THEME["bg"],
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.4,
    })


def save_fig(fig, name):
    png = os.path.join(CHARTS_DIR, f"{name}.png")
    svg = os.path.join(CHARTS_DIR, f"{name}.svg")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return png, svg


def row_of(df, arm, mode=None):
    mask = df.arm == arm
    if mode is not None:
        mask &= df.evp_mode == mode
    return df[mask].iloc[0]


def chart01_wait_time(df):
    spec = [
        ("A1_actuated_degraded_40", "OFF"), ("A1_actuated", "OFF"),
        ("Fixed_42s", "ON"), ("A3_ppo", "OFF"), ("A6_ppo_evp", "ON"),
        ("GreenWave_v1.1", "ON"), ("GreenWave_v2", "ON"), ("pure_mp_2s", "ON"),
    ]
    items = []
    for arm, mode in spec:
        r = row_of(df, arm, mode)
        items.append((r.label, float(r.mean_wait_s), r.source, int(r.violations_total)))
    items.sort(key=lambda x: x[1])
    labels, vals, sources, viol = zip(*items)
    colors = [ACCENT if "GreenWave_v2" in l else (TEAL if "GreenWave_v1.1" in l else GRAY) for l in labels]

    fig, ax = plt.subplots(figsize=(10, 6.5))
    y = np.arange(len(labels))
    ax.barh(y, vals, color=colors, height=0.62, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("5-seed mean wait (s)")
    ax.set_title("01_wait_time_comparison — 5-seed mean wait across unified arms")
    xmax = max(vals) * 1.42
    ax.set_xlim(0, xmax)
    for i, (v, s, vv) in enumerate(zip(vals, sources, viol)):
        tag = "member1 VAL" if s == "member1_val_rerun" else "local 10-arm"
        badge = "  ·  0 viol" if vv == 0 else ""
        ax.text(v + xmax * 0.018, i, f"{v:.2f}s   [{tag}]{badge}", va="center", fontsize=7.5)
    ax.grid(axis="x", alpha=0.4)
    fig.tight_layout()
    return fig


def chart02_pareto(df):
    showcase = {("pure_mp_2s", "ON"), ("pure_mp_2s", "OFF"),
                ("GreenWave_v2", "ON"), ("GreenWave_v2", "OFF"),
                ("GreenWave_v1.1", "ON")}
    xs, ys, cs, ms, ss, ann = [], [], [], [], [], []
    for _, r in df.iterrows():
        key = (r.arm, r.evp_mode)
        x, y = float(r.mean_wait_s), int(r.violations_total)
        supplementary = r.tier == "supplementary"
        if key in showcase:
            c, m, s = ACCENT, "*", 140
        elif y == 0:
            c, m, s = TEAL, "o", 70
        elif supplementary:
            c, m, s = GRAY, "o", 40
        else:
            c, m, s = RED, "o", 70
        xs.append(x); ys.append(y); cs.append(c); ms.append(m); ss.append(s)
        ann.append((x, y, f'{r.label} — EVP {r.evp_mode}'))

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    for x, y, c, m, s in zip(xs, ys, cs, ms, ss):
        ax.scatter(x, y, color=c, marker=m, s=s, zorder=3, edgecolors="black", linewidths=0.5)
    ax.axhspan(-0.6, 0.6, color=ACCENT, alpha=0.07, zorder=1)
    ax.text(xs[0] if xs else 0, 0.32, "zero-violation band", color=ACCENT, fontsize=7.5)
    for x, y, txt in ann:
        ax.annotate(txt, (x, y), fontsize=6.3, xytext=(5, 4), textcoords="offset points")
    ax.set_xlabel("Mean wait (s, 5-seed)")
    ax.set_ylabel("Total safety violations (5-seed sum)")
    ax.set_title("02_safety_vs_efficiency_pareto — unified arms")
    ax.set_ylim(bottom=-1)
    fig.tight_layout()
    return fig


def chart03_evp_ablation(df):
    arms = [("Fixed_42s", "Fixed 42s"), ("GreenWave_v1.1", "GreenWave_v1.1"),
            ("pure_mp_2s", "pure_mp_2s"), ("GreenWave_v2", "GreenWave_v2 (Rung 1.5 ep10)")]
    off_vals, on_vals, names = [], [], []
    for arm, name in arms:
        r_off = row_of(df, arm, "OFF")
        r_on = row_of(df, arm, "ON")
        off_vals.append(float(r_off.ambulance_delay_s_mean))
        on_vals.append(float(r_on.ambulance_delay_s_mean))
        names.append(name)

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    y = np.arange(len(names))
    ax.barh(y - 0.21, off_vals, height=0.4, color="#cbd5e1", zorder=3, label="EVP OFF")
    ax.barh(y + 0.21, on_vals, height=0.4, color=ACCENT, zorder=3, label="EVP ON")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Ambulance time-loss (s, 5-seed mean)")
    ax.set_title("03_ev_delay_and_evp_ablation — Member 1 VAL EVP OFF vs EVP ON")
    xmax = max(off_vals) * 1.25
    ax.set_xlim(0, xmax)
    for i, (ov, onv, name) in enumerate(zip(off_vals, on_vals, names)):
        ax.text(ov + xmax * 0.015, i - 0.21, f"{ov:.1f}s", va="center", fontsize=7.5)
        ax.text(onv + xmax * 0.015, i + 0.21, f"{onv:.1f}s", va="center", fontsize=7.5, color="#047857", fontweight="bold")
        pct = (ov - onv) / ov * 100
        ax.annotate(f"−{pct:.0f}%", (onv, i + 0.21), fontsize=7.5, color="#047857",
                    xytext=(onv + xmax * 0.03, 0), textcoords="offset points", va="center")
    ax.legend(fontsize=8, loc="lower right")
    note = ("Local 10-arm EVP arms (single EVP-ON mode; no paired EVP OFF ablation in local CSV):\n"
            "  A5_maxpressure_evp 5.16s  ·  A6_ppo_evp 10.87s  (ev_delay_s_mean)")
    ax.text(0.985, 0.02, note, transform=ax.transAxes, fontsize=7, va="bottom", ha="right",
            bbox=dict(boxstyle="round", fc="#f8fafc", ec="#cbd5e1"))
    fig.tight_layout()
    return fig


def chart04_per_seed(ps):
    order = ["A1_actuated_degraded_40", "A1_actuated", "Fixed_42s", "A3_ppo",
             "GreenWave_v1.1", "pure_mp_2s", "GreenWave_v2"]
    colors = {
        "A1_actuated_degraded_40": GRAY,
        "A1_actuated": RED,
        "Fixed_42s": BLUE,
        "A3_ppo": AMBER,
        "GreenWave_v1.1": TEAL,
        "pure_mp_2s": PURPLE,
        "GreenWave_v2": ACCENT,
    }
    modes = {"Fixed_42s": "ON", "pure_mp_2s": "ON", "GreenWave_v2": "ON",
             "GreenWave_v1.1": "ON", "A1_actuated_degraded_40": "OFF",
             "A1_actuated": "OFF", "A3_ppo": "OFF"}
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    x_labels = [str(s) for s in SEEDS]
    for arm in order:
        mode = modes[arm]
        sub = ps[(ps.arm == arm) & (ps.evp_mode == mode)].sort_values("seed")
        vals = [float(sub[sub.seed == s].mean_wait_s.iloc[0]) for s in SEEDS]
        ax.plot(x_labels, vals, marker="o", label=f'{label_of(arm, mode)} — EVP {mode}',
                color=colors[arm], zorder=3)
    # seed 9004 callout: GreenWave_v2 vs pure_mp_2s
    v_gw = float(ps[(ps.arm == "GreenWave_v2") & (ps.evp_mode == "ON") & (ps.seed == 9004)].mean_wait_s.iloc[0])
    v_mp = float(ps[(ps.arm == "pure_mp_2s") & (ps.evp_mode == "ON") & (ps.seed == 9004)].mean_wait_s.iloc[0])
    ax.annotate(f"9004: GreenWave_v2 {v_gw:.1f}s < pure_mp_2s {v_mp:.1f}s",
                xy=("9004", v_gw), xytext=("9002", v_gw + 26),
                fontsize=8, color="#047857", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#047857", lw=1.2))
    ax.set_xlabel("seed (VAL traffic demand)")
    ax.set_ylabel("mean wait (s)")
    ax.set_title("04_per_seed_stress_scaling — seeds 9000–9004")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    return fig


def chart05_evolution(df):
    steps = [("Fixed_42s", "ON"), ("A1_actuated", "OFF"), ("A1_actuated_degraded_40", "OFF"),
             ("A3_ppo", "OFF"), ("GreenWave_v1.1", "ON"), ("GreenWave_v2", "ON")]
    vals = [float(row_of(df, a, m).mean_wait_s) for a, m in steps]
    labels = [f'{label_of(a, m)} — EVP {m}' for a, m in steps]
    base = vals[0]
    colors = [RED, GRAY, GRAY, AMBER, TEAL, ACCENT]

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    x = np.arange(len(steps))
    bars = ax.bar(x, vals, color=colors, width=0.6, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8, rotation=16, ha="right")
    ax.set_ylabel("5-seed mean wait (s)")
    ax.set_title("05_evolution_v1_to_v2 — progression from Fixed 42s to GreenWave_v2")
    for i, (xi, v) in enumerate(zip(x, vals)):
        ax.text(xi, v + max(vals) * 0.02, f"{v:.2f}s", ha="center", fontsize=8)
        if i == 0:
            continue
        pct = (base - v) / base * 100
        sign = "+" if pct > 0 else "−"
        ax.annotate(f"{sign}{abs(pct):.0f}% vs Fixed 42s", (xi, v / 2), ha="center", va="center",
                    fontsize=8, color="white", fontweight="bold")
    fig.tight_layout()
    return fig


def chart06_tail_co2(df):
    arms = [("Fixed_42s", "ON", "Fixed 42s — EVP ON"),
            ("GreenWave_v1.1", "ON", "GreenWave_v1.1 — EVP ON"),
            ("pure_mp_2s", "ON", "pure_mp_2s — EVP ON"),
            ("GreenWave_v2", "ON", "GreenWave_v2 (Rung 1.5 ep10) — EVP ON")]
    p95 = [float(row_of(df, a, "ON").p95_wait_s) for a, _, _ in arms]
    worst = [float(row_of(df, a, "ON").worst_seed_wait_s) for a, _, _ in arms]
    amb = [float(row_of(df, a, "ON").ambulance_delay_s_mean) for a, _, _ in arms]
    co2 = [float(row_of(df, a, "ON").co2_g_per_veh_km) for a, _, _ in arms]
    short = [n.replace(" — EVP ON", "") for _, _, n in arms]
    colors = [GRAY, GRAY, AMBER, ACCENT]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    panels = [
        ("p95 Wait (s)", p95, "s"),
        ("Worst-Seed Wait (s)", worst, "s"),
        ("Ambulance Delay (s)", amb, "s"),
        ("CO₂ (g/veh·km)", co2, "g/veh·km"),
    ]
    for ax, (title, vals, unit) in zip(axes.flat, panels):
        ax.bar(short, vals, color=colors, width=0.58, zorder=3)
        ax.set_xticks(range(len(short)))
        ax.set_xticklabels(short, fontsize=7.2, rotation=14, ha="right")
        ax.set_title(title, fontsize=9.5)
        for xi, v in zip(range(len(vals)), vals):
            ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.22)
    mean_gw = float(row_of(df, "GreenWave_v2", "ON").mean_wait_s)
    mean_mp = float(row_of(df, "pure_mp_2s", "ON").mean_wait_s)
    fig.suptitle(
        "06_tail_latency_and_co2_head_to_head — Member 1 VAL EVP ON scoreboard\n"
        f"Mean wait: GreenWave_v2 {mean_gw:.3f}s vs pure_mp_2s {mean_mp:.3f}s "
        f"(+{mean_gw - mean_mp:.2f}s) — GreenWave_v2 wins tail latency (32.6 vs 35.8s p95), "
        f"worst seed (18.2 vs 18.7s at 9004) and ambulance response (9.7 vs 10.6s).",
        fontsize=9.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    return fig


# ---------------------------------------------------------------------------
def write_report(summary, parity_lines):
    lines = []
    lines.append("# Unified benchmark report — VAL 9000–9004 + local 10-arm grid")
    lines.append("")
    lines.append("## Sources")
    lines.append("- `member1_val_rerun`: `C:\\Users\\REACTOR\\Downloads\\val_rerun_scoreboard.md` — Member 1 VAL")
    lines.append("  9000–9004 control run (post-blind), 5 seeds, 40 episodes, SUMO 1.28.0.")
    lines.append("- `local_10arm_benchmark`: `results/benchmark_grid2x2_v2_summary.csv` /")
    lines.append("  `results/benchmark_grid2x2_v2_per_seed.csv` — local 10-arm grid, seeds 9000–9004.")
    lines.append("")
    lines.append("## Cross-harness parity (verified before merging)")
    lines.append("")
    for line in parity_lines:
        lines.append(f"- {line}")
    lines.append("")
    lines.append("## Unified arm table")
    lines.append("")
    lines.append("| arm | source | evp_mode | tier | label | mean_wait_s | p95_wait_s | worst_seed_wait_s | violations_total | ambulance_delay_s_mean | co2_g_per_veh_km | provenance_mean |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in summary.iterrows():
        lines.append("| {arm} | {source} | {evp_mode} | {tier} | {label} | {mean_wait_s:.3f} | {p95:.1f} | {worst:.1f} | {viol} | {amb:.1f} | {co2} | {prov} |".format(
            arm=r.arm, source=r.source, evp_mode=r.evp_mode, tier=r.tier, label=r.label,
            mean_wait_s=r.mean_wait_s, p95=r.p95_wait_s, worst=r.worst_seed_wait_s,
            viol=r.violations_total, amb=r.ambulance_delay_s_mean,
            co2="n/a" if pd.isna(r.co2_g_per_veh_km) else f'{r.co2_g_per_veh_km:.1f}',
            prov=r.provenance_mean))
    lines.append("")
    lines.append("## Key takeaways")
    lines.append("- `GreenWave_v2` (Rung 1.5 ep10) EVP ON: 11.457s mean wait, 0 violations, p95 32.6s,")
    lines.append("  ambulance delay 9.7s — beats `pure_mp_2s` on tail latency (p95 32.6 vs 35.8s), worst seed")
    lines.append("  (18.2 vs 18.7s at seed 9004) and ambulance response (9.7 vs 10.6s), despite a +0.19s mean-wait gap.")
    lines.append("- All `GreenWave_v*` / `pure_mp_2s` arms record 0 safety violations; actuated / fixed baselines")
    lines.append("  record 1–27 violations across the 5 seeds.")
    lines.append("- `pure_mp_2s` remains the strongest analytical baseline on mean wait (11.269s EVP ON).")
    lines.append("")
    lines.append("## Honest scope note")
    lines.append("VAL 9000–9004 is the **public dev / selection split**: these seeds were used throughout")
    lines.append("development and checkpoint selection, so Member 1's VAL numbers are optimistic by construction.")
    lines.append("They are printed here as a cross-harness consistency check of the two simulators, **not** as")
    lines.append("evidence of generalization; the blind core/stress split remains the honest measurement.")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("- `results/benchmark_grid2x2_unified_summary.csv` — unified arm table.")
    lines.append("- `results/benchmark_grid2x2_unified_per_seed.csv` — unified per-seed table.")
    lines.append("- `results/charts/0{1..6}_*.png` + `.svg` — publication-grade chart suite (PNG @300 DPI).")
    with open(UNIFIED_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    tables, consistency_map, per_seed, safety = parse_scoreboard(SCOREBOARD)

    local_summary = pd.read_csv(LOCAL_SUMMARY)
    local_per_seed = pd.read_csv(LOCAL_PER_SEED)

    # ---- Cross-harness parity (assert BEFORE merging) ----
    gw_v2_local = float(local_summary[local_summary.arm == "GreenWave_v2"].iloc[0].avg_wait_s_mean)
    gw_v11_local = float(local_summary[local_summary.arm == "GreenWave_v1.1"].iloc[0].avg_wait_s_mean)

    ref_ep10_on = consistency_map[("GreenWave_v2", "ON")]
    ref_v11_on = consistency_map[("GreenWave_v1.1", "ON")]
    delta_gw_v2 = abs(gw_v2_local - ref_ep10_on)
    delta_gw_v11 = abs(gw_v11_local - ref_v11_on)

    parity_lines = [
        f"GreenWave_v2 local mean {gw_v2_local:.6f}s vs Member 1 'Rung 1.5 ep10' EVP ON {ref_ep10_on:.3f}s "
        f"→ Δ {delta_gw_v2:.6f}s ≤ 0.001s: {'PASS' if delta_gw_v2 <= PARITY_TOL else 'FAIL'}",
        f"GreenWave_v1.1 local mean {gw_v11_local:.6f}s vs Member 1 'v1.1 best (dt=5)' EVP ON {ref_v11_on:.3f}s "
        f"→ Δ {delta_gw_v11:.6f}s ≤ 0.001s: {'PASS' if delta_gw_v11 <= PARITY_TOL else 'FAIL'}",
    ]
    for line in parity_lines:
        print(line)
    assert delta_gw_v2 <= PARITY_TOL, "parity failed: GreenWave_v2"
    assert delta_gw_v11 <= PARITY_TOL, "parity failed: GreenWave_v1.1"

    # ---- Safety cross-check ----
    for (arm, mode), v in safety.items():
        t = tables[mode][arm]
        assert t["violations"] == v, f"safety mismatch {arm} {mode}: table {t['violations']} vs safety {v}"

    # ---- Build unified tables ----
    summary = build_unified_rows(tables, consistency_map, per_seed, local_summary, local_per_seed)
    per_seed_df = build_per_seed_rows(tables, per_seed, local_per_seed)

    os.makedirs(CHARTS_DIR, exist_ok=True)
    summary.to_csv(UNIFIED_SUMMARY, index=False)
    per_seed_df.to_csv(UNIFIED_PER_SEED, index=False)

    # ---- Charts ----
    theme()
    charts = [
        ("01_wait_time_comparison", chart01_wait_time(summary)),
        ("02_safety_vs_efficiency_pareto", chart02_pareto(summary)),
        ("03_ev_delay_and_evp_ablation", chart03_evp_ablation(summary)),
        ("04_per_seed_stress_scaling", chart04_per_seed(per_seed_df)),
        ("05_evolution_v1_to_v2", chart05_evolution(summary)),
        ("06_tail_latency_and_co2_head_to_head", chart06_tail_co2(summary)),
    ]
    written = []
    for name, fig in charts:
        png, svg = save_fig(fig, name)
        written += [png, svg]
        print(f"{png}  ({os.path.getsize(png)} bytes)")
        print(f"{svg}  ({os.path.getsize(svg)} bytes)")

    # ---- Report ----
    write_report(summary, parity_lines)
    print(f"{UNIFIED_SUMMARY}  ({os.path.getsize(UNIFIED_SUMMARY)} bytes)")
    print(f"{UNIFIED_PER_SEED}  ({os.path.getsize(UNIFIED_PER_SEED)} bytes)")
    print(f"{UNIFIED_REPORT}  ({os.path.getsize(UNIFIED_REPORT)} bytes)")

    # ---- Verification: files exist & non-empty; no NaN in plotted fields ----
    for path in written + [UNIFIED_SUMMARY, UNIFIED_PER_SEED, UNIFIED_REPORT]:
        assert os.path.exists(path) and os.path.getsize(path) > 0, f"missing/empty output: {path}"
    nan_check = summary[["mean_wait_s", "p95_wait_s", "violations_total"]].isna().any().any()
    assert not nan_check, "NaN detected in core summary metrics"
    print("\nAll outputs verified: 12 chart files (6 PNG @300 DPI + 6 SVG), 3 stats/report files, no NaN in core metrics.\n")

    print("=== Merged arms summary ===")
    print(summary[["arm", "source", "evp_mode", "tier", "label", "mean_wait_s",
                   "p95_wait_s", "violations_total", "ambulance_delay_s_mean"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
