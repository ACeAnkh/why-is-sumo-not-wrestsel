"""Generate presentation/web-ready charts from v2 benchmark CSVs."""
import argparse
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PER_SEED = os.path.join(ROOT, "results", "benchmark_grid2x2_v2_per_seed.csv")
SUMMARY = os.path.join(ROOT, "results", "benchmark_grid2x2_v2_summary.csv")
OUT = os.path.join(ROOT, "results", "charts")

ACCENT = "#10b981"  # emerald
TEAL = "#5eead4"
LIGHT_THEME = dict(bg="white", fg="#111827", grid="#e5e7eb", bar="#94a3b8")
DARK_THEME = dict(bg="#0b1220", fg="#e5e7eb", grid="#1f2937", bar="#475569")


def theme(dark):
    t = DARK_THEME if dark else LIGHT_THEME
    plt.rcParams.update({
        "figure.facecolor": t["bg"],
        "axes.facecolor": t["bg"],
        "axes.edgecolor": t["fg"],
        "axes.labelcolor": t["fg"],
        "text.color": t["fg"],
        "xtick.color": t["fg"],
        "ytick.color": t["fg"],
        "grid.color": t["grid"],
        "savefig.facecolor": t["bg"],
        "savefig.transparent": False,
    })
    return t


def save(fig, name, dark):
    suffix = "_dark" if dark else ""
    base = name.replace(".png", "") + suffix
    png = os.path.join(OUT, base + ".png")
    svg = os.path.join(OUT, base + ".svg")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return png, svg


def chart01(s, t):
    order = s.sort_values("avg_wait_s_mean", ascending=True)
    arms = order["arm"].tolist()
    vals = order["avg_wait_s_mean"].tolist()
    colors = []
    for a in arms:
        if a == "GreenWave_v2":
            colors.append(ACCENT)
        elif a == "GreenWave_v1.1":
            colors.append(TEAL)
        else:
            colors.append(t["bar"])
    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(arms))
    ax.barh(y, vals, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(arms)
    ax.invert_yaxis()
    ax.set_xlabel("Mean avg_wait (s)")
    ax.set_title("Wait Time Comparison (5-seed mean)")
    for i, (a, v) in enumerate(zip(arms, vals)):
        p95 = s.loc[s.arm == a, "p95_wait_s_mean"].iloc[0]
        ax.text(v + 0.5, i, f"{v:.2f}s  (p95 {p95:.1f})", va="center", fontsize=8)
    # broken x-axis for A1_actuated
    ax2 = ax.twiny()
    return fig


def chart02(s, t):
    fig, ax = plt.subplots(figsize=(9, 6))
    for _, r in s.iterrows():
        c = ACCENT if r.arm == "GreenWave_v2" else (TEAL if r.arm == "GreenWave_v1.1" else t["bar"])
        ax.scatter(r.avg_wait_s_mean, r.safety_violations_total, color=c, s=80, zorder=3)
        ax.annotate(r.arm, (r.avg_wait_s_mean, r.safety_violations_total), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.axvspan(0, 13, ymin=0, ymax=0.15, color=ACCENT, alpha=0.08)
    ax.text(1, 0.5, "Ideal Safe + Fast", color=ACCENT, fontsize=9)
    ax.set_xlabel("avg_wait_s (mean)")
    ax.set_ylabel("total safety violations")
    ax.set_title("Safety vs Efficiency Pareto")
    ax.grid(True, alpha=0.4)
    return fig


def chart03(s, t):
    arms = ["GreenWave_v2", "A5_maxpressure_evp", "GreenWave_v1.1", "A4_fixed_evp", "A0_fixed"]
    sub = s.set_index("arm").loc[arms]
    active2 = [(sub.loc[a, "ev_delay_s_9000"] + sub.loc[a, "ev_delay_s_9003"]) / 2 for a in arms]
    means = [sub.loc[a, "ev_delay_s_mean"] for a in arms]
    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(arms))
    ax.barh(y, active2, color=[ACCENT if a == "GreenWave_v2" else t["bar"] for a in arms])
    ax.set_yticks(y)
    ax.set_yticklabels(arms)
    ax.invert_yaxis()
    ax.set_xlabel("EV delay (s)")
    ax.set_title("Emergency Vehicle Delay (active-2 seeds mean)")
    for i, (a, m) in enumerate(zip(arms, means)):
        ax.text(active2[i] + 0.5, i, f"5-seed mean {m:.2f}s", va="center", fontsize=8)
    return fig


def chart04(p, t):
    order = [9001, 9002, 9000, 9003, 9004]
    arms = ["A0_fixed", "A2_maxpressure", "A3_ppo", "GreenWave_v1.1", "GreenWave_v2"]
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = {"A0_fixed": t["bar"], "A2_maxpressure": "#60a5fa", "A3_ppo": "#f59e0b",
              "GreenWave_v1.1": TEAL, "GreenWave_v2": ACCENT}
    for a in arms:
        vals = [p[(p.arm == a) & (p.seed == sd)].avg_wait_s.iloc[0] for sd in order]
        ax.plot([str(s) for s in order], vals, marker="o", label=a, color=colors[a])
    ax.set_xlabel("seed (traffic demand)")
    ax.set_ylabel("avg_wait_s")
    ax.set_title("Per-Seed Stress Scaling")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.4)
    # collision badges on peak seed 9004
    for a in arms:
        v = p[(p.arm == a) & (p.seed == 9004)].collisions_total.iloc[0]
        if v and v > 0:
            yv = p[(p.arm == a) & (p.seed == 9004)].avg_wait_s.iloc[0]
            ax.annotate(f"coll {int(v)}", (str(9004), yv), fontsize=7, color="#ef4444")
    return fig


def chart05(s, t):
    arms = ["A0_fixed", "GreenWave_v1.1", "GreenWave_v2"]
    sub = s.set_index("arm").loc[arms]
    waits = [sub.loc[a, "avg_wait_s_mean"] for a in arms]
    p95 = [sub.loc[a, "p95_wait_s_mean"] for a in arms]
    evd = [sub.loc[a, "ev_delay_s_mean"] for a in arms]
    viol = [sub.loc[a, "safety_violations_total"] for a in arms]
    fig, axes = plt.subplots(1, 4, figsize=(12, 4))
    metrics = [("Wait", waits, "s"), ("P95 Wait", p95, "s"), ("EV Delay", evd, "s"), ("Violations", viol, "")]
    for ax, (name, vals, unit) in zip(axes, metrics):
        ax.bar(arms, vals, color=[t["bar"], TEAL, ACCENT])
        ax.set_title(name)
        ax.set_xticklabels(arms, rotation=30, ha="right", fontsize=7)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.1f}{unit}", ha="center", va="bottom", fontsize=7)
    fig.suptitle("Evolution A0 -> v1.1 -> v2")
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dark", action="store_true")
    ap.add_argument("--copy-to", dest="copy_to")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    t = theme(args.dark)
    s = pd.read_csv(SUMMARY)
    p = pd.read_csv(PER_SEED)

    files = []
    files += save(chart01(s, t), "01_wait_time_comparison.png", args.dark)
    files += save(chart02(s, t), "02_safety_vs_efficiency_pareto.png", args.dark)
    files += save(chart03(s, t), "03_ev_delay_comparison.png", args.dark)
    files += save(chart04(p, t), "04_per_seed_stress_scaling.png", args.dark)
    files += save(chart05(s, t), "05_evolution_v1_to_v2.png", args.dark)

    if args.copy_to:
        os.makedirs(args.copy_to, exist_ok=True)
        for f in files:
            shutil.copy2(f, args.copy_to)

    for f in files:
        print(f"{f}  ({os.path.getsize(f)} bytes)")
    print()
    print("Re-run dark:    python scripts/generate_v2_charts.py --dark")
    print("Re-run copy:    python scripts/generate_v2_charts.py --copy-to public\\charts")


if __name__ == "__main__":
    main()