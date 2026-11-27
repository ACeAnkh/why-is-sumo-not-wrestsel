#!/usr/bin/env python3
"""Aggregate results/runs/<scenario>/<seed>/<arm>/kpis.json -> results/tables/*.

Outputs
-------
``summary.csv`` / ``summary.md``
    mean per (scenario, arm), paired % change of ``avg_wait_s`` vs the reference arm with a
    95% paired-bootstrap CI (10,000 resamples) and the win-rate (fraction of seeds improved).
``equity.csv`` / ``equity.md``
    per-approach and per-mode breakdown pooled over seeds (contract I-4/I-6: the equity table).

Numbers come only from ``metrics.py`` (kpis.json); this script never recomputes a KPI from
tripinfo.
"""
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from metrics import paired_bootstrap_ci  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "results"))
REF = sys.argv[1] if len(sys.argv) > 1 else "A0_fixed"

KEYS = [
    "avg_wait_s", "person_wait_s", "p95_wait_s", "max_wait_s",
    "worst_approach_avg_wait_s", "avg_depart_delay_s",
    "amb_timeloss_mean_s", "amb_corridor_timeloss_mean_s",
    "amb_corridor_stops_at_red_mean",
    "throughput_veh_h", "n_remaining_at_3600", "co2_g_per_veh_km", "n_unfinished",
]
EQUITY_KEYS = ["avg_wait_s", "p95_wait_s", "avg_depart_delay_s", "avg_timeloss_s"]


def load_runs(root=ROOT):
    """{scenario: {arm: {seed: kpis.json}}} from every run directory."""
    runs = {}
    pattern = os.path.join(root, "runs", "*", "*", "*", "kpis.json")
    for path in glob.glob(pattern):
        parts = path.split(os.sep)
        arm, seed, scenario = parts[-2], int(parts[-3]), parts[-4]
        try:
            with open(path, encoding="utf-8") as fh:
                runs.setdefault(scenario, {}).setdefault(arm, {})[seed] = json.load(fh)
        except (OSError, ValueError):
            continue
    return runs


def _mean_defined(values):
    values = [v for v in values if v is not None]
    return (sum(values) / len(values)) if values else None


def _fmt(value, digits=1):
    return "-" if value is None else ("%.*f" % (digits, value))


def _ci_text(ci):
    if ci["point"] is None:
        return "", ""
    text = "%+.1f%% [%+.1f, %+.1f]" % (ci["point"], ci["lo"], ci["hi"])
    return text, ("%.2f" % ci["win_rate"])


def summary(runs, ref=REF):
    header = ["scenario", "arm", "n"] + KEYS + ["wait_vs_ref", "win_rate"]
    rows = []
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for scenario in sorted(runs):
        for arm in sorted(runs[scenario]):
            seed_runs = runs[scenario][arm]
            values = {k: _mean_defined(r.get(k) for r in seed_runs.values()) for k in KEYS}
            ci_text, win = "", ""
            if arm != ref and ref in runs[scenario]:
                ref_runs = runs[scenario][ref]
                seeds = sorted(set(seed_runs) & set(ref_runs))
                arm_vals = [seed_runs[s].get("avg_wait_s") for s in seeds]
                ref_vals = [ref_runs[s].get("avg_wait_s") for s in seeds]
                ci = paired_bootstrap_ci(arm_vals, ref_vals, n_resamples=10000, seed=0)
                ci_text, win = _ci_text(ci)
            rows.append([scenario, arm, len(seed_runs)]
                        + [values[k] for k in KEYS] + [ci_text, win])
            md.append("| %s | %s | %d | " % (scenario, arm, len(seed_runs))
                      + " | ".join(_fmt(values[k]) for k in KEYS)
                      + " | %s | %s |" % (ci_text, win))
    return header, rows, md


def equity(runs):
    """Pool by_approach / by_mode over seeds, weighted by the group vehicle count."""
    header = ["scenario", "arm", "scope", "group", "n"] + EQUITY_KEYS
    rows = []
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for scenario in sorted(runs):
        for arm in sorted(runs[scenario]):
            groups = {}
            for k in runs[scenario][arm].values():
                for scope, field in (("approach", "by_approach"), ("mode", "by_mode")):
                    for group, stats in (k.get(field) or {}).items():
                        g = groups.setdefault((scope, group), {"n": 0, "sum_wait": 0.0,
                                                               "sum_delay": 0.0, "sum_loss": 0.0,
                                                               "p95": [], "delay_n": 0, "loss_n": 0})
                        n = int(stats.get("n") or 0)
                        g["n"] += n
                        g["sum_wait"] += float(stats.get("sum_wait_s") or 0.0)
                        if stats.get("avg_depart_delay_s") is not None:
                            g["sum_delay"] += stats["avg_depart_delay_s"] * n
                            g["delay_n"] += n
                        if stats.get("avg_timeloss_s") is not None:
                            g["sum_loss"] += stats["avg_timeloss_s"] * n
                            g["loss_n"] += n
                        if stats.get("p95_wait_s") is not None:
                            g["p95"].append(stats["p95_wait_s"])
            for (scope, group), g in sorted(groups.items()):
                row = {
                    "scenario": scenario, "arm": arm, "scope": scope, "group": group,
                    "n": g["n"],
                    "avg_wait_s": (g["sum_wait"] / g["n"]) if g["n"] else None,
                    "p95_wait_s": _mean_defined(g["p95"]),
                    "avg_depart_delay_s": (g["sum_delay"] / g["delay_n"]) if g["delay_n"] else None,
                    "avg_timeloss_s": (g["sum_loss"] / g["loss_n"]) if g["loss_n"] else None,
                }
                rows.append([row[k] for k in header])
                md.append("| %s | %s | %s | %s | %d | " % (scenario, arm, scope, group, row["n"])
                          + " | ".join(_fmt(row[k]) for k in EQUITY_KEYS) + " |")
    return header, rows, md


def _write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def _write_md(path, lines):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    runs = load_runs()
    tables = os.path.join(ROOT, "tables")
    os.makedirs(tables, exist_ok=True)

    header, rows, md = summary(runs)
    _write_csv(os.path.join(tables, "summary.csv"), header, rows)
    _write_md(os.path.join(tables, "summary.md"), md)

    eq_header, eq_rows, eq_md = equity(runs)
    _write_csv(os.path.join(tables, "equity.csv"), eq_header, eq_rows)
    _write_md(os.path.join(tables, "equity.md"), eq_md)

    print("\n".join(md))
    print()
    print("\n".join(eq_md))


if __name__ == "__main__":
    main()
