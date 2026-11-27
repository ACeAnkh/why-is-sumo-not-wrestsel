#!/usr/bin/env python3
"""Aggregate results/runs/<scenario>/<seed>/<arm>/kpis.json -> results/tables/summary.{csv,md}.
Mean per (scenario, arm) and paired % change of avg_wait_s vs the reference arm with 95% bootstrap CI."""
import glob, json, os, random, statistics as st, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
REF = sys.argv[1] if len(sys.argv) > 1 else "A0_fixed"
KEYS = ["avg_wait_s", "person_wait_s", "p95_wait_s", "worst_approach_avg_wait_s", "avg_depart_delay_s", "amb_timeloss_mean_s", "throughput_veh_h", "co2_g_per_veh_km", "n_unfinished"]
runs = {}
for f in glob.glob(os.path.join(ROOT, "runs", "*", "*", "*", "kpis.json")):
    p = f.split(os.sep); arm, seed, sc = p[-2], int(p[-3]), p[-4]
    runs.setdefault(sc, {}).setdefault(arm, {})[seed] = json.load(open(f))
def boot(d, n=10000):
    r = random.Random(0); m = [st.mean(r.choice(d) for _ in d) for _ in range(n)]; m.sort(); return m[int(.025 * n)], m[int(.975 * n)]
rows = []; md = ["| scenario | arm | n | " + " | ".join(KEYS) + " | wait vs ref (95% CI) |", "|" + "---|" * (len(KEYS) + 4)]
for sc in sorted(runs):
    for arm in sorted(runs[sc]):
        rs = runs[sc][arm]; vals = {k: st.mean(r[k] for r in rs.values() if r.get(k) is not None) if any(r.get(k) is not None for r in rs.values()) else None for k in KEYS}
        cmp = ""
        if arm != REF and REF in runs[sc]:
            seeds = sorted(set(rs) & set(runs[sc][REF])); d = [100 * (rs[s]["avg_wait_s"] - runs[sc][REF][s]["avg_wait_s"]) / runs[sc][REF][s]["avg_wait_s"] for s in seeds]
            if len(d) > 1: lo, hi = boot(d); cmp = "%+.0f%% [%+.0f, %+.0f]" % (st.mean(d), lo, hi)
        rows.append([sc, arm, len(rs)] + [vals[k] for k in KEYS] + [cmp])
        md.append("| %s | %s | %d | " % (sc, arm, len(rs)) + " | ".join("-" if vals[k] is None else "%.1f" % vals[k] for k in KEYS) + " | %s |" % cmp)
os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
import csv; csv.writer(open(os.path.join(ROOT, "tables", "summary.csv"), "w")).writerows([["scenario", "arm", "n"] + KEYS + ["wait_vs_ref"]] + rows)
open(os.path.join(ROOT, "tables", "summary.md"), "w").write("\n".join(md)); print("\n".join(md))
