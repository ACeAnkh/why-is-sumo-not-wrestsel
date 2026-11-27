#!/usr/bin/env python3
"""GreenWave Edge alignment check. Run from anywhere: `make align`  (see skills/wfeo-align/SKILL.md).

Reads shared/contracts.yaml and answers: do the three members' outputs fit together, and who is behind?
Status words:  OK | PENDING (not due yet) | DUE (due today) | MISSING (past due) | INVALID (present but wrong)
               STALE (made with a different config than the lock) | FAIL (a rule from AGENTS/MAIN_PROMPT is broken) | WARN
Exit code: default 1 on INVALID/STALE/FAIL; --strict also 1 on MISSING/DUE/WARN. Use --strict at Gate 3 and Freeze.
"""
import argparse, csv, datetime as dt, fnmatch, glob, gzip, hashlib, json, os, re, subprocess, sys
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "shared"))
import provenance  # noqa: E402

try:
    import jsonschema
except ImportError:  # degrade, do not crash
    jsonschema = None

R = []          # results: dicts(level, area, owner, msg)
def add(level, area, owner, msg): R.append(dict(level=level, area=area, owner=owner, msg=msg))
def P(*a): return os.path.join(ROOT, *a)
def rel(p): return os.path.relpath(p, ROOT)

# ------------------------------------------------------------------ load
C = yaml.safe_load(open(P("shared", "contracts.yaml")))
PARAMS = yaml.safe_load(open(P("configs", "params.yaml")))
ap = argparse.ArgumentParser()
ap.add_argument("--today"); ap.add_argument("--strict", action="store_true"); ap.add_argument("--json", action="store_true")
ap.add_argument("--as", dest="who", choices=["M1", "M2", "M3"]); ap.add_argument("--since", default="HEAD")
ap.add_argument("--write-lock", action="store_true"); ap.add_argument("--print-params-sha", action="store_true")
A = ap.parse_args()
if A.print_params_sha:
    print(provenance.params_sha()); sys.exit(0)
TODAY = dt.date.fromisoformat(A.today) if A.today else dt.date.today()
def gate_date(x):
    x = C["gates"].get(x, x)
    return x if isinstance(x, dt.date) else dt.date.fromisoformat(str(x))
def due_state(due):
    d = gate_date(due)
    return "future" if TODAY < d else ("today" if TODAY == d else "past")
SEEDS = list(range(C["test_seeds"][0], C["test_seeds"][1] + 1))

def absent(art, detail=""):
    s = due_state(art["due"])
    lvl = {"future": "PENDING", "today": "DUE", "past": "MISSING"}[s]
    add(lvl, art["id"], art["producer"], "%s%s (due %s)" % (art["path"], (" - " + detail) if detail else "", gate_date(art["due"])))

def globbed(path):
    return [f for f in glob.glob(P(path)) if os.path.isfile(f) and os.path.basename(f) != ".gitkeep"]

# ------------------------------------------------------------------ artifact checks
def check_arms_matrix(art):
    scen = C["scenarios"][art["scenarios"]] if isinstance(art["scenarios"], str) else art["scenarios"]
    seeds = SEEDS if art["seeds"] == "test" else art["seeds"]
    stage = art.get("stage", "G1")
    need_files = list(C["run_files"]["required_from_G1"]) + (C["run_files"]["required_from_G2"] if stage != "G1" else [])
    need_keys = list(C["kpi_required"]["from_G1"]) + (C["kpi_required"]["from_G2"] if stage != "G1" else [])
    expected = len(scen) * len(seeds) * len(art["arms"]); found = 0; bad = []; missing_by_arm = {}
    for arm in art["arms"]:
        for sc in scen:
            for sd in seeds:
                d = P("results", "runs", sc, str(sd), arm)
                miss = [f for f in need_files if not os.path.isfile(os.path.join(d, f))]
                if miss:
                    missing_by_arm[arm] = missing_by_arm.get(arm, 0) + 1; continue
                found += 1
                try:
                    k = json.load(open(os.path.join(d, "kpis.json")))
                except Exception as e:
                    bad.append("%s/%s/%s: kpis.json unreadable (%s)" % (sc, sd, arm, e)); continue
                mk = [x for x in need_keys if x not in k]
                if mk: bad.append("%s/%s/%s: kpis.json lacks %s" % (sc, sd, arm, ",".join(mk)))
    if bad:
        add("INVALID", art["id"], art["producer"], "%d run(s) malformed, e.g. %s" % (len(bad), "; ".join(bad[:3])))
    if found == expected and not bad:
        add("OK", art["id"], art["producer"], "%d/%d runs" % (found, expected))
    elif found == 0:
        absent(art, "0/%d runs" % expected)
    else:
        detail = "%d/%d runs; missing per arm: %s" % (found, expected, ", ".join("%s x%d" % kv for kv in sorted(missing_by_arm.items())))
        s = due_state(art["due"])
        add({"future": "PENDING", "today": "DUE", "past": "MISSING"}[s], art["id"], art["producer"], detail + " (due %s)" % gate_date(art["due"]))

def check_json_schema(art, spec):
    files = globbed(art["path"])
    if not files: return absent(art)
    if jsonschema is None: return add("WARN", art["id"], art["producer"], "pip install jsonschema to validate")
    try:
        inst = json.load(open(files[0]))
        if spec == "__metaschema__": jsonschema.Draft7Validator.check_schema(inst)
        else: jsonschema.validate(inst, json.load(open(P(spec))))
        add("OK", art["id"], art["producer"], "valid against %s" % spec)
    except Exception as e:
        add("INVALID", art["id"], art["producer"], "%s: %s" % (art["path"], str(e).split("\n")[0][:160]))

def check_params_keys(art):
    need = ["signal", "sim", "seeds", "occupancy_assumed", "sensing", "evp", "tiers"]
    miss = [k for k in need if k not in PARAMS]
    if miss: return add("INVALID", art["id"], "M1", "configs/params.yaml lacks %s" % ",".join(miss))
    if list(PARAMS["seeds"]["test"]) != list(C["test_seeds"]):
        return add("FAIL", art["id"], "M1", "params seeds.test %s != contracts test_seeds %s" % (PARAMS["seeds"]["test"], C["test_seeds"]))
    add("OK", art["id"], "M1", "keys present; test seeds agree with contracts")
    if PARAMS.get("hypotheses_frozen_on") is None and TODAY > gate_date("G1"):
        add("WARN", "hypotheses", "M1", "hypotheses_frozen_on is still null after Gate 1 (28 Nov): freeze thresholds BEFORE looking at test results")

def check_invariants_clean(art):
    files = globbed(art["path"])
    if not files: return absent(art)
    viol = []
    for f in files:
        try:
            v = json.load(open(f)).get("violations")
            if v != 0: viol.append("%s=%s" % (rel(os.path.dirname(f)).replace("results/runs/", ""), v))
        except Exception: viol.append(rel(f) + " unreadable")
    if viol: add("FAIL", art["id"], art["producer"], "runs with safety violations (invalid per AGENTS rule 2): %s" % "; ".join(viol[:5]))
    else: add("OK", art["id"], art["producer"], "%d invariants.json, all zero violations" % len(files))

def check_cost_model(art):
    files = globbed(art["path"])
    if not files: return absent(art)
    rows = list(csv.reader(open(files[0], newline="")))
    if len(rows) < 2: return add("INVALID", art["id"], "M3", "cost_model.csv has no data rows")
    head = [h.lower() for h in rows[0]]
    sc = next((i for i, h in enumerate(head) if "source" in h or "quote" in h), None)
    uc = next((i for i, h in enumerate(head) if "unit" in h), None)
    if sc is None: return add("INVALID", art["id"], "M3", "no source/quote column")
    nosrc = [r[0] for r in rows[1:] if len(r) <= sc or not r[sc].strip()]
    tbd = [r[0] for r in rows[1:] if uc is not None and len(r) > uc and r[uc].strip().upper() in ("", "TBD")]
    if nosrc: add("INVALID", art["id"], "M3", "lines without quote/ASSUMPTION label: %s" % ", ".join(nosrc))
    elif tbd: add("WARN", art["id"], "M3", "unit cost still TBD: %s" % ", ".join(tbd))
    else: add("OK", art["id"], "M3", "%d lines, all sourced" % (len(rows) - 1))

def check_status_fresh(art):
    f = P(art["path"])
    if not os.path.isfile(f): return absent(art)
    m = re.search(r"^updated:\s*(\d{4}-\d{2}-\d{2})", open(f).read(), re.M)
    if not m: return add("INVALID", art["id"], art["producer"], "first line must be 'updated: YYYY-MM-DD'")
    age = (TODAY - dt.date.fromisoformat(m.group(1))).days
    add("WARN" if age > 2 else "OK", art["id"], art["producer"], "status updated %d day(s) ago" % age)

for art in C["artifacts"]:
    chk = art["check"]
    if chk == "arms_matrix": check_arms_matrix(art)
    elif chk.startswith("json_schema:"): check_json_schema(art, chk.split(":", 1)[1])
    elif chk == "params_keys": check_params_keys(art)
    elif chk == "invariants_clean": check_invariants_clean(art)
    elif chk == "cost_model": check_cost_model(art)
    elif chk == "status_fresh": check_status_fresh(art)
    else:  # exists / nonempty
        fs = globbed(art["path"])
        if fs and (chk == "exists" or any(os.path.getsize(f) > 0 for f in fs)): add("OK", art["id"], art["producer"], art["path"])
        else: absent(art)

# ------------------------------------------------------------------ cross-member rules (AGENTS non-negotiables)
def load_runs():
    out = {}
    for f in glob.glob(P("results", "runs", "*", "*", "*", "kpis.json")):
        p = f.split(os.sep); arm, seed, sc = p[-2], p[-3], p[-4]
        try: out[(sc, seed, arm)] = json.load(open(f))
        except Exception: pass
    return out
RUNS = load_runs()

# rule 1: same route + same SUMO seed for every arm; arm names canonical
by_cell = {}
for (sc, sd, arm), k in RUNS.items():
    if arm not in C["arms"]: add("FAIL", "arm-names", "ALL", "results/runs/%s/%s/%s is not a canonical arm id (see contracts.yaml arms)" % (sc, sd, arm))
    if str(k.get("seed")) != sd: add("FAIL", "seed-match", C["arms"].get(arm, {}).get("producer", "ALL"), "%s/%s/%s: kpis seed=%s but directory seed=%s" % (sc, sd, arm, k.get("seed"), sd))
    by_cell.setdefault((sc, sd), {})[arm] = k
for (sc, sd), arms in by_cell.items():
    routes = {a: k.get("route") for a, k in arms.items() if k.get("route")}
    if len(set(routes.values())) > 1:
        add("FAIL", "same-route", "ALL", "%s/%s: arms used different route files %s (AGENTS rule 1)" % (sc, sd, sorted(set(routes.values()))))
if not any(r["level"] == "FAIL" and r["area"] in ("same-route", "seed-match", "arm-names") for r in R) and RUNS:
    add("OK", "same-inputs", "ALL", "every run: canonical arm, seed matches directory, one route file per (scenario, seed)")

# paired seeds: every arm present for a scenario must cover the same seed set (needed for paired CIs)
seedsets = {}
for (sc, sd, arm) in RUNS: seedsets.setdefault((sc, arm), set()).add(sd)
for sc in sorted({s for s, _ in seedsets}):
    sets = {a: v for (s, a), v in seedsets.items() if s == sc}
    if len({frozenset(v) for v in sets.values()}) > 1 and TODAY >= gate_date("G2"):
        add("WARN", "paired-seeds", "ALL", "%s: arms cover different seed sets %s - paired CIs need identical seeds" % (sc, {a: len(v) for a, v in sets.items()}))

# stale provenance vs lock
LOCK_F = P("shared", "LOCK.json")
LOCK = json.load(open(LOCK_F)) if os.path.isfile(LOCK_F) else None
cur_sha = provenance.params_sha()
if LOCK:
    stale = [("/".join(k)) for k, v in RUNS.items() if v.get("params_sha") not in (None, LOCK["params_sha"])]
    if stale: add("STALE", "stale-runs", "ALL", "%d run(s) made with a params_sha different from the lock (%s), e.g. %s -> re-run (AGENTS rule 7)" % (len(stale), LOCK["params_sha"], ", ".join(stale[:3])))
    mism = [f for f, h in LOCK["files"].items() if not os.path.isfile(P(f)) or hashlib.sha256(open(P(f), "rb").read()).hexdigest() != h]
    if cur_sha != LOCK["params_sha"] and "configs/params.yaml" not in mism: mism.append("configs/params.yaml")
    if mism: add("FAIL", "lock", "ALL", "LOCK MISMATCH after freeze: %s. Needs an accepted shared/CHANGES.md entry + full re-run + `make lock`" % ", ".join(mism))
    else: add("OK", "lock", "ALL", "frozen files unchanged since %s" % LOCK["locked_utc"][:10])
elif TODAY > gate_date("G1"):
    add("WARN", "lock", "M1", "no shared/LOCK.json after Gate 1: run `make lock` once thresholds and protocol are agreed")

# sanity gate: oversat must separate controllers (smoke test lesson)
by_arm = {}
for (sc, sd, arm), k in RUNS.items():
    if sc == "oversat" and k.get("throughput_veh_h") is not None: by_arm.setdefault(arm, []).append(k["throughput_veh_h"])
if len(by_arm) >= 2:
    means = [sum(v) / len(v) for v in by_arm.values()]
    if (max(means) - min(means)) / max(means) < 0.005:
        add("WARN", "oversat", "M1", "oversat throughput identical across arms (%.0f veh/h): demand is not above capacity - recalibrate (docs/05 sanity gate 4)" % max(means))
for (sc, sd, arm), k in RUNS.items():
    if k.get("n_measured") and k.get("n_unfinished", 0) / k["n_measured"] > 0.05 and sc != "oversat":
        add("WARN", "unfinished", C["arms"].get(arm, {}).get("producer", "ALL"), "%s/%s/%s: %d/%d measured vehicles unfinished (gridlock or bug?)" % (sc, sd, arm, k["n_unfinished"], k["n_measured"])); break

# leak guard: M2 code must not touch test seeds before Gate 2
if TODAY <= gate_date("G2"):
    hits = []
    for f in glob.glob(P("member2_rl", "**", "*.py"), recursive=True):
        if re.search(r"\b1000[0-9]{2}\b|split\s*=\s*['\"]test['\"]|--split\s+test", open(f).read()): hits.append(rel(f))
    if hits: add("WARN", "test-seed-leak", "M2", "references to test seeds/split in %s before Gate 2 (docs/05: never evaluate or tune on test)" % ", ".join(hits))
# params vs demand_gen.py seed ranges
dg = P("member1_sim_shield", "sumo_env", "demand_gen.py")
if os.path.isfile(dg):
    m = re.search(r'"train": range\((\d+), (\d+)\), "val": range\((\d+), (\d+)\), "test": range\((\d+), (\d+)\)', open(dg).read())
    if m:
        a = [int(x) for x in m.groups()]; got = {"train": [a[0], a[1] - 1], "validation": [a[2], a[3] - 1], "test": [a[4], a[5] - 1]}
        want = {k: list(PARAMS["seeds"][k]) for k in got}
        if got != want: add("FAIL", "seed-ranges", "M1", "demand_gen.py leak-guard ranges %s != params.yaml %s" % (got, want))
        else: add("OK", "seed-ranges", "M1", "demand_gen.py leak guard matches params.yaml")

# I-6 submission lint: numbers must be traceable
CLAIM = re.compile(r"\d\s?(%|ms\b|s\b|min\b|g/veh|veh/h|x\b)")
TAG = re.compile(r"\[src:([^\]\s#]+)[^\]]*\]|\[ASSUMPTION[^\]]*\]|\[SIMULATED[^\]]*\]", re.I)
untagged, badsrc, nclaims = [], [], 0
for f in glob.glob(P("member3_web_writing", "submission", "*.md")):
    if os.path.basename(f) == "REQUIREMENTS.md": continue
    fence = False
    for n, line in enumerate(open(f, encoding="utf-8"), 1):
        if line.strip().startswith("```"): fence = not fence; continue
        if fence or line.lstrip().startswith("#") or re.match(r"^\s*\|[\s:|-]+\|\s*$", line): continue
        for m in re.finditer(r"\[src:([^\]\s#]+)", line):
            if not os.path.exists(P(m.group(1))): badsrc.append("%s:%d -> %s" % (os.path.basename(f), n, m.group(1)))
        if CLAIM.search(line):
            nclaims += 1
            if not TAG.search(line): untagged.append("%s:%d" % (os.path.basename(f), n))
if badsrc: add("INVALID", "claims-src", "M3", "[src:] points to a missing file: %s" % "; ".join(badsrc[:4]))
if untagged:
    lvl = "INVALID" if TODAY >= gate_date("FREEZE") else "WARN"
    add(lvl, "claims-tags", "M3", "%d numeric line(s) without [src:]/[ASSUMPTION]/[SIMULATED], e.g. %s" % (len(untagged), ", ".join(untagged[:5])))
elif nclaims and not badsrc: add("OK", "claims-tags", "M3", "%d numeric lines, all tagged" % nclaims)

# CHANGES.md format
ch = P("shared", "CHANGES.md")
if os.path.isfile(ch):
    txt = open(ch, encoding="utf-8").read()
    for blk in re.split(r"(?m)^## ", txt)[1:]:
        if not blk.startswith("RFC-"): continue
        if re.search(r"status:\s*accepted", blk) and not all(x in (re.search(r"approved:(.*)", blk) or [None, ""])[1] for x in ("M1", "M2", "M3")):
            add("FAIL", "changes", "ALL", "%s is 'accepted' without approved: M1 M2 M3" % blk.split()[0])

# structure
for must in ["MAIN_PROMPT.md", "AGENTS.md", "shared/INTERFACES.md", "shared/contracts.yaml", "configs/params.yaml",
             "member1_sim_shield/PROMPT.md", "member2_rl/PROMPT.md", "member3_web_writing/PROMPT.md", "skills/wfeo-align/SKILL.md"]:
    if not os.path.isfile(P(must)): add("FAIL", "structure", "ALL", "missing %s" % must)

# ownership (needs git)
if A.who:
    try:
        subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--git-dir"], stderr=subprocess.DEVNULL)
        changed = set(subprocess.check_output(["git", "-C", ROOT, "diff", "--name-only", A.since], stderr=subprocess.DEVNULL).decode().split())
        changed |= set(subprocess.check_output(["git", "-C", ROOT, "ls-files", "--others", "--exclude-standard"]).decode().split())
        own = C["ownership"]; mine, shared = own[A.who], own["shared_needs_changes_entry"]
        hit = lambda f, pats: any(fnmatch.fnmatch(f, p) for p in pats)
        has_entry = "shared/CHANGES.md" in changed
        foreign = [f for f in sorted(changed) if not hit(f, mine) and not hit(f, shared) and f != "shared/CHANGES.md"
                   and any(hit(f, own[m]) for m in own if m in ("M1", "M2", "M3") and m != A.who)]
        needs = [f for f in sorted(changed) if hit(f, shared) and not hit(f, mine)]
        if foreign: add("FAIL", "ownership", A.who, "%s changed files owned by someone else: %s" % (A.who, ", ".join(foreign[:6])))
        if needs and not has_entry: add("FAIL", "ownership", A.who, "shared files changed without a shared/CHANGES.md entry: %s" % ", ".join(needs[:6]))
        if not foreign and not (needs and not has_entry): add("OK", "ownership", A.who, "%d changed file(s), all within %s's folders" % (len(changed), A.who))
    except Exception:
        add("WARN", "ownership", A.who, "not a git repo (or git missing): run `git init` on Day 0 so ownership and git_hash provenance work")

# ------------------------------------------------------------------ lock writer
if A.write_lock:
    files = {f: hashlib.sha256(open(P(f), "rb").read()).hexdigest() for f in C["lock"]["files"]}
    new = dict(params_sha=cur_sha, files=files, locked_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), git_hash=provenance.git_hash())
    if LOCK and (LOCK["files"] != files or LOCK["params_sha"] != cur_sha):
        ok = False
        if os.path.isfile(ch):
            last = [b for b in re.split(r"(?m)^## ", open(ch, encoding="utf-8").read())[1:] if b.startswith("RFC-")]
            if last: b = last[-1]; ok = bool(re.search(r"status:\s*accepted", b) and re.search(r"rerun:\s*all arms", b, re.I) and all(x in (re.search(r"approved:(.*)", b) or [None, ""])[1] for x in ("M1", "M2", "M3")))
        if not ok:
            print("REFUSED: frozen files changed. Add an accepted RFC to shared/CHANGES.md (approved: M1 M2 M3, rerun: all arms), re-run all arms, then `make lock`."); sys.exit(2)
    json.dump(new, open(LOCK_F, "w"), indent=2); print("wrote shared/LOCK.json  params_sha=%s" % cur_sha); sys.exit(0)

# ------------------------------------------------------------------ report
ORDER = ["FAIL", "STALE", "INVALID", "MISSING", "DUE", "WARN", "PENDING", "OK"]
if A.json:
    print(json.dumps(R, indent=2, default=str)); bad = [r for r in R if r["level"] in ("FAIL", "STALE", "INVALID")]
    sys.exit(1 if bad or (A.strict and any(r["level"] in ("MISSING", "DUE", "WARN") for r in R)) else 0)
print("GreenWave alignment check - today %s (UTC)   next gate: %s" % (TODAY, next((("%s %s" % (g, d)) for g, d in sorted(C["gates"].items(), key=lambda kv: str(kv[1])) if gate_date(g) >= TODAY), "none")))
counts = {}
for r in R: counts[r["level"]] = counts.get(r["level"], 0) + 1
print("  " + "  ".join("%s=%d" % (l, counts[l]) for l in ORDER if l in counts) + "\n")
for lvl in ORDER:
    rows = [r for r in R if r["level"] == lvl]
    if not rows or lvl == "OK": continue
    print("[%s]" % lvl)
    for r in sorted(rows, key=lambda r: (r["owner"], r["area"])): print("  %-4s %-16s %s" % (r["owner"], r["area"], r["msg"]))
    print()
ok = [r for r in R if r["level"] == "OK"]
print("[OK] %d checks: %s" % (len(ok), ", ".join(sorted({r["area"] for r in ok}))))
bad = [r for r in R if r["level"] in ("FAIL", "STALE", "INVALID")]
soft = [r for r in R if r["level"] in ("MISSING", "DUE", "WARN")]
sys.exit(1 if bad or (A.strict and soft) else 0)
