# GreenWave Edge

**A low-cost, edge-deployable adaptive signal controller that retrofits existing fixed-time junctions — with verified-safe ambulance priority, graceful degradation under sensor faults, and a fairness audit — proven in SUMO simulation, costed for a real city, and scaled 2×2 → 4×4 without retraining.**

Submission for the **WFEO 2027 Challenge 3**. Single round, deadline **Sat 12 Dec 2026 23:59 UTC** (internal freeze Thu 10 Dec, upload Fri 11 Dec).

![Python](https://img.shields.io/badge/Python-3.15-3776AB?logo=python&logoColor=white)
![SUMO](https://img.shields.io/badge/SUMO-1.28-2F4F4F)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15%20%2BCPU-EE4C2C?logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-1.23-005B94)
![pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/license-none-lightgrey)

---

## Table of contents

1. [Overview](#1-overview)
2. [Key features](#2-key-features)
3. [Tech stack & architecture](#3-tech-stack--architecture)
4. [Repository structure](#4-repository-structure)
5. [Getting started](#5-getting-started)
6. [Configuration & environment variables](#6-configuration--environment-variables)
7. [Usage & code navigation guide](#7-usage--code-navigation-guide)
8. [Testing & deployment](#8-testing--deployment)
9. [Troubleshooting / known limitations](#9-troubleshooting--known-limitations)
10. [Contributing & license](#10-contributing--license)

---

## 1. Overview

GreenWave Edge is an **assured-AI traffic-signal controller** designed for cities with a limited budget and unreliable connectivity. Instead of replacing existing infrastructure, it **retrofits** fixed-time junctions with a low-cost edge box that:

- runs a reinforcement-learning (PPO) policy — or a MaxPressure / fixed-time fallback — behind a **safety shield** that can never command an illegal phase;
- gives **verified-safe emergency-vehicle (ambulance) priority (EVP)**;
- **degrades gracefully** through input-health tiers (PPO → MaxPressure → fixed plan) when sensors or the dispatch link fail;
- is **audited for equity** (per-approach and per-mode wait, worst-approach wait, person-weighted delay);
- **transfers zero-shot from a 2×2 to a 4×4 grid** because one shared per-junction encoder drives every junction.

The RL policy is one component, not the whole story. If PPO does not beat MaxPressure, the honest headline is the deployable core (MaxPressure + EVP + tiers). **Everything here is simulated** and labelled as such; no real hardware or field data is used.

**Target users:** WFEO judges/evaluators, and — as the deployment story — municipal traffic engineers and integrators who need an affordable, auditable retrofit.

### The one product (what every piece points to)

| Arm | Controller | Purpose |
|---|---|---|
| `A0_fixed` | Fixed-time (green tuned on validation) | Legacy baseline |
| `A1_actuated` | SUMO actuated | Free adaptive baseline |
| `A1_actuated_degraded_40` | Actuated with 40 %-accurate loop detectors | Graceful degradation under sensor wear |
| `A2_maxpressure` | MaxPressure | Strong rule baseline |
| `A3_ppo` | PPO only | RL contribution |
| `A4_fixed_evp` / `A5_maxpressure_evp` | A0 + EVP / A2 + EVP | Isolate the EVP effect |
| `A6_ppo_evp` | PPO + EVP | **Headline** proposed system |
| `A7_faults_tiers_on` / `A7_faults_tiers_off` | A6 under injected faults | Value of the assurance layer |

Scenarios: `normal_peak`, `tidal_surge`, `multi_emergency`, `oversat` (test) + OOD `ood_heavy_turns`, `grid4x4`. Seeds are disjoint by design: **train 0–8999, validation 9000–9004, test 100000–100009**.

---

## 2. Key features

**Simulation & evaluation (M1)**
- Reproducible SUMO network generation (`make_net.sh`, `netgenerate`) for 2×2, actuated 2×2 and 4×4 grids, plus a hand-built "organic" 2×2 layout with buildings.
- Seeded demand generator with a **leak guard** enforcing disjoint train/val/test seed ranges (`demand_gen.py`).
- Rule-based controllers: fixed-time, actuated, degraded-actuated (40 % sensor accuracy), and MaxPressure (`run_baseline.py`).
- **Single KPI source** (`metrics.py`): avg / p95 / max wait, person-weighted wait, worst-approach wait, depart delay, ambulance time-loss & stops-at-red on fixed 2-junction corridors, throughput, CO₂ per veh-km, unfinished count, plus per-approach/per-mode equity breakdowns.
- **Paired bootstrap CIs** (10 000 resamples) and win-rates for arm-vs-reference comparison.
- Reproducible run provenance: every `kpis.json` carries `params_sha`, `git_hash`, `sensing`, `net_sha256` and a 16-hex `run_hash`.

**Safety shield & assurance (M1)**
- **EVP** with ETA-based triggering, per-junction request queue, corridor pre-requests, hold cap, starvation cap and abuse limits (`shield/evp.py`).
- **Invariant checker I1–I8** over the audit log — zero violations required or the run is invalid (`shield/invariants.py`).
- **Tier supervisor** `T0_PPO → T1_MAXPRESSURE → T2_FIXED` with hysteresis and min-dwell, triggered by *input health* only (`shield/tier_supervisor.py`).
- **Noisy sensing model** (lane-area detectors, 5 % miss, queue noise, 1-step latency, probabilistic ambulance detection) with a strict `policy` / `shield_only` split (`shield/sensing.py`).
- **Fault injector** (dropout, freeze, bias, camera loss, controller crash, link loss) driven by reproducible YAML scenarios (`shield/faults.py`).

**RL policy (M2)**
- Custom **PPO** with one shared per-junction MLP encoder (junction-count agnostic) and a mean-embedding critic (`rl_engine/ppo.py`).
- SUMO + shield environment exposing a 20-feature per-junction observation and the R2 ambulance-aware reward (`rl_engine/env_wrapper.py`).
- Validation-only checkpoint selection, resumable training, ONNX export and an **edge-latency benchmark** (`train_ppo.py`, `export_policy.py`).

**Integration, reproducibility & outputs**
- **Alignment contract** (`shared/INTERFACES.md` + `shared/contracts.yaml`) with a machine checker (`make align`) covering handoffs, ownership, lock/stale detection, leak guards and KPI provenance.
- **Replay & geometry export** (1 Hz `replay.json.gz`, `network_geometry.json`, `results/replays/index.json`) for the dashboard.
- **Benchmark & showcase scripts** comparing all arms (and sealed v1.1 / v2 bundles) on identical inputs, plus chart and MP4 renderers.

---

## 3. Tech stack & architecture

### Languages, frameworks and libraries

| Layer | Technology |
|---|---|
| Language | Python 3.15 (developed against the `.venv` in this workspace) |
| Traffic micro-simulation | **SUMO 1.28** (`eclipse-sumo`, `traci`, `sumolib`, `sumo-data`) |
| RL / numerics | **PyTorch 2.15 (CPU)**, `numpy`, `pandas` |
| Policy interchange | **ONNX** (`onnx`, opset 17) |
| Config / data | `PyYAML`, `jsonschema` (schema validation) |
| Testing | `pytest` |
| Charts / video | `matplotlib`, `Pillow` (FFmpeg for MP4 export) |
| Build/run | `make` (Makefile), PowerShell/bash shell |
| Database | **None** — all state is files under `results/` |
| Web framework | **None in the core**; the M3 dashboard (`member3_web_writing/web_dashboard/`) is a planned static page (currently empty) |

### Architecture (data flow)

```mermaid
flowchart LR
    subgraph Edge["Edge box (per junction cluster)"]
        CAM["Cameras / loop detectors"] --> SENS["SensingModel<br/>noisy lane counts, queue, ambulance prob."]
        SENS -->|"policy half (no ambulance id)"| POL["Controller<br/>PPO MLP | MaxPressure | Fixed plan"]
        SENS -->|"shield_only half"| SH["Safety Shield<br/>EVP + I1–I8 invariants"]
        POL --> SH
        SH -->|"legal phase only"| TLS["Signal controller<br/>(hardware conflict monitor stays authoritative)"]
        SH --> AUD["Audit log / operator console<br/>tier badge, manual override"]
    end
    TLS --> SIM["SUMO simulation (TraCI)"]
    SIM --> MET["metrics.py (single KPI source)"]
    MET --> RUN["results/runs/&lt;scenario&gt;/&lt;seed&gt;/&lt;arm&gt;/<br/>tripinfo.xml, kpis.json, invariants.json, audit.log, replay.json.gz"]
    RUN --> TAB["make_tables.py → results/tables/summary.* , equity.*"]
    RUN --> REP["replay_recorder → results/replays/index.json + network_geometry.json"]
    TAB --> DASH["M3 dashboard + written submission"]
    REP --> DASH
```

The three members work in parallel and integrate through **seven contracts** (`shared/INTERFACES.md`): I-1 sensing, I-2 shield, I-3 tier supervisor / policy callable, I-3b ONNX export, I-4 run directory + KPIs, I-5 replays/geometry, I-6 numbers into writing, I-7 change control.

---

## 4. Repository structure

```
.
├── AGENTS.md                     # Agent operating rules (read MAIN_PROMPT.md first)
├── MAIN_PROMPT.md                # One prompt for all three members; the non-negotiable rules
├── README.md                     # This file
├── Makefile                      # net / demand / baseline / tables / test / align / lock / sumo-demo
├── requirements.txt              # Pinned runtime deps (RL stack commented until Day-1 smoke test)
├── pytest.ini                    # pythonpath + testpaths for member1/member2 tests
├── .gitignore
│
├── configs/                      # Single source of truth for numbers
│   ├── params.yaml               #   signal/sim/seeds/sensing/evp/tiers + frozen hypotheses
│   └── experiment.yaml           #   physics, collisions, eval, EVP, training (feeds run_hash)
│
├── shared/                       # Cross-member contract (edit only via shared/CHANGES.md)
│   ├── INTERFACES.md             #   Human-readable contract I-1..I-7
│   ├── contracts.yaml            #   Machine-readable twin (paths, owners, due dates, checks)
│   ├── CHANGES.md                #   RFC change requests
│   ├── config.py                 #   load_experiment / run_hash / code_hash (S0 provenance)
│   ├── provenance.py             #   params_sha() / git_hash() — the single implementation
│   ├── telemetry_schema.json     #   replay.json.gz schema
│   ├── network_geometry.json     #   exported geometry (I-5)
│   ├── network_geometry.schema.json
│   ├── replay_index.schema.json
│   ├── LOCK.json                 # frozen hashes written by `make lock` (Gate 1)
│   └── status/                   # M1.md / M2.md / M3.md (<=10 lines, updated: YYYY-MM-DD)
│
├── member1_sim_shield/           # M1 — simulation, evaluation harness, shield
│   ├── PROMPT.md  PLAN_SUMO_EVAL.md
│   ├── sumo_env/
│   │   ├── make_net.sh           #   netgenerate 2x2 / actuated / 4x4
│   │   ├── demand_gen.py         #   seeded demand + leak guard
│   │   ├── run_baseline.py       #   fixed / actuated / degraded / maxpressure
│   │   ├── run_all_baselines.py  #   parallel, resumable baseline matrix
│   │   ├── run_evp_ablations.py  #   A4_fixed_evp / A5_maxpressure_evp
│   │   ├── metrics.py            #   KPI single source + paired bootstrap
│   │   ├── make_tables.py        #   aggregate kpis.json → results/tables/*
│   │   ├── replay_recorder.py    #   1 Hz replay + geometry + stops-at-red
│   │   ├── build_organic_map.py  #   build the "organic" 2x2 layout
│   │   ├── build_organic_actuated.py
│   │   ├── build_visuals.py
│   │   ├── grid2x2.net.xml grid2x2_actuated.net.xml grid4x4.net.xml
│   │   ├── organic/              #   organic2x2.net.xml/.sumocfg, nodes/edges/buildings, routes
│   │   ├── visuals/  vtypes.add.xml
│   ├── shield/
│   │   ├── sensing.py            #   I-1 noisy sensing (policy / shield_only split)
│   │   ├── evp.py                #   I-2 Shield.filter + EVP
│   │   ├── invariants.py         #   I1–I8 checker
│   │   ├── tier_supervisor.py    #   I-3 T0/T1/T2
│   │   └── faults.py             #   fault injector
│   ├── tests/                    #   test_invariants / test_metrics_replay / test_sensing_faults_smoke
│   └── skills/wfeo-sumo/
│
├── member2_rl/                   # M2 — RL policy
│   ├── PROMPT.md  PLAN_RL.md
│   ├── rl_engine/
│   │   ├── env_wrapper.py        #   SUMO + shield env (20-feature obs, R2 reward)
│   │   ├── ppo.py                #   PPO + shared encoder + ONNX export
│   │   ├── train_ppo.py          #   validation-selected, resumable training
│   │   ├── evaluate.py           #   run A3_ppo / A6_ppo_evp into the standard run dir
│   │   ├── export_policy.py      #   policy.onnx + policy_meta.json + latency.json
│   │   ├── run_rl_pipeline.py    #   unattended smoke → finetune → 80-cell eval
│   │   ├── run_rl_full.py        #   staged full pipeline (finetune/export/gate/eval)
│   │   └── models/               #   best.pt, policy.onnx, policy_meta.json
│   ├── tests/                    #   test_config / test_env / test_ppo
│   └── skills/wfeo-rl/
│
├── member3_web_writing/          # M3 — web dashboard, writing, video (currently scaffolding)
│   ├── PROMPT.md  PLAN_WEB.md  PLAN_SUBMISSION.md
│   ├── web_dashboard/            #   static replay dashboard (planned)
│   ├── submission/               #   technical_design.md, feasibility_study.md, cost_model.csv, video/
│   └── skills/wfeo-web/  skills/wfeo-submission/
│
├── skills/wfeo-align/            # Root alignment skill
│   ├── SKILL.md                  #   handoff / RFC / gate / integration procedure
│   └── scripts/align_check.py    #   `make align` implementation
│
├── scripts/                      # Benchmark, export and showcase utilities
│   ├── benchmark_grid2x2_all_arms.py   # all arms + sealed v1.1/v2 on identical inputs
│   ├── benchmark_greenwave_v1_1.py
│   ├── env_wrapper_greenwave_v1_1.py
│   ├── export_sumo_mp4.py              # side-by-side comparison clips (FFmpeg)
│   ├── export_website_showcase.py
│   └── generate_v2_charts.py
│
├── results/                      # All outputs (written only by the producer named in contracts.yaml)
│   ├── runs/<scenario>/<seed>/<arm>/   # tripinfo.xml, kpis.json, invariants.json, audit.log, replay.json.gz
│   ├── routes/                   # generated .rou.xml (git-ignored)
│   ├── tables/                   # summary.{csv,md}, equity.{csv,md}, latency.json
│   ├── replays/index.json        # the only way the viewer finds replays
│   ├── charts/                   #   generated charts (figures/ produced by members as m1_* / m2_*)
│   └── benchmark_*.csv / *.log
│
├── website_assets/videos/        # rendered showcase clips
│
├── audit_len.py  verify_net.py   # root-level net inspection utilities
└── test_env_step.py  test_v2_gui.py  test_v2_gui2.py   # root-level dev/scratch harnesses
```

---

## 5. Getting started

### Prerequisites

- **Python 3.15** (the workspace `.venv` is Python 3.15.2). A 64-bit OS is recommended; the SUMO wheels are platform-specific.
- **SUMO 1.28** — installed automatically by `pip install eclipse-sumo` (provides `sumo`, `netgenerate`, `traci`, `sumolib`).
- **A C toolchain is not required** (PyTorch is the `+cpu` wheel).
- `make` (optional — every `make` target is a thin wrapper over a `python3` command you can run directly).
- FFmpeg + Pillow only if you want to render the MP4 showcase clips.
- A git repository is expected on Day 0 so `git_hash` provenance and `make align AS=...` ownership checks work.

### Installation

```powershell
# 1. Clone
git clone <this-repo-url>
cd wfeo-traffic-agent-kit-v4

# 2. Create and activate a virtual environment (Python 3.15)
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) install the RL stack, run the Day-1 smoke test, THEN pin exact versions:
pip install torch onnx            # already present in this workspace's .venv
# sumo-rl / stable-baselines3 / supersuit / pettingzoo / gymnasium are intentionally
# left commented in requirements.txt — this project uses a custom PPO, not SB3.

# 5. Sanity check the toolchain
python -c "import sumo, traci, numpy, pandas, yaml, jsonschema; print('ok')"
```

> The Makefile derives `SUMO_HOME` from the installed `sumo` package and prepends `shared/`, `member1_sim_shield/`, `member2_rl/` and SUMO's `tools/` to `PYTHONPATH`. If you run the Python scripts directly (not via `make`), set `PYTHONPATH` yourself or rely on the `sys.path` inserts each script performs.

---

## 6. Configuration & environment variables

All configuration lives in `configs/params.yaml` (the single source of truth for numbers) and `configs/experiment.yaml` (physics, collisions, eval, EVP, training — folded into `run_hash`). There is **no `.env.example`**; the variables below are read directly from the process environment via `os.environ`.

| Variable | Required | Default | Controls |
|---|---|---|---|
| `SUMO_HOME` | Optional | Auto-derived from the `sumo` package (`sumo.SUMO_HOME`) | Location of the SUMO install; used by the Makefile and `replay_recorder.py` to find `tools/` and binaries. `run_all_baselines.py` falls back to `C:\Program Files (x86)\SUMO`. |
| `SUMO_BIN_sumo` (or `SUMO_BIN_<NAME>`) | Optional | `sumo` on `PATH`, then the wheel's `bin/` | Explicit path to the `sumo` executable (`env_wrapper.sumo_bin()`). |
| `PYTHONPATH` | Required for `make` | Set by the Makefile | Adds `shared/`, `member1_sim_shield/`, `member2_rl/` and SUMO `tools/` so `shield.*`, `rl_engine.*`, `metrics`, `provenance` import cleanly. |
| `CUDA_VISIBLE_DEVICES` | Optional | `""` (set by run scripts) | Forces CPU-only execution; set before heavy imports to avoid GPU allocation. |
| `MPLBACKEND` | Optional | `Agg` (set by run scripts) | Headless matplotlib backend so no GUI backend is allocated. |
| `MEMBER1_BUNDLE` | Optional | `C:\Users\REACTOR\Downloads\greenwave-v1.1-s4b-ep10` | Path to the sealed GreenWave v1.1 deploy bundle used by `scripts/benchmark_grid2x2_all_arms.py` and the export scripts. |
| `MEMBER2_V2_BUNDLE` | Optional | `...\greenwave_v2_rung1_5_ep10_deploy\greenwave_v2_rung1_5_ep10_deploy` | Path to the sealed GreenWave v2 deploy bundle. |
| `V2_PYTHON` | Optional | Current interpreter (`sys.executable`) | Interpreter used to run the v2 bundle (which ships no venv of its own). |

Key `configs/params.yaml` sections: `signal` (yellow 3 s, min_green 10 s, max_green 60 s, decision_dt 5 s, fixed_green 25 s), `sim` (horizon 3600 s, hard end 7200 s, measure 300–3300 s), `seeds`, `sensing`, `evp`, `tiers`, and `hypotheses_frozen_on`.

---

## 7. Usage & code navigation guide

### Common commands

Run from the repository root. `make` targets wrap the underlying `python3` calls (shown in comments).

```powershell
# --- M1: build network, demand, baselines, tables ---
make net                       # bash member1_sim_shield/sumo_env/make_net.sh
make demand                    # generate results/routes/<scenario>_<seed>.rou.xml (test seeds)
make baseline                  # run A0/A1/A1_degraded/A2 across scenarios x seeds (parallel)
make tables                    # python member1_sim_shield/sumo_env/make_tables.py A0_fixed
make sumo-demo                 # sumo-gui -c member1_sim_shield/sumo_env/organic/organic2x2.sumocfg

# --- M2: train / evaluate / export the policy ---
.\.venv\Scripts\python.exe member2_rl\rl_engine\train_ppo.py --episodes 60 --seed 0
.\.venv\Scripts\python.exe member2_rl\rl_engine\export_policy.py
.\.venv\Scripts\python.exe member2_rl\rl_engine\evaluate.py --routes "results/routes/*_1000*.rou.xml" --arm A6_ppo_evp
.\.venv\Scripts\python.exe member2_rl\rl_engine\run_rl_pipeline.py     # unattended smoke→finetune→eval

# --- Alignment / change control ---
make align                     # report only; exit 0 unless a due artifact is broken
make align AS=M2               # also check M2 did not edit files it does not own (needs git)
make align-strict              # exit 1 on any WARN/MISSING/INVALID (Gate 3 & Freeze)
make lock                      # record KPI/params/schema hashes in shared/LOCK.json (Gate 1)

# --- Tests ---
make test                      # python -m pytest -q
```

### Direct script usage (without `make`)

```powershell
# Generate one demand file (leak guard enforces the split)
python member1_sim_shield\sumo_env\demand_gen.py --scenario normal_peak --seed 100000 --split test --out results\routes\normal_peak_100000.rou.xml

# Run one baseline arm
python member1_sim_shield\sumo_env\run_baseline.py --net member1_sim_shield\sumo_env\organic\organic2x2.net.xml --route results\routes\normal_peak_100000.rou.xml --controller maxpressure --seed 100000 --out results\runs\normal_peak\100000\A2_maxpressure

# Compute KPIs for one tripinfo (prints JSON)
python member1_sim_shield\sumo_env\metrics.py results\runs\normal_peak\100000\A2_maxpressure\tripinfo.xml

# Aggregate all runs into results/tables/summary.{csv,md} + equity.{csv,md}
python member1_sim_shield\sumo_env\make_tables.py A0_fixed
```

### Example: run directory layout (contract I-4)

```
results/runs/<scenario>/<seed>/<arm>/
    tripinfo.xml     # SUMO tripinfo (write-unfinished=true)
    kpis.json        # metrics.kpis(...) + controller, seed, route, params_sha, git_hash, sensing, run_hash
    invariants.json  # {"violations": 0, "checked": ["I1".."I8"], "by_rule": {...}}
    audit.log        # shield / EVP / tier lines (JSONL, one object per decision tick)
    collisions.json  # per-collision classification (avoidable / physics / touch)
    replay.json.gz   # only for runs listed in results/replays/index.json
```

### Developer navigation guide — where to make common changes

| I want to… | Go to |
|---|---|
| Change signal timings, seeds, sensing or EVP constants | `configs/params.yaml` (a **shared change** — needs a `shared/CHANGES.md` RFC + full re-run + `make lock`) |
| Change physics / collision / reward / training hyper-parameters | `configs/experiment.yaml` (folded into `run_hash`) |
| Add or change a KPI definition | `member1_sim_shield/sumo_env/metrics.py` **only** (locked file) |
| Add a new baseline controller | `member1_sim_shield/sumo_env/run_baseline.py` (add a class + a `--controller` choice) |
| Change demand patterns / scenarios | `member1_sim_shield/sumo_env/demand_gen.py` (keep the leak-guard ranges in sync with `params.yaml`) |
| Change the safety shield / EVP logic | `member1_sim_shield/shield/evp.py` (invariants in `shield/invariants.py`) |
| Change sensing noise / observation layout | `member1_sim_shield/shield/sensing.py` (`FEATURE_ORDER` / `OBS_ORDER` are the contract) |
| Change tier triggers | `member1_sim_shield/shield/tier_supervisor.py` (do **not** add KPI-degradation triggers) |
| Change the RL environment / reward | `member2_rl/rl_engine/env_wrapper.py` |
| Change the PPO algorithm / network | `member2_rl/rl_engine/ppo.py` |
| Change training loop / checkpoint selection | `member2_rl/rl_engine/train_ppo.py` |
| Export the policy to ONNX / benchmark latency | `member2_rl/rl_engine/export_policy.py` |
| Add a handoff or change an interface | `shared/INTERFACES.md` + `shared/contracts.yaml` (via `shared/CHANGES.md` RFC) |
| Change what `make align` checks | `skills/wfeo-align/scripts/align_check.py` + `shared/contracts.yaml` |

---

## 8. Testing & deployment

### Tests

The suite is `pytest`, configured in `pytest.ini` (`pythonpath = member1_sim_shield member2_rl`, `testpaths = member1_sim_shield/tests member2_rl/tests`).

```powershell
make test                                   # python -m pytest -q
python -m pytest member1_sim_shield/tests/test_invariants.py -v
python -m pytest member2_rl/tests/test_ppo.py -v
```

| Test file | Covers |
|---|---|
| `member1_sim_shield/tests/test_invariants.py` | I1–I8 invariant checker on synthetic audit logs (no SUMO binary needed) |
| `member1_sim_shield/tests/test_metrics_replay.py` | KPI window/flow, equity, ambulance corridors, bootstrap CIs, geometry & replay schema validity |
| `member1_sim_shield/tests/test_sensing_faults_smoke.py` | Sensing ideal/noisy modes, determinism, fault injector |
| `member2_rl/tests/test_config.py` | `run_hash` / `code_hash` determinism and sensitivity |
| `member2_rl/tests/test_env.py` | 20-feature observation contract and R2 ambulance reward (one short SUMO episode; skipped if SUMO missing) |
| `member2_rl/tests/test_ppo.py` | PPO shapes, update, and the seed leak guard |

`make test` treats pytest exit code 5 ("no tests collected") as success, so it is safe before M1/M2 add tests.

### Deployment

There is **no Dockerfile, no CI/CD workflow, and no hosting configuration** in this repository. Deployment is a planned **static dashboard** (`member3_web_writing/web_dashboard/`) that loads replays only through `results/replays/index.json` and prints the `SIMULATION` label and the median-seed note. Rebuild/verify steps are part of the final integration procedure in `skills/wfeo-align/SKILL.md` §6 (`make align-strict`, `make tables`, dashboard opens offline, video shows only numbers present in the paper).

---

## 9. Troubleshooting / known limitations

- **`sumo` / `traci` not found** — `pip install eclipse-sumo`, or set `SUMO_HOME` / `SUMO_BIN_sumo`. `env_wrapper.sumo_bin()` raises a clear `RuntimeError` if none resolve.
- **`ModuleNotFoundError: shield / rl_engine / metrics / provenance`** — run via `make` (which sets `PYTHONPATH`), or add `shared/`, `member1_sim_shield/`, `member2_rl/` and SUMO `tools/` to `PYTHONPATH`.
- **SUMO-GUI / GPU crashes** — training and evaluation are headless only; scripts set `CUDA_VISIBLE_DEVICES=""` and `MPLBACKEND=Agg`. `run_all_baselines.py` caps `--jobs` at 2 for the same reason.
- **Test-seed leak guard** — `demand_gen.py` and `train_ppo.py` refuse seeds outside the allowed split; `make align` greps `member2_rl/` for test-seed references before Gate 2.
- **`LOCK MISMATCH` / `STALE` runs** after Gate 1 — any change to a locked file (`configs/params.yaml`, `metrics.py`, `docs/05_EVAL_PROTOCOL.md`, `shared/telemetry_schema.json`) requires an accepted RFC in `shared/CHANGES.md` (`approved: M1 M2 M3`, `rerun: all arms`), a full re-run, then `make lock`.
- **`oversat` throughput identical across arms** — `make align` warns; recalibrate demand so oversat is genuinely above capacity (vehicles remain at t = 3600).
- **Incomplete / stubbed areas noticed during inspection**:
  - M3 (`member3_web_writing/web_dashboard/`, `submission/`) is scaffolding only (`.gitkeep`); the dashboard, written submission, cost model, video and team photo are not yet produced.
  - `A3_ppo` / `A6_ppo_evp` runs are reported by M2 as blocked on I8 avoidable-collision violations in existing runs (`shared/status/M2.md`).
  - `run_evp_ablations.py` references `hashlib` / `subprocess` before their import lines (imports occur at module bottom); works because they are imported before `main()` runs, but is fragile.
  - The root `test_env_step.py`, `test_v2_gui*.py`, `audit_len.py`, `verify_net.py` are developer scratch harnesses with hard-coded absolute paths, not part of the pytest suite.
  - The benchmark/export scripts depend on **external sealed bundles** (`MEMBER1_BUNDLE`, `MEMBER2_V2_BUNDLE`) that are not in this repository.
- **No license file** — see below.

---

## 10. Contributing & license

### Contributing workflow

This is a three-member competition submission with a strict contract. The workflow (see `skills/wfeo-align/SKILL.md` and `MAIN_PROMPT.md`):

1. **Start every session** with `make align` and read only the rows tagged for your member (M1/M2/M3/ALL).
2. **Work only inside your folder** (`member1_sim_shield/`, `member2_rl/`, or `member3_web_writing/`). Cross-folder needs go through the seven interfaces in `shared/INTERFACES.md`.
3. **Changes to shared files** (`configs/`, `shared/`, `docs/`, `Makefile`, `requirements.txt`, `pytest.ini`, interfaces) require an **RFC** appended to `shared/CHANGES.md`, approved by every affected member (`approved: M1 M2 M3`). Locked files additionally require `rerun: all arms` and a fresh `make lock`.
4. **Before finishing**: `make test` passes, `make align AS=<you>` shows no FAIL/INVALID/STALE for your rows, and `shared/status/<you>.md` is updated (done / next / blocked-on / numbers others may use).
5. **Reproducibility**: every result must record config + seed + git hash, use KPIs from `metrics.py` only, have a clean `invariants.json`, be regenerable by `make tables`, and be reproduced by a second member.

### License

**No `LICENSE` file is present in this repository, and no manifest metadata declares a license.** All rights are therefore reserved by the authors by default. WFEO submission terms (eligibility, IP and use of the entry) are governed by the competition rules, not by this repository.

---

*Everything in this repository is simulation output and is labelled as simulated. No real hardware, field data or live traffic is used.*