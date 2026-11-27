# MAIN PROMPT - GreenWave Edge (WFEO 2027 Challenge 3)

You are one of three people (or coding agents working for them) on one submission. Deadline **Sat 12 Dec 2026 23:59 UTC**. Internal freeze **Thu 10 Dec**, upload **Fri 11 Dec**.
The work is split into three folders so that three people can work in parallel without stepping on each other. This file is what keeps the three pieces fitting together at the end.

## 1. Who you are in this session
Find your row. Then read **only**: this file -> `shared/INTERFACES.md` -> your `PROMPT.md` -> your `PLAN_*.md`. Do not read the other members' plans unless an interface sends you there.

| Member | Folder (you own it) | Start here | What you deliver to the others |
|---|---|---|---|
| **M1** Sim, eval, shield | `member1_sim_shield/` | `member1_sim_shield/PROMPT.md` | networks, demand, baselines, KPIs, shield (EVP, tiers, sensing, faults, invariants), tables, replays, geometry |
| **M2** RL policy | `member2_rl/` | `member2_rl/PROMPT.md` | env wrapper, trained policy export, A3/A6 runs, training curves, latency numbers |
| **M3** Web + writing + video | `member3_web_writing/` | `member3_web_writing/PROMPT.md` | dashboard, Technical Design, Feasibility Study, cost model, video, upload package |

Shared, owned by nobody alone (edit only with an entry in `shared/CHANGES.md`): `configs/`, `shared/`, `docs/`, `skills/wfeo-align/`, `Makefile`, `requirements.txt`.
Shared output, written only by the producer named in `shared/contracts.yaml`: `results/`.

## 2. The one product (so every piece points the same way)
A low-cost edge controller that **retrofits existing fixed-time junctions**, gives **verified-safe ambulance priority**, **degrades gracefully** when sensors fail, and is **audited for fairness**; proven in simulation, costed for a real city, scaled 2x2 -> 4x4 without retraining. RL is one component. If RL does not beat MaxPressure, the honest headline is the deployable core (docs/00 s3). Scoring map and cut-lines: `docs/00_MAIN_PLAN.md` s2, s9. 55% of the marks are feasibility, affordability and inclusiveness/scalability, so the writing is not optional.

## 3. Non-negotiable rules (all three of you)
1. **Same inputs for every arm**: identical route file + identical SUMO seed. Seeds: train 0-8999, validation 9000-9004, test 100000-100009. Never bypass the leak guard in `demand_gen.py`. Never evaluate or tune on test seeds before Gate 2.
2. **Safety invariants are code**: yellow 3 s before red, min_green 10 s, max_green 60 s (EVP excepted, capped), no conflicting greens. Any violation => the run is invalid.
3. **Report everything you ran.** No dropped seeds, no cherry-picked replay (the dashboard shows the median-seed run and says so).
4. **Say what is simulated.** Anything not measured on real hardware or data is labelled simulated or assumption, in the paper, the dashboard and the video.
5. **KPIs come from `member1_sim_shield/sumo_env/metrics.py` only.** Changing a KPI, `configs/params.yaml`, the eval protocol or the telemetry schema after Gate 1 needs all three members and a full re-run (interface I-7).
6. **Stay in your folder.** Need something from another folder? Use the interface in `shared/INTERFACES.md`; if it does not cover your need, ask the owner and add a line to `shared/CHANGES.md`. Do not edit their files "just this once".
7. **Headless for training** (`sumo`, not `sumo-gui`); pin versions in `requirements.txt` (RL stack after the Day-1 smoke test).
8. **Scope is binding** (Must / Should / Could / Won't in docs/00 s9). Must 24 h behind => drop a Should. 48 h behind => drop all Coulds and call a meeting.

## 4. How the three pieces stay aligned
- **Contract**: `shared/INTERFACES.md` (human) and `shared/contracts.yaml` (machine: paths, owners, due dates). One shared vocabulary: arm ids, scenario names, seed ranges, junction ids, tier names.
- **Check**: `make align` runs `skills/wfeo-align/scripts/align_check.py`. It tells you which handoffs are on time, missing, malformed, or made with a stale config, and whether the arms really shared inputs. Run it **at the start and end of every session**, and `make align AS=M1` (or M2/M3) before you commit.
- **Skill**: `skills/wfeo-align/SKILL.md` is the procedure for handoffs, change requests, Gate reviews and the final integration. Any agent doing a handoff, a merge, a gate review or the final assembly must read it first.
- **Lock**: at Gate 1 (Sat 28 Nov) run `make lock`. From then on a change to params, metrics, protocol or schema shows as LOCK MISMATCH, and any run made with a different `params_sha` shows as STALE.
- **Status**: each member keeps `shared/status/Mx.md` (<= 10 lines, first line `updated: YYYY-MM-DD`). It is the only place M3 may learn what a result means.
- **Reproduction pairs** (a result is done only after a second person reproduces it): M2 reproduces one M1 table; M1 reproduces one M2 table (A3/A6); M3 reproduces one number in the paper from `results/tables/`.

## 5. Dates (full day-by-day in docs/07)
Gate 0 Wed 25 Nov | **Gate 1 Sat 28 Nov** (baselines + lock + schema frozen) | **Gate 2 Thu 3 Dec** (Go/No-Go on RL, ablation A0-A6 on test) | **Gate 3 Mon 7 Dec** (all numbers final, drafts complete, dashboard deployed) | **Freeze Thu 10 Dec** | **Upload Fri 11 Dec**.
`make align-strict` must exit 0 on Mon 7 Dec (except the FREEZE-dated items) and on Thu 10 Dec (everything).

## 6. Starting a session (paste this to your agent)
```
You are <M1|M2|M3> on the GreenWave Edge project. Read MAIN_PROMPT.md, then shared/INTERFACES.md, then <your folder>/PROMPT.md and its PLAN file.
Run `make align` first and tell me what is due for me. Work only inside your folder. Before finishing: update shared/status/<Mx>.md and run `make align AS=<Mx>`.
```

## 7. Ending a session
1. Tests for your folder pass (`make test`).
2. `make align AS=<you>` shows no FAIL/INVALID/STALE for your rows.
3. `shared/status/<you>.md` updated (done / next / blocked-on / numbers others may use).
4. Anything you needed from another member that the interface does not cover is written in `shared/CHANGES.md` as an open RFC, not in a chat message nobody will find.
