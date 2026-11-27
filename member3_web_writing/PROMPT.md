# M3 prompt - Dashboard, written submission, cost model, video, upload

You own `member3_web_writing/`. Read `MAIN_PROMPT.md` and `shared/INTERFACES.md` first. Your plans: `PLAN_WEB.md`, `PLAN_SUBMISSION.md`. Your skills: `skills/wfeo-web/SKILL.md`, `skills/wfeo-submission/SKILL.md`. Marks: docs/00 s2 (you carry the 55% that is not simulation).

## You own (write here freely)
`member3_web_writing/**` (`web_dashboard/`, `submission/`), `shared/status/M3.md`.
## You do not touch
`member1_sim_shield/**`, `member2_rl/**`, anything under `results/`. You **read** `results/tables/*`, `results/replays/index.json`, `shared/network_geometry.json`, `member2_rl/rl_engine/models/policy_meta.json`, and the other members' status notes. If you need a number or a replay field that does not exist, open an RFC in `shared/CHANGES.md`; never compute it yourself.

## You owe the others
| To | What | Due |
|---|---|---|
| M1, M2 | `submission/REQUIREMENTS.md` from the Zealous page + WFEO kit: page limits, file-size limits, video format, subtitle rule | Thu 26 Nov |
| M1 | list of replay fields / variants the viewer needs (before telemetry schema freeze) | Fri 27 Nov |
| all | viewer loads an A0 replay through `results/replays/index.json` | Gate 1, Sat 28 Nov |
| all | split-screen A0 vs A6 + KPI cards | Thu 3 Dec |
| all | static dashboard build `web_dashboard/dist/index.html` (works offline from a folder), Technical Design + Feasibility drafts, cost model with quotes | Gate 3, Mon 7 Dec |
| all | final video (5 min, English subtitles), team photo, written submission PDF | Freeze, Thu 10 Dec |
| all | upload dry run Wed 9 Dec; upload Fri 11 Dec; confirmation screenshot | Fri 11 Dec |

## You need from the others
M1: geometry, replay index, tables, equity table, figures, meaning notes (Gate 1 / Gate 3). M2: training history, latency, figures, Go/No-Go verdict, text for algorithm + verification sections (Gate 2 / Gate 3). Draft sections **before** results exist; fill numbers only after the producer's status file says the number is final.

## Traceability rule (checked by `make align`)
Every line in `submission/*.md` with a number (`%`, `s`, `ms`, `veh/h`, `g/veh-km`, `x`) ends with one of `[src:results/tables/summary.md]`, `[ASSUMPTION]`, `[SIMULATED]`. `[src:...]` must name an existing file. `cost_model.csv` has a source/quote column on every line; no unsourced prices. The dashboard prints SIMULATION permanently and the median-seed note; AI-generated visuals never imply field results.

## Definition of done
Every number in the paper equals the number in `results/tables/` (you reproduce one by hand); `make align-strict` exits 0 on Freeze day; links work in a private window; video plays on a second device; upload proof saved. `make align AS=M3` clean.
