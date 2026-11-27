---
name: wfeo-align
description: Root alignment skill for the 3-member WFEO 2027 Challenge 3 project (GreenWave Edge). Use before and after any handoff between M1/M2/M3, before changing configs/params.yaml, metrics.py, the telemetry schema or any interface, at every Gate review (28 Nov, 3 Dec, 7 Dec), and for the final integration before the 10 Dec freeze. Runs `make align`, interprets it, and tells you who must do what.
---
# wfeo-align
Contract: `shared/INTERFACES.md` (human) + `shared/contracts.yaml` (machine). Rules: `MAIN_PROMPT.md` s3. Checker: `skills/wfeo-align/scripts/align_check.py` (`make align`).

## 1. Every session
1. `make align` first. Read only the rows with your owner tag (M1/M2/M3/ALL).
2. Work inside your folder. Cross-folder need => use the interface; not covered => RFC (below).
3. Before you stop: `make test`, `make align AS=<you>`, update `shared/status/<you>.md`.

## 2. Reading the report
| Status | Meaning | What to do |
|---|---|---|
| FAIL | a non-negotiable broke (different route/seed across arms, safety violations, LOCK MISMATCH, edited a file you do not own, test seeds touched) | stop; fix or revert before anything else |
| STALE | run made with a different `params_sha` than the lock | re-run that arm; do not quote it |
| INVALID | artifact exists but is malformed (schema, missing KPI key, untagged/unsourced number, status header) | producer fixes; consumer does not work around it |
| MISSING | past its due date | producer says why in status; apply cut-line rule (24 h => drop a Should) |
| DUE | due today | producer delivers or flags blocked |
| WARN | probable problem (oversat not separating arms, unfinished vehicles, test-seed reference, hypotheses not frozen) | owner decides within a day |
| PENDING | not due yet | nothing |

## 3. Handoff (producer -> consumer)
Producer: write the artifact at the exact contract path, run `make align AS=<you>` (row must be OK), update status with the 3-line meaning/limits note, tell the consumer. Consumer: read the artifact **through the contract path only** (replay index, tables, policy_meta). If something is wrong, open an RFC to the producer; never patch their output locally.

## 4. Change request (RFC) - for anything in `shared/`, `configs/`, `docs/`, or any interface
Append to `shared/CHANGES.md`:
```
## RFC-<n> <title>
status: open | accepted | rejected
from: M<x>   affects: M<y> M<z>   touches: <files / interface id>
why: <one line>   change: <one line>
rerun: none | all arms | <list>
approved: M1 M2 M3
```
Accepted only when every affected member has put their initials in `approved:`. If it touches a locked file (params, metrics.py, docs/05, telemetry schema): `rerun: all arms`, re-run everything, then `make lock`. `make lock` refuses otherwise.

## 5. Gate review (run together, 20 min)
- **Gate 1 (Sat 28 Nov):** `make align` shows no FAIL/INVALID; baseline_runs OK (120 runs); `hypotheses_frozen_on` filled; then `make lock`.
- **Gate 2 (Thu 3 Dec):** `ablation_runs` 280/280 and `invariants_clean` OK; Go/No-Go verdict in M2 status with paired CIs; M2 reproduced one M1 table and M1 one M2 table.
- **Gate 3 (Mon 7 Dec):** `make align-strict` exits 0 except FREEZE-dated rows; every number M3 uses has a producer status note; dashboard build opens offline.
- **Freeze (Thu 10 Dec):** `make align-strict` exits 0, no exceptions; only typo/legal fixes after.

## 6. Final integration (Tue 8 - Thu 10 Dec), in this order
1. `make align-strict`; fix every row. 2. `make tables` and diff against the numbers in `submission/*.md`: they must match to the printed precision. 3. Confirm the dashboard prints SIMULATION and the median-seed note and loads only via `results/replays/index.json`. 4. Confirm the video shows only numbers present in the paper. 5. Confirm every simulated/assumed item is labelled in paper, dashboard and video. 6. Tag the git commit as `freeze-2026-12-10`; the upload package is built from that tag only.

## 7. Before every merge (carried over from v3 `wfeo-main`)
- [ ] Every arm used the same route file + SUMO seed? Test seeds untouched by training (leak guard not bypassed)?
- [ ] `invariants.json` clean for all new runs? KPIs computed only by `metrics.py`, definitions unchanged (else re-run all arms)?
- [ ] Result has config + seed + git hash and is regenerable by `make tables`?
- [ ] Claim in docs/paper/video labelled simulated/assumed where not measured on real data?
- [ ] Still inside the Must/Should cut-lines (docs/00 s9)? Is a Must behind schedule (docs/07)?

## Gotchas
- Do not add KPI-degradation triggers to the tier supervisor (they fire on real demand surges; docs/06) and do not put ambulance flags in the policy state.
- Never present a replay as live, or simulation as field data.
- Scoring weights: 55% of marks are feasibility, affordability, inclusiveness/scalability; writing work is not optional.
- A number without a `[src:...]`/`[ASSUMPTION]`/`[SIMULATED]` tag is a bug, not a style issue.
- Do not "fix" an interface in your own folder (e.g. reorder features in M2); the owner changes it and bumps the contract.
- `git init` on Day 0, otherwise `git_hash` is `nogit` and `--as` ownership checks are skipped.
- A passing `make align` proves the pieces fit and the rules held; it does not prove the results are good. The reproduction pair does that.
