---
name: wfeo-submission
description: Writing and packaging skill for the WFEO 2027 submission - Technical Design, Feasibility Study, cost model, equity/cyber/governance sections, 5-minute video, upload checklist. Use when editing member3_web_writing/submission/ or planning the video.
---
# wfeo-submission
Plan: `member3_web_writing/PLAN_SUBMISSION.md`. Deadline 12 Dec 2026 23:59 UTC; freeze 10 Dec; upload 11 Dec.
## Do
- Draft sections before results exist; fill numbers from `results/tables/summary.md` only.
- Cost numbers need a quote or an ASSUMPTION label; include sensitivity analysis.
- Cover: equity table, low-connectivity operation, privacy, cyber threat table, human oversight, SDG mapping, limitations.
- Video: English subtitles, licence-clear assets, label simulation, show what RL adds AND what it does not.
## Gotchas
- Judging rubric weights live in docs/00 s2 - check each section against it.
- AI-generated visuals must not imply field results (WFEO rule).
- Verify required formats/limits from the Zealous page on Day 0 (not verified in this kit).

## Handoffs (details: `member3_web_writing/PROMPT.md`, `shared/INTERFACES.md`)
- Every numeric line ends with `[src:<file under results/>]`, `[ASSUMPTION]` or `[SIMULATED]`; `make align` lints it and checks `[src:]` files exist.
- Numbers only from `results/tables/*` and `policy_meta.json`, and only after the producer's status file marks them final.
- Run `make align AS=M3` before you commit; at Freeze `make align-strict` must exit 0.
