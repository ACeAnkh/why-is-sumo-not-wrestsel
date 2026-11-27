# WFEO 2027 Challenge 3 - GreenWave Edge kit v4 (split into three work folders)

Submission deadline **12 Dec 2026 23:59 UTC** (single round). Internal freeze **10 Dec**, upload **11 Dec**.
WFEO requires: 5-min video + team photo + English written submission containing a **Technical Design**, a **Feasibility Study** and a **Small Prototype**.
Scoring: Innovation 15 | Engineering design 20 | Feasibility 20 | Affordability & sustainability 15 | Inclusiveness, scalability, impact 20 | Prototype & demo 10.

## What v4 changes vs v3
v3 had the right plan but organised by file type. v4 organises by **person**, so three people can work at once, and adds the layer that makes the three pieces fit at the end:
`MAIN_PROMPT.md` (one prompt for everyone) + `shared/INTERFACES.md` and `shared/contracts.yaml` (the contract) + `skills/wfeo-align` with `make align` (the check). Plans and tested starter scripts from v3 are unchanged except for paths; `kpis.json` now also records `params_sha`, `git_hash` and `sensing`.
Also fixed: `shared/telemetry_schema.json` had a non-schema string inside `properties`; the geometry and replay-index schemas are now separate files.

## Layout
```
MAIN_PROMPT.md  AGENTS.md  README.md  Makefile  requirements.txt  pytest.ini
member1_sim_shield/   M1: PROMPT.md PLAN_SUMO_EVAL.md skills/wfeo-sumo  sumo_env/ (tested starters)  shield/  tests/
member2_rl/           M2: PROMPT.md PLAN_RL.md        skills/wfeo-rl    rl_engine/  tests/
member3_web_writing/  M3: PROMPT.md PLAN_WEB.md PLAN_SUBMISSION.md skills/wfeo-web, wfeo-submission  web_dashboard/  submission/
shared/               INTERFACES.md contracts.yaml CHANGES.md telemetry_schema.json *.schema.json provenance.py status/M1-M3.md
skills/wfeo-align/    SKILL.md  scripts/align_check.py
configs/params.yaml   single source of truth for numbers
docs/                 00 main plan, 05 eval protocol, 06 controller spec, 07 schedule+risks, smoke test, critique of v2
results/              runs/<scenario>/<seed>/<arm>/  tables/  replays/  figures/   (written only by the producer named in contracts.yaml)
```

## Day-0 checklist (today, 1-2 hours)
- [ ] `git init` and commit (needed for `git_hash` provenance and `make align AS=...`).
- [ ] Confirm eligibility/registration: team of 3-5, led by an engineering student or young engineer under 30; everyone registered.
- [ ] M3: open the Zealous page and WFEO information-kit PDF; copy limits into `member3_web_writing/submission/REQUIREMENTS.md` (not verified in this kit).
- [ ] `pip install -r requirements.txt`; `make net demand baseline tables` (minutes); `make align`.
- [ ] Everyone reads `MAIN_PROMPT.md` and `shared/INTERFACES.md` together (20 min); each reads their `PROMPT.md`.
- [ ] Agree on docs/00 s3 (hypotheses) and s9 (cut-lines).

## Daily loop
`make align` -> work in your folder -> `make test` -> `make align AS=<M1|M2|M3>` -> update `shared/status/<Mx>.md`.
Gate 1 (28 Nov): `make lock`. Gate 3 (7 Dec) and Freeze (10 Dec): `make align-strict`.
