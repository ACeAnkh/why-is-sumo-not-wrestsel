# GreenWave Edge - WFEO 2027 Challenge 3
Team of 3, deadline 12 Dec 2026 23:59 UTC. **Read `MAIN_PROMPT.md` first**, then `shared/INTERFACES.md`, then your folder's `PROMPT.md`.

| Role | Folder (you own it) | Prompt | Skill |
|---|---|---|---|
| M1 Sim, eval, shield | `member1_sim_shield/` | `member1_sim_shield/PROMPT.md` | `member1_sim_shield/skills/wfeo-sumo` |
| M2 RL policy | `member2_rl/` | `member2_rl/PROMPT.md` | `member2_rl/skills/wfeo-rl` |
| M3 Web, writing, video | `member3_web_writing/` | `member3_web_writing/PROMPT.md` | `member3_web_writing/skills/wfeo-web`, `.../wfeo-submission` |
| All | `shared/`, `configs/`, `docs/`, `results/` | `MAIN_PROMPT.md` | `skills/wfeo-align` |

Rules in one line each: same route+seed for every arm; test seeds untouched until Gate 2; safety invariants zero violations; KPIs only from `metrics.py`; everything simulated is labelled; stay in your folder; changes to shared files go through `shared/CHANGES.md`. Details: `MAIN_PROMPT.md` s3.
Start and end every session with `make align` (end: `make align AS=<M1|M2|M3>`).

## Environment
Shell is Windows PowerShell. NEVER use bash syntax (`&&`, `grep`, `head`, `tail`, `ls -la`, `cat` with flags). Use PowerShell equivalents (`;`, `Select-String`, `Get-Content -TotalCount`, `Get-ChildItem`) or Python one-liners instead.
