# 07 Schedule and risks (deadline Sat 12 Dec 23:59 UTC; internal freeze Thu 10 Dec)

| Date | M1 Sim/Eval/Shield | M2 RL | M3 Web/Writing |
|---|---|---|---|
| Wed 25 Nov | Day-0 checklist; `make net demand baseline` | install, version pins, read sumo-rl example | requirements.txt from Zealous; outline paper; cost-model supplier list |
| Thu 26 | calibrate demand; A0 tuning | sumo-rl PPO smoke test on our net | viewer skeleton + mock replay |
| Fri 27 | A1/A2 10-seed tables; metrics extensions | wrapper with noisy obs + masking | geometry loader, vehicle renderer |
| Sat 28 | **Gate 1**; freeze thresholds + protocol | smoke test passes or Plan B | loads A0 replay; schema frozen |
| Sun 29 | sensing model + fault injector | training run 1 (R1) | split-screen + KPI cards |
| Mon 30 | EVP + invariants + tests | training run 2 (R2/seeds) | signals, tiers, charts |
| Tue 1 Dec | tier supervisor + tests | validation + checkpoint | operator console; paper sec 2-3 draft |
| Wed 2 | full ablation arms A0-A5 | A3/A6 eval on validation | ablation tab; supplier quotes |
| Thu 3 | **Gate 2 / Go-No-Go** | decision + export/latency bench | paper sec 4 skeleton |
| Fri 4 | 4x4 net + transfer runs | co-write technical design | cost model v1 |
| Sat 5 | fault runs A7; recorder | verification section | equity/cyber sections |
| Sun 6 | equity tables; figures | figures; latency numbers | replays wired; static deploy |
| Mon 7 | **Gate 3**: all numbers final | | feasibility study draft |
| Tue 8 | proof-read numbers | review paper | record demo + voice-over |
| Wed 9 | reproduce 1 table independently | review | edit video; subtitles |
| Thu 10 | **FREEZE** | | final export; team photo |
| Fri 11 | upload dry-run -> upload | | upload; verify |
| Sat 12 | buffer only | | |

## Risk register
| # | risk | likelihood/impact | mitigation | owner |
|---|---|---|---|---|
| 1 | RL does not beat MaxPressure | M/H | pre-agreed fallback story (docs/00), report honestly | M2 |
| 2 | sumo-rl/SuperSuit/SB3 version conflict | H/M | pinned reqs, Day-1 smoke test, Plan B | M2 |
| 3 | Written parts underdone (55% of marks) | H/H | M3 owns writing from Day 1; paper sections drafted before results exist; 7 Dec numbers freeze | M3 |
| 4 | Demo fails at recording | M/H | replay-first, static hosting, screen-record early | M3 |
| 5 | Unsourced cost numbers | M/H | quotes or labelled assumptions only | M3 |
| 6 | Eval bug invalidates results | M/H | determinism + invariants + second-member reproduction | M1 |
| 7 | Eligibility/registration problem | L/H | Day-0 check | all |
| 8 | Upload failure/size limit | M/H | read limits Day 0, dry-run 9 Dec, upload 11 Dec | M3 |
| 9 | Burn-out / key member unavailable | M/H | cut-lines, pairs on each Must, daily 10-line status | all |
| 10 | Over-claiming | M/H | "simulated" labels, CIs, limitations section, AI-use statement | all |
