# 00 Main plan - GreenWave Edge

## 1. One-sentence product
A low-cost, edge-deployable adaptive signal controller that **retrofits existing fixed-time junctions**, gives **verified-safe emergency-vehicle priority**, **degrades gracefully** when sensors or connectivity fail, and is **audited for fairness** (buses, side streets) - proven in simulation, costed for real deployment, and scaled from 2x2 to 4x4 without retraining.

The RL policy is one component, not the whole story. The story is *assured* AI signal control that a city with a limited budget and unreliable internet could actually adopt.

## 2. Scoring map (WFEO 2027, same weights for all challenges)
| Criterion (weight) | What we must show | Artifact | Owner |
|---|---|---|---|
| Innovation & creativity (15) | Assurance layer (shield + input-health tiers), noisy low-cost sensing model, equity audit, zero-shot 2x2->4x4 transfer, retrofit framing | paper s3, video 0:45-1:30 | M2/M3 |
| Engineering design & technical quality (20) | Architecture, algorithms, safety invariants, reproducible eval with CIs, ablations | technical_design.md, results tables | M1/M2 |
| Feasibility & practical implementation (20) | BOM, edge latency measurement, install/maintenance plan, pilot plan, risks | feasibility_study.md | M3 + M1 inputs |
| Affordability & sustainability (15) | Cost per junction, benefit-cost ratio with local assumptions, CO2 per vehicle-km, edge-box energy | feasibility_study.md s4 | M3 |
| Inclusiveness, scalability, societal impact (20) | Person-delay/bus, worst-approach wait, ambulance time saved, low-connectivity mode, 4x4 transfer, governance/privacy/cyber, human oversight, SDG 3/9/11 | paper s6-7, equity table | all |
| Prototype & demo (10) | Public replay dashboard (+ optional live mode) | member3_web_writing/web_dashboard/, video | M3 |

## 3. Hypotheses (pre-registered; reported whether or not they hold)
- **H1** Any adaptive controller beats fixed-time on person-weighted wait (sanity check).
- **H2** PPO+shield matches or beats MaxPressure+shield on mean person-wait, p95 wait and worst-approach wait in tidal_surge and OOD scenarios (the "RL adds value" claim).
- **H3** EVP reduces ambulance time-loss by >=60% vs the same controller without EVP, with zero safety violations.
- **H4** Under injected sensor faults the tier supervisor keeps KPIs within 15% of fault-free MaxPressure+shield and never violates invariants.
- **H5** A policy trained only on 2x2 stays within 10% of MaxPressure on a 4x4 grid.
Thresholds are initial guesses: freeze them on **28 Nov**, before looking at test results.
**If H2 fails (decision 3 Dec):** headline becomes "MaxPressure+EVP+tiers is the cheap deployable core; RL is an option that helps in X and not in Y". Still a strong, honest submission.

## 4. Architecture (what the Technical Design documents)
```
cameras/loops -> feature extractor (lane counts, queue, ambulance prob.) -> policy (PPO MLP 64x64 | MaxPressure | fixed plan)
   -> SHIELD (EVP, min/max green, yellow, conflict check) -> signal-controller interface (hardware conflict monitor stays authoritative)
   -> operator console (tier badge, audit log, manual override); inference on the edge box; only aggregate counts leave the site
```
Tiers: T0 PPO -> T1 MaxPressure -> T2 fixed plan (docs/06).

## 5. Arms (ablation matrix; identical route file + seed for every arm)
| id | controller | purpose |
|---|---|---|
| A0 | Fixed (green tuned on validation) | legacy baseline |
| A1 | SUMO actuated | free adaptive baseline |
| A2 | MaxPressure | strong rule baseline |
| A3 | PPO only | RL contribution |
| A4 / A5 | A0+EVP / A2+EVP | isolate the EVP effect |
| A6 | PPO+EVP (headline) | proposed system |
| A7 | A6 under injected faults, tiers on vs off | value of the assurance layer |

## 6. Scenarios (parameters in docs/05)
train (randomised) | validation (5 seeds) | test: normal_peak, tidal_surge, multi_emergency, oversat | OOD: ood_heavy_turns, 4x4 grid, sensor-fault variants. >=10 test seeds each.

## 7. Gates (dates; exit criteria are tests)
- **Gate 0 - Wed 25 Nov**: Day-0 checklist (README_V3).
- **Gate 1 - Sat 28 Nov**: `make net demand baseline` end-to-end; A0-A2 tables with 10 seeds; H-thresholds frozen; sumo-rl PPO smoke test runs 20 episodes on our net; viewer loads an A0 replay; telemetry schema frozen.
- **Gate 2 - Thu 3 Dec (Go/No-Go)**: best PPO checkpoint chosen on validation; shield passes unit tests; full ablation A0-A6 on test seeds; RL-vs-fallback story decided.
- **Gate 3 - Mon 7 Dec**: 4x4 transfer + fault runs done; replays recorded; dashboard deployed as a static page; Technical Design + Feasibility drafts complete; cost model has real quotes.
- **Freeze - Thu 10 Dec**: final video, final written submission, team photo. Only typo/legal fixes after.
- **Upload - Fri 11 Dec**: submit, verify playback/integrity, keep proof. Sat 12 Dec (deadline 23:59 UTC) is emergency buffer only.

## 8. Roles (rebalanced)
- **M1** network, demand, baselines, metrics, eval harness, statistics, **shield** (EVP, tiers, sensing noise, fault injector, invariants), 4x4 net, tables/figures.
- **M2** PPO environment wrapper, training, checkpoint selection, policy export + latency benchmark; from 3 Dec co-writes Technical Design and verification.
- **M3** replay viewer (+ live mode if time), video, **written-submission lead**, cost model; M1/M2 supply figures and numbers by 7 Dec.
Sync Tue/Thu, 20 min. Progress checklist: docs/07.
Folders, handoffs and the alignment check: `MAIN_PROMPT.md`, `shared/INTERFACES.md`, `skills/wfeo-align/SKILL.md` (`make align`).

## 9. Cut-lines (binding)
- **Must**: A0-A2; PPO or documented failure; EVP; tiers T0-T2 with input-health triggers; invariants checked; eval protocol with CIs; replay dashboard; Technical Design; Feasibility Study with costs; 5-min video; written submission; team photo.
- **Should**: 4x4 transfer; fault-injection demo; equity table; edge latency benchmark; public static demo link; reward ablation.
- **Could**: live TraCI mode; 4-phase protected-left network; YOLO-on-sample-clip benchmark; ESP32 LED toy junction; a real OSM junction cluster from your own city.
- **Won't**: Blender/3D, mobile app, new RL algorithms beyond PPO, pedestrians (state as limitation + roadmap).
Rule: a Must 24 h behind => drop a Should; 48 h behind => drop all Coulds and meet.

## 10. Definition of done for any result
Config + seed + git hash recorded; metrics from `metrics.py` only; invariants log clean; table regenerated by `make tables`; a second member reproduced it.
