# 04 Submission plan (this is where 55% of the marks are)

WFEO requires: **5-minute video** (English subtitles if not English), **team photo**, **English written submission**. The challenge page also expects three engineering outputs: **Technical Design**, **Feasibility Study** (technical feasibility, estimated costs, maintenance, practical implementation), **Small Prototype**. Day 0: copy page/file-size limits from the Zealous page into `member3_web_writing/submission/REQUIREMENTS.md` (not verified here).

## Written submission outline (adapt to the template/limits)
1. Executive summary (half page): problem, solution, 3 headline numbers (with CIs), cost per junction, one-line honesty note (simulated).
2. Problem & context: a real inefficiency/safety gap in a real city (use local data/news/official stats with citations; no invented figures). Who is left behind today (buses, side streets, ambulances, low-bandwidth cities).
3. Solution & **Technical Design**: architecture figure; sensing; policy; shield; tiers; operator console; interfaces; data flow; why it retrofits fixed-time junctions; standards/interoperability (check what your target city runs; keep the interface abstract and say how an adapter would map to a standard signal-controller interface).
4. Prototype & evaluation: protocol (docs/05), arms, scenarios, results table with CIs, ablations (what RL adds, what EVP adds, what tiers add), noise on/off, 4x4 transfer, limitations.
5. **Feasibility Study**: (a) technical: edge latency measurements, sensing assumptions, integration points; (b) cost: BOM per junction + install + connectivity + O&M; (c) maintenance: camera cleaning, model re-validation cadence, spares, operator training; (d) implementation: 3-phase plan (shadow mode -> advisory -> closed loop at 1 junction -> corridor), success criteria, rollback; (e) risk register (docs/07).
6. **Affordability & sustainability**: cost template below; benefit-cost with explicit local assumptions (value of time, fuel, CO2 price or none, ambulance-minute value from literature with citation); payback; energy of edge box; CO2 g/veh-km from sim; sensitivity analysis (cost +-30%, benefit -50%).
7. **Inclusiveness, scalability, societal impact**: equity table (delay by approach and by mode vs baseline; worst-case approach); low-connectivity operation (edge-only, offline fallback tiers); accessibility/colour-blind-safe UI; privacy (no raw video leaves site, aggregate counts only, retention rules); cybersecurity (threat table below); human oversight and accountability (named responsible operator, audit log, override); bias testing (demand patterns across neighbourhoods); SDG mapping (3 health via ambulance time, 9 infrastructure/innovation, 11 sustainable cities, 7 only if you quantify energy/efficiency). Scalability: 2x2->4x4 results, per-junction cost curve, what changes at 50 junctions.
8. Limitations and roadmap: no pedestrians/cyclists, no all-red interval, synthetic grid, no field validation, sensing noise modelled not measured; next steps with a pilot partner.
9. Team, roles, references, AI-use statement (what AI tools helped; all figures verified by the team).

## Cost template (`member3_web_writing/submission/cost_model.csv`; every line has source or ASSUMPTION label)
| item | qty/junction | unit cost (local currency) | source/quote | life (yr) | O&M %/yr |
|---|---|---|---|---|---|
| edge computer (Pi-class or Jetson-class) | 1 | TBD quote | | | |
| IP cameras / detector sensors | 4 | TBD | | | |
| controller interface / relay adapter | 1 | TBD | | | |
| enclosure, power, UPS | 1 | TBD | | | |
| connectivity (cellular, optional) | 1 | TBD | | | |
| installation labour + traffic management | 1 | TBD | | | |
| commissioning & validation | 1 | TBD | | | |
Do not publish prices you cannot source. Get 2-3 local supplier quotes by 5 Dec. Compute: capex, annual opex, per-junction annualised cost, benefit (veh-hours saved x occupancy x value of time + fuel/CO2 + ambulance minutes), BCR, payback.

## Threat table (STRIDE-lite; fill with mitigations you implement or plan)
Spoofed ambulance request -> authenticated dispatch feed, rate limit, max grants/hour, audit. | Sensor spoofing/occlusion -> health checks, redundancy, T1/T2 fallback. | Model tampering -> signed model files, read-only filesystem, hash check at boot. | Privacy -> edge-only inference, no raw video retention, aggregate counts only. | Remote access -> VPN, role-based access, no inbound ports. | Hardware conflict monitor remains the final safety authority.

## Video storyboard (5:00)
0:00-0:30 hook + problem (real local context) | 0:30-1:15 solution + architecture (retrofit, edge, shield) | 1:15-2:30 live demo (split-screen, ambulance preemption, fault -> tier switch, operator console) | 2:30-3:30 results (ablation chart with CIs; say what RL adds and what it does not) | 3:30-4:15 feasibility: cost per junction, BCR, pilot plan, equity + privacy + cyber | 4:15-4:45 scalability (4x4) + roadmap | 4:45-5:00 team + link. Rules: English subtitles; label "simulation"; licence-clear music/footage only; no synthetic imagery implying field results.

## Packaging checklist (Fri 11 Dec)
[ ] video exports at required spec, plays on a second device, subtitles burned in/uploaded [ ] team photo [ ] written submission PDF (fonts embedded) [ ] links work in a private window [ ] numbers in paper == numbers in `results/tables` [ ] AI-use statement [ ] uploaded early; screenshot of confirmation.
