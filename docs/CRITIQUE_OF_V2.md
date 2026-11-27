# Critique of kit v2 (blunt version)

Tags: [verified] = checked against sumo-rl / SUMO source or a run I did; [WFEO] = from the official 2027 pages; [judgment] = engineering opinion.

## A. Strategy - the biggest problems
1. **It is a research-benchmark plan, not a submission plan.** [WFEO] Marks: feasibility 20, affordability/sustainability 15, inclusiveness/scalability/societal impact 20 (=55%); prototype/demo only 10. v2 has no cost model, no maintenance plan, no deployment pathway, no equity audit, no cybersecurity/data-governance section, no SDG mapping - all of which the challenge text lists as "key issues". The three required outputs (Technical Design, Feasibility Study, Small Prototype) are not even listed; only a video is.
2. **Innovation score risk.** [WFEO] The challenge page itself cites Beijing's DRL signal control and Singapore adaptive signals as examples. "RL beats fixed timer in SUMO" is the example, not the differentiator. The differentiator available to you is assurance: a safety shield, input-health fallback tiers, noisy low-cost sensing, equity audit, cost/retrofit story, scalability test. v2 mentions some of these as bullets but never specifies or tests them.
3. **No deadline awareness.** [WFEO] Submission closes 12 Dec 2026 23:59 UTC. v2 has gates but no dates, no cut-lines, no Go/No-Go if RL underperforms, and the 5-minute video is a last bullet for one person.
4. **Pre-committed outcomes** ("Definition of Victory": >=20-35% wait, >=40-60% ambulance). Results are things you measure, not things you promise. [WFEO] AI/visuals must not misrepresent feasibility; promising numbers before measuring invites exactly that, and judges will ask what you do if RL loses.

## B. Evaluation validity
5. **Strawman baseline.** [verified] On my generated demand (3 seeds, not your test set) SUMO's built-in actuated control cut mean wait 58% vs a fixed 30/30 plan, and a 40-line MaxPressure cut it 35% (normal peak). A "20-35% vs fixed" RL result may be indistinguishable from free, training-free controllers. You need Actuated + MaxPressure arms or a sharp judge will deflate the headline in one question.
6. **The ambulance result is not an RL result.** EVP is deterministic; "RL + EVP vs fixed" bundles them. You need Fixed+EVP, MaxPressure+EVP, RL+EVP so you can say what RL adds. [verified] Ambulance raw travel time also depends on route length (random OD); use time-loss on fixed 2-junction corridors. In my smoke test mean ambulance time-loss was ~32 s (normal peak) so a 40-60% *travel-time* cut is only plausible under heavy congestion.
7. **Throughput does not discriminate.** [verified] Under-saturated demand gives identical vehicles/hour for every controller (2466-2472 veh/h across arms). Use an over-capacity scenario and "vehicles still in network at t=3600", plus entry-queue delay (`departDelay`, not included in waitingTime).
8. **One seed per test file, no confidence intervals**, only 3 test files, all from the same generator as training ("unseen" = in-distribution). Need >=10 seeds/scenario, paired comparisons with CIs, plus an out-of-distribution scenario.
9. **CO2 in mg/s** depends on how many vehicles are in the network. Use g per vehicle-km (tripinfo emissions).
10. **Survivorship bias**: with teleporting off, average wait over *arrived* vehicles hides gridlock. Include unfinished trips.

## C. Technical issues
11. **Constraint contradiction.** AGENTS.md: max_green <= 60 s and "no starvation" are non-negotiable; EVP "holds green along the route" with no cap or release rule. And [verified] sumo-rl's `enforce_max_green` defaults to False, so max_green is not enforced unless you set it.
12. **delta_time=5 is mostly cosmetic.** [verified] sumo-rl ignores a phase change until yellow_time + min_green (=13 s here) has elapsed, so effective switching cadence is ~15 s. Fine, but say so and don't claim 5-s reactivity.
13. **Train/deploy mismatch.** Policy sees `lane_emergency_flags` but EVP overrides it; if you train without the shield and deploy with it, the policy meets states it never saw (post-preemption recovery). Train with the shield in the loop; drop emergency flags from the policy state.
14. **Oracle sensing inside a CCTV story.** EVP uses exact TraCI ambulance position at 150 m; state uses whole-lane counts (default sumo-rl observation; check). Real CCTV+YOLO sees ~60-100 m, misses vehicles, mislabels. Model it (E2 detectors + noise + detection probability) or drop the claim. [verified] sumo-rl supports a custom `observation_class`.
15. **EVP trigger is a fixed 150 m.** It should be ETA-based (yellow + clearance + queue discharge). No conflict policy for two ambulances on crossing corridors (your own test_multi_emergency), no release/recovery rule.
16. **Tier-1 trigger ">30% wait spike" fires on legitimate demand surges** - i.e. exactly in your tidal-surge scenario - so the headline result would silently become MaxPressure. Use input-health/OOD/latency triggers; keep KPI spikes as operator alerts. Also missing: hysteresis, safe hand-over, recovery rule, a fault model (what *is* "camera fault" in sim?), "sensor confidence" definition, how a >2 s watchdog exists in a lockstep simulator.
17. **Reward.** VecNormalize does not "balance" components (it rescales the sum). W^1.5 summed over vehicles can explode; CO2 term is noisy. Start with a known-good reward (sumo-rl diff-waiting-time or pressure), add bus weight/aging only after the baseline trains; report CO2 as an outcome.
18. **Phases.** "4 clean phases with protected lefts" is not what a default generated 2x2 gives [verified: netgenerate yields 2 green phases, permissive lefts]. Hand-drawing in netedit costs hours and is unreproducible. Script it (make_net.sh) and treat 4-phase as a stretch.
19. **Two TraCI instances in one FastAPI process** need labelled connections; sim step 1 s vs "10-20 FPS" streaming needs client-side interpolation; neither is specified. Live lockstep on a judge-facing demo is the riskiest possible default - make replay the default.
20. **Dependency risk** (sumo-rl + PettingZoo + SuperSuit + SB3 + gymnasium versions) is unmanaged: no pinned requirements, no Day-1 smoke test, no Plan B.

## D. Team and process
21. Member 1's plan is the smallest (1.4 KB) and Member 2's the biggest and riskiest, while Member 3 carries dashboard + backend + the whole pitch. Rebalanced in v3 (M1 also owns the shield and eval harness; M2 owns only the policy, then helps write).
22. Hard serial dependencies (RL needs the net; web needs both) with no mocks: M2/M3 idle for days. v3 starts everyone from the same generated net on Day 1.
23. File numbering vs members is inconsistent (01=M1, 02=M3, 03=M2). Fixed in v3. Docs and skills duplicate the same facts (drift risk); `shared/telemetry_schema.json` is referenced but not provided; `network_geometry.json` has no format.

## E. What v2 got right (keep)
Identical seeds for all arms; headless training; domain randomisation with held-out files; person-weighted fairness idea; graceful degradation concept; replay backup; 2D-first scope discipline; refusing to teleport vehicles.
