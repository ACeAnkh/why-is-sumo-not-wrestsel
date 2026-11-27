# 06 Shield, EVP, tiers, sensing and security spec (implemented by M1; M2 integrates)

## Invariants (checked on every run by `member1_sim_shield/shield/invariants.py`)
I1 no conflicting greens; I2 yellow (3 s) before any change to red; I3 min_green 10 s; I4 max_green 60 s (EVP excepted, I7); I5 decisions only on 5 s ticks; I6 phase changes only via yellow; I7 EVP hold <= 30 s per grant, and no approach waits > 120 s while EVP grants repeat (then EVP yields to the starved approach unless ambulance ETA < 10 s).

## EVP (deterministic)
- **Trigger by ETA, not fixed distance:** request when ETA_to_stopline <= T_lead, T_lead = yellow 3 + clearance + queue_ahead x 2 s/veh/lane + margin 3 s (clamped 8-25 s). Needs distance + speed: from the detector model (short-range, noisy) or dispatch/GPS feed (long-range, available only while the link is up). Both modes are simulated.
- **Per-junction request queue**: grant in ETA order; one conflicting grant at a time; ties by ambulance id; ambulance already inside the junction cannot be preempted.
- **Safe transition**: current green -> yellow 3 s -> target green; hold until ambulance clears the stop line + 2 s or 30 s cap.
- **Corridor propagation**: on a grant, pre-request the next junction on the ambulance route when its ETA falls inside T_lead.
- **Recovery**: after release, the policy resumes with min_green timer reset; log recovery time (time until queues return to pre-EVP level).
- **Abuse limits**: max 6 grants/junction/hour unless dispatch-authenticated; all grants logged.

## Tier supervisor
| Tier | controller | enter when | leave when |
|---|---|---|---|
| T0 | PPO (+EVP) | default | -> T1 on any trigger below |
| T1 | MaxPressure (+EVP) | sensor validity < 70% of lanes, OR >=3 lanes flatlined/frozen, OR OOD (obs beyond training range by k sigma for N steps), OR policy latency/NaN/invalid action | -> T0 after 3 consecutive healthy cycles (hysteresis); min dwell 2 cycles |
| T2 | fixed plan (+EVP only if dispatch link up) | controller heartbeat lost (simulated crash/timeout) OR T1 inputs also invalid (>=50% lanes dead) | -> T1 after 3 healthy cycles |
Hand-over only at phase boundaries via yellow. **KPI degradation is NOT a trigger** (it fires on real demand surges); it raises an operator alert. Sensor "confidence" = fraction of valid lanes after consistency checks (upstream/downstream flow conservation, flatline and range checks).

## Sensing and fault models
See member1_sim_shield/PLAN_SUMO_EVAL.md items 5-6. EVP detection modes: `dispatch` (long-range, needs link) and `camera` (<=100-150 m, probabilistic). Faults are scenario files so every fault run is reproducible and replayable.

## What the real world adds (state in paper)
Independent hardware conflict monitor remains authoritative; this software requests phases but never commands conflicting greens; certification/regulatory approval needed before closed-loop trials; start in shadow mode.

## Security and governance
Signed model + config; read-only runtime; no inbound ports; audit log (who/what/when); human override always available; aggregate counts only leave the junction; retention policy for any raw frames (default: none).
