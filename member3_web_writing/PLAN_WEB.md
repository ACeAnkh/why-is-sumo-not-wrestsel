# 03 Web dashboard & prototype - Member 3 (also written-submission lead)

## Principle: replay-first
The judged prototype must never fail. Default mode plays **pre-recorded** runs (`results/runs/.../replay.json.gz`); a static site can be hosted free (e.g. GitHub Pages) and linked from the submission. Live TraCI mode is optional (Could).

## Must-have
1. Split screen: left = A0 Fixed, right = A6 headline; same scenario + seed; synced by sim_time; play/pause, 1x/2x/5x, scenario select; run shown = **median seed** (stated on screen).
2. Roads from `shared/network_geometry.json` (M1 exports bounds, edge polylines, junction centres, lane counts). Vehicles: cars, buses (badge), ambulances (pulsing ring + corridor highlight during EVP). Colour-blind-safe palette; never encode state by red/green alone.
3. Signal indicators + countdown per junction; tier badge; EVP grant markers.
4. KPI cards: avg wait, person-wait, ambulance time-loss, CO2 g/veh-km, p95 wait, worst-approach wait; deltas vs A0; update 2-4 Hz; permanent "SIMULATION" label.
5. Charts: rolling wait/CO2; static ablation bar chart A0-A6 with CIs; training-curve tab.
6. **Operator console**: tier history, shield overrides, audit log ("t=812 J1 EVP grant amb_2 ETA 9 s"), manual "hold fixed plan" button (plays the recorded override variant) - covers the challenge's human-oversight/explainability point.
7. "Spawn ambulance" / "Inject camera fault" = choose among **pre-recorded variants** (4 entry points, 2 fault types), labelled "recorded variants of the same simulation".
8. Scalability tab: 2x2 vs 4x4 results.

## Rendering
Sim frames are 1 Hz: interpolate position/angle client-side at 60 FPS; canvas drawn in `requestAnimationFrame` from refs; UI cards throttled. Replay stores vehicles as compact arrays (gzip; target <10 MB/run). Test on a low-end laptop; record the demo at 1080p.

## Tech
Vite + vanilla TypeScript or Preact (React fine if canvas stays outside React state). No backend for replay. Optional FastAPI + WebSocket live mode: each simulation = labelled `traci` connection; same frame schema.

## Prototype extras (Could, after Gate 3)
ESP32 + 12 LEDs toy junction driven by the telemetry stream; YOLOv8n on a licence-clear traffic clip (CPU fps + small hand-labelled check; never claim field accuracy).

## Dates
Sat 28 Nov viewer loads A0 replay | Thu 3 Dec split-screen with A6 + KPIs | Mon 7 Dec all features + deployed page | Tue 8-Wed 9 Dec video cut | Thu 10 Dec freeze.
