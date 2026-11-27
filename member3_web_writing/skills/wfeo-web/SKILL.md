---
name: wfeo-web
description: Member 3 skill - replay-first 2D split-screen dashboard (static site), operator console, KPI/ablation/training tabs, optional live TraCI mode. Use when editing member3_web_writing/web_dashboard/.
---
# wfeo-web
Plan: `member3_web_writing/PLAN_WEB.md`. Schema: `shared/telemetry_schema.json`.
## Do
- Default = recorded replays of the **median seed**; say so on screen; permanent "SIMULATION" label.
- Interpolate 1 Hz frames to 60 FPS client-side; canvas outside framework state; KPI cards at 2-4 Hz.
- Colour-blind-safe palette; no red/green-only encoding.
- Spawn/fault buttons choose among recorded variants and are labelled so.
## Gotchas
- Two live simulations need labelled traci connections; do this only after Gate 3.
- Keep replay files small (compact arrays, gzip).
- Static deploy must work offline from a folder (for the video recording).

## Handoffs (details: `member3_web_writing/PROMPT.md`, `shared/INTERFACES.md`)
- Find replays only through `results/replays/index.json`; roads from `shared/network_geometry.json`; validate frames against `shared/telemetry_schema.json`.
- Missing field or variant? RFC in `shared/CHANGES.md` to M1; do not edit the recorder or the schema.
