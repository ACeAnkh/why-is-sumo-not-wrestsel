#!/usr/bin/env bash
# Reproducible network generation (no hand-drawn netedit files). Tested with SUMO 1.28.
# Junction ids: A0 A1 B0 B1 (2x2). Border edges: left0A0, A0left0, bottom1B0, ... (entry = <side><n><junction>)
set -euo pipefail
cd "$(dirname "$0")"
COMMON="--grid --grid.length 250 --grid.attach-length 250 --default.lanenumber 2 --default.speed 13.89 \
        --default-junction-type traffic_light --tls.cycle.time 90 --no-turnarounds true"
netgenerate $COMMON --grid.x-number 2 --grid.y-number 2 -o grid2x2.net.xml
netgenerate $COMMON --grid.x-number 2 --grid.y-number 2 --tls.default-type actuated -o grid2x2_actuated.net.xml
netgenerate $COMMON --grid.x-number 4 --grid.y-number 4 -o grid4x4.net.xml   # scalability test (zero-shot policy transfer)
echo "nets built"
