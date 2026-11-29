#!/usr/bin/env python3
"""Build organic2x2_actuated.net.xml from organic2x2.net.xml.

Copies the grid, switches every traffic light to an actuated program identical to
grid2x2_actuated.net.xml (2-phase NS/EW, 3 s yellow), and adds one lane-area
(induction-loop) detector per incoming lane covering the last 80 m before the stop
line (sensing.window_m).  Detectors are the sensor the actuated controller polls.
"""
import os
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ORGANIC = os.path.join(HERE, "organic", "organic2x2.net.xml")
OUT = os.path.join(HERE, "organic", "organic2x2_actuated.net.xml")
WINDOW_M = 80.0  # detector length; matches configs/params.yaml sensing.window_m

# Actuated program identical to grid2x2_actuated.net.xml: 2 phases + yellows.
PHASES = [
    ("GGGgrrrrGGGgrrrr", 42),
    ("yyyyrrrryyyyrrrr", 3),
    ("rrrrGGGgrrrrGGGg", 42),
    ("rrrryyyyrrrryyyy", 3),
]

tree = ET.parse(ORGANIC)
root = tree.getroot()

# --- tlLogic: static -> actuated with the standard program -------------------
for tl in root.findall("tlLogic"):
    jid = tl.get("id")
    tl.set("type", "actuated")
    tl.set("programID", "0")
    tl.set("offset", "0")
    for p in list(tl):
        tl.remove(p)
    for state, dur in PHASES:
        ET.SubElement(tl, "phase", duration=str(dur), state=state,
                      minDur="5", maxDur="50")

# --- lane-area detectors on every incoming lane of every signalised junction ---
det_id = 0
for j in root.findall("junction"):
    if j.get("type") != "traffic_light":
        continue
    inc = j.get("incLanes", "").split()
    for lane_id in inc:
        lane = None
        for e in root.findall("edge"):
            for ln in e.findall("lane"):
                if ln.get("id") == lane_id:
                    lane = ln
                    break
            if lane is not None:
                break
        if lane is None:
            continue
        try:
            length = float(lane.get("length", "0"))
        except ValueError:
            length = 0.0
        if length <= 0:
            continue
        dlen = min(WINDOW_M, length)
        dpos = max(0.0, length - dlen)
        det_id += 1
        ET.SubElement(
            root, "laneAreaDetector",
            id="det_%s_%s" % (jid, lane_id),
            lane=lane_id,
            pos="%.2f" % dpos,
            length="%.2f" % dlen,
        )

tree.write(OUT, encoding="utf-8", xml_declaration=True)
print("wrote %s  detectors=%d" % (OUT, det_id))
