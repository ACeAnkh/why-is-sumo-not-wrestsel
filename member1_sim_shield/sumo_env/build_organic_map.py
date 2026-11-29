#!/usr/bin/env python3
"""Build an organic, irregular 4-intersection map (organic2x2) for SUMO 1.28.0.

Pipeline (all reproducible, deterministic):
  1. Emit plain nodes.nod.xml + edges.edg.xml (skewed quadrilateral, curved splines).
  2. Compile with netconvert -> organic2x2.net.xml (corner-detail 8, tls guess).
  3. Read the compiled net with sumolib, build buffered lane/junction obstacles.
  4. Procedurally place street-aligned buildings, a central park + pond, pocket
     greens and tree canopies with a strict 5 m clearance check.
  5. Write a complete, SUMO-1.28.0-safe gui-settings.xml.
  6. Regenerate routes/flows (demand_gen.py) + organic2x2.sumocfg.
  7. Validate with `sumo -c ... --end 50` and print a summary.

Junction IDs stay A0(SW) B0(SE) A1(NW) B1(NE) with type traffic_light so the
existing TraCI / RL / demand scripts keep working unchanged.
"""
import math
import os
import re
import subprocess
import sys

import sumolib

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "organic")
NET_PATH = os.path.join(OUT_DIR, "organic2x2.net.xml")
NOD_PATH = os.path.join(OUT_DIR, "nodes.nod.xml")
EDG_PATH = os.path.join(OUT_DIR, "edges.edg.xml")
POLY_PATH = os.path.join(OUT_DIR, "buildings.poly.xml")
GUI_PATH = os.path.join(OUT_DIR, "gui-settings.xml")
CFG_PATH = os.path.join(OUT_DIR, "organic2x2.sumocfg")
ROUTE_PATH = os.path.join(OUT_DIR, "organic2x2_routes.rou.xml")
SUMO_HOME = os.environ.get("SUMO_HOME", r"C:\Program Files (x86)\SUMO")
BIN = os.path.join(SUMO_HOME, "bin")
CLEAR = 5.0            # strict minimum clearance from any lane / junction (m)
LANE_W = 3.2           # SUMO default lane width (net has no explicit width)
JUNC_R = 26.0          # junction keep-out radius (covers internal lanes + 5 m)

# ---------------------------------------------------------------- geometry utils
def unit(dx, dy):
    n = math.hypot(dx, dy) or 1.0
    return dx / n, dy / n


def curve(p0, p1, bow, n=6):
    """Quadratic-Bezier centreline from p0 to p1 with a perpendicular bow (m)."""
    (x0, y0), (x1, y1) = p0, p1
    mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    ux, uy = unit(x1 - x0, y1 - y0)
    cx, cy = mx - uy * bow, my + ux * bow          # control point offset
    pts = []
    for i in range(n):
        t = i / (n - 1)
        a = (1 - t) ** 2
        b = 2 * (1 - t) * t
        c = t * t
        pts.append((a * x0 + b * cx + c * x1, a * y0 + b * cy + c * y1))
    return pts


def buffer_polyline(pts, d):
    """Return a closed polygon buffering a polyline by +/- d (metres)."""
    left, right = [], []
    n = len(pts)
    for i, (x, y) in enumerate(pts):
        if i == 0:
            ux, uy = unit(pts[1][0] - x, pts[1][1] - y)
        elif i == n - 1:
            ux, uy = unit(x - pts[i - 1][0], y - pts[i - 1][1])
        else:
            ux, uy = unit(pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1])
        nx, ny = -uy, ux
        left.append((x + nx * d, y + ny * d))
        right.append((x - nx * d, y - ny * d))
    return left + right[::-1]


def circle_poly(cx, cy, r, n=18):
    return [(cx + r * math.cos(2 * math.pi * i / n),
             cy + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _seg_hit(a, b, c, d):
    d1, d2 = _orient(c, d, a), _orient(c, d, b)
    d3, d4 = _orient(a, b, c), _orient(a, b, d)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def point_in_poly(pt, poly):
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            xin = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if x < xin:
                inside = not inside
    return inside


def polys_intersect(p, q):
    """True if simple polygons p and q overlap or touch."""
    for pt in p:
        if point_in_poly(pt, q):
            return True
    for pt in q:
        if point_in_poly(pt, p):
            return True
    for i in range(len(p)):
        a, b = p[i], p[(i + 1) % len(p)]
        for j in range(len(q)):
            c, d = q[j], q[(j + 1) % len(q)]
            if _seg_hit(a, b, c, d):
                return True
    return False


def is_simple(poly):
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue
            c, d = poly[j], poly[(j + 1) % n]
            if _seg_hit(a, b, c, d):
                return False
    return True


def poly_area(poly):
    s = 0.0
    for i in range(len(poly)):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % len(poly)]
        s += x0 * y1 - x1 * y0
    return abs(s) / 2.0


def rot(px, py, ang):
    c, s = math.cos(ang), math.sin(ang)
    return px * c - py * s, px * s + py * c


def local_to_world(cx, cy, ang, lx, ly):
    rx, ry = rot(lx, ly, ang)
    return cx + rx, cy + ry


def rect_poly(cx, cy, ang, w, h):
    return [local_to_world(cx, cy, ang, x, y)
            for x, y in [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]]


def lshape_poly(cx, cy, ang, w, h, t):
    """L footprint (6 verts) inside a w x h box, leg thickness t."""
    pts = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, -h / 2 + t),
           (-w / 2 + t, -h / 2 + t), (-w / 2 + t, h / 2), (-w / 2, h / 2)]
    return [local_to_world(cx, cy, ang, x, y) for x, y in pts]


def ushape_poly(cx, cy, ang, w, h, t):
    """U footprint (8 verts) opening to +y, leg thickness t."""
    pts = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (w / 2 - t, h / 2),
           (w / 2 - t, -h / 2 + t), (-w / 2 + t, -h / 2 + t), (-w / 2 + t, h / 2), (-w / 2, h / 2)]
    return [local_to_world(cx, cy, ang, x, y) for x, y in pts]


# ---------------------------------------------------------------- network layout
JUNC = {"A0": (190.0, 180.0), "B0": (420.0, 240.0),
        "A1": (250.0, 440.0), "B1": (500.0, 500.0)}
# external stub end nodes: id -> (x, y)
STUB_END = {
    "left0": (50.0, 160.0), "bottom0": (170.0, 50.0),
    "right0": (570.0, 265.0), "bottom1": (445.0, 100.0),
    "left1": (100.0, 460.0), "top0": (225.0, 590.0),
    "right1": (640.0, 470.0), "top1": (530.0, 650.0),
}
# interior corridors (both directions) with a gentle bow
CORRIDORS = [("A0", "B0", 5.0), ("B0", "A0", 5.0),
             ("A1", "B1", -5.0), ("B1", "A1", -5.0),
             ("A0", "A1", 4.0), ("A1", "A0", 4.0),
             ("B0", "B1", -4.0), ("B1", "B0", -4.0)]
# external stubs: (entry_id, exit_id, end_node, junction_node, bow)
#   entry edge goes end -> junction ; exit edge goes junction -> end
STUBS = [
    ("left0A0", "A0left0", "left0", "A0", 3.0),
    ("bottom0A0", "A0bottom0", "bottom0", "A0", 3.0),
    ("right0B0", "B0right0", "right0", "B0", 3.0),
    ("bottom1B0", "B0bottom1", "bottom1", "B0", 3.0),
    ("left1A1", "A1left1", "left1", "A1", 3.0),
    ("top0A1", "A1top0", "top0", "A1", 3.0),
    ("right1B1", "B1right1", "right1", "B1", 3.0),
    ("top1B1", "B1top1", "top1", "B1", 3.0),
]


def shape_str(pts):
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)


def write_network():
    os.makedirs(OUT_DIR, exist_ok=True)
    # nodes
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<nodes>"]
    for jid, (x, y) in JUNC.items():
        lines.append(f'    <node id="{jid}" x="{x:.2f}" y="{y:.2f}" type="traffic_light"/>')
    for nid, (x, y) in STUB_END.items():
        lines.append(f'    <node id="{nid}" x="{x:.2f}" y="{y:.2f}" type="priority"/>')
    lines.append("</nodes>")
    open(NOD_PATH, "w", encoding="utf-8").write("\n".join(lines) + "\n")

    # edges (each directed edge carries an explicit curved shape)
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<edges>"]
    for a, b, bow in CORRIDORS:
        pts = curve(JUNC[a], JUNC[b], bow)
        lines.append(f'    <edge id="{a}{b}" from="{a}" to="{b}" numLanes="2" speed="13.89" shape="{shape_str(pts)}"/>')
    for eid, xid, end, jn, bow in STUBS:
        end_xy = STUB_END[end]
        jn_xy = JUNC[jn]
        pts = curve(end_xy, jn_xy, bow)            # entry centreline end -> junction
        lines.append(f'    <edge id="{eid}" from="{end}" to="{jn}" numLanes="2" speed="13.89" shape="{shape_str(pts)}"/>')
        lines.append(f'    <edge id="{xid}" from="{jn}" to="{end}" numLanes="2" speed="13.89" shape="{shape_str(pts[::-1])}"/>')
    lines.append("</edges>")
    open(EDG_PATH, "w", encoding="utf-8").write("\n".join(lines) + "\n")

    cmd = [os.path.join(BIN, "netconvert"),
           "--node-files", NOD_PATH, "--edge-files", EDG_PATH,
           "--output-file", NET_PATH,
           "--junctions.corner-detail", "8",
           "--tls.guess", "true",
           "--default.lanewidth", str(LANE_W),
           "--no-turnarounds", "true",
           "--offset.disable-normalization", "false",
           "--verbose"]
    env = dict(os.environ, SUMO_HOME=SUMO_HOME, Path=BIN + os.pathsep + os.environ.get("Path", ""))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    if r.returncode != 0:
        raise SystemExit("netconvert failed")
    return cmd


# ---------------------------------------------------------------- obstacles
def build_obstacles(net):
    obs = []
    for e in net.getEdges():
        if e.isSpecial():
            continue
        for lane in e.getLanes():
            w = lane.getWidth()
            w = w if w and w > 0 else LANE_W
            obs.append(buffer_polyline(lane.getShape(), w / 2.0 + CLEAR))
    for n in net.getNodes():
        if n.getType() == "traffic_light" and not n.getID().startswith(":"):
            x, y = n.getCoord()
            obs.append(circle_poly(x, y, JUNC_R))
    return obs


def clear_of(poly, obs):
    return not any(polys_intersect(poly, o) for o in obs)


# ---------------------------------------------------------------- scenery
BUILD_COLS = [(218, 218, 211), (206, 206, 198)]      # #DADAD3 / #CECEC6
PARK_COL = (205, 228, 190)                            # #CDE4BE
POND_COL = (168, 212, 236)                            # #A8D4EC
TREE_COLS = [(139, 181, 122), (120, 165, 104)]        # #8BB57A / #78A568

BLOCKS = {
    "west": [JUNC["A0"], JUNC["A1"], STUB_END["left1"], STUB_END["left0"]],
    "east": [JUNC["B0"], JUNC["B1"], STUB_END["right1"], STUB_END["right0"]],
    "south": [JUNC["A0"], JUNC["B0"], STUB_END["bottom1"], STUB_END["bottom0"]],
    "north": [JUNC["A1"], JUNC["B1"], STUB_END["top1"], STUB_END["top0"]],
    "center": [JUNC["A0"], JUNC["B0"], JUNC["B1"], JUNC["A1"]],
}


def centroid(poly):
    return (sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly))


def block_angle(poly):
    (x0, y0), (x1, y1) = poly[0], poly[1]
    return math.atan2(y1 - y0, x1 - x0)


def place_buildings(obs):
    polys = []
    import random
    rnd = random.Random(42)
    bid = 0
    for name in ("west", "east", "south", "north"):
        blk = BLOCKS[name]
        cx, cy = centroid(blk)
        ang = block_angle(blk)
        # local half-extents of the block in its own frame
        loc = [rot(p[0] - cx, p[1] - cy, -ang) for p in blk]
        xs = [p[0] for p in loc]; ys = [p[1] for p in loc]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        # candidate grid
        step = 30.0
        gx = x0 + 12
        while gx + 12 < x1:
            gy = y0 + 12
            while gy + 12 < y1:
                w = rnd.uniform(16, 24)
                h = rnd.uniform(14, 22)
                lx, ly = gx + w / 2, gy + h / 2
                if lx + w / 2 < x1 and ly + h / 2 < y1:
                    kind = rnd.random()
                    t = min(w, h) * rnd.uniform(0.35, 0.5)
                    if kind < 0.55:
                        poly = rect_poly(*local_to_world(cx, cy, ang, lx, ly), ang, w, h)
                    elif kind < 0.8:
                        poly = lshape_poly(*local_to_world(cx, cy, ang, lx, ly), ang, w, h, t)
                    else:
                        poly = ushape_poly(*local_to_world(cx, cy, ang, lx, ly), ang, w, h, t)
                    if is_simple(poly) and clear_of(poly, obs):
                        col = BUILD_COLS[bid % 2]
                        polys.append((f"bld_{bid}", col, "-6", poly))
                        bid += 1
                gy += step
            gx += step
    return polys, bid


def shrink_to_clear(poly, obs, cx, cy, f=0.92, minf=0.15):
    """Scale polygon about (cx,cy) until it clears all obstacles (5 m buffer)."""
    cur = poly
    while f > minf and not clear_of(cur, obs):
        f *= 0.9
        cur = [(cx + (x - cx) * f, cy + (y - cy) * f) for x, y in poly]
    return cur, f


def place_park(obs):
    polys = []
    import random
    rnd = random.Random(7)
    blk = BLOCKS["center"]
    cx, cy = centroid(blk)
    park = []
    for i in range(22):
        a = 2 * math.pi * i / 22
        r = 70 + rnd.uniform(-10, 12)
        park.append((cx + r * math.cos(a), cy + r * math.sin(a) * 0.82))
    park, pf = shrink_to_clear(park, obs, cx, cy)
    if is_simple(park) and clear_of(park, obs):
        polys.append(("park_central", PARK_COL, "-8", park))
    # pond inside park (kept well within the shrunken park)
    pond = circle_poly(cx - 6, cy + 3, 16.0 * pf, 16)
    pond, _ = shrink_to_clear(pond, obs, cx, cy)
    if is_simple(pond) and clear_of(pond, obs) and point_in_poly((cx, cy), park):
        polys.append(("pond_central", POND_COL, "-7", pond))
    # pocket greens in outer blocks
    for i, name in enumerate(("west", "east", "south", "north")):
        blk = BLOCKS[name]
        pcx, pcy = centroid(blk)
        pocket = circle_poly(pcx, pcy, 18.0, 14)
        pocket, _ = shrink_to_clear(pocket, obs, pcx, pcy)
        if is_simple(pocket) and clear_of(pocket, obs):
            polys.append((f"pocket_{i}", PARK_COL, "-8", pocket))
    return polys


def place_trees(obs, parks):
    polys = []
    import random
    rnd = random.Random(11)
    tid = 0
    # tree clusters inside each park polygon
    for pid, _col, _layer, poly in parks:
        xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
        bx0, bx1, by0, by1 = min(xs), max(xs), min(ys), max(ys)
        tries = 0
        placed = 0
        while placed < 10 and tries < 200:
            tries += 1
            r = rnd.uniform(3.5, 6.0)
            tx = rnd.uniform(bx0 + r, bx1 - r)
            ty = rnd.uniform(by0 + r, by1 - r)
            if not point_in_poly((tx, ty), poly):
                continue
            tpoly = circle_poly(tx, ty, r, 8)
            if clear_of(tpoly, obs):
                polys.append((f"tree_{tid}", TREE_COLS[tid % 2], "-5", tpoly))
                tid += 1; placed += 1
    # avenue-lining trees: sample along each interior corridor, offset to the side
    for a, b, bow in [("A0", "B0", 5.0), ("A1", "B1", -5.0), ("A0", "A1", 4.0), ("B0", "B1", -4.0)]:
        pts = curve(JUNC[a], JUNC[b], bow, 8)
        for i in range(1, len(pts) - 1):
            x, y = pts[i]
            ux, uy = unit(pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1])
            for side in (-1, 1):
                r = 4.0
                tx, ty = x - uy * side * (LANE_W + CLEAR + r), y + ux * side * (LANE_W + CLEAR + r)
                tpoly = circle_poly(tx, ty, r, 8)
                if clear_of(tpoly, obs):
                    polys.append((f"tree_{tid}", TREE_COLS[tid % 2], "-5", tpoly))
                    tid += 1
    return polys


def write_scenery(obs):
    buildings, nb = place_buildings(obs)
    parks = place_park(obs)
    trees = place_trees(obs, parks)
    allp = buildings + parks + trees

    # verify: simple + closed + clearance
    for pid, _c, _l, poly in allp:
        assert is_simple(poly), f"self-intersecting polygon {pid}"
        assert clear_of(poly, obs), f"clearance violation {pid}"

    def fmt(poly):
        return " ".join(f"{x:.2f},{y:.2f}" for x, y in poly)

    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<!-- generated by build_organic_map.py (organic2x2) -->', "<additional>"]
    for pid, (r, g, b), layer, poly in allp:
        out.append(f'    <poly id="{pid}" type="visual" layer="{layer}" '
                   f'color="{r},{g},{b}" fillColor="{r},{g},{b}" fill="1" shape="{fmt(poly)}"/>')
    out.append("</additional>")
    open(POLY_PATH, "w", encoding="utf-8").write("\n".join(out) + "\n")
    return len(buildings), len(parks), len(trees), len(allp)


# ---------------------------------------------------------------- gui settings
GUI_XML = """<?xml version="1.0" encoding="UTF-8"?>
<viewsettings>
    <scheme name="real world">
        <opengl antialiase="0" dither="0" fps="0" drawBoundaries="0"/>
        <background backgroundColor="238,238,233" showGrid="0" gridXSize="100" gridYSize="100" gridColor="255,255,255"/>
        <edges laneEdgeMode="0" scaleMode="0" laneShowBorders="1" showBikeMarkings="1" showLinkDecals="0" showRails="0" hideConnectors="0" widthExaggeration="1.00">
            <colorScheme name="uniform">
                <entry color="76,84,94" name="uniform"/>
            </colorScheme>
        </edges>
        <junctions junctionMode="0" drawShape="1" drawLinkTLIndex="0" drawLinkJunctionIndex="0">
            <colorScheme name="uniform">
                <entry color="76,84,94" name="uniform"/>
            </colorScheme>
        </junctions>
        <vehicles vehicleMode="0" vehicleQuality="2" vehicle_minSize="2.20" vehicle_exaggeration="1.20" showBlinker="1">
            <colorScheme name="given/assigned vehicle color">
                <entry color="240,220,60"/>
            </colorScheme>
        </vehicles>
    </scheme>
    <viewport zoom="170" x="345" y="350" angle="0"/>
    <delay value="40"/>
    <snapshot>
        <file value="organic2x2.png"/>
    </snapshot>
</viewsettings>
"""


def write_gui():
    open(GUI_PATH, "w", encoding="utf-8").write(GUI_XML)


# ---------------------------------------------------------------- routes + config
def write_routes_and_config():
    demand = os.path.join(HERE, "demand_gen.py")
    env = dict(os.environ, SUMO_HOME=SUMO_HOME, Path=BIN + os.pathsep + os.environ.get("Path", ""))
    subprocess.run([sys.executable, demand, "--net", NET_PATH,
                    "--scenario", "normal_peak", "--seed", "9000", "--scale", "1.0",
                    "--n-amb", "3", "--split", "val", "--out", ROUTE_PATH],
                   check=True, env=env)
    cfg = f"""<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <input>
        <net-file value="organic2x2.net.xml"/>
        <route-files value="organic2x2_routes.rou.xml"/>
        <additional-files value="buildings.poly.xml"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="3600"/>
        <step-length value="1"/>
    </time>
    <processing>
        <time-to-teleport value="-1"/>
    </processing>
</configuration>
"""
    open(CFG_PATH, "w", encoding="utf-8").write(cfg)


def validate():
    env = dict(os.environ, SUMO_HOME=SUMO_HOME, Path=BIN + os.pathsep + os.environ.get("Path", ""))
    cmd = [os.path.join(BIN, "sumo"), "-c", CFG_PATH,
           "--step-length", "1", "--end", "50", "--no-step-log", "true"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    return r


# ---------------------------------------------------------------- main
def main():
    write_network()
    net = sumolib.net.readNet(NET_PATH)
    obs = build_obstacles(net)
    nb, npk, nt, ntot = write_scenery(obs)
    write_gui()
    write_routes_and_config()
    res = validate()

    # summary
    interior = ["A0B0", "B0A0", "A1B1", "B1A1", "A0A1", "A1A0", "B0B1", "B1B0"]
    print("\n=== organic2x2 build summary ===")
    print("interior corridor edge lengths (m):")
    for eid in interior:
        e = net.getEdge(eid)
        print(f"  {eid}: {e.getLength():.1f}")
    # confirm identical rendering attributes on the 4 interior corridors
    attrs = set()
    for eid in interior:
        e = net.getEdge(eid)
        for lane in e.getLanes():
            attrs.add((lane.getSpeed(), round(lane.getWidth(), 2) if lane.getWidth() > 0 else LANE_W, e.getID()[0]))
    print(f"polygons: {ntot} (buildings={nb}, parks/ponds={npk}, trees={nt})")
    print(f"distinct (speed,width) across interior lanes: {sorted({(s, w) for s, w, _ in attrs})}")
    print(f"gui antialiase=0 (fill-gap fix), roads 76,84,94, laneShowBorders=1, hideConnectors=0")
    warn = (res.stderr or "") + (res.stdout or "")
    warns = [l for l in warn.splitlines() if "Warning" in l or "Error" in l]
    print(f"sumo --end 50 exit={res.returncode}; warnings/errors={len(warns)}")
    for l in warns[:20]:
        print("  " + l)
    if res.returncode != 0:
        sys.stderr.write(res.stdout + res.stderr)
        raise SystemExit("validation failed")


if __name__ == "__main__":
    main()