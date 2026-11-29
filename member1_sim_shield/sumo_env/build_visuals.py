#!/usr/bin/env python3
"""Generate a clean, light-gray cartographic SUMO basemap for the 2x2 grid.

Every polygon is a 4-vertex axis-aligned rectangle on layers -8 to -5.
Zero polygons on layer >= 0. Deterministic random.Random(42).
"""
import os
import re
import random
import sumolib

HERE = os.path.dirname(os.path.abspath(__file__))
NET_PATH = os.path.join(HERE, "grid2x2.net.xml")
VIS_DIR = os.path.join(HERE, "visuals")

SEEN = set()
CUR_BOX = None

BG_COLOR = (242, 243, 245)
PARCEL_FAINT = (234, 236, 239)
PARK_SAGE = (220, 232, 220)
WATER_BLUE = (212, 228, 240)
WALKWAY = (234, 236, 239)
HOSPITAL_PARCEL = (239, 230, 231)
BUILDING_TONES = [
    (220, 224, 230),
    (211, 216, 223),
    (226, 229, 234),
]
ROAD_HALF_WIDTH = 4.8
SIDEWALK_SETBACK = 5.0
BORDER_SETBACK = 8.0
MAP_MIN = 0.0
MAP_MAX = 750.0

GRID_COORDS = [250.0, 500.0]


def _rgb(c):
    return tuple(v / 255.0 for v in c)


def _uid(pid):
    if pid not in SEEN:
        SEEN.add(pid)
        return pid
    i = 2
    while f"{pid}_{i}" in SEEN:
        i += 1
    u = f"{pid}_{i}"
    SEEN.add(u)
    return u


def _rect(x0, y0, x1, y1):
    assert x0 < x1 and y0 < y1, (x0, y0, x1, y1)
    return f"{x0:.2f},{y0:.2f} {x1:.2f},{y0:.2f} {x1:.2f},{y1:.2f} {x0:.2f},{y1:.2f}"


def _extent(shape):
    xs, ys = [], []
    for tok in shape.split():
        x, y = tok.split(",")
        xs.append(float(x))
        ys.append(float(y))
    return min(xs), min(ys), max(xs), max(ys)


def _poly(polys, pid, color, shape, layer):
    pid = _uid(pid)
    r, g, b = color
    assert layer in ("-8", "-7", "-6", "-5"), (pid, layer)
    toks = shape.split()
    assert len(toks) == 4, (pid, len(toks))
    if CUR_BOX is not None:
        ex0, ey0, ex1, ey1 = _extent(shape)
        bx0, by0, bx1, by1 = CUR_BOX
        assert ex0 >= bx0 - 0.02 and ey0 >= by0 - 0.02 and ex1 <= bx1 + 0.02 and ey1 <= by1 + 0.02, (
            "block polygon outside its box", pid, CUR_BOX, (ex0, ey0, ex1, ey1))
    polys.append(
        f'    <poly id="{pid}" type="visual" layer="{layer}" color="{r:.3f},{g:.3f},{b:.3f}" '
        f'fillColor="{r:.3f},{g:.3f},{b:.3f}" fill="1" shape="{shape}"/>'
    )


def _add_rect_building(polys, x0, y0, x1, y1, tone_idx, pid, layer="-6"):
    """Add a single rectangular building footprint."""
    color = _rgb(BUILDING_TONES[tone_idx % len(BUILDING_TONES)])
    _poly(polys, pid, color, _rect(x0, y0, x1, y1), layer)


def _courtyard_block(polys, bx0, by0, bx1, by1, rnd, base_id, tone_indices):
    """Perimeter courtyard: 4 rectangles framing an inner courtyard + inner infill."""
    w = bx1 - bx0
    h = by1 - by0
    depth = rnd.uniform(min(w, h) * 0.18, min(w, h) * 0.25)
    cx0 = bx0 + depth
    cy0 = by0 + depth
    cx1 = bx1 - depth
    cy1 = by1 - depth
    assert cx0 < cx1 and cy0 < cy1
    _add_rect_building(polys, bx0, by0, bx1, cy0, tone_indices[0], f"{base_id}_s")  # south
    _add_rect_building(polys, bx0, cy1, bx1, by1, tone_indices[1], f"{base_id}_n")  # north
    _add_rect_building(polys, bx0, cy0, cx0, cy1, tone_indices[2], f"{base_id}_w")  # west
    _add_rect_building(polys, cx1, cy0, bx1, cy1, tone_indices[3], f"{base_id}_e")  # east
    # inner infill buildings
    ix0, iy0, ix1, iy1 = cx0 + 4, cy0 + 4, cx1 - 4, cy1 - 4
    if ix1 - ix0 > 20 and iy1 - iy0 > 20:
        for i in range(rnd.randint(5, 8)):
            bw = rnd.uniform(10, 18)
            bh = rnd.uniform(10, 18)
            x = rnd.uniform(ix0, ix1 - bw)
            y = rnd.uniform(iy0, iy1 - bh)
            _add_rect_building(polys, x, y, x + bw, y + bh, tone_indices[i % 4], f"{base_id}_in{i}", "-5")


def _l_shaped_corner(polys, bx0, by0, bx1, by1, rnd, base_id, tone_indices, corner="bl"):
    """L-shaped mid-rise corner building from 2 flush rectangles + secondary wings."""
    w = bx1 - bx0
    h = by1 - by0
    leg_w = rnd.uniform(w * 0.35, w * 0.55)
    leg_h = rnd.uniform(h * 0.35, h * 0.55)
    n_tones = len(tone_indices)
    if corner == "bl":
        _add_rect_building(polys, bx0, by0, bx0 + leg_w, by1, tone_indices[0], f"{base_id}_v")
        _add_rect_building(polys, bx0 + leg_w, by0, bx1, by0 + leg_h, tone_indices[1 % n_tones], f"{base_id}_h")
        # secondary wing
        _add_rect_building(polys, bx0 + leg_w + 6, by0 + leg_h + 6, bx1 - 6, by1 - 6, tone_indices[2 % n_tones], f"{base_id}_w1", "-5")
        # additional infill
        for i in range(rnd.randint(3, 5)):
            bw = rnd.uniform(10, 16)
            bh = rnd.uniform(10, 16)
            x = rnd.uniform(bx0 + leg_w + 8, bx1 - 8 - bw)
            y = rnd.uniform(by0 + leg_h + 8, by1 - 8 - bh)
            _add_rect_building(polys, x, y, x + bw, y + bh, tone_indices[(i+1) % n_tones], f"{base_id}_in{i}", "-5")
    elif corner == "br":
        _add_rect_building(polys, bx1 - leg_w, by0, bx1, by1, tone_indices[0], f"{base_id}_v")
        _add_rect_building(polys, bx0, by0, bx1 - leg_w, by0 + leg_h, tone_indices[1 % n_tones], f"{base_id}_h")
        _add_rect_building(polys, bx0 + 6, by0 + leg_h + 6, bx1 - leg_w - 6, by1 - 6, tone_indices[2 % n_tones], f"{base_id}_w1", "-5")
        for i in range(rnd.randint(3, 5)):
            bw = rnd.uniform(10, 16)
            bh = rnd.uniform(10, 16)
            x = rnd.uniform(bx0 + 8, bx1 - leg_w - 8 - bw)
            y = rnd.uniform(by0 + leg_h + 8, by1 - 8 - bh)
            _add_rect_building(polys, x, y, x + bw, y + bh, tone_indices[(i+1) % n_tones], f"{base_id}_in{i}", "-5")
    elif corner == "tl":
        _add_rect_building(polys, bx0, by0, bx0 + leg_w, by1, tone_indices[0], f"{base_id}_v")
        _add_rect_building(polys, bx0 + leg_w, by1 - leg_h, bx1, by1, tone_indices[1 % n_tones], f"{base_id}_h")
        _add_rect_building(polys, bx0 + leg_w + 6, by0 + 6, bx1 - 6, by1 - leg_h - 6, tone_indices[2 % n_tones], f"{base_id}_w1", "-5")
        for i in range(rnd.randint(3, 5)):
            bw = rnd.uniform(10, 16)
            bh = rnd.uniform(10, 16)
            x = rnd.uniform(bx0 + leg_w + 8, bx1 - 8 - bw)
            y = rnd.uniform(by0 + 8, by1 - leg_h - 8 - bh)
            _add_rect_building(polys, x, y, x + bw, y + bh, tone_indices[(i+1) % n_tones], f"{base_id}_in{i}", "-5")
    elif corner == "tr":
        _add_rect_building(polys, bx1 - leg_w, by0, bx1, by1, tone_indices[0], f"{base_id}_v")
        _add_rect_building(polys, bx0, by1 - leg_h, bx1 - leg_w, by1, tone_indices[1 % n_tones], f"{base_id}_h")
        _add_rect_building(polys, bx0 + 6, by0 + 6, bx1 - leg_w - 6, by1 - leg_h - 6, tone_indices[2 % n_tones], f"{base_id}_w1", "-5")
        for i in range(rnd.randint(3, 5)):
            bw = rnd.uniform(10, 16)
            bh = rnd.uniform(10, 16)
            x = rnd.uniform(bx0 + 8, bx1 - leg_w - 8 - bw)
            y = rnd.uniform(by0 + 8, by1 - leg_h - 8 - bh)
            _add_rect_building(polys, x, y, x + bw, y + bh, tone_indices[(i+1) % n_tones], f"{base_id}_in{i}", "-5")


def _parallel_rows(polys, bx0, by0, bx1, by1, rnd, base_id, tone_indices, orientation="horizontal"):
    """Parallel urban row buildings with 6-12m alleys + cross wings."""
    w = bx1 - bx0
    h = by1 - by0
    n_tones = len(tone_indices)
    if orientation == "horizontal":
        num = rnd.randint(5, 6)
        total_gap = rnd.uniform(6.0, 9.0) * (num - 1)
        building_h = (h - total_gap - 8) / num
        y = by0 + 4
        for i in range(num):
            if y + building_h > by1 - 4:
                break
            _add_rect_building(polys, bx0 + 4, y, bx1 - 4, y + building_h, tone_indices[i % n_tones], f"{base_id}_r{i}")
            if i < num - 1:
                gap = rnd.uniform(6.0, 9.0)
                # cross connector
                if rnd.random() < 0.6:
                    cw = rnd.uniform(8, 14)
                    cx = rnd.uniform(bx0 + 10, bx1 - 10 - cw)
                    _add_rect_building(polys, cx, y + building_h, cx + cw, y + building_h + gap, tone_indices[(i+2)%n_tones], f"{base_id}_c{i}", "-5")
            y += building_h + (rnd.uniform(6.0, 9.0) if i < num - 1 else 0)
    else:
        num = rnd.randint(5, 6)
        total_gap = rnd.uniform(6.0, 9.0) * (num - 1)
        building_w = (w - total_gap - 8) / num
        x = bx0 + 4
        for i in range(num):
            if x + building_w > bx1 - 4:
                break
            _add_rect_building(polys, x, by0 + 4, x + building_w, by1 - 4, tone_indices[i % n_tones], f"{base_id}_r{i}")
            if i < num - 1:
                gap = rnd.uniform(6.0, 9.0)
                if rnd.random() < 0.6:
                    ch = rnd.uniform(8, 14)
                    cy = rnd.uniform(by0 + 10, by1 - 10 - ch)
                    _add_rect_building(polys, x + building_w, cy, x + building_w + gap, cy + ch, tone_indices[(i+2)%n_tones], f"{base_id}_c{i}", "-5")
            x += building_w + (rnd.uniform(6.0, 9.0) if i < num - 1 else 0)


def _setback_slabs(polys, bx0, by0, bx1, by1, rnd, base_id, tone_indices):
    """Setback commercial slabs with varied proportions + podium pieces."""
    w = bx1 - bx0
    h = by1 - by0
    num = rnd.randint(5, 6)
    n_tones = len(tone_indices)
    if w > h:
        total_gap = rnd.uniform(8.0, 11.0) * (num - 1)
        slab_w = (w - total_gap - 8) / num
        x = bx0 + 4
        for i in range(num):
            if x + slab_w > bx1 - 4:
                break
            slab_h = rnd.uniform(h * 0.35, h * 0.65)
            max_y_off = h - slab_h - 8
            y_off = rnd.uniform(4, max(4.0, max_y_off))
            _add_rect_building(polys, x, by0 + y_off, x + slab_w, by0 + y_off + slab_h, tone_indices[i % n_tones], f"{base_id}_s{i}")
            # podium extension
            if rnd.random() < 0.5:
                pw = rnd.uniform(6, 12)
                ph = rnd.uniform(8, 16)
                px = x + rnd.uniform(0, slab_w - pw)
                py = by0 + y_off + slab_h + 2
                if py + ph < by1 - 4:
                    _add_rect_building(polys, px, py, px + pw, py + ph, tone_indices[(i+1)%n_tones], f"{base_id}_p{i}", "-5")
            x += slab_w + rnd.uniform(8.0, 11.0)
    else:
        total_gap = rnd.uniform(8.0, 11.0) * (num - 1)
        slab_h = (h - total_gap - 8) / num
        y = by0 + 4
        for i in range(num):
            if y + slab_h > by1 - 4:
                break
            slab_w = rnd.uniform(w * 0.35, w * 0.65)
            max_x_off = w - slab_w - 8
            x_off = rnd.uniform(4, max(4.0, max_x_off))
            _add_rect_building(polys, bx0 + x_off, y, bx0 + x_off + slab_w, y + slab_h, tone_indices[i % n_tones], f"{base_id}_s{i}")
            if rnd.random() < 0.5:
                pw = rnd.uniform(8, 16)
                ph = rnd.uniform(6, 12)
                px = bx0 + x_off + slab_w + 2
                py = y + rnd.uniform(0, slab_h - ph)
                if px + pw < bx1 - 4:
                    _add_rect_building(polys, px, py, px + pw, py + ph, tone_indices[(i+1)%n_tones], f"{base_id}_p{i}", "-5")
            y += slab_h + rnd.uniform(8.0, 11.0)


def _hospital_campus(polys, bx0, by0, bx1, by1, rnd, base_id):
    """Hospital campus: parcel pad + multi-wing footprint (layer -6/-5)."""
    _poly(polys, f"{base_id}_parcel", _rgb(HOSPITAL_PARCEL), _rect(bx0, by0, bx1, by1), "-8")
    w = bx1 - bx0
    h = by1 - by0
    cx = (bx0 + bx1) / 2
    cy = (by0 + by1) / 2
    wing_w = w * 0.28
    wing_h = h * 0.35
    gap = min(w, h) * 0.08
    _add_rect_building(polys, cx - wing_w - gap, by0 + h * 0.1, cx - gap, by0 + h * 0.1 + wing_h, 0, f"{base_id}_w1", "-6")
    _add_rect_building(polys, cx + gap, by0 + h * 0.1, cx + wing_w + gap, by0 + h * 0.1 + wing_h, 1, f"{base_id}_w2", "-6")
    _add_rect_building(polys, bx0 + w * 0.1, cy - wing_h / 2, bx0 + w * 0.1 + wing_w, cy + wing_h / 2, 2, f"{base_id}_w3", "-5")
    _add_rect_building(polys, bx1 - w * 0.1 - wing_w, cy - wing_h / 2, bx1 - w * 0.1, cy + wing_h / 2, 0, f"{base_id}_w4", "-5")
    _add_rect_building(polys, cx - wing_w / 2, by1 - h * 0.15 - wing_h, cx + wing_w / 2, by1 - h * 0.15, 1, f"{base_id}_w5", "-6")
    # additional pavilions
    for i in range(rnd.randint(4, 6)):
        pw = rnd.uniform(12, 20)
        ph = rnd.uniform(12, 20)
        px = rnd.uniform(bx0 + 6, bx1 - 6 - pw)
        py = rnd.uniform(by0 + 6, by1 - 6 - ph)
        # avoid main wings
        if not (cx - wing_w - gap - 10 < px + pw and px < cx + wing_w + gap + 10 and by0 + h * 0.1 - 10 < py + ph and py < by0 + h * 0.1 + wing_h + 10):
            _add_rect_building(polys, px, py, px + pw, py + ph, (i+2)%3, f"{base_id}_pav{i}", "-5")


def _park_with_water(polys, bx0, by0, bx1, by1, rnd, base_id, has_water=False):
    """Park parcel with optional water basin and walkways + pavilions."""
    _poly(polys, f"{base_id}_park", _rgb(PARK_SAGE), _rect(bx0, by0, bx1, by1), "-8")
    if has_water:
        w = bx1 - bx0
        h = by1 - by0
        cx = (bx0 + bx1) / 2
        cy = (by0 + by1) / 2
        bw = w * 0.35
        bh = h * 0.25
        _poly(polys, f"{base_id}_water", _rgb(WATER_BLUE), _rect(cx - bw/2, cy - bh/2, cx + bw/2, cy + bh/2), "-7")
    wx = bx0 + (bx1 - bx0) * 0.15
    wy = by0 + (by1 - by0) * 0.5
    _poly(polys, f"{base_id}_walk1", _rgb(WALKWAY), _rect(wx, by0 + 4, wx + 3, by1 - 4), "-7")
    _poly(polys, f"{base_id}_walk2", _rgb(WALKWAY), _rect(bx0 + 4, wy, bx1 - 4, wy + 3), "-7")
    # park pavilions
    for i in range(rnd.randint(4, 6)):
        pw = rnd.uniform(8, 14)
        ph = rnd.uniform(8, 14)
        px = rnd.uniform(bx0 + 6, bx1 - 6 - pw)
        py = rnd.uniform(by0 + 6, by1 - 6 - ph)
        _add_rect_building(polys, px, py, px + pw, py + ph, i % len(BUILDING_TONES), f"{base_id}_pav{i}", "-6")


def _urban_parcel(polys, bx0, by0, bx1, by1, base_id):
    """Faint urban parcel pad for downtown/commercial blocks."""
    _poly(polys, f"{base_id}_parcel", _rgb(PARCEL_FAINT), _rect(bx0, by0, bx1, by1), "-8")


def _scattered_infill(polys, bx0, by0, bx1, by1, rnd, base_id, tone_indices, count_range=(7, 10)):
    """Add scattered small buildings across the block."""
    w = bx1 - bx0
    h = by1 - by0
    n = rnd.randint(*count_range)
    for i in range(n):
        bw = rnd.uniform(10, 18)
        bh = rnd.uniform(10, 18)
        x = rnd.uniform(bx0 + 6, bx1 - 6 - bw)
        y = rnd.uniform(by0 + 6, by1 - 6 - bh)
        _add_rect_building(polys, x, y, x + bw, y + bh, tone_indices[i % len(tone_indices)], f"{base_id}_infill{i}", "-5")


def compute_block_boxes(net):
    """Compute 9 safe city-block boxes with setbacks from roads and borders."""
    junctions = [n for n in net.getNodes() if n.getType() == "traffic_light" and not n.getID().startswith(":")]
    xs = sorted({round(j.getCoord()[0], 3) for j in junctions})
    ys = sorted({round(j.getCoord()[1], 3) for j in junctions})
    assert xs == [250.0, 500.0] and ys == [250.0, 500.0], (xs, ys)

    road_offset = ROAD_HALF_WIDTH + SIDEWALK_SETBACK
    x_edges = [MAP_MIN + BORDER_SETBACK]
    for xc in xs:
        x_edges.append(xc - road_offset)
        x_edges.append(xc + road_offset)
    x_edges.append(MAP_MAX - BORDER_SETBACK)

    y_edges = [MAP_MIN + BORDER_SETBACK]
    for yc in ys:
        y_edges.append(yc - road_offset)
        y_edges.append(yc + road_offset)
    y_edges.append(MAP_MAX - BORDER_SETBACK)

    boxes = {}
    for ri in range(3):
        for ci in range(3):
            x0, x1 = x_edges[ci * 2], x_edges[ci * 2 + 1]
            y0, y1 = y_edges[ri * 2], y_edges[ri * 2 + 1]
            assert x0 < x1 and y0 < y1, (ri, ci, x0, x1, y0, y1)
            boxes[(ri, ci)] = (x0, y0, x1, y1)
    return boxes


def build_polys(net_path=NET_PATH):
    global CUR_BOX, SEEN
    SEEN.clear()
    rnd = random.Random(42)
    net = sumolib.net.readNet(net_path)
    boxes = compute_block_boxes(net)

    polys = []

    for ri in range(3):
        for ci in range(3):
            bx0, by0, bx1, by1 = boxes[(ri, ci)]
            b = f"b{ri}{ci}"
            CUR_BOX = (bx0, by0, bx1, by1)

            tone_idx = (ri * 3 + ci) % len(BUILDING_TONES)
            t_inds = [(tone_idx + i) % len(BUILDING_TONES) for i in range(4)]

            if (ri, ci) == (1, 0):
                _park_with_water(polys, bx0, by0, bx1, by1, rnd, b, has_water=True)
                _scattered_infill(polys, bx0, by0, bx1, by1, rnd, b, t_inds, (3, 5))
            elif (ri, ci) == (0, 2):
                _park_with_water(polys, bx0, by0, bx1, by1, rnd, b, has_water=False)
                _scattered_infill(polys, bx0, by0, bx1, by1, rnd, b, t_inds, (3, 5))
            elif (ri, ci) == (2, 0):
                _hospital_campus(polys, bx0, by0, bx1, by1, rnd, b)
                _scattered_infill(polys, bx0, by0, bx1, by1, rnd, b, t_inds, (2, 4))
            else:
                _urban_parcel(polys, bx0, by0, bx1, by1, b)

                typ = (ri * 3 + ci) % 4
                if typ == 0:
                    _courtyard_block(polys, bx0, by0, bx1, by1, rnd, b, t_inds)
                elif typ == 1:
                    corners = ["bl", "br", "tl", "tr"]
                    _l_shaped_corner(polys, bx0, by0, bx1, by1, rnd, b, t_inds, corners[(ri + ci) % 4])
                elif typ == 2:
                    _parallel_rows(polys, bx0, by0, bx1, by1, rnd, b, t_inds[:4], "horizontal" if (bx1 - bx0) > (by1 - by0) else "vertical")
                elif typ == 3:
                    _setback_slabs(polys, bx0, by0, bx1, by1, rnd, b, t_inds[:4])
                _scattered_infill(polys, bx0, by0, bx1, by1, rnd, b, t_inds, (2, 4))

            CUR_BOX = None

    assert 110 <= len(polys) <= 180, f"polygon count {len(polys)} out of range [110, 180]"
    ids = [re.search(r'id="([^"]+)"', p).group(1) for p in polys]
    assert len(ids) == len(set(ids)), "duplicate ids"

    header = ['<?xml version="1.0" encoding="UTF-8"?>',
              '<!-- generated by build_visuals.py -->',
              '<additional>']
    return "\n".join(header + polys + ["</additional>"]) + "\n"


GUI_SETTINGS = """<?xml version="1.0" encoding="UTF-8"?>
<viewsettings>
    <viewport zoom="155" x="375" y="375" angle="0"/>
    <delay value="40"/>
    <opengl antialiase="1" dither="0"/>
    <background backgroundColor="242,243,245" showGrid="0"/>
    <edges laneEdgeMode="0" scaleMode="0" laneShowBorders="1" showLinkDecals="0" showRails="0" hideConnectors="1" widthExaggeration="1.00">
        <colorScheme name="uniform"><entry color="63,69,77"/></colorScheme>
    </edges>
    <junctions junctionMode="0" drawShape="1" drawLinkTLIndex="0" drawLinkJunctionIndex="0">
        <colorScheme name="uniform"><entry color="63,69,77"/></colorScheme>
    </junctions>
    <vehicles vehicleQuality="2" vehicle_minSize="2.20" vehicle_exaggeration="1.20" showBlinker="1">
        <colorScheme name="by vType">
            <entry vType="passenger" color="240,220,60"/>
            <entry vType="bus" color="86,156,214"/>
            <entry vType="ambulance" color="229,57,53"/>
        </colorScheme>
    </vehicles>
</viewsettings>
"""


def main():
    os.makedirs(VIS_DIR, exist_ok=True)
    out = build_polys()
    with open(os.path.join(VIS_DIR, "buildings.poly.xml"), "w", encoding="utf-8") as f:
        f.write(out)
    with open(os.path.join(VIS_DIR, "gui-settings.xml"), "w", encoding="utf-8") as f:
        f.write(GUI_SETTINGS)
    print("total polygons:", len(re.findall(r'<poly ', out)))
    from collections import Counter
    print("layer summary:", dict(Counter(re.findall(r'layer="([^"]+)"', out))))


if __name__ == "__main__":
    main()