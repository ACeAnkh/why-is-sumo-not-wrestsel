import xml.etree.ElementTree as ET, math, os

def totlen(path):
    root = ET.parse(path).getroot()
    tot = 0.0; n = 0
    for e in root.findall("edge"):
        if e.get("id", "").startswith(":"):
            continue
        for ln in e.findall("lane"):
            sh = ln.get("shape")
            if not sh:
                continue
            pts = [tuple(map(float, p.split(","))) for p in sh.split()]
            for i in range(1, len(pts)):
                tot += math.hypot(pts[i][0] - pts[i-1][0], pts[i][1] - pts[i-1][1])
            n += 1
    return tot, n

base = "member1_sim_shield\\sumo_env"
for name in ["grid2x2.net.xml", "organic\\organic2x2.net.xml"]:
    p = os.path.join(base, name)
    t, n = totlen(p)
    print("%s total lane length = %.1f m over %d lanes" % (name, t, n))
