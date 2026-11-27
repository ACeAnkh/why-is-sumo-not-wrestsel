"""Unit tests for the single KPI source (metrics.py) and the I-5 replay/geometry exporter.

Run with:  pytest member1_sim_shield/tests/test_metrics_replay.py
No SUMO binary is needed: tripinfo and replay frames are synthetic; the geometry exporter and
the stop-at-red analyser read the real grid2x2.net.xml.
"""
import gzip
import json
import os
import sys

import jsonschema
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SUMO = os.path.abspath(os.path.join(HERE, "..", "sumo_env"))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if SUMO not in sys.path:
    sys.path.insert(0, SUMO)

import metrics  # noqa: E402
import replay_recorder  # noqa: E402

NET = os.path.join(SUMO, "grid2x2.net.xml")
TELEMETRY_SCHEMA = os.path.join(REPO, "shared", "telemetry_schema.json")
GEOMETRY_SCHEMA = os.path.join(REPO, "shared", "network_geometry.schema.json")
INDEX_SCHEMA = os.path.join(REPO, "shared", "replay_index.schema.json")


# --------------------------------------------------------------------------- fixtures
def _write_tripinfo(path, rows, run_end=3800.0):
    out = ['<?xml version="1.0" encoding="UTF-8"?>', "<tripinfos>"]
    for r in rows:
        arrival = r.get("arrival")
        duration = r.get("dur")
        if duration is None:
            duration = (arrival - r["depart"]) if arrival is not None else (run_end - r["depart"])
        attrs = [
            ("id", r["id"]), ("vType", r.get("vt", "passenger")),
            ("depart", "%.2f" % r["depart"]),
            ("departLane", r.get("lane", "bottom0A0_0")),
            ("departDelay", "%.2f" % r.get("ddelay", 0.0)),
            ("duration", "%.2f" % duration),
            ("routeLength", "%.2f" % r.get("route", 0.0)),
            ("waitingTime", "%.2f" % r.get("wait", 0.0)),
            ("timeLoss", "%.2f" % r.get("loss", 0.0)),
        ]
        if arrival is not None:
            attrs.append(("arrival", "%.2f" % arrival))
            attrs.append(("arrivalLane", r.get("arr_lane", r.get("lane", "bottom0A0_0"))))
        if r.get("wc") is not None:
            attrs.append(("waitingCount", str(r["wc"])))
        out.append("  <tripinfo " + " ".join('%s="%s"' % a for a in attrs) + ">")
        out.append('    <emissions CO2_abs="%.1f"/>' % r.get("co2", 0.0))
        out.append("  </tripinfo>")
    out.append("</tripinfos>")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return str(path)


MAIN_ROWS = [
    # warm-up: departs before the window, arrival before the window -> not measured
    dict(id="warm", vt="passenger", depart=100, arrival=200, wait=5, loss=10, route=500,
         lane="bottom0A0_0", co2=100000),
    dict(id="p2", vt="passenger", depart=400, arrival=700, wait=30, loss=45, route=500,
         lane="bottom0A0_0", co2=200000),
    dict(id="p3", vt="passenger", depart=500, arrival=900, wait=60, loss=90, route=500,
         lane="bottom0A0_1", ddelay=10, co2=300000),
    dict(id="b1", vt="bus", depart=600, arrival=1000, wait=120, loss=150, route=500,
         lane="left0A0_0", ddelay=20, co2=1000000),
    # ambulances on opposite-side (2-junction) corridors
    dict(id="a1", vt="ambulance", depart=900, arrival=1200, wait=40, loss=70, route=480,
         lane="left0A0_1", arr_lane="right0B0_0", co2=150000, wc=2),
    dict(id="a2", vt="ambulance", depart=1000, arrival=1400, wait=20, loss=30, route=480,
         lane="top0A1_0", arr_lane="bottom1B0_0", ddelay=5, co2=140000, wc=1),
    # departs after the window -> not measured, arrives after the window -> not throughput
    dict(id="p4", vt="passenger", depart=3400, arrival=3500, wait=10, loss=12, route=500,
         lane="top1B1_0", co2=100000),
    # unfinished measured vehicle: counted, never dropped
    dict(id="p5", vt="passenger", depart=2000, arrival=None, wait=200, loss=300, route=500,
         lane="right0B0_0", co2=50000),
    # unfinished, departed after the window: still in the network at 3600
    dict(id="p6", vt="passenger", depart=3500, arrival=None, wait=50, loss=60, route=500,
         lane="right1B1_0", co2=60000),
    # measured, arrives exactly at 3600 -> not "remaining at 3600"
    dict(id="p7", vt="passenger", depart=3200, arrival=3600, wait=100, loss=120, route=500,
         lane="top1B1_0", co2=250000),
    # measured, arrives before 3600 -> not remaining
    dict(id="p8", vt="passenger", depart=3100, arrival=3400, wait=40, loss=50, route=500,
         lane="top1B1_1", co2=210000),
]


@pytest.fixture
def main_tripinfo(tmp_path):
    return _write_tripinfo(tmp_path / "tripinfo.xml", MAIN_ROWS)


# --------------------------------------------------------------------------- metrics
def test_measurement_window_and_flow(main_tripinfo):
    k = metrics.kpis(main_tripinfo)
    assert k["n_measured"] == 8                 # departures in [300, 3300]
    assert k["n_departed_window"] == 8
    assert k["n_arrived_window"] == 5           # arrivals in [300, 3300]
    assert k["throughput_veh_h"] == pytest.approx(5 / (3000 / 3600))
    assert k["n_unfinished"] == 1               # p5 only


def test_remaining_in_network_at_3600(main_tripinfo):
    k = metrics.kpis(main_tripinfo)
    # p5 (unfinished) and p6 (departed 3500, unfinished); p7 arrives exactly at 3600
    assert k["n_remaining_at_3600"] == 2
    assert k["pct_remaining_at_3600"] == pytest.approx(100.0 * 2 / 11)


def test_wait_depart_delay_and_tails(main_tripinfo):
    k = metrics.kpis(main_tripinfo)
    assert k["avg_wait_s"] == pytest.approx(610 / 8)
    assert k["avg_depart_delay_s"] == pytest.approx(35 / 8)   # entry-queue delay, reported separately
    assert k["p95_wait_s"] == 120
    assert k["max_wait_s"] == 200
    assert k["avg_timeloss_s"] == pytest.approx(855 / 8)
    assert k["person_wait_s"] == pytest.approx(4425 / 43.5)
    assert k["co2_g_per_veh_km"] == pytest.approx(2300 / 3.96)


def test_equity_breakdowns(main_tripinfo):
    k = metrics.kpis(main_tripinfo)
    assert k["worst_approach_avg_wait_s"] == pytest.approx(200.0)
    assert k["by_approach"]["bottom"]["n"] == 2
    assert k["by_approach"]["bottom"]["avg_wait_s"] == pytest.approx(45.0)
    assert k["by_approach"]["left"]["avg_wait_s"] == pytest.approx(80.0)
    assert k["by_approach"]["top"]["avg_wait_s"] == pytest.approx(160 / 3)
    assert k["by_approach"]["right"]["avg_wait_s"] == pytest.approx(200.0)
    assert k["by_mode"]["passenger"]["n"] == 5
    assert k["by_mode"]["passenger"]["avg_wait_s"] == pytest.approx(86.0)
    assert k["by_mode"]["bus"]["avg_wait_s"] == pytest.approx(120.0)
    assert k["by_mode"]["ambulance"]["avg_wait_s"] == pytest.approx(30.0)
    assert len(metrics.equity_rows(k)) == 7      # 4 approaches + 3 modes


def test_ambulance_corridor_kpis(main_tripinfo):
    k = metrics.kpis(main_tripinfo, amb_red_stops={"a1": 1, "a2": 0})
    assert k["amb_n"] == 2
    assert k["amb_corridor_n"] == 2              # both opposite-side (2-junction) corridors
    assert k["amb_corridor_length_m"] == pytest.approx(480.0)
    assert k["amb_timeloss_mean_s"] == pytest.approx(50.0)
    assert k["amb_corridor_timeloss_mean_s"] == pytest.approx(50.0)
    assert k["amb_stops_mean"] == pytest.approx(1.5)          # waitingCount
    assert k["amb_corridor_stops_mean"] == pytest.approx(1.5)
    assert k["amb_corridor_stops_at_red_total"] == 1          # from the replay analyser
    assert k["amb_corridor_stops_at_red_mean"] == pytest.approx(0.5)
    # without a replay the red-stop KPI is explicitly unknown, not invented
    assert metrics.kpis(main_tripinfo)["amb_corridor_stops_at_red_mean"] is None


def test_boundaries_are_inclusive(tmp_path):
    rows = [
        dict(id="e1", depart=300, arrival=300, wait=1, loss=1, route=100, lane="left0A0_0"),
        dict(id="e2", depart=3300, arrival=3300, wait=2, loss=2, route=100, lane="left0A0_1"),
        dict(id="before", depart=299.99, arrival=3299, wait=3, loss=3, route=100, lane="top0A1_0"),
        dict(id="after", depart=3300.01, arrival=3300.5, wait=4, loss=4, route=100, lane="top0A1_1"),
    ]
    k = metrics.kpis(_write_tripinfo(tmp_path / "edges.xml", rows))
    assert k["n_measured"] == 2                  # exactly 300 and 3300 included
    assert k["n_arrived_window"] == 3            # 'before' arrives inside the window
    assert k["throughput_veh_h"] == pytest.approx(3 / (3000 / 3600))


def test_empty_measurement_returns_full_schema(tmp_path):
    k = metrics.kpis(_write_tripinfo(tmp_path / "empty.xml", [MAIN_ROWS[0]]))
    assert k["n_measured"] == 0
    assert k["avg_wait_s"] is None
    assert k["p95_wait_s"] is None
    assert k["worst_approach_avg_wait_s"] is None
    assert k["throughput_veh_h"] == 0.0
    assert k["by_approach"] == {} and k["by_mode"] == {}


def test_kpis_cover_contract_required_keys(main_tripinfo):
    import yaml
    contracts = yaml.safe_load(open(os.path.join(REPO, "shared", "contracts.yaml"), encoding="utf-8"))
    required = set(contracts["kpi_required"]["from_G1"]) - {"controller", "seed"}
    k = metrics.kpis(main_tripinfo)
    assert required <= set(k), "metrics.py misses contract keys: %s" % sorted(required - set(k))


# --------------------------------------------------------------------------- bootstrap
def test_paired_bootstrap_ci_no_difference():
    ci = metrics.paired_bootstrap_ci([10, 20, 30], [10, 20, 30])
    assert ci["n_resamples"] == 10000
    assert ci["point"] == pytest.approx(0.0)
    assert ci["lo"] == pytest.approx(0.0)
    assert ci["hi"] == pytest.approx(0.0)
    assert ci["win_rate"] == 0.0


def test_paired_bootstrap_ci_improvement_and_determinism():
    a = [8, 16, 24, 32]
    b = [10, 20, 30, 40]
    ci1 = metrics.paired_bootstrap_ci(a, b, seed=7)
    ci2 = metrics.paired_bootstrap_ci(a, b, seed=7)
    assert ci1 == ci2                             # deterministic
    assert ci1["point"] == pytest.approx(-20.0)
    assert ci1["lo"] == pytest.approx(-20.0)
    assert ci1["hi"] == pytest.approx(-20.0)
    assert ci1["win_rate"] == 1.0
    abs_ci = metrics.paired_bootstrap_ci(a, b, relative=False, seed=7)
    assert abs_ci["point"] == pytest.approx(-5.0)


def test_paired_bootstrap_ci_validates_pairing():
    with pytest.raises(ValueError):
        metrics.paired_bootstrap_ci([1, 2], [1])


# --------------------------------------------------------------------------- geometry
def test_geometry_export_matches_schema(tmp_path):
    out = tmp_path / "network_geometry.json"
    data = replay_recorder.export_network_geometry(NET, str(out))
    schema = json.load(open(GEOMETRY_SCHEMA, encoding="utf-8"))
    jsonschema.validate(json.load(open(out, encoding="utf-8")), schema)

    assert data["net"] == "grid2x2"
    assert data["bounds"] == [0.0, 0.0, 750.0, 750.0]
    assert {"A0", "A1", "B0", "B1"} <= set(data["junctions"])
    assert data["junctions"]["A0"] == [250.0, 250.0]
    assert not [j for j in data["junctions"] if j.startswith(":")]
    assert len(data["edges"]) == 24
    assert not [e for e in data["edges"] if e.startswith(":")]
    assert data["edges"]["A0A1"]["lanes"] == 2
    assert len(data["edges"]["A0A1"]["shape"]) >= 2
    # centreline of the two lanes (x = 254.8 and 251.6), not lane 0's offset
    assert data["edges"]["A0A1"]["shape"][0][0] == pytest.approx(253.2)


# --------------------------------------------------------------------------- replay
def _replay(tmp_path):
    rec = replay_recorder.ReplayRecorder(
        scenario="normal_peak", seed=100000, arm="A0_fixed", net="grid2x2",
        median_seed_of=[100000, 100001, 100002])
    rec.add_frame(
        t=400,
        tls={"A0": {"state": "GGGgrrrrGGGgrrrr", "phase": 0, "t_in_phase": 0.0}},
        veh=[dict(id="p1", type="passenger", x=254.8, y=235.0, angle=0.0, speed=5.0,
                  wait=10.0, loss=12.0, route=100.0, origin="bottom0A0", depart=400.0)],
        events=["shield_override=0"],
    )
    rec.add_frame(
        t=401,
        tls={"A0": {"state": "rrrrGGGgrrrrGGGg", "phase": 2, "t_in_phase": 1.0}},
        veh=[dict(id="amb_1", type="ambulance", x=245.2, y=480.0, angle=180.0, speed=0.0,
                  wait=20.0, loss=30.0, route=80.0, origin="top0A1", depart=401.0)],
        tier="T0_PPO", evp=["A0"],
    )
    path = rec.write(str(tmp_path / "run"))
    return path


def test_replay_matches_schema(tmp_path):
    path = _replay(tmp_path)
    assert path.endswith("replay.json.gz")
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    schema = json.load(open(TELEMETRY_SCHEMA, encoding="utf-8"))
    jsonschema.validate(payload, schema)

    header = payload["header"]
    assert header["version"] == 2 and header["dt_s"] == 1
    assert header["arm"] == "A0_fixed" and header["label"] == "SIMULATION"
    assert header["median_seed_of"] == [100000, 100001, 100002]
    assert payload["vehicle_ids"] == ["p1", "amb_1"]
    assert len(payload["frames"]) == 2
    assert payload["frames"][0]["tls"]["A0"]["phase"] == 0
    assert payload["frames"][1]["tier"] == "T0_PPO"
    assert payload["frames"][1]["evp"] == ["A0"]
    assert payload["frames"][0]["veh"][0][:2] == [0, 0]      # passenger type code 0
    assert payload["frames"][1]["veh"][0][:2] == [1, 2]      # ambulance type code 2
    kpi = payload["frames"][1]["kpi"]
    for key in ("avg_wait_s", "person_wait_s", "p95_wait_s", "worst_approach_wait_s"):
        assert isinstance(kpi[key], (int, float))


def test_replay_rejects_bad_arm_and_rate():
    with pytest.raises(ValueError):
        replay_recorder.ReplayRecorder("normal_peak", 1, "fixed")
    with pytest.raises(ValueError):
        replay_recorder.ReplayRecorder("normal_peak", 1, "A0_fixed", dt_s=2)


def test_index_upsert_and_schema(tmp_path):
    index = str(tmp_path / "replays" / "index.json")
    path_a = "results/runs/normal_peak/100000/A0_fixed/replay.json.gz"
    replay_recorder.update_replay_index(
        index, replay_recorder.make_index_entry("normal_peak", "A0_fixed", 100000, "base",
                                                path_a, [100000, 100001]))
    # same key replaces, does not duplicate
    replay_recorder.update_replay_index(
        index, replay_recorder.make_index_entry("normal_peak", "A0_fixed", 100000, "base",
                                                path_a, [100000, 100001, 100002]))
    data = replay_recorder.update_replay_index(
        index, replay_recorder.make_index_entry("normal_peak", "A0_fixed", 100000, "amb_entry_0",
                                                path_a, [100000, 100001]))
    schema = json.load(open(INDEX_SCHEMA, encoding="utf-8"))
    jsonschema.validate(json.load(open(index, encoding="utf-8")), schema)
    assert data["version"] == 1
    assert len(data["entries"]) == 2
    assert [e["variant"] for e in data["entries"]] == ["amb_entry_0", "base"]
    assert all("\\" not in e["path"] for e in data["entries"])


def test_median_seed_picker():
    scores = {100000: {"avg_wait_s": 40}, 100001: {"avg_wait_s": 10},
              100002: {"avg_wait_s": 30}}
    seed, seeds = replay_recorder.pick_median_seed(scores, key="avg_wait_s")
    assert seed == 100002 and seeds == [100000, 100001, 100002]


# --------------------------------------------------------------------------- stops at red
def test_stops_at_red_detection_on_real_net():
    vehicle_ids = ["amb_x", "amb_y"]
    red = "rrrrGGGgrrrrGGGg"      # bottom0A0 links 8..11 are red
    green = "GGGgrrrrGGGgrrrr"    # bottom0A0 links 8..11 are green
    frames = [
        {"t": 0, "tls": {"A0": {"state": red}},
         "veh": [[0, 2, 254.8, 235.0, 0.0, 0.0]]},
        {"t": 1, "tls": {"A0": {"state": red}},
         "veh": [[0, 2, 254.8, 235.0, 0.0, 0.0]]},          # debounced: same stop
        {"t": 2, "tls": {"A0": {"state": green}},
         "veh": [[0, 2, 254.8, 235.0, 0.0, 0.0]]},          # green: no stop
        {"t": 3, "tls": {"A0": {"state": red}},
         "veh": [[1, 2, 254.8, 235.0, 0.0, 0.0]]},          # second ambulance
        {"t": 4, "tls": {"A0": {"state": red}},
         "veh": [[0, 2, 254.8, 235.0, 0.0, 10.0]]},         # moving: not a stop
    ]
    result = replay_recorder.detect_stops_at_red(frames, vehicle_ids, NET)
    assert result["per_vehicle"] == {"amb_x": 1, "amb_y": 1}
    assert result["total"] == 2
    assert result["n_ambulances"] == 2
    assert result["mean"] == pytest.approx(1.0)
    assert result["by_junction"]["A0"] == 2
