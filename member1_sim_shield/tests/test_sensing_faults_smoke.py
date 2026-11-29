#!/usr/bin/env python3
"""Smoke tests for sensing_api and faults_api.

Run with: pytest member1_sim_shield/tests/test_sensing_faults_smoke.py
No SUMO binary needed; uses mocked traci.
"""
import os
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHIELD = os.path.abspath(os.path.join(HERE, "..", "shield"))
if SHIELD not in sys.path:
    sys.path.insert(0, SHIELD)

import sensing
import faults


class MockTraci:
    """Minimal traci mock for deterministic testing."""
    def __init__(self):
        self.lanes = {
            "A0": ["bottom0A0_0", "bottom0A0_1", "left0A0_0", "left0A0_1",
                   "top0A0_0", "top0A0_1", "right0A0_0", "right0A0_1"],
            "A1": ["bottom0A1_0", "bottom0A1_1", "left0A1_0", "left0A1_1",
                   "top0A1_0", "top0A1_1", "right0A1_0", "right0A1_1"],
            "B0": ["bottom0B0_0", "bottom0B0_1", "left0B0_0", "left0B0_1",
                   "top0B0_0", "top0B0_1", "right0B0_0", "right0B0_1"],
            "B1": ["bottom0B1_0", "bottom0B1_1", "left0B1_0", "left0B1_1",
                   "top0B1_0", "top0B1_1", "right0B1_0", "right0B1_1"],
        }
        self.lane_data = {}
        self.vehicle_data = {}
        self._init_data()

        class TrafficLight:
            def __init__(self, outer):
                self.outer = outer
            def getControlledLinks(self, tl_id):
                links = []
                for lane in self.outer.lanes.get(tl_id, []):
                    links.append([(lane, 0, 0)])
                return links

        class Lane:
            def __init__(self, outer):
                self.outer = outer
            def getLastStepVehicleNumber(self, lane_id):
                return self.outer.lane_data.get(lane_id, {}).get("queue", 0)
            def getLastStepOccupancy(self, lane_id):
                return self.outer.lane_data.get(lane_id, {}).get("occupancy", 0.0)
            def getLastStepMeanSpeed(self, lane_id):
                return self.outer.lane_data.get(lane_id, {}).get("speed", 0.0)
            def getLastStepVehicleIDs(self, lane_id):
                return self.outer.lane_data.get(lane_id, {}).get("vehicles", [])

        class Vehicle:
            def __init__(self, outer):
                self.outer = outer
            def getTypeID(self, vid):
                return self.outer.vehicle_data.get(vid, {}).get("type", "passenger")
            def getLanePosition(self, vid):
                return self.outer.vehicle_data.get(vid, {}).get("pos", 0.0)
            def getSpeed(self, vid):
                return self.outer.vehicle_data.get(vid, {}).get("speed", 0.0)

        self.trafficlight = TrafficLight(self)
        self.lane = Lane(self)
        self.vehicle = Vehicle(self)

    def _init_data(self):
        for tl, lanes in self.lanes.items():
            for lane in lanes:
                self.lane_data[lane] = {
                    "queue": 5,
                    "occupancy": 0.3,
                    "speed": 8.0,
                    "vehicles": [f"veh_{lane}_1", f"veh_{lane}_2"]
                }
                for vid in self.lane_data[lane]["vehicles"]:
                    self.vehicle_data[vid] = {"type": "passenger", "pos": 40.0, "speed": 8.0}

        self.lane_data["bottom0A0_0"]["vehicles"] = ["amb_1", "veh_bottom0A0_0_2"]
        self.vehicle_data["amb_1"] = {"type": "ambulance", "pos": 50.0, "speed": 10.0}


@pytest.fixture(autouse=True)
def patch_traci(monkeypatch):
    mock = MockTraci()
    import sensing as sensing_mod
    monkeypatch.setattr(sensing_mod, "traci", mock)
    yield mock


def test_sensing_ideal_mode_returns_ground_truth():
    """Ideal mode (sensor_accuracy=1.0, noise_scale=0.0) returns exact detector readings."""
    params = {
        "window_m": 80,
        "miss_prob": 0.05,
        "queue_noise_sd": 1.0,
        "latency_steps": 1,
        "amb_detect_prob": {"within_100m": 0.9, "within_150m": 0.5},
        "amb_false_pos_per_min_per_approach": 0.002
    }
    model = sensing.SensingModel(params, seed=42, noise_scale=0.0)

    obs = model.observe("A0", 100)

    assert "policy" in obs
    assert "shield_only" in obs
    assert "features" in obs["policy"]
    assert "lane_valid" in obs["policy"]

    features = obs["policy"]["features"]
    lane_valid = obs["policy"]["lane_valid"]

    assert len(features) > 0
    assert len(lane_valid) == len(features) / 3
    assert all(v is True for v in lane_valid)

    for i in range(0, len(features), 3):
        assert features[i] == 5.0
        assert features[i+1] == 0.3
        assert features[i+2] == 8.0


def test_sensing_degraded_mode_empirical_accuracy():
    """Degraded mode (noise_scale=1.0) produces noisy readings with expected characteristics."""
    params = {
        "window_m": 80,
        "miss_prob": 0.05,
        "queue_noise_sd": 1.0,
        "latency_steps": 1,
        "amb_detect_prob": {"within_100m": 0.9, "within_150m": 0.5},
        "amb_false_pos_per_min_per_approach": 0.002
    }
    model = sensing.SensingModel(params, seed=123, noise_scale=1.0)

    obs = model.observe("A0", 200)

    features = obs["policy"]["features"]
    lane_valid = obs["policy"]["lane_valid"]

    assert len(features) > 0
    assert len(lane_valid) == len(features) / 3

    for i in range(0, len(features), 3):
        queue = features[i]
        occ = features[i+1]
        speed = features[i+2]
        assert queue >= 0
        assert 0.0 <= occ <= 1.0
        assert speed >= 0.0


def test_sensing_deterministic_seed_reproducibility():
    """Same seed produces identical observations."""
    params = {
        "window_m": 80,
        "miss_prob": 0.05,
        "queue_noise_sd": 1.0,
        "latency_steps": 1,
        "amb_detect_prob": {"within_100m": 0.9, "within_150m": 0.5},
        "amb_false_pos_per_min_per_approach": 0.002
    }

    model1 = sensing.SensingModel(params, seed=999, noise_scale=1.0)
    model2 = sensing.SensingModel(params, seed=999, noise_scale=1.0)

    obs1 = model1.observe("A0", 100)
    obs2 = model2.observe("A0", 100)

    assert obs1["policy"]["features"] == obs2["policy"]["features"]
    assert obs1["policy"]["lane_valid"] == obs2["policy"]["lane_valid"]
    assert obs1["shield_only"]["amb"] == obs2["shield_only"]["amb"]


def test_sensing_ambulance_detection_structure():
    """Ambulance detection returns proper structure with prob, dist, speed."""
    params = {
        "window_m": 80,
        "miss_prob": 0.05,
        "queue_noise_sd": 1.0,
        "latency_steps": 1,
        "amb_detect_prob": {"within_100m": 0.9, "within_150m": 0.5},
        "amb_false_pos_per_min_per_approach": 0.002
    }
    model = sensing.SensingModel(params, seed=42, noise_scale=0.0)

    obs = model.observe("A0", 100)
    amb = obs["shield_only"]["amb"]

    assert "prob" in amb
    assert "dist_m" in amb
    assert "speed_mps" in amb
    assert isinstance(amb["prob"], float)
    assert amb["prob"] >= 0.0


def test_faults_api_dropout_and_bias():
    """Fault injector correctly reports dropout and bias events."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("""
description: test scenario
faults:
  - type: dropout
    start_t: 100
    end_t: 200
    junction: A0
    lanes: ["bottom0A0_0"]
    params: {}
  - type: bias
    start_t: 300
    end_t: 400
    junction: A0
    lanes: ["left0A0_0"]
    params: {bias: -0.3}
  - type: camera_loss
    start_t: 500
    end_t: 600
    junction: A1
    lanes: ["top0A1"]
    params: {}
""")
        scenario_path = f.name

    try:
        injector = faults.FaultInjector(scenario_path, seed=42)

        injector.step(150)
        assert injector.should_dropout("A0", "bottom0A0_0") is True
        assert injector.should_dropout("A0", "bottom0A0_1") is False

        injector.step(350)
        bias = injector.get_bias("A0", "left0A0_0")
        assert abs(bias - 0.7) < 0.001

        injector.step(550)
        assert injector.camera_lost("A1", "top0A1") is True

        summary = injector.get_summary()
        assert summary["n_events"] == 3
        assert summary["events"][0]["type"] == "dropout"
    finally:
        os.unlink(scenario_path)


def test_faults_api_controller_crash_and_link_loss():
    """Fault injector handles controller_crash and link_loss types."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("""
description: crash and link loss test
faults:
  - type: controller_crash
    start_t: 1000
    end_t: 1030
    junction: B1
    params: {}
  - type: link_loss
    start_t: 0
    end_t: 3600
    junction: A0
    params: {}
""")
        scenario_path = f.name

    try:
        injector = faults.FaultInjector(scenario_path, seed=1)

        injector.step(1010)
        assert injector.controller_crashed("B1") is True

        injector.step(100)
        assert injector.link_lost("A0") is True
        assert injector.link_lost("A1") is False
    finally:
        os.unlink(scenario_path)


def test_faults_api_deterministic_seed():
    """Fault injector is deterministic with same seed."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("""
faults:
  - type: dropout
    start_t: 100
    end_t: 200
    junction: A0
    params: {}
""")
        scenario_path = f.name

    try:
        inj1 = faults.FaultInjector(scenario_path, seed=42)
        inj2 = faults.FaultInjector(scenario_path, seed=42)

        inj1.step(150)
        inj2.step(150)

        assert inj1.active == inj2.active
    finally:
        os.unlink(scenario_path)


def test_feature_order_defined():
    """FEATURE_ORDER is defined and non-empty."""
    assert hasattr(sensing, "FEATURE_ORDER")
    assert isinstance(sensing.FEATURE_ORDER, list)
    assert len(sensing.FEATURE_ORDER) > 0
    assert all(isinstance(f, str) for f in sensing.FEATURE_ORDER)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])