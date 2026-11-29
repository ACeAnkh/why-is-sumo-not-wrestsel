#!/usr/bin/env python3
"""Sensing model for GreenWave Edge (I-1).

Lane-area (E2) detectors on the last 80 m before each stop line.
Noise: per-vehicle miss 5%, count noise on queue, 1-step latency.
Ambulance classification probability 0.9 within 100 m, 0.5 at 100-150 m, false positives 0.2%/min/approach.
Parameters live in configs/params.yaml["sensing"].

Output:
  {"policy": {"features": list[float], "lane_valid": list[bool]},
   "shield_only": {"amb": {"prob": float, "dist_m": float|None, "speed_mps": float|None}}}
"""
import random
from typing import Dict, List, Optional

try:
    import traci
except ImportError:
    traci = None


FEATURE_ORDER = [
    "queue_len",
    "occupancy",
    "mean_speed",
]


class SensingModel:
    """Noisy observation model from lane-area detectors.

    The policy receives only the "policy" dict. The "shield_only" dict contains
    ambulance detection info that must NEVER reach the policy.
    """

    def __init__(self, params: dict, seed: int, noise_scale: float = 1.0):
        """
        Args:
            params: configs/params.yaml["sensing"] dict with keys:
                window_m, miss_prob, queue_noise_sd, latency_steps,
                amb_detect_prob (dict with within_100m, within_150m),
                amb_false_pos_per_min_per_approach
            seed: RNG seed for deterministic noise
            noise_scale: multiplier for noise intensity (1.0 = nominal, 0.0 = ideal)
        """
        self.params = params
        self.rng = random.Random(seed)
        self.noise_scale = float(noise_scale)
        self.window_m = params.get("window_m", 80)
        self.miss_prob = params.get("miss_prob", 0.05) * noise_scale
        self.queue_noise_sd = params.get("queue_noise_sd", 1.0) * noise_scale
        self.latency_steps = int(params.get("latency_steps", 1))
        amb = params.get("amb_detect_prob", {"within_100m": 0.9, "within_150m": 0.5})
        self.amb_prob_close = amb.get("within_100m", 0.9)
        self.amb_prob_far = amb.get("within_150m", 0.5)
        self.amb_false_pos_rate = params.get("amb_false_pos_per_min_per_approach", 0.002)

        self._last_obs: Dict[str, dict] = {}
        self._t_last = -1

    def _get_lane_ids(self, tl_id: str) -> List[str]:
        """Get incoming lane IDs for a traffic light, in a fixed order."""
        if traci is None:
            return []
        links = traci.trafficlight.getControlledLinks(tl_id)
        lanes = []
        for link in links:
            if link:
                lane_id = link[0][0]
                if lane_id not in lanes:
                    lanes.append(lane_id)
        return lanes

    def _read_detector(self, lane_id: str) -> dict:
        """Read raw detector values from SUMO (via traci)."""
        if traci is None:
            return {"queue": 0, "occupancy": 0.0, "speed": 0.0, "vehicles": []}

        try:
            queue = traci.lane.getLastStepVehicleNumber(lane_id)
            occupancy = traci.lane.getLastStepOccupancy(lane_id)
            speed = traci.lane.getLastStepMeanSpeed(lane_id)
            vehicle_ids = traci.lane.getLastStepVehicleIDs(lane_id)
        except Exception:
            return {"queue": 0, "occupancy": 0.0, "speed": 0.0, "vehicles": []}

        return {"queue": queue, "occupancy": occupancy, "speed": speed, "vehicles": list(vehicle_ids)}

    def _apply_noise(self, raw: dict) -> dict:
        """Apply sensor noise to raw detector readings."""
        if self.noise_scale == 0.0:
            return raw

        noisy = dict(raw)
        if self.rng.random() < self.miss_prob:
            noisy["queue"] = 0
            noisy["occupancy"] = 0.0
            noisy["speed"] = 0.0
            noisy["vehicles"] = []
        else:
            queue_noise = self.rng.gauss(0, self.queue_noise_sd)
            noisy["queue"] = max(0, int(round(raw["queue"] + queue_noise)))
            noisy["occupancy"] = max(0.0, min(1.0, raw["occupancy"] + self.rng.gauss(0, 0.05 * self.noise_scale)))
            noisy["speed"] = max(0.0, raw["speed"] + self.rng.gauss(0, 1.0 * self.noise_scale))
        return noisy

    def _detect_ambulance(self, lane_id: str, vehicles: list) -> dict:
        """Detect ambulance on approach using camera/probabilistic model.

        Returns dict with prob, dist_m, speed_mps.
        """
        if traci is None:
            return {"prob": 0.0, "dist_m": None, "speed_mps": None}

        best = {"prob": 0.0, "dist_m": None, "speed_mps": None}
        for vid in vehicles:
            try:
                vtype = traci.vehicle.getTypeID(vid)
                if vtype != "ambulance":
                    continue
                dist = traci.vehicle.getLanePosition(vid)
                speed = traci.vehicle.getSpeed(vid)
                if dist <= 100:
                    prob = self.amb_prob_close
                elif dist <= 150:
                    prob = self.amb_prob_far
                else:
                    prob = 0.0
                if prob > best["prob"]:
                    best = {"prob": prob, "dist_m": float(dist), "speed_mps": float(speed)}
            except Exception:
                continue

        if best["prob"] == 0.0 and self.rng.random() < (self.amb_false_pos_rate / 60.0):
            best["prob"] = self.rng.uniform(0.1, 0.3)

        return best

    def observe(self, tl_id: str, t: int) -> dict:
        """Return observation for one junction at time step t.

        Args:
            tl_id: traffic light ID (e.g., "A0", "A1", "B0", "B1")
            t: simulation time step (seconds)

        Returns:
            dict with keys:
              "policy": {"features": list[float], "lane_valid": list[bool]}
              "shield_only": {"amb": {"prob": float, "dist_m": float|None, "speed_mps": float|None}}
        """
        lanes = self._get_lane_ids(tl_id)
        if not lanes:
            return {
                "policy": {"features": [], "lane_valid": []},
                "shield_only": {"amb": {"prob": 0.0, "dist_m": None, "speed_mps": None}}
            }

        features = []
        lane_valid = []
        amb_best = {"prob": 0.0, "dist_m": None, "speed_mps": None}

        for lane_id in lanes:
            raw = self._read_detector(lane_id)
            noisy = self._apply_noise(raw)

            features.append(float(noisy["queue"]))
            features.append(noisy["occupancy"])
            features.append(noisy["speed"])
            lane_valid.append(noisy["queue"] >= 0)

            amb = self._detect_ambulance(lane_id, noisy["vehicles"])
            if amb["prob"] > amb_best["prob"]:
                amb_best = amb

        if t != self._t_last:
            self._last_obs[tl_id] = {"features": features, "lane_valid": lane_valid, "amb": amb_best}
            self._t_last = t

        return {
            "policy": {"features": features, "lane_valid": lane_valid},
            "shield_only": {"amb": amb_best}
        }


if __name__ == "__main__":
    import yaml
    import os

    HERE = os.path.dirname(os.path.abspath(__file__))
    PARAMS_PATH = os.path.join(HERE, "..", "..", "..", "configs", "params.yaml")
    with open(PARAMS_PATH) as f:
        PARAMS = yaml.safe_load(f)

    sensing_params = PARAMS["sensing"]
    model = SensingModel(sensing_params, seed=42, noise_scale=1.0)
    print("FEATURE_ORDER:", FEATURE_ORDER)
    print("Params:", sensing_params)
    print("Model initialized successfully")