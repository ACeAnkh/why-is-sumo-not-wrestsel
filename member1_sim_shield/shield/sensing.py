#!/usr/bin/env python3
"""Sensing model for GreenWave Edge (I-1).

Lane-area (E2) detectors on the last 80 m before each stop line.
Noise: per-vehicle miss 5%, count noise on queue, 1-step latency.
Ambulance classification probability 0.9 within 100 m, 0.5 at 100-150 m, false positives 0.2%/min/approach.
Parameters live in configs/params.yaml["sensing"].

Output:
  {"policy": {"features": list[float], "lane_valid": list[bool]},
   "shield_only": {"amb": {"prob": float, "dist_m": float|None, "speed_mps": float|None}}}

S1/S2 RL EXTENSION (additive, backward compatible):
  When constructed WITHOUT ``source`` (legacy callers: faults.py, the M1 smoke test) the
  model behaves exactly as before: ``observe()`` returns the per-lane
  ``[queue, occupancy, speed]`` triples and ``FEATURE_ORDER`` describes that legacy layout
  via ``LEGACY_FEATURE_ORDER``. When constructed WITH ``source`` (the RL env_wrapper, I-2)
  ``observe()`` returns the 20-feature S1/S2 layout (``OBS_ORDER`` = 18 per-junction
  features + 2 neighbour features) with a per-approach ambulance *urgency* scalar in the
  policy half; ambulance identity stays in ``shield_only``. The slot order (not the network
  lane id) is the contract, identical for 2x2 and 4x4 so a policy transfers unchanged.
"""
import random
from typing import Dict, List, Optional

try:
    import traci
except ImportError:
    traci = None

# --------------------------------------------------------------------------- S1/S2 RL layout
N_APPROACH = 4
N_PHASE_SLOTS = 4

# 18 per-junction features: 4 approaches x (queue_norm, occ_norm) + 4 phase one-hot +
# t_in_phase_norm + min_green_flag + 4 ambulance urgency scalars.
FEATURE_ORDER: list[str] = (
    [f"lane{i}_{k}" for i in range(N_APPROACH) for k in ("queue_norm", "occ_norm")]
    + [f"phase_{i}" for i in range(N_PHASE_SLOTS)]
    + ["t_in_phase_norm", "min_green_flag"]
    + [f"amb_urgency_lane{i}" for i in range(N_APPROACH)]
)
# S2: neighbour coordination, assembled by the environment (the only place that sees more
# than one junction) and appended after FEATURE_ORDER.
NEIGHBOR_ORDER: list[str] = ["nb_same_phase_frac", "nb_queue_norm"]
OBS_ORDER: list[str] = FEATURE_ORDER + NEIGHBOR_ORDER
URGENCY_HORIZON_S = 25.0        # an ambulance further than this is not yet worth delaying anyone
QUEUE_IDX: tuple[int, ...] = tuple(range(0, 2 * N_APPROACH, 2))   # queue features in FEATURE_ORDER

# Legacy layout (kept for the pre-S1 callers that still read FEATURE_ORDER as triples).
LEGACY_FEATURE_ORDER = ["queue_len", "occupancy", "mean_speed"]

# vehicle -> metres of queue at standstill (4.5 m car + 2.5 m gap)
_M_PER_VEH = 7.0


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


class _TraCISource:
    """Default (simulation) source for the RL layout. Imported lazily so tests need no SUMO/traci."""

    def __init__(self):
        import traci  # noqa: F401  (only here so shield imports stay SUMO-free)
        self._t = traci
        self._phase_start: dict[str, tuple[int, float]] = {}

    def lanes(self, tl_id):
        return sorted(set(self._t.trafficlight.getControlledLanes(tl_id)))

    def lane_vehicles(self, lane):
        return int(self._t.lane.getLastStepVehicleNumber(lane))

    def lane_occupancy(self, lane):
        return float(self._t.lane.getLastStepOccupancy(lane)) / 100.0

    def lane_speed(self, lane):
        return float(self._t.lane.getLastStepMeanSpeed(lane))

    def phase(self, tl_id):
        return int(self._t.trafficlight.getPhase(tl_id))

    def phase_elapsed(self, tl_id):
        now = float(self._t.simulation.getTime())
        ph = int(self._t.trafficlight.getPhase(tl_id))
        start = self._phase_start.get(tl_id)
        if start is None or start[0] != ph:
            self._phase_start[tl_id] = (ph, now)
            return 0.0
        return now - start[1]

    def sim_time(self):
        return float(self._t.simulation.getTime())

    def emergency_vehicles(self):
        now = self.sim_time()
        if getattr(self, "_amb_t", None) == now:
            return self._amb_cache
        out = []
        ids = self._t.vehicle.getIDList()
        for vid in ids:
            if "amb" not in vid.lower() and "amb" not in self._t.vehicle.getTypeID(vid).lower():
                continue
            lane = self._t.vehicle.getLaneID(vid)
            pos = float(self._t.vehicle.getLanePosition(vid))
            out.append({"id": vid, "lane": lane,
                        "distance_m": max(0.0, float(self._t.lane.getLength(lane)) - pos),
                        "speed_mps": float(self._t.vehicle.getSpeed(vid))})
        self._amb_t, self._amb_cache = now, out
        return out


class SensingModel:
    """Noisy observation model from lane-area detectors.

    The policy receives only the "policy" dict. The "shield_only" dict contains
    ambulance detection info that must NEVER reach the policy.

    Two modes share one class:
      * ``source is None`` (legacy) -> per-lane ``[queue, occupancy, speed]`` features.
      * ``source`` provided (RL, I-2) -> the 20-feature S1/S2 observation (OBS_ORDER).
    """

    def __init__(self, params: dict, seed: int, noise_scale: float = 1.0, source=None):
        """
        Args:
            params: configs/params.yaml["sensing"] dict with keys:
                window_m, miss_prob, queue_noise_sd, latency_steps,
                amb_detect_prob (dict with within_100m, within_150m),
                amb_false_pos_per_min_per_approach
            seed: RNG seed for deterministic noise
            noise_scale: multiplier for noise intensity (1.0 = nominal, 0.0 = ideal)
            source: optional sensing source (I-1). When given, the RL 20-feature layout is
                produced; when ``None`` the legacy per-lane layout is produced.
        """
        self.params = params
        self.seed = int(seed)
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

        # ---- S1/S2 RL attributes (additive; only exercised when source is provided) ----
        self.source = source
        p = dict(params or {})
        ns = self.noise_scale
        self.q_cap = max(1.0, self.window_m / _M_PER_VEH)
        self.det_100 = 1.0 - (1.0 - float(amb.get("within_100m", 0.9))) * ns
        self.det_150 = 1.0 - (1.0 - float(amb.get("within_150m", 0.5))) * ns
        self.fp_per_min = float(params.get("amb_false_pos_per_min_per_approach", 0.0)) * ns
        self.decision_dt_s = float(p.get("decision_dt_s", 5))
        self.min_green_s = float(p.get("min_green_s", 10))
        self.max_green_s = float(p.get("max_green_s", 60))
        self._buf: dict[str, list] = {}
        self._cache: dict[tuple, dict] = {}   # observe() is idempotent per (tl, t): shield and policy share it

    # ------------------------------------------------------------------ legacy helpers (I-1)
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

    # ------------------------------------------------------------------ S1/S2 RL helpers (new)
    def _rng(self, tl_id: str, t: int, tag: str) -> random.Random:
        # str seeding -> hashlib-based, so identical across processes/platforms
        return random.Random(f"{self.seed}|{tl_id}|{int(t)}|{tag}")

    def _lanes(self, tl_id: str) -> list[list[str]]:
        """One group of lanes per approach (edge), so a 2-lane approach is one feature pair."""
        groups: dict[str, list[str]] = {}
        for lane in sorted(set(self.source.lanes(tl_id))):
            groups.setdefault(lane.rsplit("_", 1)[0], []).append(lane)
        return list(groups.values())[:N_APPROACH]

    def _measure(self, lanes: list[str], rng: random.Random):
        n, occ, spd = 0, 0.0, 0.0
        for lane in lanes:
            k = int(self.source.lane_vehicles(lane))
            if self.miss_prob > 0.0 and k > 0:
                k = sum(1 for _ in range(k) if rng.random() >= self.miss_prob)
            n += k
            occ += float(self.source.lane_occupancy(lane))
            spd += float(self.source.lane_speed(lane))
        occ /= max(1, len(lanes))
        q = float(n)
        if self.queue_noise_sd > 0.0:
            q = max(0.0, q + rng.gauss(0.0, self.queue_noise_sd))
            occ = max(0.0, occ + rng.gauss(0.0, 0.02 * self.queue_noise_sd))
        return _clip(q / (self.q_cap * max(1, len(lanes)))), _clip(occ)

    def _ambulance(self, tl_id: str, t: int, lanes: list[list[str]]) -> dict:
        """shield_only ambulance view: nearest detected emergency vehicle."""
        rng = self._rng(tl_id, t, "amb")
        ambs = list(self.source.emergency_vehicles() or [])
        on_site = {l for group in lanes for l in group}
        cand = [a for a in ambs if a.get("lane") in on_site]
        out = {"prob": 0.0, "dist_m": None, "speed_mps": None}
        if cand:
            best = min(cand, key=lambda a: float(a.get("distance_m", 1e9)))
            dist = float(best.get("distance_m", 1e9))
            prob = self.det_100 if dist <= 100.0 else self.det_150 if dist <= 150.0 else 0.0
            if prob > 0.0 and rng.random() < prob:
                out = {"prob": float(prob), "dist_m": dist,
                       "speed_mps": float(best.get("speed_mps", 0.0))}
        if out["prob"] == 0.0 and self.fp_per_min > 0.0:
            # false positive: phantom detection on a random approach of this junction
            if rng.random() < self.fp_per_min * (self.decision_dt_s / 60.0) * max(1, len(lanes)):
                out = {"prob": float(max(self.det_100, 0.5) * 0.5),
                       "dist_m": rng.uniform(60.0, 150.0),
                       "speed_mps": rng.uniform(8.0, 18.0)}
        return out

    # ------------------------------------------------------------------ I-1 dispatch
    def observe(self, tl_id: str, t: int) -> dict:
        """Return observation for one junction at time step t.

        Dispatches to the RL 20-feature builder when a ``source`` was supplied, otherwise to
        the legacy per-lane builder (unchanged pre-S1 behaviour).
        """
        if self.source is not None:
            return self._observe_rl(tl_id, t)
        return self._observe_legacy(tl_id, t)

    def _observe_legacy(self, tl_id: str, t: int) -> dict:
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

    def _observe_rl(self, tl_id: str, t: int) -> dict:
        t = int(t)
        key = (tl_id, t)
        hit = self._cache.get(key)
        if hit is not None:                 # shield.filter and the policy obs share one draw per tick
            return hit
        lanes = self._lanes(tl_id)
        rng = self._rng(tl_id, t, "lanes")
        q = [0.0] * N_APPROACH
        occ = [0.0] * N_APPROACH
        valid = [False] * N_APPROACH
        for i, group in enumerate(lanes):
            q[i], occ[i] = self._measure(group, rng)
            valid[i] = True

        amb = self.source.emergency_vehicles()
        urgency = [0.0] * N_APPROACH
        for a in amb:                      # no ids reach the policy: only "how soon, on which approach"
            ln = a.get("lane")
            # floor at 5 m/s: an ambulance stuck in the queue must read as urgent, not as absent
            eta = float(a.get("distance_m", 1e9)) / max(5.0, float(a.get("speed_mps", 1.0)))
            for i, group in enumerate(lanes):
                if ln in group:
                    urgency[i] = max(urgency[i], _clip(1.0 - eta / URGENCY_HORIZON_S))

        phase = int(self.source.phase(tl_id))
        elapsed = float(self.source.phase_elapsed(tl_id))
        feats = [float(x) for i in range(N_APPROACH) for x in (q[i], occ[i])]
        slot = phase % N_PHASE_SLOTS
        feats += [1.0 if i == slot else 0.0 for i in range(N_PHASE_SLOTS)]
        feats.append(_clip(elapsed / max(1.0, self.max_green_s)))
        feats.append(1.0 if elapsed < self.min_green_s else 0.0)
        feats += urgency

        policy = {"features": [float(x) for x in feats], "lane_valid": valid}
        buf = self._buf.setdefault(tl_id, [])
        if buf and buf[-1][0] == t:      # same tick observed twice (policy + shield) -> no history loss
            buf[-1] = (t, policy)
        else:
            buf.append((t, policy))
        if len(buf) > self.latency_steps + 1:
            del buf[0]
        if self.latency_steps > 0:
            delayed = next((p for (bt, p) in buf if bt == t - self.latency_steps), buf[0][1])
        else:
            delayed = policy
        # copied so a caller cannot mutate the ring buffer in place
        out = {"features": list(delayed["features"]), "lane_valid": list(delayed["lane_valid"])}
        self._cache[key] = {"policy": out, "shield_only": {"amb": self._ambulance(tl_id, t, lanes)}}
        return self._cache[key]


__all__ = ["FEATURE_ORDER", "LEGACY_FEATURE_ORDER", "NEIGHBOR_ORDER", "OBS_ORDER", "QUEUE_IDX",
           "SensingModel", "N_APPROACH", "N_PHASE_SLOTS", "URGENCY_HORIZON_S"]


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
    print("OBS_ORDER:", OBS_ORDER)
    print("Params:", sensing_params)
    print("Model initialized successfully")