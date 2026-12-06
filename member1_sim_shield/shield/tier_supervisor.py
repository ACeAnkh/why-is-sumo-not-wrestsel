"""Tier supervisor (I-3, docs/06 tier table): which controller runs this cycle.

``T0_PPO`` (default) -> ``T1_MAXPRESSURE`` on bad *inputs* (never on KPI), -> ``T2_FIXED``
when even the fallback inputs are gone. Recovery needs ``healthy_cycles_to_recover``
consecutive healthy cycles and ``min_dwell_cycles`` blocks a second change, so the tier
cannot flap. The tier is never part of the policy input.

``params`` may be the whole ``params.yaml`` dict or just the ``tiers`` sub-dict.
Keys read: ``valid_lane_frac_t1`` .70, ``flatline_lanes_t1`` 3, ``dead_lane_frac_t2`` .50,
``healthy_cycles_to_recover`` 3, ``min_dwell_cycles`` 2, plus ``ood_sigma_steps_n`` 5 and
``latency_ms_t1`` 200 (docs/06: OOD for N steps, and policy latency is a T1 trigger;
``latency_ms=None`` disables the latency check).

Hand-over happens at a phase boundary: ``step`` commits the new tier, ``should_handover``
reports it once so the environment can switch the controller via the shield's yellow
(``T2_FIXED`` is the safety fallback and takes over immediately).
"""
from __future__ import annotations

TIERS = ("T0_PPO", "T1_MAXPRESSURE", "T2_FIXED")


class TierSupervisor:
    def __init__(self, params: dict, policies: dict, seed: int = 0):
        p = params if isinstance(params, dict) else {}
        t = p.get("tiers") if isinstance(p.get("tiers"), dict) else p
        self.valid_lane_frac_t1 = float(t.get("valid_lane_frac_t1", 0.70))
        self.flatline_lanes_t1 = int(t.get("flatline_lanes_t1", 3))
        self.dead_lane_frac_t2 = float(t.get("dead_lane_frac_t2", 0.50))
        self.recover_cycles = int(t.get("healthy_cycles_to_recover", 3))
        self.min_dwell = int(t.get("min_dwell_cycles", 2))
        self.ood_sigma_steps_n = float(t.get("ood_sigma_steps_n", 5))
        self.latency_ms_t1 = t.get("latency_ms_t1", 200)
        self.policies = dict(policies or {})
        self.seed = int(seed)
        self.tier = "T0_PPO"          # last stepped junction (single-junction convenience)
        self.events: list[dict] = []
        self._s: dict[str, dict] = {}

    # -- health -------------------------------------------------------------
    def _state(self, tl_id: str) -> dict:
        s = self._s.get(tl_id)
        if s is None:
            s = {"tier": "T0_PPO", "dwell": 0, "changes": 0, "ok": 0, "ok_t2": 0,
                 "pending": False}
            self._s[tl_id] = s
        return s

    def _flags(self, health: dict) -> tuple[bool, list[str]]:
        """(is_t2_problem, list of T1 reasons)."""
        h = health or {}
        valid = float(h.get("valid_lane_frac", 1.0))
        flat = int(h.get("flatlined_lanes", 0) or 0)
        ood = h.get("ood_sigma_steps")
        lag = h.get("latency_ms")
        reasons = []
        if valid < self.valid_lane_frac_t1:
            reasons.append(f"valid_lane_frac {valid:.2f} < {self.valid_lane_frac_t1:.2f}")
        if flat >= self.flatline_lanes_t1:
            reasons.append(f"flatlined_lanes {flat} >= {self.flatline_lanes_t1}")
        if ood is not None and float(ood) >= self.ood_sigma_steps_n:
            reasons.append(f"ood {float(ood):.1f} sigma >= {self.ood_sigma_steps_n:.1f}")
        if h.get("controller_error", False):
            reasons.append("controller_error")
        if self.latency_ms_t1 is not None and lag is not None and float(lag) > float(self.latency_ms_t1):
            reasons.append(f"latency {float(lag):.0f}ms > {float(self.latency_ms_t1):.0f}ms")
        t2 = []
        if h.get("heartbeat_ok", True) is False:
            t2.append("heartbeat lost")
        if (1.0 - valid) >= self.dead_lane_frac_t2:
            t2.append(f"dead lanes {1.0 - valid:.2f} >= {self.dead_lane_frac_t2:.2f}")
        return bool(t2), reasons + t2

    # -- I-3 ----------------------------------------------------------------
    def step(self, tl_id: str, t: int, health: dict) -> str:
        s = self._state(tl_id)
        s["dwell"] += 1
        t2_bad, reasons = self._flags(health)
        t1_bad = bool(reasons)
        s["ok"] = s["ok"] + 1 if not (t1_bad or t2_bad) else 0
        s["ok_t2"] = s["ok_t2"] + 1 if not t2_bad else 0
        cur, want = s["tier"], None
        if t2_bad and cur != "T2_FIXED":
            want = "T2_FIXED"
        elif t1_bad and cur == "T0_PPO":
            want = "T1_MAXPRESSURE"
        elif cur == "T2_FIXED" and s["ok_t2"] >= self.recover_cycles:
            want = "T1_MAXPRESSURE"
        elif cur == "T1_MAXPRESSURE" and s["ok"] >= self.recover_cycles:
            want = "T0_PPO"
        if want is not None:
            if s["changes"] and s["dwell"] < self.min_dwell:
                return self._done(tl_id, cur)     # min dwell: hysteresis, no flapping
            reason = "; ".join(reasons) if reasons else f"healthy for {self.recover_cycles} cycles"
            self.events.append({"t": int(t), "tl": tl_id, "event": "tier_change",
                                "from": cur, "to": want, "reason": reason})
            s.update(tier=want, dwell=0, changes=s["changes"] + 1, pending=True)
            return self._done(tl_id, want)
        return self._done(tl_id, cur)

    def _done(self, tl_id: str, tier: str) -> str:
        self.tier = tier
        return tier

    def policy_for(self, tl_id: str, t: int):
        p = self.policies.get(self._state(tl_id)["tier"])
        return getattr(p, "act", p)

    def tier_of(self, tl_id: str) -> str:
        return self._state(tl_id)["tier"]

    def should_handover(self, tl_id: str, t: int, phase_changed: bool) -> bool:
        s = self._state(tl_id)
        if not s["pending"]:
            return False
        if phase_changed or s["tier"] == "T2_FIXED":
            s["pending"] = False
            return True
        return False


__all__ = ["TierSupervisor", "TIERS"]
