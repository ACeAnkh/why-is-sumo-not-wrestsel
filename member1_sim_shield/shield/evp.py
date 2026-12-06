"""EVP priority + safety shield (I-2, docs/06).

``Shield.filter(tl_id, t, proposed_phase)`` is called on every decision tick (it is a
no-op between ticks, which is what makes I5 checkable) and returns the phase the
simulation must execute. It enforces:

* I2 yellow 3 s before any change to another green, I6 phase changes only via yellow,
  I3 min_green 10 s, I4 max_green 60 s (excepted while an EVP grant is served),
  I5 decisions only on ``t % decision_dt_s == 0``, I7 EVP hold <= ``max_hold_s`` and
  no approach starved past ``starvation_cap_s`` while grants repeat.

``params`` may be the whole ``params.yaml`` dict or just the ``signal``/``evp``
sub-dicts. Keys read (with docs/06 defaults):
``signal``: ``yellow_s`` 3, ``min_green_s`` 10, ``max_green_s`` 60, ``decision_dt_s`` 5;
``evp``: ``max_hold_s`` 30, ``clearance_margin_s`` 3, ``headway_s_per_veh`` 2,
``max_grants_per_junction_per_hour`` 6, ``starvation_cap_s`` 120.

``logic`` describes a junction: ``{"n_phases": int, "green_phases": [int],
"yellow_of": {green: yellow}}`` (optionally keyed by ``tl_id``). Defaults describe the
grid nets in ``sumo_env/`` (phase 0/1 = NS green/yellow, 2/3 = EW green/yellow).

EVP target phase: the ambulance approach cannot be derived from the I-1 ``shield_only``
dict (prob/dist/speed only), so after the noisy model has *detected* an ambulance the
shield reads the same source record for identity and approach (optional keys
``id``, ``lane``, ``target_phase``, ``next_tl``, ``next_eta_s``; also usable from a
dispatch feed). Without those keys it targets the next green in cycle order.

TIMING (docs/06 yellow 3 s vs decision tick 5 s are incommensurate): the shield keeps
I5 - every decision is tick aligned - so the amber phase is executed for one whole
decision tick (5 s >= yellow_s). The audit log therefore shows a 5 s amber, never a
0 s or mid-tick one; I2 holds as "at least yellow_s of amber", not "exactly 3.0 s".
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from .sensing import QUEUE_IDX

DEFAULT_LOGIC = {"n_phases": 4, "green_phases": [0, 2], "yellow_of": {0: 1, 2: 3}}
SOURCES = ("policy", "veto_min_green", "veto_max_green", "evp")


@dataclass
class ShieldDecision:
    phase: int
    source: str
    evp_active: bool
    log_lines: list[str] = field(default_factory=list)


class _J:
    """Per-junction shield state."""

    def __init__(self, greens: list[int], yellow_of: dict[int, int], phase: int):
        self.greens = greens
        self.yellow_of = yellow_of
        self.phase = int(phase)
        self.prev_phase = int(phase)
        self.phase_start = 0                 # min_green timer (reset on EVP release)
        self.green_since = 0                 # max_green timer: never reset by an EVP release,
        self.target: int | None = None       # otherwise 60 + 30 + 60 s of green escapes I4      # green being transitioned to
        self.yellow_start = 0
        self.pending_source = "policy"
        self.evp_active = False
        self.grant: dict | None = None
        self.requests: dict[str, dict] = {}
        self.grants: list[int] = []
        self.last_green = {g: 0 for g in greens}
        self.yielded: set[str] = set()
        self.lane_phase: dict = {}          # incoming lane -> green phase that serves it (from the .net.xml)
        self.last_queue: float | None = None
        self.recovery: dict | None = None
        self.priority: dict | None = None    # S1: request the policy is expected to serve itself
        self.priority_since: int | None = None   # first tick we asked the policy; drives the fallback


class Shield:
    def __init__(self, params: dict, sensing, evp: bool, seed: int, logic: dict | None = None):
        p = params if isinstance(params, dict) else {}
        sig = p.get("signal") if isinstance(p.get("signal"), dict) else {}
        ev = p.get("evp") if isinstance(p.get("evp"), dict) else {}
        # be liberal: a bare signal/evp dict is accepted too
        if not sig and any(k in p for k in ("yellow_s", "min_green_s", "max_green_s", "decision_dt_s")):
            sig = p
        if not ev and any(k in p for k in ("max_hold_s", "clearance_margin_s", "headway_s_per_veh",
                                           "starvation_cap_s", "max_grants_per_junction_per_hour")):
            ev = p
        self.sensing = sensing
        self.evp = bool(evp)
        self.seed = int(seed)
        self.yellow_s = float(sig.get("yellow_s", 3))
        self.min_green_s = float(sig.get("min_green_s", 10))
        self.max_green_s = float(sig.get("max_green_s", 60))
        self.dt = float(sig.get("decision_dt_s", 5))
        self.max_hold_s = float(ev.get("max_hold_s", 30))
        self.clearance_margin_s = float(ev.get("clearance_margin_s", 3))
        self.headway_s = float(ev.get("headway_s_per_veh", 2))
        self.max_grants = int(ev.get("max_grants_per_junction_per_hour", 6))
        # S1: "priority" lets the policy serve the ambulance (it gets the urgency feature) and
        # only forces a preemption when the target direction has been red past the fallback
        # budget. "preemption" is the old behaviour and stays available for the ablation.
        self.mode = str(ev.get("mode", "preemption")).lower()
        self.priority_fallback_s = float(ev.get("priority_fallback_s", 20))
        self.starvation_cap_s = float(ev.get("starvation_cap_s", 120))
        self.logic = logic
        self.q_cap = float(getattr(sensing, "q_cap", 10.0))
        self.audit: list[dict] = []
        self._s: dict[str, _J] = {}

    # -- junction logic / state --------------------------------------------
    def _junction_logic(self, tl_id: str) -> dict:
        lg = self.logic
        if isinstance(lg, dict) and isinstance(lg.get(tl_id), dict):
            return lg[tl_id]
        return lg if isinstance(lg, dict) else {}

    def _logic(self, tl_id: str) -> tuple[list[int], dict[int, int]]:
        lg = self.logic
        if isinstance(lg, dict) and isinstance(lg.get(tl_id), dict):
            lg = lg[tl_id]
        if not isinstance(lg, dict):
            lg = {}
        greens = sorted(int(g) for g in (lg.get("green_phases") or DEFAULT_LOGIC["green_phases"]))
        yof = {int(k): int(v) for k, v in (lg.get("yellow_of") or {}).items()}
        for g in greens:
            yof.setdefault(g, DEFAULT_LOGIC["yellow_of"].get(g, g + 1))
        return greens, yof

    def _state(self, tl_id: str, proposed_phase=None) -> _J:
        st = self._s.get(tl_id)
        if st is None:
            greens, yof = self._logic(tl_id)
            # the junction starts in its first green; I-2 gives no "current phase"
            st = _J(greens, yof, greens[0])
            st.lane_phase = dict(self._junction_logic(tl_id).get("lane_phase") or {})
            self._s[tl_id] = st
        return st

    def _next_green(self, st: _J, cur: int) -> int:
        gs = st.greens
        if len(gs) < 2:
            return cur
        return gs[(gs.index(cur) + 1) % len(gs)] if cur in gs else gs[0]

    # -- EVP helpers --------------------------------------------------------
    def _amb_info(self, tl_id: str, ambs: list[dict]) -> dict:
        """Identity/approach of the detected ambulance (still shield-only data)."""
        try:
            lanes = set(self.sensing.source.lanes(tl_id))
        except Exception:
            lanes = set()
        cand = [a for a in ambs if a.get("lane") in lanes] if lanes else list(ambs)
        if not cand:
            return {}
        return min(cand, key=lambda a: float(a.get("distance_m", 1e9)))

    def _target_phase(self, st: _J, lane) -> int:
        ph = st.lane_phase.get(lane) if lane else None          # the phase that actually serves that lane
        if isinstance(ph, int) and ph in st.greens:
            return ph
        return self._next_green(st, st.phase)

    def _t_lead(self, queue_ahead: float) -> float:
        raw = (self.yellow_s + self.clearance_margin_s
               + float(queue_ahead) * self.headway_s + 3.0)
        return max(8.0, min(25.0, raw))

    def _intake(self, st: _J, tl_id: str, t: int, amb: dict, obs: dict) -> list[str]:
        if not amb or float(amb.get("prob") or 0.0) <= 0.0 or amb.get("dist_m") is None:
            return []
        speed = float(amb.get("speed_mps") or 0.0)
        dist = float(amb["dist_m"])
        # a queue-blocked ambulance is the one EVP exists for: floor the speed so a stopped
        # vehicle still produces a near ETA instead of vanishing from the request set
        eta = dist / max(5.0, speed)
        feats = obs["policy"]["features"]
        queue_ahead = sum(feats[i] for i in QUEUE_IDX) * self.q_cap / 4.0
        t_lead = self._t_lead(queue_ahead)
        if eta > t_lead:
            return []
        try:
            ambs = list(self.sensing.source.emergency_vehicles() or [])
        except Exception:
            ambs = []
        info = self._amb_info(tl_id, ambs)
        aid = str(info.get("id") or f"amb@{int(dist)}")
        target = info.get("target_phase")
        target = int(target) if isinstance(target, int) and target in st.greens else self._target_phase(st, info.get("lane"))
        prev = st.requests.get(aid)
        if prev is not None:
            target = int(prev["target"])      # latch: the served direction must not flip while it approaches
        st.requests[aid] = {"amb": aid, "eta": eta, "target": target, "t": t,
                            "t_lead": t_lead, "auth": bool(info.get("authenticated"))}
        lines = [f"t={t} {tl_id} EVP request amb={aid} eta={eta:.1f}s target={target} (T_lead {t_lead:.1f}s)"]
        # corridor propagation: next junction on the ambulance route, if the ETA is inside its T_lead
        nxt = info.get("next_tl")
        if nxt and nxt != tl_id and float(info.get("next_eta_s", t_lead + 1)) <= t_lead:
            nst = self._state(str(nxt), None)
            nst.requests[aid] = {"amb": aid, "eta": float(info.get("next_eta_s", eta)), "target":
                                 self._target_phase(nst, None), "t": t, "t_lead": t_lead,
                                 "auth": bool(info.get("authenticated"))}
            lines.append(f"t={t} {nxt} EVP pre-request (corridor) from amb={aid}")
        return lines

    def _starvation(self, st: _J, t: int) -> int | None:
        for g in st.greens:
            if g != st.phase and t - st.last_green.get(g, 0) > self.starvation_cap_s:
                return g
        return None

    def _release(self, st: _J, tl_id: str, t: int, why: str, lines: list[str]) -> None:
        g = st.grant or {}
        held = t - int(g.get("t_grant", t))
        st.evp_active = False
        st.grant = None
        st.phase_start = t                       # min_green timer reset after recovery
        if why == "starvation" and g.get("amb_id"):
            st.yielded.add(str(g["amb_id"]))     # only re-honoured at eta < 10 s
        st.recovery = {"t0": t, "pre_queue": st.last_queue, "logged": False}
        lines.append(f"t={t} {tl_id} EVP release ({why}) after {held}s; min_green reset")

    def _grant(self, st: _J, tl_id: str, t: int, starved: int | None, lines: list[str]) -> None:
        # a request lives at most t_lead: after that the ambulance either passed or the
        # situation changed, and preempting for it would be a phantom grant
        for aid, req in list(st.requests.items()):
            if t - int(req.get("t", t)) > float(req.get("t_lead", 25.0)):
                st.requests.pop(aid, None)
                lines.append(f"t={t} {tl_id} EVP request expired amb={aid} (older than T_lead)")
        for req in sorted(st.requests.values(), key=lambda r: (r["eta"], r["amb"])):
            aid, target = req["amb"], int(req["target"])
            if target == st.phase:
                st.requests.pop(aid, None)      # already green for that approach
                continue
            if aid in st.yielded and req["eta"] > 10.0:
                continue                        # docs/06: yield unless ETA < 10 s
            if not req.get("auth") and len([g for g in st.grants if g > t - 3600]) >= self.max_grants:
                st.requests.pop(aid, None)
                lines.append(f"t={t} {tl_id} EVP denied amb={aid}: abuse limit {self.max_grants}/h (not authenticated)")
                continue
            if starved is not None:
                st.requests.pop(aid, None)
                st.yielded.add(aid)
                lines.append(f"t={t} {tl_id} EVP yielded amb={aid}: phase {starved} starved > {self.starvation_cap_s:.0f}s")
                continue
            if t - st.phase_start < self.min_green_s:
                return                          # I3 is hard, even for EVP
            if self.mode == "priority":
                # The clock is the AMBULANCE's wait, not the phase's red time: the policy gets
                # priority_fallback_s to serve it before the shield takes over. (Keying it to the
                # phase red time made the fallback fire immediately, because a request only appears
                # when the ambulance is ~T_lead away - the policy never got a chance.)
                if st.priority_since is None:
                    st.priority_since = t
                waited = t - st.priority_since
                if waited < self.priority_fallback_s:
                    st.priority = {"amb": aid, "target": target, "eta": req["eta"], "waited": waited}
                    lines.append(f"t={t} {tl_id} priority amb={aid}: policy may serve phase {target} "
                                 f"(ambulance waited {waited:.0f}s < fallback {self.priority_fallback_s:.0f}s)")
                    return                      # no phase change: the policy is in charge
                lines.append(f"t={t} {tl_id} priority fallback amb={aid}: waited {waited:.0f}s >= "
                             f"{self.priority_fallback_s:.0f}s -> preemption")
                st.priority, st.priority_since = None, None
            st.grant = {"amb_id": aid, "target": target, "t_grant": t, "t_reached": None}
            st.evp_active = True
            st.grants.append(t)
            st.requests.pop(aid, None)
            st.yielded.discard(aid)
            self._start(st, t, target, "evp")
            lines.append(f"t={t} {tl_id} EVP grant amb={aid} -> phase {target} "
                         f"(eta {req['eta']:.1f}s, T_lead {req['t_lead']:.1f}s)")
            return

    def _start(self, st: _J, t: int, target: int, source: str) -> None:
        st.phase = int(st.yellow_of.get(st.phase, st.phase + 1))
        st.target = int(target)
        st.yellow_start = t
        st.pending_source = source

    def _policy(self, st: _J, tl_id: str, t: int, proposed, starved: int | None,
                lines: list[str]) -> str:
        cur, elapsed = st.phase, t - st.phase_start
        age = t - st.green_since
        # I4 strict reading: an EVP hold may extend a green, but only by max_hold_s,
        # and a release does not re-arm the 60 s cap (docs/06 leaves this open).
        too_long = age >= self.max_green_s + (self.max_hold_s if st.evp_active else 0.0)
        if too_long:
            nxt = self._next_green(st, cur)
            if nxt != cur:
                self._start(st, t, nxt, "veto_max_green")
                lines.append(f"t={t} {tl_id} max_green: green {cur} ran {age:.0f}s, switching")
                return "veto_max_green"
        prop = proposed if isinstance(proposed, int) and proposed in st.greens else None
        if prop is None and starved is not None:
            prop = starved                       # EVP yielded: serve the starved approach
            lines.append(f"t={t} {tl_id} EVP yields: phase {starved} starved "
                         f"> {self.starvation_cap_s:.0f}s, serving it instead")
        if prop is not None and prop != cur:
            if elapsed < self.min_green_s:
                return "veto_min_green"
            self._start(st, t, prop, "veto_max_green" if elapsed >= self.max_green_s else "policy")
            return "veto_max_green" if elapsed >= self.max_green_s else "policy"
        return "policy"

    def _record(self, tl_id: str, t: int, st: _J, source: str, in_yellow: bool) -> None:
        self.audit.append({
            "t": int(t), "tl": tl_id, "phase": int(st.phase), "prev_phase": int(st.prev_phase),
            "source": source, "evp_active": bool(st.evp_active),
            "green_s": float(t - st.phase_start),
            "yellow_s": float(self.yellow_s) if in_yellow else 0.0,
            "kind": "yellow" if in_yellow else "green",
        })
        st.prev_phase = int(st.phase)

    # -- I-2 ----------------------------------------------------------------
    def filter(self, tl_id: str, t: int, proposed_phase: int | None) -> ShieldDecision:
        t = int(t)
        st = self._state(tl_id, proposed_phase)
        if t % int(self.dt) != 0:                  # I5: no decisions between ticks
            return ShieldDecision(int(st.phase), "evp" if st.evp_active else "policy",
                                  bool(st.evp_active), [])
        lines: list[str] = []
        obs = self.sensing.observe(tl_id, t)
        amb = ((obs.get("shield_only") or {}).get("amb") or {})
        st.last_queue = float(sum(obs["policy"]["features"][i] for i in QUEUE_IDX)) * self.q_cap

        # 1. yellow running -> finish it or keep it
        if st.target is not None:
            if t - st.yellow_start < self.yellow_s:
                source = "evp" if st.evp_active else st.pending_source
                self._record(tl_id, t, st, source, True)
                return ShieldDecision(int(st.phase), source, bool(st.evp_active), lines)
            st.phase, st.target = int(st.target), None
            st.phase_start = t
            st.green_since = t
            st.last_green[st.phase] = t
            if st.grant is not None:
                st.grant["t_reached"] = t
            lines.append(f"t={t} {tl_id} green {st.phase}")

        # 2. recovery log (queues back to pre-EVP level)
        if st.recovery and not st.recovery.get("logged") and st.recovery.get("pre_queue") is not None:
            if st.last_queue <= st.recovery["pre_queue"] + 1e-9:
                lines.append(f"t={t} {tl_id} recovery: queues back to pre-EVP level "
                             f"in {t - st.recovery['t0']}s")
                st.recovery["logged"] = True
                st.phase_start = t

        # 3. EVP request intake / release / grant
        starved = None
        if self.evp:
            lines += self._intake(st, tl_id, t, amb, obs)
            if st.evp_active and st.grant:
                g = st.grant
                cleared = float(amb.get("prob") or 0.0) <= 0.0 or (
                    amb.get("dist_m") is not None and float(amb["dist_m"]) <= 1.0)
                t_done = int(g.get("t_reached") or g["t_grant"])
                if (cleared and t >= t_done + 2.0) or t - int(g["t_grant"]) >= self.max_hold_s:
                    self._release(st, tl_id, t, "cleared" if cleared else "hold_cap", lines)
            starved = self._starvation(st, t)
            if st.evp_active and starved is not None:
                self._release(st, tl_id, t, "starvation", lines)
            if not st.evp_active and st.requests:
                self._grant(st, tl_id, t, starved, lines)

        # 4. policy (the shield is not holding the junction)
        if st.target is not None:
            source = st.pending_source
        elif st.evp_active:
            source = "evp"
        else:
            source = self._policy(st, tl_id, t, proposed_phase, starved, lines)

        in_yellow = st.target is not None
        self._record(tl_id, t, st, source, in_yellow)
        return ShieldDecision(int(st.phase), source, bool(st.evp_active), lines)

    def flush(self, run_dir: str) -> None:
        os.makedirs(str(run_dir), exist_ok=True)
        path = os.path.join(str(run_dir), "audit.log")
        with open(path, "w", encoding="utf-8") as fh:
            for rec in sorted(self.audit, key=lambda r: (r["t"], r["tl"])):
                fh.write(json.dumps(rec) + "\n")


__all__ = ["Shield", "ShieldDecision", "SOURCES", "DEFAULT_LOGIC"]
