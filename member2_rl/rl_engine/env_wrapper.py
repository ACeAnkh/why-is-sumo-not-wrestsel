"""SUMO + shield environment for the GreenWave Edge policy (interface I-2).

One agent drives every junction of the network with the same per-junction encoder, so a
2x2 policy runs unchanged on 4x4. The policy only ever sees
``SensingModel.observe(...)["policy"]``; the safety shield gets the ``shield_only`` half and
owns every legal phase change (yellow 3 s, min_green 10 s, max_green 60 s, EVP).
"""
import json
import math
import os
import sys

import numpy as np
import traci
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
S = os.path.join(ROOT, "member1_sim_shield", "sumo_env")
for p in (os.path.join(ROOT, "shared"), os.path.join(ROOT, "member1_sim_shield"), S):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import load_experiment, run_hash                # noqa: E402  (S0: one config, one hash)
from metrics import kpis                                    # noqa: E402  (single KPI source, I-4)
from provenance import params_sha, git_hash                 # noqa: E402
from shield.evp import Shield                               # noqa: E402  (I-2)
from shield.sensing import FEATURE_ORDER, OBS_ORDER, QUEUE_IDX, SensingModel   # noqa: E402  (I-1)

NET2X2 = os.path.join(S, "grid2x2.net.xml")
NET4X4 = os.path.join(S, "grid4x4.net.xml")
TYPE_CODE = {"passenger": 0, "bus": 1, "ambulance": 2}


def load_params(path=None):
    with open(path or os.path.join(ROOT, "configs", "params.yaml")) as f:
        return yaml.safe_load(f)


def sumo_bin(name="sumo"):
    """SUMO executable: SUMO_BIN env var, then PATH, then the eclipse-sumo wheel."""
    env = os.environ.get("SUMO_BIN_" + name.upper())
    if env and os.path.exists(env):
        return env
    from shutil import which
    found = which(name)
    if found:
        return found
    try:
        import sumo
        exe = os.path.join(sumo.SUMO_HOME, "bin", name + (".exe" if os.name == "nt" else ""))
        if os.path.exists(exe):
            return exe
    except ImportError:
        pass
    raise RuntimeError("%s not found: pip install eclipse-sumo or set SUMO_HOME" % name)


class _SubSource:
    """Sensing source (I-1) fed by one TraCI subscription per step instead of per-lane round trips."""

    def __init__(self, env):
        self.env = env

    def lanes(self, tl_id):
        return self.env._lanes_by_tl[tl_id]

    def lane_vehicles(self, lane):
        return int(self.env._sub.get(lane, {}).get(traci.constants.LAST_STEP_VEHICLE_NUMBER, 0))

    def lane_occupancy(self, lane):        # traci reports percent, the sensing model expects 0..1
        return float(self.env._sub.get(lane, {}).get(traci.constants.LAST_STEP_OCCUPANCY, 0.0)) / 100.0

    def lane_speed(self, lane):
        return float(self.env._sub.get(lane, {}).get(traci.constants.LAST_STEP_MEAN_SPEED, 0.0))

    def phase(self, tl_id):
        return int(self.env.cur[tl_id])      # the shield owns every phase change

    def phase_elapsed(self, tl_id):
        return float(self.env.t - self.env._phase_t0.get(tl_id, 0))

    def sim_time(self):
        return float(self.env.t)

    def emergency_vehicles(self):
        return self.env.emergency_vehicles()


class SumoSignalEnv:
    """Gym-less multi-junction env: obs (J, n_feat), action (J,) index into each junction's green phases."""

    def __init__(self, route, seed=0, net=NET2X2, evp=False, noise_scale=1.0, horizon=3600, hard_end=7200,
                 cfg_override=None,
                 params=None, out=None, replay_until=None, arm="A3_ppo", sensing_mode="noisy", evp_mode=None,
                 supervisor=False):
        self.params = params or load_params()
        self.cfg = load_experiment()
        if cfg_override:                 # camp-only: per-process reward overrides (e.g. --amb-coord-w)
            self.cfg.setdefault("evp", {}).update(cfg_override)
        ev_cfg = {k: v for k, v in (self.cfg.get("evp") or {}).items() if k != "train_prob"}
        if evp_mode:                     # a timer-based controller cannot use a reward-driven
            ev_cfg["mode"] = evp_mode    # priority signal, so it keeps preemption (see run_baseline)
        if ev_cfg:
            self.params.setdefault("evp", {}).update(ev_cfg)
        self.route, self.seed, self.net, self.evp = route, int(seed), net, bool(evp)
        self.noise_scale, self.horizon, self.hard_end = noise_scale, int(horizon), int(hard_end)
        self.out = out                      # run dir: tripinfo.xml, audit.log, replay.json.gz
        self.replay_until = replay_until
        self.arm, self.sensing_mode = arm, sensing_mode
        self.supervisor = bool(supervisor)   # S2 tier: max-pressure fallback when the network saturates
        tr = self.params.get("tiers") or {}
        self.sup_hi = float(tr.get("sup_hi", 0.55))     # mean normalised queue that engages it
        self.sup_lo = float(tr.get("sup_lo", 0.30))     # ... and that releases it
        self.w_amb = float((self.cfg.get("evp") or {}).get("w_amb", 1.5))
        # ExpE (green wave): per-tick bonus when a movement is simultaneously green at both
        # ends of a link and the feeding approach holds traffic — rewards corridor progression.
        # 0.0 by default: the original kit's reward is untouched unless evp.coord_w is set.
        self.coord_w = float((self.cfg.get("evp") or {}).get("coord_w", 0.0))
        # ExpF/G (ambulance urgency): amb wait growth can be normalised per ambulance present
        # ("amb") instead of per vehicle ("veh", original behaviour). Default keeps the original.
        self.amb_norm = str((self.cfg.get("evp") or {}).get("amb_norm", "veh"))
        # ExpJ (ambulance green wave): per-tick bonus when the ambulance's incoming movement is
        # green at this junction AND the next junction on its path is green to receive it.
        # 0.0 by default (original semantics).
        self.amb_coord_w = float((self.cfg.get("evp") or {}).get("amb_coord_w", 0.0))
        # ExpN: per-collision reward penalty (camp only; 0.0 = original semantics)
        self.collision_pen = float((self.cfg.get("evp") or {}).get("collision_pen", 0.0))
        self._last_base = None
        self.t = 0
        self.collisions, self._col_seen, self._resp = [], set(), 0
        self._n_teleports, self._tp_seen = 0, set()   # AUDIT FIX (B1): teleport accounting
        self._frames, self._veh_ids, self._audit = [], [], []
        self._amb_known, self._amb_t, self._amb_cache = {}, -1, []
        self._started = False
        self.audit = []                     # shield lines for the run (I-4 audit.log)

    # ------------------------------------------------------------------ lifecycle
    def reset(self, route=None, seed=None, evp=None):
        if route is not None:
            self.route = route
        if seed is not None:
            self.seed = int(seed)
        if evp is not None:
            self.evp = bool(evp)
        if self._started:
            self.close()
        cmd = [sumo_bin(), "-n", self.net, "-r", self.route, "--seed", str(self.seed),
               "--time-to-teleport", "-1", "--no-step-log", "true", "--no-warnings", "true",
               "--device.emissions.probability", "1", "--begin", "0"]
        col = self.cfg.get("collisions", {})
        if col.get("check", True):      # S0 physical layer: count real collisions, do not let SUMO hide them
            cmd += ["--collision.action", "warn", "--collision.check-junctions", "true",
                    "--collision.mingap-factor", str(col.get("mingap_factor", 0.3))]
        if self.out:
            os.makedirs(self.out, exist_ok=True)
            self._tripinfo = os.path.join(self.out, "tripinfo.xml")
            cmd += ["--tripinfo-output", self._tripinfo, "--tripinfo-output.write-unfinished", "true"]
        else:
            self._tripinfo = None
        traci.start(cmd)
        self._started = True
        self.t = 0
        self._frames, self._veh_ids = [], []
        self.collisions, self._col_seen, self._resp = [], set(), 0
        self._n_teleports, self._tp_seen = 0, set()   # AUDIT FIX (B1): teleport accounting
        self._prev_wait, self._overrides, self._grants = 0.0, 0, 0
        self._prev_amb_wait = 0.0

        tls = [t for t in sorted(traci.trafficlight.getIDList()) if t[0] in "AB" and len(t) == 2]
        self.tls = tls
        self.logic, self.green, self.cur = {}, {}, {}
        self.phase_dur, self.n_phases = {}, {}
        for tl in tls:
            phases = traci.trafficlight.getAllProgramLogics(tl)[0].phases
            self.logic[tl] = [p.state for p in phases]
            self.phase_dur[tl] = [float(p.duration) for p in phases]
            self.n_phases[tl] = len(phases)
            self.green[tl] = [i for i, s in enumerate(phases) if "G" in s.state or "g" in s.state]
            self.cur[tl] = self.green[tl][0]
            traci.trafficlight.setPhase(tl, self.cur[tl])
            traci.trafficlight.setPhaseDuration(tl, 9999 if self.cur[tl] in self.green[tl] else self.params["signal"]["decision_dt_s"])
        if not tls:
            raise RuntimeError("no A*/B* traffic lights in " + self.net)
        self._links = {tl: traci.trafficlight.getControlledLinks(tl) for tl in tls}
        self._tl_index = {tl: i for i, tl in enumerate(tls)}
        self._sup_on, self._sup_hi, self._sup_lo = False, 0, 0
        self._sup_ticks, self._sup_level_max, self._mp_last = 0, 0.0, {}

        self._lanes_by_tl = {tl: traci.trafficlight.getControlledLanes(tl) for tl in tls}
        self._phase_t0 = {tl: 0 for tl in tls}
        self._green_t0 = {tl: 0 for tl in tls}          # start of the current GREEN run (yellow keeps it)
        # Clearance state machine (mirrors run_baseline.MaxPressure.step): the env is the sole
        # authority for setPhase and never snaps green->green. cur_g is the last GREEN executed,
        # next_g the green being cleared to, clear_until when the programme reaches it,
        # green_since the start of the current green (min_green clock).
        self.cur_g = {tl: self.cur[tl] for tl in tls}
        self.next_g = {tl: None for tl in tls}
        self.clear_until = {tl: None for tl in tls}
        self.green_since = {tl: 0 for tl in tls}
        for lane in dict.fromkeys(l for ls in self._lanes_by_tl.values() for l in ls):
            traci.lane.subscribe(lane, (traci.constants.VAR_WAITING_TIME, traci.constants.LAST_STEP_VEHICLE_NUMBER,
                                        traci.constants.LAST_STEP_OCCUPANCY, traci.constants.LAST_STEP_MEAN_SPEED))
        self._sub = {}
        self.sensing = SensingModel(self.params["sensing"], seed=self.seed, noise_scale=self.noise_scale,
                                    source=_SubSource(self))
        # lane -> (junction, approach group index): lets a controller read the downstream queue of a
        # movement (MaxPressure needs it) from the SAME noisy observation every junction already gets.
        self.lane_owner = {}
        for tl in tls:
            for gi, grp in enumerate(self.sensing._lanes(tl)):
                for ln in grp:
                    self.lane_owner.setdefault(ln, (tl, gi))
        # queue_norm is divided by q_cap * lanes-in-group; undo both to get vehicles back
        self._q_fac = {(tl, gi): float(self.sensing.q_cap) * max(1, len(grp))
                       for tl in tls for gi, grp in enumerate(self.sensing._lanes(tl))}
        self.neighbor_tls = {}
        for tl in tls:
            nbs = set()
            for conn in traci.trafficlight.getControlledLinks(tl):
                for (inl, outl, via) in conn:
                    ow = self.lane_owner.get(outl)
                    if ow and ow[0] != tl:
                        nbs.add(ow[0])       # the exit edge is an approach of that junction
            self.neighbor_tls[tl] = sorted(nbs)
        logic, self.lane_phase, self.yellow_of = {}, {}, {}
        for tl in tls:
            states = self.logic[tl]
            links = traci.trafficlight.getControlledLinks(tl)
            lane_phase = {}
            for gi in self.green[tl]:
                for k, ch in enumerate(states[gi]):
                    if ch in "Gg" and k < len(links) and links[k]:
                        lane_phase.setdefault(links[k][0][0], gi)
            yellow_of = {g: (g + 1 if g + 1 < len(states) and "G" not in states[g + 1] and "g" not in states[g + 1] else g)
                         for g in self.green[tl]}
            self.lane_phase[tl] = lane_phase
            self.yellow_of[tl] = yellow_of
            logic[tl] = {"n_phases": len(states), "green_phases": self.green[tl],
                         "yellow_of": yellow_of, "lane_phase": lane_phase}
        self.shields = {tl: Shield(self.params, self.sensing, evp=self.evp, seed=self.seed, logic=logic)
                        for tl in tls}
        for tl in tls:                                  # decide at t=0 so the audit trail starts at 0, not at 5
            d0 = self.shields[tl].filter(tl, 0, self.cur[tl])
            if int(d0.phase) != self.cur[tl]:           # shield changed at t=0 (EVP at start): execute it
                self.cur[tl] = int(d0.phase)
                traci.trafficlight.setPhase(tl, self.cur[tl])
                traci.trafficlight.setPhaseDuration(tl, 9999 if self.cur[tl] in self.green[tl] else self.phase_dur[tl][self.cur[tl]])
            if self.cur[tl] in self.green[tl]:          # sync the clearance state to the executed phase
                self.cur_g[tl], self.green_since[tl] = self.cur[tl], 0
            else:                                       # already clearing at t=0: cur_g is the green we left
                self.cur_g[tl] = self.green[tl][0]
                self.clear_until[tl] = self.phase_dur[tl][self.cur[tl]]
        traci.simulationStep()
        self._sub = traci.lane.getAllSubscriptionResults() or {}
        return self._obs()

    def close(self):
        try:
            traci.close()
        finally:
            self._started = False

    # ------------------------------------------------------------------ core
    def step(self, action):
        """action: (J,) index into each junction's green phases (the shield may veto)."""
        prev = self._lane_wait()
        before = self._n_veh()
        _col_before = len(self.collisions)   # counted BEFORE the window: _advance polls every second now
        self._advance(self.params["signal"]["decision_dt_s"])
        self._collisions()                   # safety net for the final sub-step; _col_seen prevents double count
        # AUDIT FIX (A3): the reward penalty counts ONLY the events the eval metric (I8)
        # holds the controller accountable for — brakeable impacts. "touch" (overlap at
        # rest, no impact) and "physics" (no brake could avoid) are excluded so the
        # training objective matches the evaluation metric and PPO gets no
        # action-irrelevant noise.
        _new_col = sum(1 for e in self.collisions[_col_before:]
                       if e.get("class") == "avoidable" and e.get("kind") == "impact")
        if self.supervisor:
            obs_now = self._obs()            # the supervisor sees the same noisy feed as the policy
            self._sup_step(obs_now, self.t)
            if self._sup_on:
                action = self._mp_action(obs_now)
        sig = self.params["signal"]
        min_g, dt = int(sig["min_green_s"]), int(sig["decision_dt_s"])
        for j, tl in enumerate(self.tls):
            want = self.green[tl][int(action[j]) % len(self.green[tl])]
            d = self.shields[tl].filter(tl, self.t, want)
            greens = self.green[tl]
            cur_g, des = self.cur_g[tl], int(d.phase)
            st = self.shields[tl]._s.get(tl)
            shield_target = int(st.target) if (st is not None and st.target is not None
                                               and st.target in greens) else None
            target_green = shield_target if shield_target is not None else (des if des in greens else None)
            executed = self.cur[tl]
            if self.next_g[tl] is not None:
                cur_phase = traci.trafficlight.getPhase(tl)
                if cur_phase == self.next_g[tl] or self.t >= self.clear_until[tl]:
                    self.cur_g[tl] = self.next_g[tl]
                    self.green_since[tl] = self.t
                    self.next_g[tl], self.clear_until[tl] = None, None
                    executed = self.cur_g[tl]
                    st2 = self.shields[tl]._s.get(tl)
                    if st2 is not None:
                        st2.phase = self.cur_g[tl]
                        st2.target = None
                        st2.phase_start = self.t
                        st2.green_since = self.t
                        st2.last_green[self.cur_g[tl]] = self.t
            elif target_green is not None and target_green != cur_g and self.t % dt == 0 \
                    and self.t - self.green_since[tl] >= min_g:
                self.next_g[tl] = target_green
                self.clear_until[tl] = self.t + self._clearance_dur(tl, cur_g, target_green)
                y = self.yellow_of[tl].get(cur_g, (cur_g + 1) % self.n_phases[tl])
                executed = y
            else:
                executed = cur_g
            if executed != self.cur[tl]:
                self.cur[tl] = executed
                self._phase_t0[tl] = self.t
                if executed in greens:
                    self._green_t0[tl] = self.t
                traci.trafficlight.setPhase(tl, executed)
                traci.trafficlight.setPhaseDuration(tl, 9999 if executed in greens else self.phase_dur[tl][executed])
            for line in d.log_lines:
                self.audit.append(line)
                self._audit.append((self.t, tl, line))
            if d.source != "policy":
                self._overrides += 1
            if d.evp_active:
                self._grants += 1
        now = self._lane_wait()
        # R2 = R1 - w_amb * (growth of ambulance waiting time): the priority signal the policy
        # is asked to learn. Only growth counts, so an ambulance leaving the net is not a bonus.
        amb_wait, n_amb_now = 0.0, 0
        for a in self.emergency_vehicles():
            n_amb_now += 1
            try:
                amb_wait += float(traci.vehicle.getAccumulatedWaitingTime(a["id"]))
            except traci.TraCIException:
                pass
        growth = max(0.0, amb_wait - self._prev_amb_wait)
        self._prev_amb_wait = amb_wait
        amb_den = max(1, n_amb_now) if self.amb_norm == "amb" else max(1, before)
        reward = (prev - now) / max(1, before) - self.w_amb * growth / amb_den
        # ambulance green wave (ExpJ): hold the corridor green along the ambulance's path
        amb_lanes = set()
        if self.amb_coord_w:
            for a in self.emergency_vehicles():
                try:
                    amb_lanes.add("%s_%d" % (traci.vehicle.getRoadID(a["id"]), traci.vehicle.getLaneIndex(a["id"])))
                except traci.TraCIException:
                    pass
        amb_cell = 0.0
        if amb_lanes:
            for tl in self.tls:
                lp_j = self.lane_phase.get(tl, {})
                for conn in self._links.get(tl, []):
                    for (inl, outl, via) in conn:
                        if inl not in amb_lanes:
                            continue
                        n = (self.lane_owner.get(outl) or (None,))[0]
                        if not n or n not in self.cur or n == tl:
                            continue
                        gi_j = lp_j.get(inl)         # lane_phase stores PHASE indices, not slot positions
                        gi_n = self.lane_phase.get(n, {}).get(outl)
                        if gi_j is None or gi_n is None:
                            continue
                        if self.cur[tl] == gi_j:     # own-side: hold green for the amb's movement here
                            amb_cell += 1.0
                            if self.cur[n] == gi_n:  # plus partial credit if the next junction receives
                                amb_cell += 0.5
        # green-wave bonus (ExpE): both ends green on a link + queue waiting to progress
        if self.coord_w:
            coord = 0.0
            for j, tl in enumerate(self.tls):
                cs_j = self.green[tl].index(self.cur[tl]) if self.cur[tl] in self.green[tl] else -1
                lp_j = self.lane_phase.get(tl, {})
                for conn in self._links.get(tl, []):
                    for (inl, outl, via) in conn:
                        n = (self.lane_owner.get(outl) or (None,))[0]
                        if not n or n not in self.cur or n == tl:
                            continue
                        gi_j, gi_n = lp_j.get(inl), self.lane_phase.get(n, {}).get(outl)
                        if gi_j is None or gi_n is None:
                            continue
                        cs_n = self.green[n].index(self.cur[n]) if self.cur[n] in self.green[n] else -1
                        if cs_j == gi_j and cs_n == gi_n:
                            if self._last_base is not None:
                                coord += float(self._last_base[j, QUEUE_IDX[gi_j]])
            reward += self.coord_w * coord / max(1, before)
        reward += self.amb_coord_w * amb_cell
        reward -= self.collision_pen * _new_col   # AUDIT FIX (A3): only avoidable+impact penalised
        done = self.t >= self.horizon or (self.t > 60 and self._n_veh() == 0)
        if self.out and self.replay_until and self.t <= self.replay_until and self.t % 5 == 0:
            self._frame()
        return self._obs(), float(reward), done, {"n_veh": before, "lane_wait_s": now,
                                                  "shield_override": self._overrides, "evp_active_ticks": self._grants}

    def _clearance_dur(self, tl, from_g, to_g):
        """Programme seconds from the phase right after `from_g` up to (exclusive) `to_g`:
        the full yellow + any all-red clearance, per the net's tlLogic (e.g. A0 phase4=1s,
        B0 phase2=2s on organic2x2). Never a hardcoded yellow."""
        n = self.n_phases[tl]
        dur = 0.0
        i = (from_g + 1) % n
        guard = 0
        while i != to_g and guard < n + 1:
            dur += float(self.phase_dur[tl][i])
            i = (i + 1) % n
            guard += 1
        return dur

    def _advance(self, n):
        # AUDIT FIX (A1): check collisions after EVERY simulated second. Checking once per
        # 5 s decision window left a 4 s blind spot — a collision whose pair separated (or
        # got respawned) inside the window was invisible to getCollidingVehiclesIDList.
        for _ in range(int(n)):
            traci.simulationStep()
            self.t += 1
            self._collisions()
            try:
                tp = [v for v in traci.simulation.getStartingTeleportIDList()
                      if v not in self._tp_seen]
                if tp:
                    self._tp_seen.update(tp)
                    self._n_teleports += len(tp)
            except Exception:
                pass

    # ------------------------------------------------------------------ physical layer (S0)
    def _collisions(self):
        """Count collisions, split avoidable vs physics, then put the car back at the route entry.

        A collision is 'physics' when the closing speed exceeds what braking can absorb inside one
        reaction time (emergency_decel * tau): no controller could have prevented it. Everything
        else is 'avoidable' and is what the controller/tier supervisor is accountable for (I8).
        Respawn removes the wreck so a rear-end cannot cascade into a jam.
        """
        col = self.cfg.get("collisions", {})
        if not col.get("check", True):
            return
        try:
            ids = list(traci.simulation.getCollidingVehiclesIDList())
        except Exception:            # older SUMO: fall back to the counter, no per-vehicle detail
            n = int(getattr(traci.simulation, "getCollidingVehiclesNumber", lambda: 0)())
            if n:
                self.collisions.append({"t": self.t, "ego": "?", "other": "?", "type": "?",
                                        "speed": 0.0, "other_speed": 0.0, "dv": 0.0,
                                        "x": 0.0, "y": 0.0, "class": "avoidable", "action": "counted"})
            return
        if not ids:
            return
        phys = self.cfg.get("physics", {})
        e_decel = float(phys.get("emergency_decel", 9.0))
        tau = float(phys.get("tau_s", 1.1))
        # AUDIT FIX (P1a, round 3): snapshot ALL simultaneous collision partners BEFORE any
        # respawn — warn mode returns both vehicles of one crash, and respawning the first
        # used to delete the counterpart from under the second, misattributing or
        # double-counting the pair. Snapshot speeds, positions AND headings first; classify
        # all events; respawn everything only after the loop.
        snap = {}
        for vid in ids:
            if vid in self._col_seen:
                continue
            try:
                sp = float(traci.vehicle.getSpeed(vid))
                x, y = traci.vehicle.getPosition(vid)
                ang = float(traci.vehicle.getAngle(vid))
                vt = traci.vehicle.getTypeID(vid)
            except Exception:
                continue
            snap[vid] = (sp, x, y, ang, vt)
        if not snap:
            return

        def _vel(spd_, ang_):
            # relative speed is a VECTOR quantity (AUDIT FIX A2b): a 90° T-bone with both
            # cars at 10 m/s has scalar |10-10|=0; decompose via SUMO heading (0° = north).
            a_ = math.radians(ang_)
            return spd_ * math.sin(a_), spd_ * math.cos(a_)

        # pair up the simultaneous crash partners (nearest-first, mutual exclusion):
        # one crash = ONE event, ego = the first (lower) id, other = its partner.
        remaining = sorted(snap)
        pairs = []
        while remaining:
            vid = remaining.pop(0)
            x, y = snap[vid][1], snap[vid][2]
            best = None
            for vid2 in remaining:
                d2 = (x - snap[vid2][1]) ** 2 + (y - snap[vid2][2]) ** 2
                if d2 <= 144.0 and (best is None or d2 < best[0]):
                    best = (d2, vid2)
            if best is not None:
                remaining.remove(best[1])
                pairs.append((vid, best[1]))
            else:
                pairs.append((vid, None))

        for vid, other in pairs:
            sp, x, y, ang, vt = snap[vid]
            osp, oang = 0.0, None
            if other is None:
                # no partner in the crash set: same-lane leader first, then nearest 12 m
                # vehicle by position (AUDIT FIX A2: cross impacts have no lane leader and
                # the old code recorded other_speed=0, whitewashing them as physics)
                try:
                    lead = traci.vehicle.getLeader(vid, 12.0)
                    if lead and lead[0]:
                        other = lead[0]
                except Exception:
                    pass
                if other is None:
                    try:
                        b2 = None
                        for vid2 in traci.vehicle.getIDList():
                            if vid2 == vid or vid2 in snap or vid2 in self._col_seen:
                                continue
                            try:
                                x2, y2 = traci.vehicle.getPosition(vid2)
                            except Exception:
                                continue
                            d2 = (x - x2) ** 2 + (y - y2) ** 2
                            if d2 <= 144.0 and (b2 is None or d2 < b2[0]):
                                b2 = (d2, vid2)
                        if b2 is not None:
                            other = b2[1]
                    except Exception:
                        pass
            if other is not None:
                try:
                    osp = float(traci.vehicle.getSpeed(other))
                    oang = float(traci.vehicle.getAngle(other))
                except Exception:
                    other, osp, oang = None, 0.0, None
            v1x, v1y = _vel(sp, ang)
            if other is not None:
                v2x, v2y = _vel(osp, oang or 0.0)
            else:
                v2x, v2y = 0.0, 0.0
            dv = math.hypot(v1x - v2x, v1y - v2y)
            # three-way split: overlap/touch at rest, brakeable impact (controller's fault,
            # I8), and impact no brake could avoid. AUDIT FIX (P1b, round 3): the physics
            # escape hatch only applies to same-direction rear-ends (heading diff < 30°);
            # a 25 km/h T-bone is still the controller's responsibility, so any crossing
            # impact with dv >= 1 m/s is avoidable+impact regardless of closing speed.
            hdiff = 0.0
            if other is not None and oang is not None:
                hdiff = min(abs(ang - oang), 360.0 - abs(ang - oang))
            if dv > e_decel * tau and (other is None or hdiff < 30.0):
                cls, kind = "physics", "impact"
            elif dv < 1.0:
                cls, kind = "avoidable", "touch"
            else:
                cls, kind = "avoidable", "impact"
            self._col_seen.add(vid)
            if other is not None:
                self._col_seen.add(other)
            self.collisions.append({"t": self.t, "ego": vid, "other": other or "?", "type": vt,
                                    "speed": round(sp, 2), "other_speed": round(osp, 2), "dv": round(dv, 2),
                                    "x": round(x, 1), "y": round(y, 1),
                                    "class": cls, "kind": kind,
                                    "action": "respawn" if col.get("respawn", True) else "kept"})
        if col.get("respawn", True):
            for vid in snap:
                self._respawn(vid)

    def _respawn(self, vid):
        """Remove the wreck and re-insert the same vehicle at its route entry (no cascade)."""
        try:
            edges = list(traci.vehicle.getRoute(vid))
            vtype = traci.vehicle.getTypeID(vid)
        except Exception:
            return
        try:
            traci.vehicle.remove(vid)
        except Exception:
            return
        self._resp += 1
        rid = "rs%d_%d" % (self.t, self._resp)
        try:
            traci.route.add(rid, edges)
            traci.vehicle.add("%s_r%d" % (vid, self._resp), rid, typeID=vtype, depart=str(self.t),
                              departLane="first", departSpeed="0", departPos="base")
        except Exception:
            pass                            # the run must never crash on a respawn

    # ------------------------------------------------ S2 tier supervisor (saturation fallback)
    def _lane_q(self, lane, obs):
        """Queue (veh) of one lane, read from the SAME noisy observation the policy sees."""
        ow = self.lane_owner.get(lane)
        if not ow:
            return 0.0                   # border edge: no controlled downstream queue to spill back
        tl, gi = ow                          # lane_owner holds (junction id, approach group index)
        j = self._tl_index.get(tl)
        if j is None:
            return 0.0
        col = QUEUE_IDX[gi] if gi < len(QUEUE_IDX) else None   # queue, not occupancy (columns interleave)
        if col is None:
            return 0.0
        return float(obs[j, col]) * self._q_fac.get((tl, gi), 10.0)

    def _mp_action(self, obs):
        """Max-pressure phase per junction: pressure = queue(entry) - queue(exit).

        Same information set as the policy (noisy detections, no oracle), hysteresis 0.5 veh and
        the aging term A2 needs so a congested exit cannot starve an approach forever.
        """
        act = []
        for tl in self.tls:
            links = self._links[tl]
            scores = {}
            for g in self.green[tl]:
                p = 0.0
                for k, ch in enumerate(self.logic[tl][g]):
                    if ch in "Gg" and k < len(links) and links[k]:
                        inl, outl = links[k][0][0], links[k][0][1]
                        p += self._lane_q(inl, obs) - self._lane_q(outl, obs)
                p = max(-6.0, min(6.0, p))       # the 80 m window saturates; keep aging decisive
                age = self.t - self._mp_last.get((tl, g), 0)
                p += 0.5 * min(1.0, age / 40.0)  # anti-starvation, same shape as A2
                scores[g] = p
            best = max(self.green[tl], key=lambda g: scores[g])
            if best != self.cur[tl]:
                self._mp_last[(tl, self.cur[tl])] = self.t
            act.append(self.green[tl].index(best))
        return np.asarray(act, dtype=np.int64)

    def _sup_step(self, obs, t):
        """Decide whether the network is saturated, with hysteresis on the mean normalised queue.

        Engage after 3 consecutive ticks (15 s) above the high mark, release after 12 ticks (60 s)
        below the low mark, so a single dense platoon cannot hand the junctions to the fallback.
        """
        level = float(np.mean(obs[:, list(QUEUE_IDX)]))
        self._sup_level_max = max(self._sup_level_max, level)
        if not self._sup_on:
            self._sup_hi = self._sup_hi + 1 if level >= self.sup_hi else 0
            if self._sup_hi >= 3:
                self._sup_on, self._sup_hi, self._sup_lo = True, 0, 0
                for tl in self.tls:
                    self._audit.append((t, tl, "tier supervisor: saturation detected -> max-pressure fallback"))
        else:
            self._sup_lo = self._sup_lo + 1 if level <= self.sup_lo else 0
            if self._sup_lo >= 12:
                self._sup_on, self._sup_lo = False, 0
                for tl in self.tls:
                    self._audit.append((t, tl, "tier supervisor: queues recovered -> policy resumed"))
        if self._sup_on:
            self._sup_ticks += 1

    def _obs(self):
        feats = []
        for tl in self.tls:
            o = self.sensing.observe(tl, self.t)
            feats.append(np.asarray(o["policy"]["features"], dtype=np.float32))
        base = np.stack(feats)                       # (J, len(FEATURE_ORDER)) = 18
        self._last_base = base                       # cached for the ExpE coordination bonus
        same, qn = [], []
        for j, tl in enumerate(self.tls):
            nbs = self.neighbor_tls.get(tl) or []
            if not nbs:
                same.append(0.0); qn.append(0.0); continue
            cur_slot = self.green[tl].index(self.cur[tl]) if self.cur[tl] in self.green[tl] else -1
            s = 0.0
            for n in nbs:
                if self.cur[n] in self.green[n] and self.green[n].index(self.cur[n]) == cur_slot:
                    s += 1.0
            same.append(s / len(nbs))
            qn.append(float(np.mean([base[self.tls.index(n), list(QUEUE_IDX)].mean() for n in nbs])))
        nb = np.asarray([same, qn], dtype=np.float32).T      # (J, 2)
        return np.concatenate([base, nb], axis=1)           # == len(OBS_ORDER)

    def _lane_wait(self):
        v = traci.constants.VAR_WAITING_TIME
        return float(sum(self._sub.get(l, {}).get(v, 0.0) for tl in self.tls for l in self._lanes_by_tl[tl]))

    def _n_veh(self):
        return traci.simulation.getMinExpectedNumber()

    # ------------------------------------------------------------------ results (I-4)
    def _frame(self):
        tls = {}
        for tl in self.tls:
            tls[tl] = {"state": traci.trafficlight.getRedYellowGreenState(tl),
                       "phase": traci.trafficlight.getPhase(tl),
                       # seconds this green has been running (0 during yellow): the prep window
                       # in the dashboard is 'forced at max_green', so the green run is the clock
                       "t_in_phase": float(self.t - self._green_t0.get(tl, 0))
                       if self.cur[tl] in self.green[tl] else 0.0}
        veh = []
        for v in traci.vehicle.getIDList():
            x, y = traci.vehicle.getPosition(v)
            a = traci.vehicle.getAngle(v)
            sp = traci.vehicle.getSpeed(v)
            tc = TYPE_CODE.get(traci.vehicle.getTypeID(v), 0)
            if v not in self._veh_ids:
                self._veh_ids.append(v)
            veh.append([self._veh_ids.index(v), tc, round(x, 1), round(y, 1), round(a, 1), round(sp, 2)])
        waits = [self._sub.get(l, {}).get(traci.constants.VAR_WAITING_TIME, 0.0)
                 for tl in self.tls for l in self._lanes_by_tl[tl]]
        per_approach = [float(np.mean([self._sub.get(l, {}).get(traci.constants.VAR_WAITING_TIME, 0.0)
                                       for l in self._lanes_by_tl[tl]] or [0.0])) for tl in self.tls]
        self._frames.append({"t": self.t, "tier": "T1_MP" if getattr(self, "_sup_on", False) else "T0_PPO",
                             "evp": [tl for tl, sh in self.shields.items()
                                     if getattr(sh, "_s", {}).get(tl) is not None and sh._s[tl].evp_active],
                             "tls": tls, "veh": veh,
                             "kpi": {"avg_wait_s": float(np.mean(waits)) if waits else 0.0,
                                     "worst_approach_wait_s": max(per_approach, default=0.0)},
                             "events": [a for a in self.audit[-3:]] if self.audit else []})

    def emergency_vehicles(self):
        """Emergency vehicles only, cached per tick. The type of each id is resolved once."""
        if self._amb_t == self.t:
            return self._amb_cache
        out = []
        for vid in traci.vehicle.getIDList():
            is_amb = self._amb_known.get(vid)
            if is_amb is None:
                is_amb = "amb" in vid.lower() or "emerg" in traci.vehicle.getTypeID(vid).lower()
                self._amb_known[vid] = is_amb
            if not is_amb:
                continue
            lane = traci.vehicle.getLaneID(vid)
            pos = float(traci.vehicle.getLanePosition(vid))
            out.append({"id": vid, "lane": lane,
                        "distance_m": max(0.0, float(traci.lane.getLength(lane)) - pos),
                        "speed_mps": float(traci.vehicle.getSpeed(vid))})
        self._amb_t, self._amb_cache = self.t, out
        return out

    def save_replay(self, scenario, arm, median_seed_of=None):
        import gzip
        if not (self.out and self._frames):
            return None
        head = {"version": 3, "scenario": scenario, "seed": self.seed, "arm": arm,
                "net": os.path.basename(self.net), "dt_s": 1, "type_codes": {"0": "passenger", "1": "bus", "2": "ambulance"},
                "label": "SIMULATION", "median_seed_of": list(median_seed_of or [self.seed]),
                "run_hash": self.hash_of(),
                "phase_limits": {"min_green_s": float(self.params["signal"]["min_green_s"]),
                                 "max_green_s": float(self.params["signal"]["max_green_s"]),
                                 "yellow_s": float(self.params["signal"]["yellow_s"])}}
        p = os.path.join(self.out, "replay.json.gz")
        with gzip.open(p, "wt", encoding="utf-8") as f:
            json.dump({"header": head, "frames": self._frames, "vehicle_ids": self._veh_ids}, f)
        return p

    def hash_of(self):
        return run_hash(self.route, self.seed, self.arm, experiment=self.cfg)

    def _write_collisions(self):
        phys = self.cfg.get("physics", {})
        touch = [c for c in self.collisions if c.get("kind") == "touch"]
        avoid = [c for c in self.collisions if c["class"] == "avoidable" and c.get("kind") != "touch"]
        doc = {"run_hash": self.hash_of(), "arm": self.arm,
               "n_collisions": len(self.collisions), "n_collisions_avoidable": len(avoid),
               "n_collisions_physics": len(self.collisions) - len(avoid) - len(touch),
               "n_collisions_touch": len(touch), "n_respawned": self._resp,
               "events": self.collisions, "tau_s": float(phys.get("tau_s", 1.1)),
               "emergency_decel": float(phys.get("emergency_decel", 9.0)),
               "note": "kind=touch: overlap at rest (dv<1 m/s, reported not blamed); "
                       "class=physics: closing speed > emergency_decel*tau, no brake can absorb it; "
                       "class=avoidable + kind=impact: the controller is accountable (invariant I8)"}
        with open(os.path.join(self.out, "collisions.json"), "w") as f:
            json.dump(doc, f, indent=2)
        return doc

    def finish(self):
        """Write tripinfo-derived KPIs, invariants.json, audit.log and collisions.json into self.out."""
        self.close()
        if not self.out:
            return {}
        k = kpis(self._tripinfo) if self._tripinfo else {}
        col = self._write_collisions()
        k.update(controller=self.arm, route=os.path.basename(self.route), seed=self.seed, sim_end_s=self.t,
                 params_sha=params_sha(), git_hash=git_hash(), sensing=self.sensing_mode,
                 shield_override=self._overrides, run_hash=self.hash_of(),
                 supervisor_ticks=int(getattr(self, "_sup_ticks", 0)),
                 supervisor_share=round(float(getattr(self, "_sup_ticks", 0)) / max(1, self.t), 4),
                 supervisor_level_max=round(float(getattr(self, "_sup_level_max", 0.0)), 3),
                 n_collisions=col["n_collisions"], n_collisions_avoidable=col["n_collisions_avoidable"],
                 n_collisions_physics=col["n_collisions_physics"], n_collisions_touch=col["n_collisions_touch"],
                 n_respawned=col["n_respawned"], n_teleports=self._n_teleports)
        recs = {}
        for tl, sh in self.shields.items():
            for r in getattr(sh, "audit", []):
                recs[(int(r.get("t", 0)), tl)] = dict(r, tl=tl)
        for t, tl, line in self._audit:                    # operator-console text rides in the same file (I-4)
            rec = recs.get((t, tl))
            if rec is not None:
                rec.setdefault("msg", []).append(line)
        with open(os.path.join(self.out, "audit.log"), "w", encoding="utf-8") as f:
            for key in sorted(recs):
                f.write(json.dumps(recs[key]) + "\n")
        from shield.invariants import check_run
        inv = check_run(self.out)
        with open(os.path.join(self.out, "invariants.json"), "w") as f:
            json.dump(inv, f, indent=2)
        k["safety_violations"] = inv.get("violations", 0)
        with open(os.path.join(self.out, "kpis.json"), "w") as f:
            json.dump(k, f, indent=2)
        return k
