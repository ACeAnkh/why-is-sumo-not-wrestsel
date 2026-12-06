"""M2 env: the (J, 20) observation contract (S1/S2) and the R2 ambulance reward.

One short SUMO episode (150 s = 30 decision ticks) on a test-seed route, ``out=None`` so no
results are written. Skipped with a clear message when SUMO/traci is not installed.
"""
import os
import sys

import yaml

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (os.path.join(ROOT, "member2_rl", "rl_engine"), os.path.join(ROOT, "shared"),
           os.path.join(ROOT, "member1_sim_shield")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Load seed ranges from params.yaml
with open(os.path.join(ROOT, "configs", "params.yaml")) as f:
    _PARAMS = yaml.safe_load(f)
TEST_SEED_START = _PARAMS["seeds"]["test"][0]

sumo = pytest.importorskip("sumo", reason="eclipse-sumo not installed: pip install eclipse-sumo")
sys.path.insert(0, os.path.join(sumo.SUMO_HOME, "tools"))       # traci/sumolib live in the wheel's tools/
traci = pytest.importorskip("traci", reason="SUMO tools/ not importable (set SUMO_HOME)")

from env_wrapper import SumoSignalEnv                                 # noqa: E402
from shield.sensing import FEATURE_ORDER, NEIGHBOR_ORDER, OBS_ORDER    # noqa: E402

ROUTE = os.path.join(ROOT, "results", "routes", "normal_peak_%d.rou.xml" % TEST_SEED_START)
N_J = 4                              # grid2x2: junctions A0, A1, B0, B1
HORIZON = 150                        # s -> 30 ticks of decision_dt_s
NB = slice(len(FEATURE_ORDER), len(OBS_ORDER))          # the two neighbour columns (18, 19)
AMB = slice(len(FEATURE_ORDER) - 4, len(FEATURE_ORDER))  # amb_urgency_lane0..3 (14..17)


@pytest.fixture
def env():
    """A reset 150 s episode, closed afterwards even when an assertion fails."""
    e = SumoSignalEnv(ROUTE, seed=TEST_SEED_START, evp=True, out=None, horizon=HORIZON)
    try:
        yield e, e.reset()
    finally:
        e.close()


def _step(e, j):
    return e.step(np.full(len(e.tls), j, dtype=int))


def test_obs_is_20_features_per_junction_for_a_150s_episode(env):
    """S1+S2: (J, 20) obs, finite, in range - and it stays that way for the whole episode."""
    e, obs = env
    assert len(FEATURE_ORDER) == 18 and len(NEIGHBOR_ORDER) == 2 and len(OBS_ORDER) == 20
    assert e.tls == ["A0", "A1", "B0", "B1"]
    steps = 0
    while True:
        assert obs.shape == (N_J, 20) == (len(e.tls), len(OBS_ORDER))
        assert obs.dtype == np.float32
        assert np.isfinite(obs).all()
        assert obs.min() >= -1e-6 and obs.max() <= 1.0 + 1e-6
        assert obs[:, NB].min() >= 0.0 and obs[:, NB].max() <= 1.001     # neighbour features
        assert obs[:, AMB].min() >= 0.0 and obs[:, AMB].max() <= 1.0     # urgency features
        obs, reward, done, info = _step(e, steps % 2)
        assert np.isfinite(reward) and set(info) == {"n_veh", "lane_wait_s",
                                                     "shield_override", "evp_active_ticks"}
        steps += 1
        if done:
            break
    assert steps == HORIZON // int(e.params["signal"]["decision_dt_s"]) == 30
    assert e.t == HORIZON


def test_neighbor_tls_is_non_empty_and_symmetric_ish(env):
    """S2: adjacency comes from the controlled-link exit lanes, so it is real, not a full mesh."""
    e, obs = env
    nb = e.neighbor_tls
    assert set(nb) == set(e.tls)
    flat = {j for nbs in nb.values() for j in nbs}
    assert flat, "no junction has a neighbour: the observation would be blind to coordination"
    for tl, nbs in nb.items():
        assert nbs, f"{tl} has no neighbour"
        assert tl not in nbs, f"{tl} lists itself as a neighbour"
        for j in nbs:
            assert j in e.tls, f"{tl} -> {j} is not a junction of this net"
            # symmetric-ish: a junction that somebody is adjacent to is itself part of the
            # adjacency graph (grid2x2 measured: fully mutual, A0<->{A1,B0}, B1<->{A1,B0})
            assert tl in flat and j in flat
    assert len(flat) == len(e.tls)
    # the neighbour columns must actually reflect that adjacency: a junction with same-phase
    # neighbours cannot report 0.0 (the grid starts with everyone on the same phase slot)
    assert obs[:, 18].max() > 0.0


def _spy(env_obj, monkeypatch):
    """Record what ``step()`` sees: prev/now lane wait and the vehicle count it divides by."""
    waits, nveh = [], []
    real_wait, real_n = env_obj._lane_wait, env_obj._n_veh

    def wait():
        v = real_wait()
        waits.append(v)
        return v

    def n_veh():
        v = real_n()
        nveh.append(v)
        return v

    monkeypatch.setattr(env_obj, "_lane_wait", wait)
    monkeypatch.setattr(env_obj, "_n_veh", n_veh)
    return waits, nveh


def _fake_ambulance(env_obj, monkeypatch, waits_of):
    """Present an ambulance every tick and make its accumulated waiting time ``waits_of``."""
    lane = sorted(env_obj._lanes_by_tl[env_obj.tls[0]])[0]
    monkeypatch.setattr(env_obj, "emergency_vehicles",
                        lambda: [{"id": "amb_fake", "lane": lane, "distance_m": 40.0, "speed_mps": 12.0}])
    monkeypatch.setattr(traci.vehicle, "getAccumulatedWaitingTime", lambda vid: waits_of())


def _r1(env_obj, waits, nveh):
    """R1 exactly as ``step()`` computes it: -(lane wait change) / n_veh."""
    return (waits[-2] - waits[-1]) / max(1, nveh[0])


def test_reward_is_r1_minus_w_amb_times_ambulance_wait_growth(env, monkeypatch):
    """R2 = R1 - w_amb * max(0, d(ambulance accumulated waiting)) / n_veh, and w_amb=0 gives R1."""
    e, _ = env
    assert e.w_amb > 0.0                                  # configs/experiment.yaml: evp.w_amb
    wait = {"v": 0.0}
    _fake_ambulance(e, monkeypatch, lambda: wait["v"])
    waits, nveh = _spy(e, monkeypatch)
    action = np.zeros(len(e.tls), dtype=int)

    wait["v"] = 7.0                                       # the ambulance waited 7 s during this step
    _, reward, _, _ = e.step(action)
    r1 = _r1(e, waits, nveh)
    assert abs(reward - (r1 - e.w_amb * 7.0 / max(1, nveh[0]))) < 1e-6
    assert reward < r1                                    # an ambulance that starves costs reward

    w_amb, e.w_amb = e.w_amb, 0.0                         # ablation: pure R1
    try:
        wait["v"] = 12.0                                  # another 5 s of ambulance waiting
        waits.clear()
        nveh.clear()
        _, reward0, _, _ = e.step(action)
        assert abs(reward0 - _r1(e, waits, nveh)) < 1e-6
    finally:
        e.w_amb = w_amb


def test_reward_ignores_shrinking_ambulance_wait(env, monkeypatch):
    """Only *growth* counts: an ambulance leaving the net (or respawned) must not pay out."""
    e, _ = env
    wait = {"v": 40.0}
    _fake_ambulance(e, monkeypatch, lambda: wait["v"])
    waits, nveh = _spy(e, monkeypatch)
    action = np.zeros(len(e.tls), dtype=int)
    e.step(action)                                        # seeds _prev_amb_wait with 40 s
    wait["v"] = 25.0                                      # it shrank -> growth clamps at 0
    waits.clear()
    nveh.clear()
    _, reward, _, _ = e.step(action)
    assert abs(reward - _r1(e, waits, nveh)) < 1e-6
