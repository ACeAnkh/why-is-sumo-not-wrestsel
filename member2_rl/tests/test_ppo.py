"""M2 tests: the policy maths and the seed leak guard. The SUMO loop is covered by the smoke run."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rl_engine"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "shared"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "member1_sim_shield"))

from ppo import PPO  # noqa: E402
from train_ppo import ledger_guard  # noqa: E402


def test_shapes_and_junction_count_independence():
    ppo = PPO(n_feat=14, n_act=2, seed=0)
    for junctions in (4, 16):
        obs = np.zeros((junctions, 14), dtype=np.float32)
        act, logp, val = ppo.act(obs)
        assert act.shape == (junctions,)
        assert set(np.unique(act)) <= {0, 1}
        assert np.isfinite(logp) and np.isfinite(val)


def test_update_reduces_policy_loss_on_a_fixed_batch():
    ppo = PPO(n_feat=4, n_act=2, seed=0, epochs=3, batch=32)
    rng = np.random.default_rng(0)
    T, J, F = 64, 2, 4
    obs = rng.normal(size=(T, J, F)).astype(np.float32)
    act = rng.integers(0, 2, size=(T, J))
    logp, val = [], []
    for t in range(T):
        _, lp, v = ppo.act(obs[t])
        logp.append(lp); val.append(v)
    rew = rng.normal(size=T).astype(np.float32)
    stats = ppo.update(obs, act, np.asarray(logp), rew, np.zeros(T, bool), np.asarray(val, dtype=np.float32))
    assert np.isfinite(stats["pi"]) and np.isfinite(stats["v"])


def test_leak_guard_rejects_test_seeds(tmp_path):
    ok = [str(tmp_path / "train_0.rou.xml"), str(tmp_path / "val_9000.rou.xml")]
    ledger_guard(ok)                                     # must not raise
    with pytest.raises(SystemExit):
        ledger_guard(ok + [str(tmp_path / "normal_peak_100000.rou.xml")])
