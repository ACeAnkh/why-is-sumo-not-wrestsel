"""S0: ``run_hash`` / ``code_hash`` - deterministic, 16 hex chars, and sensitive to every input.

No SUMO and no episode: the hash must be reproducible from bytes alone, otherwise a KPI in
``results/`` cannot be traced back to the code + config that produced it.
"""
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if os.path.join(ROOT, "shared") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "shared"))

from config import code_hash, load_experiment, run_hash      # noqa: E402

# Load seed ranges from params.yaml
with open(os.path.join(ROOT, "configs", "params.yaml")) as f:
    _PARAMS = yaml.safe_load(f)
TEST_SEED_START = _PARAMS["seeds"]["test"][0]
TEST_SEED_END = _PARAMS["seeds"]["test"][1]

EXP = {"evp": {"mode": "priority", "priority_fallback_s": 20, "w_amb": 1.5}}
HEX = set("0123456789abcdef")


def _route(tmp_path, name="normal_peak_%d.rou.xml" % TEST_SEED_START, body="<routes>\n</routes>\n"):
    p = tmp_path / name
    p.write_bytes(body.encode())          # bytes, so the route hash is byte-exact
    return str(p)


def test_run_hash_is_16_lowercase_hex_chars(tmp_path):
    h = run_hash(_route(tmp_path), TEST_SEED_START, "A3_ppo", experiment=EXP)
    assert len(h) == 16
    assert set(h) <= HEX


def test_run_hash_is_deterministic(tmp_path):
    route = _route(tmp_path)
    first = run_hash(route, TEST_SEED_START, "A3_ppo", experiment=EXP)
    assert run_hash(route, TEST_SEED_START, "A3_ppo", experiment=dict(EXP)) == first
    assert run_hash(route, TEST_SEED_START, "A3_ppo", experiment=EXP) == first     # repeat calls agree
    # experiment=None means "the file on disk", which must fold to the same hash as loading it here
    assert run_hash(route, TEST_SEED_START, "A3_ppo") == run_hash(route, TEST_SEED_START, "A3_ppo",
                                                           experiment=load_experiment())


def test_run_hash_changes_with_every_input(tmp_path):
    route = _route(tmp_path)
    exp = dict(EXP, evp=dict(EXP["evp"]))
    base = run_hash(route, TEST_SEED_START, "A3_ppo", experiment=exp)
    route2 = _route(tmp_path, "normal_peak_%d.rou.xml" % (TEST_SEED_START + 1), "<routes>\n<!-- different -->\n</routes>\n")
    exp2 = dict(exp, evp=dict(exp["evp"], w_amb=0.0))
    moved = {
        "route bytes": run_hash(route2, TEST_SEED_START, "A3_ppo", experiment=exp),
        "seed": run_hash(route, TEST_SEED_START + 1, "A3_ppo", experiment=exp),
        "arm": run_hash(route, TEST_SEED_START, "A0_fixed", experiment=exp),
        "experiment": run_hash(route, TEST_SEED_START, "A3_ppo", experiment=exp2),
    }
    for label, h in moved.items():
        assert h != base, f"{label} does not move the hash"
        assert len(h) == 16 and set(h) <= HEX
    assert len({base, *moved.values()}) == 1 + len(moved)         # and they are all distinct


def test_code_hash_is_stable_and_hex():
    first = code_hash()
    assert first == code_hash()
    assert len(first) == 12 and set(first) <= HEX
