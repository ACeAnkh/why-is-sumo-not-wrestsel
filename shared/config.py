"""Experiment config + run hash (S0).

One file (`configs/experiment.yaml`) plus `configs/params.yaml` decide every run; `run_hash`
folds both, the route file, the seed, the arm and the source of the decision path into 16 hex
characters. A KPI without its run_hash is not evidence.
"""
from __future__ import annotations

import hashlib
import json
import os

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EXPERIMENT = os.path.join(ROOT, "configs", "experiment.yaml")

# files whose behaviour the hash must cover: the decision path (sensing -> shield/env -> KPIs)
_CODE = ["member2_rl/rl_engine/env_wrapper.py", "member1_sim_shield/shield/sensing.py",
         "member1_sim_shield/shield/evp.py", "member1_sim_shield/shield/invariants.py",
         "member1_sim_shield/sumo_env/metrics.py"]


def load_experiment(path=None):
    with open(path or EXPERIMENT) as f:
        return yaml.safe_load(f)


def _sha_file(p):
    h = hashlib.sha256()
    try:
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 16), b""):
                h.update(chunk)
    except OSError:
        return "missing"
    return h.hexdigest()


def code_hash():
    h = hashlib.sha256()
    for rel in _CODE:
        h.update(_sha_file(os.path.join(ROOT, rel)).encode())
    return h.hexdigest()[:12]


def run_hash(route, seed, arm, experiment=None, params_sha=None):
    """16 hex chars. Same route bytes + seed + arm + config + code => same hash."""
    exp = experiment if experiment is not None else load_experiment()
    parts = {
        "experiment": exp,
        "params_sha": params_sha or _params_sha(),
        "route_sha": _sha_file(route) if route else "none",
        "seed": int(seed),
        "arm": str(arm),
        "code": code_hash(),
    }
    blob = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def _params_sha():
    from provenance import params_sha          # shared/provenance.py is the single implementation
    return params_sha()


__all__ = ["load_experiment", "run_hash", "code_hash", "EXPERIMENT", "ROOT"]
