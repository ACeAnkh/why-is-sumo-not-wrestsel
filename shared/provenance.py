"""Single implementation of run provenance. Import it, never re-implement it (see shared/INTERFACES.md I-4, I-7).
    params_sha()  -> 12-hex hash of configs/params.yaml minus keys listed in contracts.yaml lock.params_ignore_keys
    git_hash()    -> short git hash of the repo, '+dirty' appended if tracked code/config (not results/) is modified, 'nogit' outside a repo
"""
import hashlib, json, os, subprocess
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
IGNORE = ("hypotheses_frozen_on",)          # mirrors shared/contracts.yaml lock.params_ignore_keys


def params_sha(path=None):
    p = yaml.safe_load(open(path or os.path.join(ROOT, "configs", "params.yaml")))
    for k in IGNORE:
        p.pop(k, None)
    return hashlib.sha256(json.dumps(p, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def git_hash():
    try:
        h = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        # only code/config count: results/ files change on every run and must not mark every other run "dirty"
        dirty = subprocess.call(["git", "-C", ROOT, "diff", "--quiet", "HEAD", "--", "member1_sim_shield", "member2_rl", "shared", "configs"], stderr=subprocess.DEVNULL) != 0
        return h + ("+dirty" if dirty else "")
    except Exception:
        return "nogit"


if __name__ == "__main__":
    print(json.dumps({"params_sha": params_sha(), "git_hash": git_hash()}))
