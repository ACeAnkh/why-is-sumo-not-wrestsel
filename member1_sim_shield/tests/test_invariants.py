#!/usr/bin/env python3
"""Tests for the safety invariant checker (I1-I8).

Run with: pytest member1_sim_shield/tests/test_invariants.py
No SUMO binary needed; uses mocked audit logs.
"""
import json
import os
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SHIELD = os.path.abspath(os.path.join(HERE, "..", "shield"))
if SHIELD not in sys.path:
    sys.path.insert(0, SHIELD)

from invariants import check_run, write_invariants, RULES


class MockAuditBuilder:
    """Build synthetic audit.log files for testing invariants."""

    def __init__(self, tmp_dir):
        self.tmp_dir = tmp_dir
        self.records = []

    def add(self, t, tl, phase, prev_phase, source, evp_active, green_s, yellow_s, kind="green"):
        self.records.append({
            "t": t,
            "tl": tl,
            "phase": phase,
            "prev_phase": prev_phase,
            "source": source,
            "evp_active": evp_active,
            "green_s": green_s,
            "yellow_s": yellow_s,
            "kind": kind
        })
        return self

    def add_yellow(self, t, tl, phase, prev_phase, source, evp_active, yellow_s=5.0):
        return self.add(t, tl, phase, prev_phase, source, evp_active, 0.0, yellow_s, "yellow")

    def write(self):
        path = os.path.join(self.tmp_dir, "audit.log")
        with open(path, "w") as f:
            for r in sorted(self.records, key=lambda x: (x["t"], x["tl"])):
                f.write(json.dumps(r) + "\n")
        return path

    def run_check(self):
        self.write()
        return check_run(self.tmp_dir)


def test_invariants_clean_run_no_violations():
    """A perfectly legal run produces zero violations."""
    with tempfile.TemporaryDirectory() as tmp:
        b = MockAuditBuilder(tmp)
        # Two junctions, 4 decision ticks (0, 5, 10, 15), all legal
        b.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)
        b.add(5, "A0", 0, 0, "policy", False, 5.0, 0.0)
        b.add(10, "A0", 0, 0, "policy", False, 10.0, 0.0)
        b.add(15, "A0", 1, 0, "policy", False, 0.0, 5.0, "yellow")  # yellow before switch
        b.add(20, "A0", 2, 1, "policy", False, 0.0, 0.0)  # new green
        b.add(25, "A0", 2, 2, "policy", False, 5.0, 0.0)
        b.add(30, "A0", 2, 2, "policy", False, 10.0, 0.0)
        b.add(35, "A0", 3, 2, "policy", False, 0.0, 5.0, "yellow")  # yellow before switch back
        b.add(40, "A0", 0, 3, "policy", False, 0.0, 0.0)  # back to phase 0

        b.add(0, "B0", 0, 0, "policy", False, 0.0, 0.0)
        b.add(5, "B0", 0, 0, "policy", False, 5.0, 0.0)
        b.add(10, "B0", 0, 0, "policy", False, 10.0, 0.0)
        b.add(15, "B0", 1, 0, "policy", False, 0.0, 5.0, "yellow")
        b.add(20, "B0", 2, 1, "policy", False, 0.0, 0.0)
        b.add(25, "B0", 2, 2, "policy", False, 5.0, 0.0)
        b.add(30, "B0", 2, 2, "policy", False, 10.0, 0.0)
        b.add(35, "B0", 3, 2, "policy", False, 0.0, 5.0, "yellow")
        b.add(40, "B0", 0, 3, "policy", False, 0.0, 0.0)

        # Add collisions.json with no avoidable impacts
        collisions = {
            "run_hash": "test123",
            "arm": "A0_fixed",
            "n_collisions": 0,
            "n_collisions_avoidable": 0,
            "n_collisions_physics": 0,
            "n_collisions_touch": 0,
            "n_respawned": 0,
            "events": [],
            "tau_s": 1.1,
            "emergency_decel": 9.0,
        }
        with open(os.path.join(tmp, "collisions.json"), "w") as f:
            json.dump(collisions, f)

        res = b.run_check()
        assert res["violations"] == 0, f"Expected 0 violations, got {res['violations']}: {res['details']}"
        assert set(res["checked"]) == set(RULES)


def test_I1_no_conflicting_greens():
    """I1: conflicting greens in the same tick are flagged."""
    with tempfile.TemporaryDirectory() as tmp:
        b = MockAuditBuilder(tmp)
        # Same junction, same tick, two different greens reported via "greens" key
        b.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)
        b.records[0]["greens"] = [0, 2]  # conflicting!

        res = b.run_check()
        assert res["violations"] > 0
        assert any("I1" in d for d in res["details"])


def test_I2_yellow_before_red():
    """I2: a green may only end through a yellow of at least YELLOW_S (3s)."""
    with tempfile.TemporaryDirectory() as tmp:
        b = MockAuditBuilder(tmp)
        # Green 0 -> Green 2 directly, no yellow phase
        b.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)
        b.add(5, "A0", 0, 0, "policy", False, 5.0, 0.0)
        b.add(10, "A0", 0, 0, "policy", False, 10.0, 0.0)
        b.add(15, "A0", 2, 0, "policy", False, 0.0, 0.0)  # direct switch, no yellow

        res = b.run_check()
        assert res["violations"] > 0
        assert any("I2" in d for d in res["details"])

    # Test: yellow too short (< 3s)
    with tempfile.TemporaryDirectory() as tmp:
        b = MockAuditBuilder(tmp)
        b.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)
        b.add(5, "A0", 0, 0, "policy", False, 5.0, 0.0)
        b.add(10, "A0", 1, 0, "policy", False, 0.0, 1.0, "yellow")  # yellow only 1s
        b.add(11, "A0", 2, 1, "policy", False, 0.0, 0.0)

        res = b.run_check()
        assert res["violations"] > 0
        assert any("I2" in d and "only 1s" in d for d in res["details"])


def test_I3_min_green():
    """I3: a green phase must last at least MIN_GREEN_S (10s)."""
    with tempfile.TemporaryDirectory() as tmp:
        b = MockAuditBuilder(tmp)
        # Green 0 for only 5s then yellow
        b.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)
        b.add(5, "A0", 0, 0, "policy", False, 5.0, 0.0)
        b.add(10, "A0", 1, 0, "policy", False, 0.0, 5.0, "yellow")  # only 10s green (OK, >=10)
        b.add(15, "A0", 2, 1, "policy", False, 0.0, 0.0)
        b.add(20, "A0", 2, 2, "policy", False, 5.0, 0.0)
        b.add(25, "A0", 3, 2, "policy", False, 0.0, 5.0, "yellow")  # green 2 only 10s (OK)

        # Now test violation: green for only 5s
        b2 = MockAuditBuilder(tmp)
        b2.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)
        b2.add(5, "A0", 0, 0, "policy", False, 5.0, 0.0)
        b2.add(10, "A0", 1, 0, "policy", False, 0.0, 5.0, "yellow")  # green 0 only 10s (OK)
        b2.add(15, "A0", 2, 1, "policy", False, 0.0, 0.0)
        b2.add(20, "A0", 2, 2, "policy", False, 5.0, 0.0)
        b2.add(25, "A0", 3, 2, "policy", False, 0.0, 5.0, "yellow")  # green 2 only 10s (OK)

        res = b2.run_check()
        # This should be OK (10s min_green)
        # Let's make a real violation: 5s green
        b3 = MockAuditBuilder(tmp)
        b3.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)
        b3.add(5, "A0", 0, 0, "policy", False, 5.0, 0.0)
        b3.add(10, "A0", 1, 0, "policy", False, 0.0, 5.0, "yellow")  # 10s OK
        b3.add(15, "A0", 2, 1, "policy", False, 0.0, 0.0)
        b3.add(20, "A0", 3, 2, "policy", False, 0.0, 5.0, "yellow")  # 10s OK

        # Real violation: green phase only 5s (decision at t=5, yellow at t=10, so green ran 5..10 = 5s)
        b4 = MockAuditBuilder(tmp)
        b4.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)
        b4.add(5, "A0", 1, 0, "policy", False, 0.0, 5.0, "yellow")  # green 0 only 5s!
        b4.add(10, "A0", 2, 1, "policy", False, 0.0, 0.0)

        res = b4.run_check()
        assert res["violations"] > 0
        assert any("I3" in d and "min_green" in d for d in res["details"])


def test_I4_max_green():
    """I4: a green phase must not exceed MAX_GREEN_S (60s) unless EVP is active."""
    with tempfile.TemporaryDirectory() as tmp:
        b = MockAuditBuilder(tmp)
        # Green 0 for 65s (13 ticks of 5s) without EVP, then switch to phase 2
        for i in range(14):  # 0, 5, 10, ..., 65
            b.add(i * 5, "A0", 0, 0, "policy", False, float(i * 5), 0.0)
        # Phase change at t=70 (after 65s green + 5s yellow)
        b.add(70, "A0", 1, 0, "policy", False, 0.0, 5.0, "yellow")
        b.add(75, "A0", 2, 1, "policy", False, 0.0, 0.0)

        res = b.run_check()
        assert res["violations"] > 0
        assert any("I4" in d and "max_green" in d for d in res["details"])

    # With EVP active, max_green can be extended
    with tempfile.TemporaryDirectory() as tmp:
        b = MockAuditBuilder(tmp)
        for i in range(14):
            b.add(i * 5, "A0", 0, 0, "policy", True, float(i * 5), 0.0)  # EVP active
        b.add(70, "A0", 1, 0, "policy", True, 0.0, 5.0, "yellow")
        b.add(75, "A0", 2, 1, "policy", True, 0.0, 0.0)

        res = b.run_check()
        # Should not violate I4 because EVP is active
        i4_violations = [d for d in res["details"] if "I4" in d]
        assert len(i4_violations) == 0, f"EVP should except max_green: {i4_violations}"


def test_I5_decision_ticks():
    """I5: decisions only on decision ticks (t % 5 == 0), no gaps/duplicates."""
    with tempfile.TemporaryDirectory() as tmp:
        b = MockAuditBuilder(tmp)
        b.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)
        b.add(3, "A0", 0, 0, "policy", False, 3.0, 0.0)  # not on 5s tick!

        res = b.run_check()
        assert res["violations"] > 0
        assert any("I5" in d and "not on a 5s tick" in d for d in res["details"])

    with tempfile.TemporaryDirectory() as tmp:
        b = MockAuditBuilder(tmp)
        b.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)
        b.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)  # duplicate tick

        res = b.run_check()
        assert res["violations"] > 0
        assert any("I5" in d and "two decisions at t=0" in d for d in res["details"])

    with tempfile.TemporaryDirectory() as tmp:
        b = MockAuditBuilder(tmp)
        b.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)
        b.add(15, "A0", 0, 0, "policy", False, 15.0, 0.0)  # gap of 15s

        res = b.run_check()
        assert res["violations"] > 0
        assert any("I5" in d and "tick gap" in d for d in res["details"])


def test_I6_phase_change_via_yellow():
    """I6: a new green may only be entered from a yellow, never directly from a green."""
    with tempfile.TemporaryDirectory() as tmp:
        b = MockAuditBuilder(tmp)
        # Green 0 -> Yellow -> Green 2 -> Green 0 (direct green-to-green at end)
        b.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)
        b.add(5, "A0", 0, 0, "policy", False, 5.0, 0.0)
        b.add(10, "A0", 1, 0, "policy", False, 0.0, 5.0, "yellow")
        b.add(15, "A0", 2, 1, "policy", False, 0.0, 0.0)
        b.add(20, "A0", 2, 2, "policy", False, 5.0, 0.0)
        b.add(25, "A0", 0, 2, "policy", False, 0.0, 0.0)  # direct green-to-green!

        res = b.run_check()
        assert res["violations"] > 0
        assert any("I6" in d and "not via yellow" in d for d in res["details"])


def test_I7_evp_hold_cap_and_starvation():
    """I7: EVP hold <= max_hold_s (30s) and no approach starved past starvation_cap_s (120s) while grants repeat."""
    with tempfile.TemporaryDirectory() as tmp:
        b = MockAuditBuilder(tmp)
        # EVP active for 35s (> 30s max_hold) on phase 0
        # Phase 0 starts at t=0, EVP granted, continues until t=35
        for i in range(8):  # 0, 5, 10, 15, 20, 25, 30, 35
            b.add(i * 5, "A0", 0, 0, "evp", True, float(i * 5), 0.0)
        # Then release EVP, go to yellow, then phase 2
        b.add(40, "A0", 1, 0, "evp", True, 0.0, 5.0, "yellow")
        b.add(45, "A0", 2, 1, "policy", False, 0.0, 0.0)

        res = b.run_check()
        assert res["violations"] > 0
        assert any("I7" in d and "EVP hold" in d for d in res["details"])

    # Starvation test: EVP granted on phase 0, phase 2 starved > 120s
    with tempfile.TemporaryDirectory() as tmp:
        b = MockAuditBuilder(tmp)
        # Normal operation: phase 0 green, then phase 2 green
        b.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)
        b.add(5, "A0", 0, 0, "policy", False, 5.0, 0.0)
        b.add(10, "A0", 0, 0, "policy", False, 10.0, 0.0)
        b.add(15, "A0", 1, 0, "policy", False, 0.0, 5.0, "yellow")
        b.add(20, "A0", 2, 1, "policy", False, 0.0, 0.0)  # phase 2 green at t=20
        b.add(25, "A0", 2, 2, "policy", False, 5.0, 0.0)
        b.add(30, "A0", 2, 2, "policy", False, 10.0, 0.0)
        b.add(35, "A0", 3, 2, "policy", False, 0.0, 5.0, "yellow")
        b.add(40, "A0", 0, 3, "policy", False, 0.0, 0.0)  # back to phase 0 at t=40

        # Now EVP granted on phase 0 from t=40 onwards for 130s
        # Multiple EVP grants (each grant = phase 0 green with EVP, then yellow, then phase 0 again)
        # This simulates "grants repeat" - each grant is a separate run
        t = 40
        for grant in range(6):  # 6 grants, each ~25s apart = 125s total
            # EVP grant on phase 0 (green)
            for i in range(5):  # 5 ticks = 25s per grant
                b.add(t, "A0", 0, 0, "evp", True, float(i * 5), 0.0)
                t += 5
            # Yellow
            b.add(t, "A0", 1, 0, "evp", True, 0.0, 5.0, "yellow")
            t += 5
            # Back to phase 0 (next grant)
            # Note: phase stays 0, but this creates a new run because of yellow
        # Phase 2 last served at t=20, now t=40 + 6*30 = 220s, starvation = 200s > 120s

        res = b.run_check()
        assert res["violations"] > 0
        assert any("I7" in d and "starved" in d for d in res["details"])


def test_I8_avoidable_collisions():
    """I8: avoidable collisions (class=avoidable, kind=impact) are violations."""
    with tempfile.TemporaryDirectory() as tmp:
        b = MockAuditBuilder(tmp)
        b.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)
        b.add(5, "A0", 0, 0, "policy", False, 5.0, 0.0)
        b.write()

        # Write collisions.json with avoidable impacts
        collisions = {
            "run_hash": "test123",
            "arm": "A0_fixed",
            "n_collisions": 2,
            "n_collisions_avoidable": 2,
            "n_collisions_physics": 0,
            "n_collisions_touch": 0,
            "n_respawned": 2,
            "events": [
                {"t": 100, "ego": "v1", "other": "v2", "type": "passenger", "speed": 10.0,
                 "other_speed": 0.0, "dv": 10.0, "x": 100.0, "y": 100.0,
                 "class": "avoidable", "kind": "impact", "action": "respawn"},
                {"t": 200, "ego": "v3", "other": "v4", "type": "passenger", "speed": 8.0,
                 "other_speed": 2.0, "dv": 6.0, "x": 200.0, "y": 200.0,
                 "class": "avoidable", "kind": "impact", "action": "respawn"},
            ],
            "tau_s": 1.1,
            "emergency_decel": 9.0,
        }
        with open(os.path.join(tmp, "collisions.json"), "w") as f:
            json.dump(collisions, f)

        res = b.run_check()
        assert res["violations"] == 2
        assert res["by_rule"]["I8"] == 2
        assert any("I8" in d and "avoidable" in d for d in res["details"])

    # Physics collisions should NOT count as violations
    with tempfile.TemporaryDirectory() as tmp:
        b = MockAuditBuilder(tmp)
        b.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)
        b.add(5, "A0", 0, 0, "policy", False, 5.0, 0.0)
        b.write()

        collisions = {
            "run_hash": "test123",
            "arm": "A0_fixed",
            "n_collisions": 1,
            "n_collisions_avoidable": 0,
            "n_collisions_physics": 1,
            "n_collisions_touch": 0,
            "n_respawned": 1,
            "events": [
                {"t": 100, "ego": "v1", "other": "v2", "type": "passenger", "speed": 30.0,
                 "other_speed": 0.0, "dv": 30.0, "x": 100.0, "y": 100.0,
                 "class": "physics", "kind": "impact", "action": "respawn"},
            ],
            "tau_s": 1.1,
            "emergency_decel": 9.0,
        }
        with open(os.path.join(tmp, "collisions.json"), "w") as f:
            json.dump(collisions, f)

        res = b.run_check()
        assert res["violations"] == 0
        assert res["by_rule"]["I8"] == 0


def test_touch_collisions_not_violations():
    """Touch collisions (overlap at rest, dv < 1 m/s) are not violations."""
    with tempfile.TemporaryDirectory() as tmp:
        b = MockAuditBuilder(tmp)
        b.add(0, "A0", 0, 0, "policy", False, 0.0, 0.0)
        b.add(5, "A0", 0, 0, "policy", False, 5.0, 0.0)
        b.write()

        collisions = {
            "run_hash": "test123",
            "arm": "A0_fixed",
            "n_collisions": 1,
            "n_collisions_avoidable": 1,
            "n_collisions_physics": 0,
            "n_collisions_touch": 1,
            "n_respawned": 1,
            "events": [
                {"t": 100, "ego": "v1", "other": "v2", "type": "passenger", "speed": 0.5,
                 "other_speed": 0.0, "dv": 0.5, "x": 100.0, "y": 100.0,
                 "class": "avoidable", "kind": "touch", "action": "respawn"},
            ],
            "tau_s": 1.1,
            "emergency_decel": 9.0,
        }
        with open(os.path.join(tmp, "collisions.json"), "w") as f:
            json.dump(collisions, f)

        res = b.run_check()
        assert res["violations"] == 0
        assert res["by_rule"]["I8"] == 0


def test_write_invariants_creates_file():
    """write_invariants writes a valid invariants.json file."""
    with tempfile.TemporaryDirectory() as tmp:
        result = {"violations": 0, "checked": ["I1", "I2", "I3"], "by_rule": {}, "details": []}
        write_invariants(tmp, result)

        path = os.path.join(tmp, "invariants.json")
        assert os.path.exists(path)
        with open(path) as f:
            data = json.load(f)
        assert data == result


def test_empty_audit_log_returns_zero_violations():
    """An empty or missing audit.log returns 0 violations by convention."""
    with tempfile.TemporaryDirectory() as tmp:
        # No audit.log file
        res = check_run(tmp)
        assert res["violations"] == 0
        assert res["checked"] == []
        assert "nothing to check" in res.get("note", "")


def test_rules_constant_defined():
    """RULES constant is defined and contains I1-I8."""
    assert RULES == ["I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])