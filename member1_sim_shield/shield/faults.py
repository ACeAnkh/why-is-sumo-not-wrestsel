#!/usr/bin/env python3
"""Fault injector for GreenWave Edge (I-1, I-3).

Supports:
  - dropout: detector reads 0 (false negative)
  - freeze: detector reports stale value
  - bias: detector value scaled by +-30%
  - camera_loss: full camera loss on k approaches
  - controller_crash: no action for N seconds
  - link_loss: disables dispatch-feed EVP

Scenario files: faults/*.yaml (time, junction, type)
"""
import os
import random
import yaml
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Any


class FaultType(Enum):
    DROPOUT = "dropout"
    FREEZE = "freeze"
    BIAS = "bias"
    CAMERA_LOSS = "camera_loss"
    CONTROLLER_CRASH = "controller_crash"
    LINK_LOSS = "link_loss"


@dataclass
class FaultEvent:
    """Single fault event from a scenario file."""
    fault_type: FaultType
    start_t: float
    end_t: float
    junction: str
    lanes: List[str] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end_t - self.start_t


class FaultInjector:
    """Manages fault injection for a simulation run.

    Loads a YAML scenario file and applies faults during simulation.
    Deterministic RNG seeding ensures reproducibility.
    """

    def __init__(self, scenario_path: str, seed: int = 0):
        """
        Args:
            scenario_path: path to faults/*.yaml file
            seed: RNG seed for stochastic fault parameters
        """
        self.scenario_path = scenario_path
        self.rng = random.Random(seed)
        self.events: List[FaultEvent] = []
        self.active: Dict[str, FaultEvent] = {}
        self._load_scenario()

    def _load_scenario(self):
        with open(self.scenario_path, "r") as f:
            data = yaml.safe_load(f)

        if not data or "faults" not in data:
            return

        for f in data["faults"]:
            try:
                ft = FaultType(f["type"])
            except ValueError:
                raise ValueError(f"Unknown fault type: {f['type']}")

            event = FaultEvent(
                fault_type=ft,
                start_t=float(f["start_t"]),
                end_t=float(f["end_t"]),
                junction=f["junction"],
                lanes=f.get("lanes", []),
                params=f.get("params", {})
            )
            self.events.append(event)

        self.events.sort(key=lambda e: e.start_t)

    def step(self, t: float):
        """Advance fault state to time t."""
        for event in self.events:
            key = f"{event.fault_type.value}:{event.junction}:{event.start_t}"
            if event.start_t <= t < event.end_t:
                if key not in self.active:
                    self.active[key] = event
            elif key in self.active:
                del self.active[key]

    def is_active(self, fault_type: FaultType, junction: str, lane: str = "") -> bool:
        """Check if a fault of given type is active for junction/lane."""
        for key, event in self.active.items():
            if event.fault_type == fault_type and event.junction == junction:
                if not event.lanes or lane in event.lanes:
                    return True
        return False

    def get_bias(self, junction: str, lane: str) -> float:
        """Get bias multiplier for a detector (1.0 = no bias)."""
        for event in self.active.values():
            if event.fault_type == FaultType.BIAS and event.junction == junction:
                if not event.lanes or lane in event.lanes:
                    bias = event.params.get("bias", 0.0)
                    return 1.0 + bias
        return 1.0

    def should_dropout(self, junction: str, lane: str) -> bool:
        """Check if detector should read 0 (dropout)."""
        return self.is_active(FaultType.DROPOUT, junction, lane)

    def should_freeze(self, junction: str, lane: str) -> bool:
        """Check if detector should report stale value."""
        return self.is_active(FaultType.FREEZE, junction, lane)

    def camera_lost(self, junction: str, approach: str) -> bool:
        """Check if camera is lost on an approach."""
        for event in self.active.values():
            if event.fault_type == FaultType.CAMERA_LOSS and event.junction == junction:
                if not event.lanes or approach in event.lanes:
                    return True
        return False

    def controller_crashed(self, junction: str) -> bool:
        """Check if controller is crashed (no action)."""
        return self.is_active(FaultType.CONTROLLER_CRASH, junction)

    def link_lost(self, junction: str) -> bool:
        """Check if dispatch link is lost (disables EVP dispatch feed)."""
        return self.is_active(FaultType.LINK_LOSS, junction)

    def get_summary(self) -> Dict:
        """Return summary of all fault events for logging."""
        return {
            "scenario": os.path.basename(self.scenario_path),
            "n_events": len(self.events),
            "events": [
                {
                    "type": e.fault_type.value,
                    "junction": e.junction,
                    "start_t": e.start_t,
                    "end_t": e.end_t,
                    "duration": e.duration,
                    "lanes": e.lanes,
                    "params": e.params
                }
                for e in self.events
            ]
        }


def create_fault_scenario(
    path: str,
    faults: List[Dict],
    description: str = ""
):
    """Utility to create a fault scenario YAML file."""
    data = {
        "description": description,
        "faults": faults
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    print(f"Created fault scenario: {path}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Create or validate fault scenarios")
    ap.add_argument("--create", help="Create example scenario at path")
    ap.add_argument("--validate", help="Validate scenario file")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed")
    a = ap.parse_args()

    if a.create:
        example = [
            {"type": "dropout", "start_t": 600, "end_t": 1200, "junction": "A0",
             "lanes": ["bottom0A0_0", "bottom0A0_1"], "params": {}},
            {"type": "bias", "start_t": 1800, "end_t": 2400, "junction": "B0",
             "lanes": ["right0B0_0"], "params": {"bias": -0.3}},
            {"type": "camera_loss", "start_t": 900, "end_t": 1500, "junction": "A1",
             "lanes": ["top0A1"], "params": {}},
            {"type": "controller_crash", "start_t": 3000, "end_t": 3030, "junction": "B1",
             "params": {}},
            {"type": "link_loss", "start_t": 0, "end_t": 3600, "junction": "A0",
             "params": {}}
        ]
        create_fault_scenario(a.create, example, "Example fault scenario for organic2x2")

    if a.validate:
        injector = FaultInjector(a.validate, seed=a.seed)
        print("Scenario valid")
        print(f"Events: {len(injector.events)}")
        for e in injector.events:
            print(f"  {e.fault_type.value} @ {e.junction} [{e.start_t}-{e.end_t}] lanes={e.lanes} params={e.params}")