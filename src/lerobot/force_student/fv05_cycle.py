"""Predeclared supported FV05 staircase. Does not provide permission or write actuators."""

from __future__ import annotations

from dataclasses import dataclass

from lerobot.force_rl.fv05_continuous import ROLE as CONTINUOUS_ROLE, Program
from lerobot.force_rl.fv05_pilot import ROLE as PILOT_ROLE, pilot_plan

NS = 1_000_000_000
HOLD_NS = 18 * NS
VERSION = "fv05.staircase.5-5-8.precision03.v2"


@dataclass(frozen=True)
class Cycle:
    """Three plateaus in one grasp. Only the first decision at or after an edge can retarget."""

    initial: float
    probe: str
    protocol: str = VERSION

    def __post_init__(self):
        """Validate both the reference and the single intervention assignment."""
        if (
            self.protocol != VERSION
            or self.initial not in (2.0, 3.0)
            or self.probe not in ("none", "build", "step", "hold", "return_step")
        ):
            raise ValueError("Unknown supported staircase")

    def at(self, stage):
        """Return the effective target of a specific plateau."""
        if stage not in (0, 1, 2):
            raise ValueError("Unknown target stage")
        return 5.0 - self.initial if stage == 1 else self.initial

    @staticmethod
    def stage(elapsed_ns):
        """Index by time from the original contact edge."""
        if not 0 <= elapsed_ns < HOLD_NS:
            raise ValueError("No valid target outside a staircase")
        return int(elapsed_ns >= 5 * NS) + int(elapsed_ns >= 10 * NS)

    @property
    def probe_stage(self):
        """Keep evaluation free of exploratory additions."""
        return {"none": -1, "build": 0, "step": 1, "return_step": 2, "hold": 2}[self.probe]

    def direction(self, stage):
        """Orient both buildup and step errors along the desired change."""
        return 1 if stage == 0 or self.at(stage) > self.at(stage - 1) else -1


def cycle_for(slot, initial):
    """Same action opportunity for the two members of a pair, none on test slots."""
    if getattr(slot, "purpose", None) == CONTINUOUS_ROLE:
        # The full slot is bound to the user's program at assembly and on replay.
        # Keep its probe in the pair identifier so planned() can reconstruct it.
        probe = slot.block.partition("-")[2]
        same_pair = Program(slot.number, slot.method, slot.condition, slot.condition, probe, probe)
        if slot != same_pair.slot(slot.number) or initial != (2.0 if slot.condition == "X" else 3.0):
            raise ValueError("Unregistered continuous target or intervention")
        return Cycle(initial, probe)
    if getattr(slot, "purpose", None) == PILOT_ROLE:
        if slot not in pilot_plan() or initial != (2.0 if slot.condition == "X" else 3.0):
            raise ValueError("Unregistered pilot slot or target")
        return Cycle(initial, "build")
    probe = "none"
    if slot.learn:
        if slot.block == "C1":
            probe = "build"
        elif slot.block in ("C2", "C3"):
            probe = "step"
        else:
            # Rotate later pairs across sustained tracking and both step directions.
            probe = ("hold", "return_step", "step", "build")[((int(slot.version[1:]) - 6) // 4) % 4]
    return Cycle(initial, probe)
