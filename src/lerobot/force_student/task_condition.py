"""Versioned algorithm payloads for B601. Transport and mode arbitration belong to the Owner."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from numbers import Real
from typing import Literal

from lerobot.force_control.async_plan import Attempt

INTERFACE_VERSION = "1.0.0"
TASK_LATENT_WIDTH = 8
Mode = Literal["position_follow", "force_feedback"]


def _finite(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class TaskCondition:
    """C0 is an oracle. C1 carries predicted newtons. C2 carries a learned task vector."""

    kind: Literal["C0", "C1", "C2"]
    target_force_N: float | None = None  # noqa: N815
    latent: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        """Check that the chosen condition carries exactly its declared representation."""
        if self.kind == "C2":
            if (
                self.target_force_N is not None
                or len(self.latent) != TASK_LATENT_WIDTH
                or not all(map(_finite, self.latent))
            ):
                raise ValueError("C2 requires exactly eight finite task features and no force target")
            return
        if self.kind not in ("C0", "C1") or self.latent or not _finite(self.target_force_N):
            raise ValueError("Explicit task conditions require a finite target in newtons")
        if self.target_force_N < 0:
            raise ValueError("Grip force must be nonnegative")


@dataclass(frozen=True)
class TaskIntent:
    """One source observation's proposal. An absent proposal and an observed release stay distinct."""

    attempt: Attempt
    sequence: int
    source_ns: int
    producer: str
    condition: TaskCondition | None
    mode: Mode | None
    grasp_probability: float | None
    release_probability: float | None
    interface_version: str = INTERFACE_VERSION

    def __post_init__(self) -> None:
        """Check the proposal's source and observation-time predictions."""
        if self.interface_version != INTERFACE_VERSION:
            raise ValueError(f"Unsupported task interface version {self.interface_version!r}")
        if min(self.sequence, self.source_ns) < 0 or not self.producer:
            raise ValueError("A task intent needs its original source and producer")
        if self.mode not in (None, "position_follow", "force_feedback"):
            raise ValueError("Unknown requested mode")
        for probability in (self.grasp_probability, self.release_probability):
            if probability is not None and not (_finite(probability) and 0 <= probability <= 1):
                raise ValueError("Permission probability must be finite and in [0, 1]")

    def to_payload(self) -> dict:
        """Expose the versioned fields for an engineering transport or offline fixture."""
        return asdict(self)

    @classmethod
    def from_payload(cls, payload: dict) -> TaskIntent:
        """Decode the same public types from JSON-compatible data."""
        fields = dict(payload)
        if fields.get("interface_version") != INTERFACE_VERSION:
            raise ValueError("Missing or unsupported task interface version")
        fields["attempt"] = Attempt(**fields["attempt"])
        if fields["condition"] is not None:
            condition = dict(fields["condition"])
            condition["latent"] = tuple(condition.get("latent", ()))
            fields["condition"] = TaskCondition(**condition)
        return cls(**fields)


@dataclass(frozen=True)
class FeedbackAction:
    """A learned proposal in degrees per decision, with positive values increasing closure."""

    delta_close_deg: float

    def __post_init__(self) -> None:
        """Require a finite physical increment."""
        if not _finite(self.delta_close_deg):
            raise ValueError("The feedback increment must be finite")

    def absolute_target(self, previous_submitted_deg: float, close_sign: int) -> float:
        """Decode with the last submitted reference and the recorded gripper orientation."""
        if close_sign not in (-1, 1) or not _finite(previous_submitted_deg):
            raise ValueError("A submitted reference and calibrated direction are required")
        return previous_submitted_deg + close_sign * self.delta_close_deg
