"""Backbone-independent task and feedback contracts. No language, transport or hardware runtime is imported."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from numbers import Real
from typing import Literal

from lerobot.force_control.async_plan import Attempt

from .task_condition import FeedbackAction, Mode, TaskIntent

PORTABLE_VERSION = "1.1.0"
GATE_VERSION = "1.2.0"
GripperIntent = Literal["POSITION", "GRIP", "RELEASE"]
FORCE_DEFINITION = "mean_bilateral_normal_N"
ActionUnit = Literal["delta_deg_per_decision", "velocity_deg_s"]


def _finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)


@dataclass(frozen=True)
class SourceStamp:
    """Observation identity and admissible time interval on the local monotonic clock."""

    attempt: Attempt
    sequence: int
    source_ns: int
    valid_until_ns: int
    producer: str
    is_valid: bool = True

    def __post_init__(self):
        """Preserve a finite observation lifetime and a named source."""
        if (
            type(self.sequence) is not int
            or type(self.source_ns) is not int
            or type(self.valid_until_ns) is not int
            or self.sequence < 0
            or not 0 <= self.source_ns <= self.valid_until_ns
            or not self.producer
            or type(self.is_valid) is not bool
        ):
            raise ValueError("Invalid observation provenance or lifetime")

    def valid_at(self, now_ns: int, attempt: Attempt) -> bool:
        """Check both freshness and the complete active task identity."""
        return self.is_valid and self.attempt == attempt and self.source_ns <= now_ns <= self.valid_until_ns


@dataclass(frozen=True)
class LatentSpace:
    """A particular encoder, semantic convention and output width shared with trained consumers."""

    version: str
    width: int

    def __post_init__(self):
        """Require an explicitly named nonempty representation."""
        if not self.version or type(self.width) is not int or self.width < 1:
            raise ValueError("A task latent requires an encoder version and positive width")


@dataclass(frozen=True)
class PortableCondition:
    """Explicit mean force or one versioned task vector; the local controller never reads the raw instruction."""

    kind: Literal["C0", "C1", "C2"]
    origin: str
    target_force_N: float | None = None  # noqa: N815
    force_definition: str | None = None
    source_span: tuple[int, int] | None = None
    space: LatentSpace | None = None
    latent: tuple[float, ...] = ()

    def __post_init__(self):
        """Keep the force definition, semantic source and latent representation unambiguous."""
        if not self.origin:
            raise ValueError("Condition provenance is required")
        if self.kind == "C2":
            if (
                self.space is None
                or len(self.latent) != self.space.width
                or not all(map(_finite, self.latent))
                or self.target_force_N is not None
                or self.force_definition is not None
                or self.source_span is not None
            ):
                raise ValueError("C2 carries only the declared latent representation")
            return
        if (
            self.kind not in ("C0", "C1")
            or not _finite(self.target_force_N)
            or self.target_force_N < 0
            or self.force_definition != FORCE_DEFINITION
            or self.space is not None
            or self.latent
        ):
            raise ValueError(
                "An explicit condition requires nonnegative bilateral mean normal force in newtons"
            )
        if self.source_span is not None and not (
            len(self.source_span) == 2
            and all(type(i) is int for i in self.source_span)
            and 0 <= self.source_span[0] < self.source_span[1]
        ):
            raise ValueError("A copied numeral must have a nonempty half-open source span")


@dataclass(frozen=True)
class SupportEvidence:
    """Independent evidence of external support, with its own source, validity and grasp identity."""

    stamp: SourceStamp
    state: Literal["supported", "unsupported", "unknown"]

    def __post_init__(self):
        """Keep missing and negative evidence distinct."""
        if self.state not in ("supported", "unsupported", "unknown"):
            raise ValueError("Invalid support state")


@dataclass(frozen=True)
class OpeningReference:
    """A source-specific device-angle target and the successful command to which its direction was referred."""

    stamp: SourceStamp
    anchor_submitted_deg: float
    target_deg: float
    close_sign: int

    def __post_init__(self):
        """Keep the coordinate convention explicit; the Owner assesses whether the target opens at consumption."""
        if (
            not _finite(self.target_deg)
            or not _finite(self.anchor_submitted_deg)
            or self.close_sign not in (-1, 1)
        ):
            raise ValueError("A position reference needs finite angles and calibrated closure direction")

    def opens_from(self, last_submitted_deg: float) -> bool:
        """Check the recorded reference or a later successful command before its use."""
        if not _finite(last_submitted_deg):
            raise ValueError("Invalid submitted position")
        return self.close_sign * (self.target_deg - last_submitted_deg) < 0


@dataclass(frozen=True)
class PortableTask:
    """Model-agnostic task condition and raw semantic proposals, separate from locally observed contact."""

    stamp: SourceStamp
    subtask_ref: str | None
    intent: str | None
    mode: Mode | None
    grasp_probability: float | None
    release_probability: float | None
    condition: PortableCondition | None
    support: SupportEvidence | None = None
    opening: OpeningReference | None = None
    interface_version: str = PORTABLE_VERSION
    gripper_intent: GripperIntent | None = None
    target_valid: bool | None = None

    def __post_init__(self):
        """Check proposals and evidence scopes without deciding control ownership."""
        if self.interface_version not in (PORTABLE_VERSION, GATE_VERSION) or self.mode not in (
            None,
            "position_follow",
            "force_feedback",
        ):
            raise ValueError("Unknown task interface or mode")
        if self.interface_version == GATE_VERSION:
            if (
                self.gripper_intent not in ("POSITION", "GRIP", "RELEASE")
                or type(self.target_valid) is not bool
            ):
                raise ValueError("A gate proposal requires one gripper intent and a target validity bit")
            if self.intent is not None or self.mode is not None:
                raise ValueError("Use only the exclusive gripper intent on the gate interface")
            if self.target_valid != (self.condition is not None):
                raise ValueError("An invalid target must be null")
            if self.condition is not None and (
                self.gripper_intent != "GRIP"
                or self.condition.kind == "C2"
                or self.condition.target_force_N <= 0
            ):
                raise ValueError("Only GRIP accepts a positive explicit force target")
            if not isinstance(self.subtask_ref, str) or not self.subtask_ref.strip():
                raise ValueError("A gate proposal requires a stage")
        elif self.gripper_intent is not None or self.target_valid is not None:
            raise ValueError("Exclusive gripper intents require the gate interface version")
        for score in (self.grasp_probability, self.release_probability):
            if score is not None and not (_finite(score) and 0 <= score <= 1):
                raise ValueError("Permission scores must be finite probabilities")
        for evidence in (self.support, self.opening):
            if evidence is not None and evidence.stamp.attempt != self.stamp.attempt:
                raise ValueError("Evidence belongs to another task revision or grasp")

    def to_payload(self) -> dict:
        """Return JSON-compatible fields. Optional unknowns remain absent values."""
        fields = asdict(self)
        if self.interface_version == PORTABLE_VERSION:
            del fields["gripper_intent"], fields["target_valid"]
        return fields

    @classmethod
    def from_gate(
        cls,
        stamp: SourceStamp,
        *,
        subtask_ref: str,
        gripper_intent: GripperIntent,
        target_force_N: float | None,  # noqa: N803
        target_valid: bool,
        grasp_probability: float | None,
        release_probability: float | None,
        origin: str,
        oracle: bool = False,
        source_span: tuple[int, int] | None = None,
        support: SupportEvidence | None = None,
        opening: OpeningReference | None = None,
    ) -> PortableTask:
        """Build a complete gate message from semantic output; preserve raw permissions and source."""
        condition = None
        if target_force_N is not None:
            if target_valid and target_force_N == 0:
                raise ValueError("explicit_zero_force_task_unsupported")
            condition = PortableCondition(
                "C0" if oracle else "C1", origin, target_force_N, FORCE_DEFINITION, source_span
            )
        return cls(
            stamp,
            subtask_ref,
            None,
            None,
            grasp_probability,
            release_probability,
            condition,
            support,
            opening,
            GATE_VERSION,
            gripper_intent,
            target_valid,
        )

    @classmethod
    def from_payload(cls, payload: dict) -> PortableTask:
        """Read a 1.1.0 message without a VLA, image decoder or history loader."""
        fields = dict(payload)
        if fields.get("interface_version") not in (PORTABLE_VERSION, GATE_VERSION):
            raise ValueError("Missing or unsupported portable version")

        def stamp(d):
            return SourceStamp(**{**d, "attempt": Attempt(**d["attempt"])})

        fields["stamp"] = stamp(fields["stamp"])
        if fields.get("condition") is not None:
            c = dict(fields["condition"])
            c["latent"] = tuple(c.get("latent", ()))
            if c.get("space") is not None:
                c["space"] = LatentSpace(**c["space"])
            if c.get("source_span") is not None:
                c["source_span"] = tuple(c["source_span"])
            fields["condition"] = PortableCondition(**c)
        for key, kind in (("support", SupportEvidence), ("opening", OpeningReference)):
            d = fields.get(key)
            if d is not None:
                fields[key] = kind(**{**d, "stamp": stamp(d["stamp"])})
        return cls(**fields)

    @classmethod
    def from_stage7(
        cls, old: TaskIntent, *, valid_until_ns: int, origin: str, latent_space: LatentSpace | None = None
    ) -> PortableTask:
        """Add explicit provenance and expiry to a legacy proposal; an old C2 needs its actual encoder identity."""
        c = old.condition
        condition = None
        if c is not None:
            if c.kind == "C2":
                condition = PortableCondition("C2", origin, space=latent_space, latent=c.latent)
            else:
                condition = PortableCondition(c.kind, origin, c.target_force_N, FORCE_DEFINITION)
        source = SourceStamp(old.attempt, old.sequence, old.source_ns, valid_until_ns, old.producer)
        return cls(source, None, None, old.mode, old.grasp_probability, old.release_probability, condition)


@dataclass(frozen=True)
class HistoryReset:
    """Which of three independent histories to reinitialize at an observed boundary."""

    semantic: bool
    contact: bool
    command: bool


def history_reset(
    previous: Attempt | None,
    current: Attempt,
    *,
    released=False,
    fault=False,
    contact_continuity_lost=False,
    command_reference_lost=False,
) -> HistoryReset:
    """Invalidate stale semantics on revision while preserving continuous physical contact and executed commands."""
    fresh_grasp = previous is None or (previous.owner_epoch, previous.grasp, previous.object_id) != (
        current.owner_epoch,
        current.grasp,
        current.object_id,
    )
    end = bool(fresh_grasp or released or fault)
    return HistoryReset(
        end or previous != current, end or contact_continuity_lost, end or command_reference_lost
    )


@dataclass(frozen=True)
class FeedbackContract:
    """Condition representation and output unit expected by one particular frozen feedback checkpoint."""

    model_version: str
    action_unit: ActionUnit
    latent_space: LatentSpace | None = None

    def __post_init__(self):
        """Require the checkpoint's action convention."""
        if not self.model_version or self.action_unit not in ("delta_deg_per_decision", "velocity_deg_s"):
            raise ValueError("A frozen controller must declare its version and action unit")

    def input_value(self, task: PortableCondition):
        """Return just newtons or the agreed task vector, without exposing its label or origin to the network."""
        if self.latent_space is None and task.kind in ("C0", "C1"):
            return task.target_force_N
        if self.latent_space is not None and task.kind == "C2" and task.space == self.latent_space:
            return task.latent
        raise ValueError("The task representation is incompatible with this frozen skill")

    def propose(
        self,
        message: PortableTask,
        observations,
        *,
        active: Attempt,
        now_ns: int,
        dt_s: float,
        predict: Callable,
    ) -> FeedbackAction:
        """Produce a candidate only. Angular rate is integrated once over the measured decision interval."""
        if not message.stamp.valid_at(now_ns, active) or message.condition is None:
            raise ValueError("The active grasp needs a current, valid task condition")
        if not _finite(dt_s) or dt_s <= 0:
            raise ValueError("A positive measured control interval is required")
        value = float(predict(observations, self.input_value(message.condition)))
        return FeedbackAction(value * dt_s if self.action_unit == "velocity_deg_s" else value)


def predict_explicit_batch(
    model, variant: str, batch, message: PortableTask, *, active: Attempt, now_ns: int, owner_feedback: bool
) -> FeedbackAction:
    """Evaluate one A1 checkpoint. Replace task slots with the actual message and local mode before encoding."""
    from dataclasses import replace

    import numpy as np

    from .multiscale_feedback import encode_feedback

    if len(batch.anchor_ns) != 1 or int(batch.anchor_ns[0]) != now_ns:
        raise ValueError("Provide the single decision at the current local observation anchor")
    if not owner_feedback:
        raise ValueError("A local feedback proposal requires the Owner's active feedback mode")

    def forward(observations, goal):
        conditioned = replace(observations, target_n=np.array([goal]), mode_feedback=np.array([1.0]))
        return model.predict(encode_feedback(conditioned, variant))[0]

    return FeedbackContract(variant, "delta_deg_per_decision").propose(
        message, batch, active=active, now_ns=now_ns, dt_s=float(batch.dt_s[0]), predict=forward
    )
