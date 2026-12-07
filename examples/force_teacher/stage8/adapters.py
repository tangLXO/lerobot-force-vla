"""Backbone boundary for source-bound, physical B601 joint references."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from lerobot.force_control.async_plan import CHUNK_SIZE, PERIOD_NS, ArmReply, Observation
from lerobot.force_student.portable_feedback import LatentSpace, PortableTask, SourceStamp
from lerobot.force_student.task_condition import TaskCondition, TaskIntent

from ..stage7.coordination import BrainChunk

AXES = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_yaw.pos",
    "wrist_roll.pos",
)
JOINTS = (*AXES, "gripper.pos")


@dataclass(frozen=True)
class AdapterObservation:
    """One retained dual-camera source, seven measured physical angles and the verbatim instruction."""

    source: Observation
    gripper_deg: float
    images: dict[str, np.ndarray]
    instruction: str

    def __post_init__(self):
        if not self.instruction.strip() or set(self.images) != {"front", "wrist"}:
            raise ValueError("An observation requires verbatim text and both named cameras")
        if len(self.source.arm_deg) != 6 or not np.isfinite(self.state).all():
            raise ValueError("Invalid seven-axis source in degrees")
        if (
            type(self.source.captured_ns) is not int
            or self.source.captured_ns < 0
            or type(self.source.sequence) is not int
            or self.source.sequence < 0
        ):
            raise ValueError("Invalid source identity or clock")
        for image in self.images.values():
            if image.shape != (480, 640, 3) or image.dtype != np.uint8:
                raise ValueError("Expected 640x480 HWC RGB uint8")

    @property
    def state(self) -> np.ndarray:
        """Return the seven B601 measured angles in canonical joint order."""
        return np.asarray((*self.source.arm_deg, self.gripper_deg), dtype=np.float32)


@dataclass(frozen=True)
class AdapterChunk:
    """Canonical absolute joint references with native slot timing and the original model output."""

    source: Observation
    model_id: str
    version: str
    raw: np.ndarray
    encoding: str
    arm_deg: tuple[tuple[float, ...], ...]
    gripper_deg: tuple[float, ...] | None
    period_ns: int
    slot0_offset_ns: int = 0
    model_intent: TaskIntent | None = None

    def __post_init__(self):
        arm = np.asarray(self.arm_deg)
        if (
            not all((self.model_id, self.version, self.encoding))
            or self.raw.ndim != 2
            or not self.raw.size
            or not np.isfinite(self.raw).all()
        ):
            raise ValueError("Missing model provenance or invalid raw action block")
        if arm.ndim != 2 or arm.shape[1] != 6 or not len(arm) or not np.isfinite(arm).all():
            raise ValueError("Expected finite physical B601 targets of shape H x 6")
        if self.gripper_deg is not None and (
            np.shape(self.gripper_deg) != (len(arm),) or not np.isfinite(self.gripper_deg).all()
        ):
            raise ValueError("Invalid gripper position reference")
        if (
            type(self.period_ns) is not int
            or self.period_ns <= 0
            or type(self.slot0_offset_ns) is not int
            or self.slot0_offset_ns < 0
        ):
            raise ValueError("Invalid native action slot clock")
        intent = self.model_intent
        if intent is not None and (
            intent.producer != self.model_id
            or (intent.attempt, intent.sequence, intent.source_ns)
            != (self.source.attempt, self.source.sequence, self.source.captured_ns)
        ):
            raise ValueError("Model semantics must identify this producer and source")
        if intent is not None and intent.condition is not None and intent.condition.kind == "C0":
            raise ValueError("External ground truth cannot be a model prediction")

    def _owner_indices(self) -> range:
        if self.slot0_offset_ns or self.period_ns % PERIOD_NS:
            raise ValueError("Owner requires source-aligned slots lasting a whole number of 20 ms ticks")
        return range(min(CHUNK_SIZE, len(self.arm_deg) * (self.period_ns // PERIOD_NS)))

    def to_arm_reply(self) -> ArmReply:
        """Hold only covered native slots on the 50 Hz Owner grid while retaining the source clock."""
        repeats = self.period_ns // PERIOD_NS
        arm = tuple(self.arm_deg[i // repeats] for i in self._owner_indices())
        return ArmReply(self.source.attempt, self.source.sequence, self.source.captured_ns, "absolute", arm)

    def to_brain_chunk(self) -> BrainChunk:
        """Export only this model's capabilities. External conditions have their own submission channel."""
        arm = self.to_arm_reply()
        gripper = None
        if self.gripper_deg is not None:
            repeats = self.period_ns // PERIOD_NS
            gripper = tuple(self.gripper_deg[i // repeats] for i in self._owner_indices())
        return BrainChunk(arm=arm, gripper_deg=gripper, intent=self.model_intent)

    def portable_task(self, *, valid_until_ns: int, latent_space: LatentSpace | None = None) -> PortableTask:
        """Expose actual semantic capabilities through algorithm contract 1.1, including absent heads."""
        if self.model_intent is not None:
            return PortableTask.from_stage7(
                self.model_intent,
                valid_until_ns=valid_until_ns,
                origin=self.model_id,
                latent_space=latent_space,
            )
        source = self.source
        stamp = SourceStamp(
            source.attempt, source.sequence, source.captured_ns, valid_until_ns, self.model_id
        )
        return PortableTask(stamp, None, None, None, None, None, None)

    def external_task(self, task: PortableTask, *, now_ns: int) -> PortableTask:
        """Accept a separate condition only for this same registered observation, with its original provenance."""
        stamp, source = task.stamp, self.source
        if (
            stamp.producer == self.model_id
            or not stamp.valid_at(now_ns, source.attempt)
            or (stamp.sequence, stamp.source_ns) != (source.sequence, source.captured_ns)
        ):
            raise ValueError("External condition has the wrong producer, source identity or lifetime")
        if self.model_intent and self.model_intent.condition is not None:
            raise ValueError("Choose one condition source explicitly before passing it to feedback")
        return task


class VLAAdapter(Protocol):
    """A backbone sees the observation and returns its own source-bound decoded outputs."""

    def predict(self, observation: AdapterObservation) -> AdapterChunk: ...


class NativeBackend(Protocol):
    """The actual backbone owns visual/language processing and the checkpoint-specific decoder."""

    identity: dict

    def forward(self, observation: AdapterObservation) -> tuple[np.ndarray, np.ndarray]: ...


class NativeVLAAdapter:
    """Cross-check the model's own physical decoder before exposing a real V0 or V1 plan."""

    def __init__(self, backend: NativeBackend):
        self.backend = backend
        self.identity = backend.identity
        if self.identity["model_id"] not in {"V0-pi0-A6", "V1-pi05-base"}:
            raise ValueError("Unknown native B601 mapping")

    def predict(self, observation: AdapterObservation) -> AdapterChunk:
        """Run real inference, retain the full raw output and independently check units and anchoring."""
        raw, decoded = self.backend.forward(observation)
        layout = self.identity
        arm_only = layout["model_id"] == "V0-pi0-A6"
        count = 6 if arm_only else 7
        if raw.shape != (50, 6 if arm_only else 32) or decoded.shape != (50, count):
            raise ValueError("Unexpected native action dimension or horizon")
        if tuple(layout["mapped_names"]) != JOINTS[:count]:
            raise ValueError("Unrecognized physical joint names or coordinate order")
        if arm_only:
            check = (
                raw * np.asarray(layout["std"], dtype=np.float32)
                + np.asarray(layout["mean"], dtype=np.float32)
                + observation.state[:6]
            )
        else:
            lo, hi = (np.asarray(layout[k], dtype=np.float32) for k in ("q01", "q99"))
            check = (raw[:, :7] + 1.0) * (hi - lo) / 2.0 + lo
        np.testing.assert_allclose(decoded, check, rtol=1e-6, atol=1e-4)
        return AdapterChunk(
            observation.source,
            layout["model_id"],
            layout["weight_sha256"],
            raw,
            layout["encoding"],
            tuple(map(tuple, decoded[:, :6].tolist())),
            None if arm_only else tuple(decoded[:, 6].tolist()),
            PERIOD_NS,
        )


class MockDeltaAdapter:
    """A 25 Hz mock with reversed axis-major incremental radians and explicitly simulated semantics."""

    model_id = "V2-scripted-deltas"

    def __init__(self, *, slots=7, predicted_target_N=None):  # noqa: N803
        if type(slots) is not int or slots < 1:
            raise ValueError("The mock requires a positive native horizon")
        self.slots = slots
        self.target = predicted_target_N

    def predict(self, observation: AdapterObservation) -> AdapterChunk:
        """Decode axis-major increments from the original measurement, never from a later state."""
        source = observation.source
        rows = np.broadcast_to(np.arange(1, 7, dtype=float)[:, None] * 1e-5, (6, self.slots)).copy()
        canonical = np.cumsum(np.rad2deg(rows[::-1].T), axis=0) + np.asarray(source.arm_deg)
        intent = None
        if self.target is not None:
            intent = TaskIntent(
                source.attempt,
                source.sequence,
                source.captured_ns,
                self.model_id,
                TaskCondition("C1", self.target),
                "force_feedback",
                1.0,
                None,
            )
        return AdapterChunk(
            source,
            self.model_id,
            "mock/1",
            rows,
            "reversed B601 axes x time; incremental radians per slot",
            tuple(map(tuple, canonical.tolist())),
            None,
            2 * PERIOD_NS,
            model_intent=intent,
        )
