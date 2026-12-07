"""Single-threaded B601 coordination for a simulated actuator, using the Owner's local clock."""

# Unit suffixes match the existing B601 configuration and force-control API.
# ruff: noqa: N815
from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Literal, Protocol

from lerobot.force_control.async_plan import (
    CHUNK_SIZE,
    PERIOD_NS,
    ArmReply,
    AsyncExecution,
    Attempt,
    Decision,
    Observation,
)
from lerobot.force_control.config import SafetyConfig, validate_close_sign
from lerobot.force_control.local_arm_plan import ArmFeedback, LocalArmTracker
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.types import ControlInputs, ControlPhase, ForceObservation, TeacherProposal
from lerobot.force_student.task_condition import FeedbackAction, TaskCondition, TaskIntent
from lerobot.sensors.sensor import SensorSample
from lerobot.sensors.synchronization import causal_samples_in_interval, latest_causal_sample


def _number(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _intent_permissions(intent: TaskIntent) -> dict[str, bool]:
    return {
        channel: value >= 0.5
        for channel, value in (("grasp", intent.grasp_probability), ("release", intent.release_probability))
        if value is not None
    }


@dataclass(frozen=True)
class CoordinationLimits:
    """Loaded from an episode's B601 settings. Only protection and position-follow settings are used."""

    safety: SafetyConfig
    close_sign: int
    target_min_N: float
    target_max_N: float
    contact_force_threshold_N: float
    follow_speed_deg_s: float
    command_ttl_ns: int
    arm_profiles: tuple[dict, ...]
    gripper_range: tuple[float, float]
    fault_action: str
    fault_joint_names: tuple[str, ...]

    def permits_condition(self, condition: TaskCondition) -> bool:
        """The algorithm validates its representation; the Owner enforces this session's force range."""
        return isinstance(condition, TaskCondition) and (
            condition.target_force_N is None
            or self.target_min_N <= condition.target_force_N <= self.target_max_N
        )

    @classmethod
    def from_run_config(cls, cfg: dict) -> CoordinationLimits:
        safety = SafetyConfig(**cfg["safety"])
        safety.validate()
        validate_close_sign(cfg["close_sign"])
        teacher, runtime, control = cfg["teacher"], cfg["runtime"], cfg["b601"]["control"]
        profiles = control["profiles"]
        if tuple(p["name"] for p in profiles) != tuple(runtime["joint_names"]) or (
            len(profiles) != 7 or profiles[-1]["name"] != "gripper"
        ):
            raise ValueError("Expected the recorded six arm axes followed by the gripper")
        low, high = teacher["target_min_N"], teacher["target_max_N"]
        if not (0 <= low < high < min(safety.hard_force_limit_left_N, safety.hard_force_limit_right_N)):
            raise ValueError("Task force range must fit inside both raw force limits")
        return cls(
            safety,
            cfg["close_sign"],
            low,
            high,
            teacher["contact_force_threshold_N"],
            teacher["gripper_follow_speed_deg_s"],
            round(runtime["command_ttl_ms"] * 1e6),
            tuple(profiles[:-1]),
            (profiles[-1]["minimum_deg"], profiles[-1]["maximum_deg"]),
            control["fault_action"],
            tuple(control["fault_joint_names"]),
        )

    @classmethod
    def recorded_b601(cls) -> CoordinationLimits:
        path = Path(__file__).with_name("coordination_b601_profile.json")
        return cls.from_run_config(json.loads(path.read_bytes()))


@dataclass(frozen=True)
class BrainChunk:
    arm: ArmReply
    grasp: bool | None = None
    release: bool | None = None
    gripper_deg: tuple[float, ...] | None = None
    intent: TaskIntent | None = None


@dataclass(frozen=True)
class PositionReference:
    attempt: Attempt
    sequence: int
    source_ns: int
    positions_deg: tuple[float, ...]
    purpose: Literal["follow", "release"] = "follow"
    origin: Literal["independent", "brain"] = "independent"

    def covers_permission(self, sequence: int) -> bool:
        return self.sequence >= sequence

    def at(self, now_ns: int, ttl_ns: int) -> float | None:
        age = now_ns - self.source_ns
        slot = age // PERIOD_NS
        if 0 <= age <= ttl_ns and slot < len(self.positions_deg):
            return self.positions_deg[slot]
        return None


@dataclass(frozen=True)
class SubmittedAction:
    now_ns: int
    arm_deg: tuple[float, ...]
    gripper_deg: float
    gripper_speed_deg_s: float
    source: str
    is_valid: bool = True
    delta_close_deg: float | None = None
    decision_ns: int | None = None


@dataclass(frozen=True)
class GripperMeasurement:
    timestamp_ns: int
    observed_ns: int
    gripper_deg: float
    is_valid: bool = True
    sequence: int | None = None


@dataclass(frozen=True)
class FeedbackContext:
    now_ns: int
    dt_s: float
    phase: Literal["position", "contact_reset", "force_feedback", "release"]
    condition: TaskCondition | None
    tactile: tuple[SensorSample, ...]
    raw_tactile: tuple[SensorSample, ...]
    current_force: ForceObservation
    gripper_deg: float
    feedback_ns: int
    q_prev_sent_deg: float
    close_sign: int
    contact_force_threshold_N: float
    action_history: tuple[SubmittedAction, ...]
    gripper_history: tuple[GripperMeasurement, ...]
    gripper_sample_is_new: bool
    condition_producer: str | None


class LocalFeedback(Protocol):
    def reset(self) -> None: ...

    def predict(self, context: FeedbackContext) -> float | FeedbackAction:
        """Return v1 FeedbackAction degrees/decision or the older learned closing-positive degrees/s."""
        ...


class PerTickDeltaAdapter:
    """Bind a scalar degrees/decision predictor to the algorithm's v1 FeedbackAction."""

    def __init__(self, model):
        self.model = model

    def reset(self) -> None:
        self.model.reset()

    def observe(self, context: FeedbackContext) -> None:
        observe = getattr(self.model, "observe", None)
        if observe is not None:
            observe(context)

    def predict(self, context: FeedbackContext) -> FeedbackAction:
        delta = self.model.predict_delta_deg(context)
        return delta if isinstance(delta, FeedbackAction) else FeedbackAction(delta)


@dataclass(frozen=True)
class TickResult:
    source: str
    reason: str
    arm_deg: tuple[float, ...] | None = None
    gripper_deg: float | None = None
    submitted: bool = False


class Coordinator:
    """The local scheduling thread owns every method and the only ordinary actuator submission.

    Pass the simulated monotonic clock for deterministic replay, or the running Owner clock to
    enforce proposal and slot deadlines across actual inference and simulated submission.
    """

    def __init__(
        self,
        feedback: LocalFeedback,
        *,
        limits: CoordinationLimits | None = None,
        clock_ns: Callable[[], int] | None = None,
        on_fault: Callable[[str, str, tuple[str, ...]], None] | None = None,
        action_history_length: int = 100,
    ):
        self.feedback = feedback
        self.limits = limits or CoordinationLimits.recorded_b601()
        self.clock_ns = clock_ns
        self.on_fault = on_fault
        if type(action_history_length) is not int or action_history_length < 1:
            raise ValueError("action_history_length must be positive")
        self.action_history: deque[SubmittedAction] = deque(maxlen=action_history_length)
        self.gripper_history: deque[GripperMeasurement] = deque(maxlen=action_history_length)
        self.attempt: Attempt | None = None
        self.condition: TaskCondition | None = None
        self.cycle = -1
        self.queue: AsyncExecution | None = None
        self.fault_reason: str | None = None
        self.fault_dispatch_error: str | None = None
        self.feedback_reset_error: str | None = None
        self._now = -1
        self._activated = -1
        self._used_grasps: set[str] = set()
        self._sources: dict[int, Observation] = {}
        self._references: dict[str, PositionReference] = {}

    def _clock(self, now_ns: int) -> None:
        if type(now_ns) is not int or now_ns < max(0, self._now):
            raise ValueError("Owner monotonic time moved backwards")
        self._now = now_ns

    def activate(
        self,
        attempt: Attempt,
        condition: TaskCondition | None,
        *,
        now_ns: int,
        cycle: int = 0,
        issued_ns: int | None = None,
    ) -> str:
        """A local supervisor scopes a task message. Remote inference cannot start a new attempt.

        Within an Owner epoch the supervisor increments the task revision on task/object changes
        and the cycle number on regrasp. issued_ns is always in the Owner's own clock domain.
        """
        self._clock(now_ns)
        issued = now_ns if issued_ns is None else issued_ns
        if type(issued) is not int or not 0 <= issued <= now_ns:
            return "invalid_task_clock"
        if now_ns - issued > self.limits.command_ttl_ns or issued < self._activated:
            return "expired_task"
        if not all(
            type(i) is int and i >= 0 for i in (attempt.owner_epoch, attempt.revision, cycle)
        ) or not all(
            isinstance(name, str) and bool(name.strip())
            for name in (attempt.task, attempt.grasp, attempt.object_id)
        ):
            return "invalid_task"
        if condition is not None and not self.limits.permits_condition(condition):
            return "invalid_condition"
        if self.attempt is not None:
            old = self.attempt
            old_version = (old.owner_epoch, old.revision, self.cycle)
            version = (attempt.owner_epoch, attempt.revision, cycle)
            if version < old_version:
                return "superseded_task"
            if version == old_version:
                if attempt != old or condition != self._activation_condition:
                    return "task_version_conflict"
                return "closed_attempt" if self.fault_reason else "duplicate_task"
            if version[:2] == old_version[:2]:
                if attempt.task != old.task or attempt.object_id != old.object_id:
                    return "task_revision_required"
                if attempt.grasp in self._used_grasps:
                    return "new_grasp_id_required"
            else:
                self._used_grasps.clear()
            self.queue.invalidate()
        self.attempt, self.cycle, self.condition = attempt, cycle, condition
        self._activation_condition = condition
        self.latest_intent: TaskIntent | None = None
        self.condition_producer: str | None = None
        self._last_arm_sequence = -1
        self._revoked_ns = {"grasp": -1, "release": -1}
        self._permission_updates: dict[str, tuple[int, bool]] = {}
        self._used_grasps.add(attempt.grasp)
        self._activated = now_ns
        self._seen_sequence = -1
        self._clear_contact_ns: int | None = None
        self._contact_ns: int | None = None
        self._last_scheduled_ns: int | None = None
        self._last_tick_ns: int | None = None
        self.last_safety_decision = None
        self._release_seq = -1
        self._last_release_update = -1
        self._last_observation: Observation | None = None
        self._last_arm_feedback: ArmFeedback | None = None
        self._had_plan = False
        self.fault_reason = None
        self.fault_dispatch_error = self.feedback_reset_error = None
        self._sources.clear()
        self._references.clear()
        self.action_history.clear()
        self.gripper_history.clear()
        limits = self.limits
        self.queue = AsyncExecution(
            attempt, grant_age_ns=limits.command_ttl_ns, release_age_ns=limits.command_ttl_ns
        )
        self.safety = SafetySupervisor(limits.safety, limits.close_sign)
        self.tracker = LocalArmTracker(
            self.queue,
            limits.arm_profiles,
            feedback_age_ns=round(limits.safety.joint_feedback_max_age_ms * 1e6),
            decision_age_ns=round(limits.safety.decision_max_age_ms * 1e6),
            ttl_ns=limits.command_ttl_ns,
        )
        try:
            self.feedback.reset()
        except Exception as exc:
            return self.fault(f"feedback_reset_failed:{type(exc).__name__}", now_ns).reason
        return "activated"

    def fault(self, reason: str, now_ns: int) -> TickResult:
        """Invalidate this whole attempt once and dispatch its recorded stop disposition."""
        self._clock(now_ns)
        if self.fault_reason is None:
            self.fault_reason = reason
            if self.queue is not None:
                self.queue.invalidate()
                self.safety.latch_fault(reason)
            self._references.clear()
            self._sources.clear()
            self.action_history.clear()
            self.gripper_history.clear()
            if self.on_fault is not None:
                try:
                    self.on_fault(reason, self.limits.fault_action, self.limits.fault_joint_names)
                except Exception as exc:
                    self.fault_dispatch_error = type(exc).__name__
            try:
                self.feedback.reset()
            except Exception as exc:
                self.feedback_reset_error = type(exc).__name__
        return TickResult("fault", self.fault_reason)

    def revoke(self, channel: Literal["grasp", "release"], now_ns: int) -> str:
        self._clock(now_ns)
        if self.queue is None or self.fault_reason:
            return "inactive"
        if channel == "grasp" and self.queue.phase != "approach":
            return self.fault("grasp_revoked_after_contact", now_ns).reason
        if channel == "release" and self.queue.phase == "released":
            return self.fault("release_revoked_after_handoff", now_ns).reason
        self.queue.revoke(channel, now_ns)
        self._revoked_ns[channel] = now_ns
        if channel == "release":
            self._references.pop("release", None)
            self._release_seq = -1
        return "revoked"

    def observe(self, observation: Observation, now_ns: int) -> str:
        """Register source time and six measured axes before handing an observation to the network."""
        self._clock(now_ns)
        if observation.attempt != self.attempt or self.queue is None or self.fault_reason:
            return "wrong_attempt"
        if type(observation.sequence) is not int or type(observation.captured_ns) is not int:
            return "invalid_observation"
        if observation.captured_ns < self._activated:
            return "prior_cycle_observation"
        last = self._last_observation
        if last is not None and observation.sequence <= last.sequence:
            return "duplicate_observation" if last == observation else "superseded_observation"
        try:
            self.queue.observe(observation, now_ns)
        except ValueError:
            return "invalid_observation"
        self._last_observation = observation
        lifetime = max(CHUNK_SIZE * PERIOD_NS, self.limits.command_ttl_ns)
        self._sources = {k: s for k, s in self._sources.items() if now_ns - s.captured_ns <= lifetime}
        self._sources[observation.sequence] = observation
        return "registered"

    def offer_permission(self, decision: Decision, now_ns: int) -> str:
        """Bind a standalone permission provider to a registered local source, including with pure A6."""
        self._clock(now_ns)
        if self.queue is None or self.fault_reason or decision.attempt != self.attempt:
            return "wrong_attempt"
        if type(decision.sequence) is not int or type(decision.allowed) is not bool:
            return "invalid_decision"
        source = self._sources.get(decision.sequence)
        if source is None:
            return "unknown_source"
        if self.queue.phase == "released" and decision.channel == "release":
            if decision.sequence <= self._last_release_update:
                return "superseded"
            if now_ns - source.captured_ns > self.limits.command_ttl_ns:
                return "expired"
            self._last_release_update = decision.sequence
            self._permission_updates["release"] = (decision.sequence, decision.allowed)
            if not decision.allowed:
                return self.fault("release_revoked_after_handoff", now_ns).reason
            return "already_released"
        status = self.queue.offer_decision(decision, now_ns)
        if status == "accepted":
            self._permission_updates[decision.channel] = (decision.sequence, decision.allowed)
        if decision.channel == "release" and status == "accepted":
            self._last_release_update = decision.sequence
            self._release_seq = decision.sequence if decision.allowed else -1
        return status

    def offer_intent(self, intent: TaskIntent, now_ns: int, *, oracle: bool = False) -> dict[str, str]:
        """Consume an algorithm v1 intent as a unit. Only the designated local oracle may supply C0."""
        self._clock(now_ns)
        result = self._intent_status(intent, now_ns, oracle=oracle)
        return self._apply_intent(intent, now_ns) if result["intent"] == "accepted" else result

    def _intent_status(self, intent: TaskIntent, now_ns: int, *, oracle: bool = False) -> dict[str, str]:
        if (
            not isinstance(intent, TaskIntent)
            or not isinstance(intent.producer, str)
            or not intent.producer.strip()
        ):
            return {"intent": "invalid_intent"}
        if self.queue is None or self.fault_reason or intent.attempt != self.attempt:
            return {"intent": "wrong_attempt"}
        if type(intent.sequence) is not int or type(intent.source_ns) is not int:
            return {"intent": "invalid_source"}
        if type(intent.attempt.owner_epoch) is not int or type(intent.attempt.revision) is not int:
            return {"intent": "invalid_source"}
        source = self._sources.get(intent.sequence)
        if source is None or source.captured_ns != intent.source_ns:
            return {"intent": "unknown_or_retimed_source"}
        if now_ns - source.captured_ns > self.limits.command_ttl_ns:
            return {"intent": "expired"}
        if intent.condition is not None:
            if not self.limits.permits_condition(intent.condition):
                return {"intent": "invalid_condition"}
            if intent.condition.kind == "C0" and not oracle:
                return {"intent": "truth_condition_on_prediction_channel"}
        previous = self.latest_intent
        if previous is not None:
            if intent.sequence < previous.sequence:
                return {"intent": "superseded"}
            if intent.sequence == previous.sequence:
                return {"intent": "duplicate_intent" if intent == previous else "intent_sequence_conflict"}
        condition = intent.condition
        if condition is not None:
            if self.condition_producer is not None and self.condition_producer != intent.producer:
                return {"intent": "condition_producer_changed"}
            if (
                self.condition is not None
                and condition != self.condition
                and (condition.kind != "C2" or self.condition.kind != "C2")
            ):
                return {"intent": "condition_revision_required"}
        decisions = _intent_permissions(intent)
        if decisions.get("release") and (decisions.get("grasp") or intent.mode == "force_feedback"):
            return {"intent": "conflicting_mode_or_permissions"}
        if any(allow and source.captured_ns <= self._revoked_ns[c] for c, allow in decisions.items()):
            return {"intent": "revoked"}
        for channel, allow in decisions.items():
            last = self._permission_updates.get(channel)
            if last and (intent.sequence < last[0] or (intent.sequence == last[0] and allow != last[1])):
                return {"intent": "permission_sequence_conflict"}
        if decisions.get("release") and (self._contact_ns is None or source.captured_ns <= self._contact_ns):
            return {"intent": "release_before_contact"}
        return {"intent": "accepted"}

    def _apply_intent(self, intent: TaskIntent, now_ns: int) -> dict[str, str]:
        if intent.condition is not None:
            self.condition, self.condition_producer = intent.condition, intent.producer
        self.latest_intent = intent
        result = {"intent": "accepted"}
        for channel, allow in _intent_permissions(intent).items():
            result[channel] = self.offer_permission(
                Decision(intent.attempt, intent.sequence, channel, allow), now_ns
            )
        if intent.mode == "force_feedback" and self.queue.phase == "hold" and self._release_seq >= 0:
            self.offer_permission(Decision(intent.attempt, intent.sequence, "release", False), now_ns)
            self._references.pop("release", None)
            result["prior_release"] = "withdrawn_by_newer_mode"
        if intent.mode == "force_feedback" and self.queue.phase == "released":
            self.fault("force_mode_requested_after_release", now_ns)
        return result

    def _reference_valid(self, positions: tuple[float, ...]) -> bool:
        low, high = self.limits.gripper_range
        return (
            isinstance(positions, tuple)
            and 1 <= len(positions) <= CHUNK_SIZE
            and all(_number(q) and low <= q <= high for q in positions)
        )

    def offer_reference(self, reference: PositionReference, now_ns: int) -> str:
        """A separately identified position provider can accompany a six-axis-only model."""
        self._clock(now_ns)
        if reference.attempt != self.attempt or self.queue is None or self.fault_reason:
            return "wrong_attempt"
        if type(reference.sequence) is not int or type(reference.source_ns) is not int:
            return "invalid_reference"
        observation = self._sources.get(reference.sequence)
        if observation is None or observation.captured_ns != reference.source_ns:
            return "unknown_or_retimed_source"
        purpose = reference.purpose
        if (
            purpose not in ("follow", "release")
            or reference.origin not in ("independent", "brain")
            or not self._reference_valid(reference.positions_deg)
        ):
            return "invalid_reference"
        if purpose == "follow" and self.queue.phase != "approach":
            return "position_masked"
        if purpose == "release" and self.queue.phase not in ("hold", "released"):
            return "wrong_phase"
        if purpose == "release" and reference.source_ns <= self._contact_ns:
            return "precontact_release_reference"
        if reference.at(now_ns, self.limits.command_ttl_ns) is None:
            return "expired"
        old = self._references.get(purpose)
        if old is not None:
            if reference.sequence < old.sequence:
                return "superseded"
            if reference == old:
                return "duplicate_reference"
            if reference.sequence == old.sequence or (
                old.origin != reference.origin and old.at(now_ns, self.limits.command_ttl_ns) is not None
            ):
                return self.fault("position_reference_conflict", now_ns).reason
        self._references[purpose] = reference
        return "accepted"

    def offer(self, chunk: BrainChunk, now_ns: int) -> dict[str, str]:
        """Install a scoped arm plan. Grasp/release events and position references retain their own lifetimes."""
        self._clock(now_ns)
        arm = chunk.arm
        if arm.attempt != self.attempt or self.queue is None or self.fault_reason:
            return {"arm": "wrong_attempt"}
        if type(arm.sequence) is not int or type(arm.plan_start_ns) is not int:
            return {"arm": "invalid_packet"}
        intent = chunk.intent
        if intent is not None and any(x is not None for x in (chunk.grasp, chunk.release)):
            return {"arm": "mixed_intent_fields"}
        if intent is not None and (
            not isinstance(intent, TaskIntent)
            or (intent.attempt, intent.sequence, intent.source_ns)
            != (arm.attempt, arm.sequence, arm.plan_start_ns)
        ):
            return {"arm": "intent_source_mismatch"}
        if intent is not None and arm.sequence <= self._last_arm_sequence:
            return {"arm": "superseded"}
        if any(flag is not None and type(flag) is not bool for flag in (chunk.grasp, chunk.release)) or (
            chunk.grasp and chunk.release
        ):
            return {"arm": "invalid_permission"}
        decisions = (("grasp", chunk.grasp), ("release", chunk.release))
        withdrawals = {}
        source = self._sources.get(arm.sequence)
        if source is not None and source.captured_ns == arm.plan_start_ns:
            for channel, flag in decisions:
                if flag is False:
                    withdrawals[channel] = self.offer_permission(
                        Decision(self.attempt, arm.sequence, channel, False), now_ns
                    )
        if self.fault_reason:
            return {"arm": "invalidated", **withdrawals}
        if chunk.gripper_deg is not None and (
            not self._reference_valid(chunk.gripper_deg) or len(chunk.gripper_deg) != len(arm.arm_deg)
        ):
            return {"arm": "invalid_gripper_reference", **withdrawals}
        official = self._intent_status(intent, now_ns) if intent is not None else {}
        if official and (official["intent"] not in ("accepted", "duplicate_intent") or self.fault_reason):
            return {"arm": "rejected_intent", **official}
        check = None
        if (
            self._last_arm_feedback is not None
            and self.tracker.last_submit_ns is not None
            and self.tracker.last_submit_ns < now_ns
            and now_ns - min(self._last_arm_feedback.received_ns) <= self.tracker.feedback_age_ns
        ):
            check = self.tracker.replacement_check(now_ns, self._last_arm_feedback)
        status = self.queue.offer_arm(arm, now_ns, check_replacement=check)
        result = {"arm": status, **withdrawals, **official}
        if status != "accepted":
            if official.get("intent") == "accepted":
                result["intent"] = "withheld_with_arm"
                for channel, allow in _intent_permissions(intent).items():
                    if not allow:
                        result[channel] = self.offer_permission(
                            Decision(arm.attempt, arm.sequence, channel, False), now_ns
                        )
            return result
        if official.get("intent") == "accepted":
            result.update(self._apply_intent(intent, now_ns))
            if self.fault_reason:
                result["arm"] = "invalidated"
                return result
        self._had_plan = True
        self._last_arm_sequence = arm.sequence
        for channel, flag in decisions:
            if flag is True:
                result[channel] = self.offer_permission(
                    Decision(self.attempt, arm.sequence, channel, flag), now_ns
                )
        if chunk.gripper_deg is not None:
            approved_release = intent is not None and (intent.release_probability or 0) >= 0.5
            purpose = (
                "release" if chunk.release or approved_release or self.queue.phase == "released" else "follow"
            )
            result["position"] = self.offer_reference(
                PositionReference(
                    self.attempt, arm.sequence, arm.plan_start_ns, chunk.gripper_deg, purpose, "brain"
                ),
                now_ns,
            )
            if self.fault_reason:
                result["arm"] = "invalidated"
        else:
            # A newer arm-only reply cannot silently inherit the gripper trajectory of a superseded brain reply.
            self._references = {p: r for p, r in self._references.items() if r.origin != "brain"}
        return result

    def _tactile(self, samples: Sequence[SensorSample], now_ns: int):
        raw = tuple(
            s
            for s in causal_samples_in_interval(samples, self._activated - 1, now_ns)
            if s.arrival_timestamp_ns >= self._activated
        )
        history = tuple(s for s in raw if s.is_valid)
        current = latest_causal_sample(history, now_ns, None)
        if current is None:
            return raw, history, None, None, "missing_tactile"
        if now_ns - current.timestamp_ns > self.limits.safety.force_max_age_ms * 1e6:
            return raw, history, None, None, "stale_tactile"
        edge_ns = None
        try:
            for sample in history:
                if sample.sequence <= self._seen_sequence:
                    continue
                left, right = sample.values["left.normal_force"], sample.values["right.normal_force"]
                if not (_number(left) and _number(right)):
                    return raw, history, None, None, "invalid_tactile"
                if left >= self.limits.safety.hard_force_limit_left_N:
                    return raw, history, None, None, "left_force_hard_limit"
                if right >= self.limits.safety.hard_force_limit_right_N:
                    return raw, history, None, None, "right_force_hard_limit"
                if (left + right) / 2 >= self.limits.contact_force_threshold_N:
                    edge_ns = sample.timestamp_ns if edge_ns is None else min(edge_ns, sample.timestamp_ns)
                elif self._clear_contact_ns is None or sample.timestamp_ns < self._clear_contact_ns:
                    self._clear_contact_ns = sample.timestamp_ns
            force = ForceObservation(
                float(current.values["left.normal_force"]),
                float(current.values["right.normal_force"]),
                current.timestamp_ns,
                current.arrival_timestamp_ns,
                current.sequence,
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            return raw, history, None, None, "invalid_tactile"
        self._seen_sequence = max(self._seen_sequence, max(s.sequence for s in raw))
        return raw, history, force, edge_ns, None

    def _approach_close_allowed(self, now_ns):
        return self.condition is not None and self.queue.grasp_allowed(now_ns)

    def _candidate(self, inputs: ControlInputs, edge_ns: int | None, observed_object: str | None):
        """Choose exactly one gripper source and, for position phases, its goal."""
        queue, now = self.queue, inputs.now_ns
        previous = inputs.q_prev_sent_deg
        if queue.phase == "approach":
            if edge_ns is not None or inputs.force.mean_N >= self.limits.contact_force_threshold_N:
                if inputs.force.mean_N < self.limits.contact_force_threshold_N:
                    return None, None, "contact_cleared_before_handoff"
                edge = inputs.force.timestamp_ns if edge_ns is None else edge_ns
                if observed_object is not None and observed_object != self.attempt.object_id:
                    return None, None, "unexpected_contact_object"
                if self.condition is None or not queue.contact(
                    now, edge_ns=edge, observed_object=observed_object
                ):
                    return None, None, "contact_without_live_authorization_or_condition"
                if self._clear_contact_ns is None or self._clear_contact_ns >= edge:
                    return None, None, "contact_without_observed_clear"
                self._contact_ns = now
                self._references.pop("follow", None)
                lead = self.limits.close_sign * (previous - inputs.q_measured_deg)
                return "contact_reset", previous - self.limits.close_sign * max(0.0, lead), None
            reference = self._references.get("follow")
            goal = reference.at(now, self.limits.command_ttl_ns) if reference else None
            if goal is not None and (
                self.limits.close_sign * (goal - previous) <= 0 or self._approach_close_allowed(now)
            ):
                return "position", goal, None
            return "position_wait", previous, None
        if queue.phase in ("hold", "released"):
            reference = self._references.get("release")
            goal = None
            if (
                reference is not None
                and self._release_seq >= 0
                and reference.covers_permission(self._release_seq)
            ):
                goal = reference.at(now, self.limits.command_ttl_ns)
            if (
                goal is not None
                and self.limits.close_sign * (goal - previous) < 0
                and (queue.phase == "released" or queue.take_release(now))
            ):
                return "release", goal, None
            if queue.phase == "released":
                return "release_wait", previous, None
            return "force_feedback", None, None
        return None, None, "invalid_phase"

    def tick(
        self,
        now_ns: int,
        *,
        arm_deg: tuple[float, ...],
        gripper_deg: float,
        feedback_ns: int,
        tactile: Sequence[SensorSample],
        submit: Callable[[tuple[float, ...], float, str], bool],
        scheduled_ns: int | None = None,
        observed_object: str | None = None,
        gripper_feedback_ns: int | None = None,
        gripper_sequence: int | None = None,
    ) -> TickResult:
        self._clock(now_ns)
        if self.queue is None or self.fault_reason:
            return TickResult("fault" if self.fault_reason else "inactive", self.fault_reason or "no_task")
        if scheduled_ns is None:
            scheduled_ns = self._activated + ((now_ns - self._activated) // PERIOD_NS) * PERIOD_NS
        if type(scheduled_ns) is not int or scheduled_ns < 0:
            return TickResult("inactive", "invalid_scheduled_tick")
        if scheduled_ns > now_ns:
            return TickResult("inactive", "future_scheduled_tick")
        if scheduled_ns < self._activated or now_ns - scheduled_ns >= PERIOD_NS:
            return TickResult("inactive", "expired_scheduled_tick")
        if self._last_scheduled_ns is not None and scheduled_ns < self._last_scheduled_ns + PERIOD_NS:
            return TickResult("inactive", "duplicate_tick")
        self._last_scheduled_ns = scheduled_ns
        dt = PERIOD_NS / 1e9 if self._last_tick_ns is None else (now_ns - self._last_tick_ns) / 1e9
        self._last_tick_ns = now_ns
        raw, history, force, edge_ns, error = self._tactile(tactile, now_ns)
        if error:
            return self.fault(error, now_ns)
        if len(arm_deg) != 6 or not all(map(_number, arm_deg)):
            return self.fault("invalid_arm_feedback", now_ns)
        if not _number(gripper_deg):
            return self.fault("invalid_gripper_feedback", now_ns)
        gripper_deg = float(gripper_deg)
        gripper_stamp = feedback_ns if gripper_feedback_ns is None else gripper_feedback_ns
        if type(gripper_stamp) is not int or gripper_stamp < self._activated:
            return self.fault("missing_current_grasp_gripper_feedback", now_ns)
        previous = self.action_history[-1].gripper_deg if self.action_history else gripper_deg
        inputs = ControlInputs(
            now_ns,
            dt,
            gripper_deg,
            previous,
            force,
            gripper_stamp,
            gripper_stamp if gripper_sequence is None else gripper_sequence,
        )
        failure = self.safety.check_inputs(inputs)
        if failure:
            return self.fault(failure.fault_reason, now_ns)
        last_measurement = self.gripper_history[-1] if self.gripper_history else None
        fresh_gripper = True
        if last_measurement is not None:
            fresh_gripper = gripper_stamp > last_measurement.timestamp_ns
            if gripper_stamp < last_measurement.timestamp_ns:
                return self.fault("inconsistent_gripper_feedback", now_ns)
            if gripper_sequence is not None and last_measurement.sequence is not None:
                if gripper_sequence < last_measurement.sequence or (
                    gripper_sequence == last_measurement.sequence and fresh_gripper
                ):
                    return self.fault("inconsistent_gripper_feedback", now_ns)
                fresh_gripper = gripper_sequence > last_measurement.sequence
            if not fresh_gripper and gripper_deg != last_measurement.gripper_deg:
                return self.fault("inconsistent_gripper_feedback", now_ns)
        if fresh_gripper:
            self.gripper_history.append(
                GripperMeasurement(gripper_stamp, now_ns, gripper_deg, sequence=gripper_sequence)
            )
        was_holding = self.queue.phase == "hold"
        source, goal, error = self._candidate(inputs, edge_ns, observed_object)
        if error:
            return self.fault(error, now_ns)
        measured_arm = ArmFeedback(arm_deg, (feedback_ns,) * 6, (feedback_ns,) * 6)
        self._last_arm_feedback = measured_arm
        command, status = self.tracker.propose(now_ns, measured_arm)
        if command is None:
            if not self._had_plan and source != "contact_reset":
                return TickResult("inactive", "waiting_for_arm")
            return self.fault(status, now_ns)
        phase = {"position_wait": "position", "release_wait": "release"}.get(source, source)
        context = FeedbackContext(
            now_ns,
            dt,
            phase,
            self.condition,
            history,
            raw,
            force,
            gripper_deg,
            gripper_stamp,
            previous,
            self.limits.close_sign,
            self.limits.contact_force_threshold_N,
            tuple(self.action_history),
            tuple(self.gripper_history),
            fresh_gripper,
            self.condition_producer,
        )
        try:
            observe = getattr(self.feedback, "observe", None)
            if observe is not None:
                observe(context)
            if phase == "force_feedback":
                action = self.feedback.predict(context)
                if isinstance(action, FeedbackAction):
                    goal = action.absolute_target(previous, self.limits.close_sign)
                elif _number(action):
                    goal = previous + self.limits.close_sign * float(action) * dt
                else:
                    return self.fault("invalid_feedback_action", now_ns)
        except Exception as exc:
            return self.fault(f"feedback_failed:{type(exc).__name__}", now_ns)
        delta = self.limits.close_sign * (goal - previous)
        if phase in ("position", "release"):
            step = self.limits.follow_speed_deg_s * dt
            delta = min(step, max(-step, delta))
        hold = phase in ("contact_reset", "force_feedback")
        proposal = TeacherProposal(
            revision=self.attempt.revision,
            phase=ControlPhase.FORCE_TRACK if phase == "force_feedback" else ControlPhase.FOLLOW,
            next_phase=ControlPhase.FORCE_TRACK if hold else ControlPhase.FOLLOW,
            inputs=inputs,
            command_enabled=True,
            target_N=self.condition.target_force_N
            if self.condition and self.condition.target_force_N is not None
            else math.nan,
            target_version=self.attempt.revision,
            error_N=math.nan,
            delta_i_deg=0.0,
            delta_p_deg=0.0,
            delta_raw_deg=delta,
            u_raw_deg_s=delta / dt,
            q_candidate_deg=previous + self.limits.close_sign * delta,
            delta_contact_deg=delta if phase == "contact_reset" else 0.0,
            delta_student_deg=delta if phase == "force_feedback" else 0.0,
            teacher_feedback_active=False,
        )
        send_ns = self.clock_ns() if self.clock_ns else now_ns
        decision = self.safety.apply(inputs, proposal, now_ns=send_ns)
        self.last_safety_decision = (now_ns, decision)
        if decision.fault_reason:
            return self.fault(decision.fault_reason, send_ns)
        if send_ns >= scheduled_ns + PERIOD_NS:
            return self.fault("scheduled_tick_expired_before_submit", send_ns)
        if not self.tracker.valid_for_submit(command, send_ns, measured_arm):
            return self.fault("expired_before_submit", send_ns)
        if source in ("position", "release"):
            reference = self._references.get("release" if source == "release" else "follow")
            if reference is None or (
                reference.at(send_ns, self.limits.command_ttl_ns) is None
                or (now_ns - reference.source_ns) // PERIOD_NS != (send_ns - reference.source_ns) // PERIOD_NS
            ):
                return self.fault("position_reference_expired_before_submit", send_ns)
            if source == "position" and delta > 0 and not self.queue.grasp_allowed(send_ns):
                return self.fault("grasp_permission_expired_before_submit", send_ns)
            if source == "release" and was_holding:
                permission = self._sources.get(self._release_seq)
                if permission is None or send_ns - permission.captured_ns > self.limits.command_ttl_ns:
                    return self.fault("release_permission_expired_before_submit", send_ns)
        target = decision.q_after_safety_deg
        if target is None or not self.limits.gripper_range[0] <= target <= self.limits.gripper_range[1]:
            return self.fault("gripper_target_outside_profile", send_ns)
        try:
            accepted = submit(command.positions, target, source) is True
        except Exception as exc:
            return self.fault(f"submission_unknown:{type(exc).__name__}", send_ns)
        end_ns = self.clock_ns() if self.clock_ns else send_ns
        if not accepted:
            return self.fault("send_failed_or_unknown", end_ns)
        if end_ns >= scheduled_ns + PERIOD_NS or not self.tracker.finish(command, command.positions, end_ns):
            self.fault("expired_during_submit", end_ns)
            return TickResult(source, "expired_during_submit", command.positions, target, True)
        self.safety.commit(previous, target, dt, True)
        if source == "contact_reset":
            self.queue.reset_result(submitted=True)
        self.action_history.append(
            SubmittedAction(
                end_ns,
                command.positions,
                target,
                self.limits.close_sign * (target - previous) / dt,
                source,
                delta_close_deg=self.limits.close_sign * (target - previous),
                decision_ns=now_ns,
            )
        )
        self._clock(end_ns)
        return TickResult(source, "submitted_to_simulator", command.positions, target, True)
