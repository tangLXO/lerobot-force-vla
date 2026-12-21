"""One bus owner with bounded mailboxes, causal input selection and command evidence.

The owner submits configured arm joints and the supported gripper. Cameras, leader reads, Dataset
transactions and trace serialization are deliberately outside this execution context.
"""

from __future__ import annotations

import copy
import json
import math
import queue
import threading
import time
from dataclasses import asdict, dataclass, replace

from lerobot.robots.rebot_b601_follower.full_arm_control_types import FullArmLeaderSample

from .capture_annotations import ANNOTATION_SCHEMA, annotate_capture
from .config import (
    canonicalize_teacher_fields,
    finite_number,
    positive,
    validate_motion_request,
    validate_profile,
)
from .hardware_types import JointSendResult, SendReceipt, SubmissionExpiredError, valid_write_timing
from .types import (
    HANDOFF_CONTRACT,
    ControlInputs,
    ControlPhase,
    FeedbackStage,
    ForceObservation,
    PolicyGripperIntent,
)

DEFAULT_FEEDBACK_BUDGET_MS = 15.0
DEFAULT_TICK_DEADLINE_MS = 40.0


@dataclass(frozen=True)
class RuntimeConfig:
    """Scheduling and semantic identity, separate from the calibrated profile."""

    control_hz: float = 50.0
    feedback_budget_ms: float = DEFAULT_FEEDBACK_BUDGET_MS
    tick_deadline_ms: float = DEFAULT_TICK_DEADLINE_MS
    command_ttl_ms: float = 200.0
    force_instance: str = "gripper_force"
    left_feature: str = "left.normal_force"
    right_feature: str = "right.normal_force"
    force_metric: str = "mean_normal"
    software_calibration_id: str = "driver_semantic_N"
    object_id: str = "unspecified"
    contact_condition_id: str = "unspecified"
    joint_names: tuple[str, ...] = ("gripper",)
    arm_intent_required: bool = False
    handover_tolerance_deg: float | None = None
    scheduler_sleep_slice_ms: float = 5.0

    def validate(self):
        """Reject malformed budgets and unsupported force semantics before connection."""
        for name in (
            "control_hz",
            "scheduler_sleep_slice_ms",
            "feedback_budget_ms",
            "tick_deadline_ms",
            "command_ttl_ms",
        ):
            positive(name, getattr(self, name))
        if self.feedback_budget_ms >= self.tick_deadline_ms:
            raise ValueError("feedback budget must be less than the tick deadline")
        if self.force_metric != "mean_normal":
            raise ValueError("Only mean_normal force is supported")
        for name in (
            "force_instance",
            "left_feature",
            "right_feature",
            "software_calibration_id",
            "object_id",
            "contact_condition_id",
        ):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be nonempty")
        if self.left_feature == self.right_feature:
            raise ValueError("Two distinct force channels are required")
        if (
            not self.joint_names
            or "gripper" not in self.joint_names
            or len(set(self.joint_names)) != len(self.joint_names)
            or any(not isinstance(name, str) or not name or "." in name for name in self.joint_names)
        ):
            raise ValueError("joint_names must contain unique bare names including gripper")
        if not isinstance(self.arm_intent_required, bool):
            raise ValueError("arm_intent_required must be boolean")
        if self.handover_tolerance_deg is not None:
            positive("handover_tolerance_deg", self.handover_tolerance_deg)


_MODE_COMMANDS = frozenset(
    (
        "arm",
        "start",
        "release",
        "reset",
        "disable",
        "end_episode",
        "discard",
        "teleop",
        "takeover",
        "resume",
        "approach",
        "position",
        "student_mode",
        "student_episode",
        "probe_lock",
    )
)
_OWNER_COMMANDS = _MODE_COMMANDS | {"parameters", "target", "segment", "rl_command", "contact_probe"}


@dataclass(frozen=True)
class OwnerCommand:
    """Latest intent with a lease in time and in the current ownership epoch."""

    kind: str
    version: int
    epoch: int
    created_ns: int
    ttl_ns: int
    value: object = None

    def __post_init__(self):
        """Reject malformed TTL/version evidence at the mailbox boundary."""
        for name in ("version", "epoch", "created_ns", "ttl_ns"):
            value = getattr(self, name)
            if type(value) is not int or value < (1 if name == "ttl_ns" else 0):
                raise ValueError(f"{name} must be an integer with a valid monotonic bound")


class LatestMailbox:
    """Store at most one intent; fault invalidation cannot revive older commands."""

    def __init__(self):
        """Allocate two fixed slots: mode transitions and ordinary latest intent."""
        self._lock = threading.Lock()
        self._value = None
        self._mode = None
        self._version = -1
        self._epoch = 0

    def put(self, command: OwnerCommand) -> bool:
        """Reject prior epochs and reordered submissions without an action backlog."""
        with self._lock:
            if command.epoch != self._epoch or command.version <= self._version:
                return False
            if command.kind in _MODE_COMMANDS:
                self._mode = command
                self._value = None
            else:
                self._value = command
            self._version = command.version
            return True

    def take(self, *, anchor_ns: int | None = None):
        """Keep a reset posted after the fault tick's anchor for the next decision."""
        with self._lock:
            if self._mode is not None:
                if anchor_ns is not None and self._mode.kind == "reset" and self._mode.created_ns > anchor_ns:
                    return None
                value, self._mode = self._mode, None
            else:
                value, self._value = self._value, None
            return value

    def invalidate(self, epoch: int):
        """Clear queued intent when safety changes ownership."""
        with self._lock:
            self._epoch = epoch
            self._value = None
            self._mode = None
            self._version = -1


@dataclass(frozen=True)
class ArmIntent:
    """Immutable leader intent using capture time, never mailbox arrival as freshness."""

    goals: tuple[tuple[str, float], ...]
    version: int
    epoch: int
    captured_ns: int
    ttl_ns: int
    metadata_json: str = "{}"

    def __post_init__(self):
        """Reject malformed evidence before it can enter the owner context."""
        OwnerCommand("arm_intent", self.version, self.epoch, self.captured_ns, self.ttl_ns)
        if not self.goals or len(dict(self.goals)) != len(self.goals):
            raise ValueError("Arm intent must contain unique position keys")
        for name, value in self.goals:
            if not isinstance(name, str) or not name.endswith(".pos"):
                raise ValueError("Arm intent keys must use joint.pos in degrees")
            finite_number(name, value)


class ArmMailbox:
    """One retained latest intent, expired or invalidated without a replay queue."""

    def __init__(self):
        """Allocate a fixed single slot and ownership epoch."""
        self._lock = threading.Lock()
        self._value = None
        self._epoch = 0
        self._version = -1

    def put(self, intent: ArmIntent) -> bool:
        """Accept monotonically newer versions in the current epoch only."""
        with self._lock:
            if intent.epoch != self._epoch or intent.version <= self._version:
                return False
            self._value, self._version = intent, intent.version
            return True

    def latest(self):
        """Read immutable intent without consuming another reader's state."""
        with self._lock:
            return self._value

    def invalidate(self, epoch):
        """Forget all previous hand positions on fault or handover."""
        with self._lock:
            self._epoch, self._version, self._value = epoch, -1, None


class _NativeForceLimitError(RuntimeError):
    """Preserve the measured safety event when the Owner is between decisions."""

    def __init__(self, reason, sample):
        super().__init__(reason)
        self.sample = sample


class ForceRuntime:
    """Run any compatible proposal source behind the same owner and safety boundary."""

    def __init__(
        self,
        device,
        sensor,
        controller,
        safety,
        trace,
        config=None,
        *,
        clock=time.perf_counter_ns,
        stop_event=None,
        student=None,
        student_mode="teacher",
        rl_control=None,
        observation_context=None,
        contact_probe=None,
    ):
        """Validate disconnected interfaces and retain no hardware access in the controller."""
        self.device, self.sensor, self.controller, self.safety, self.trace = (
            device,
            sensor,
            controller,
            safety,
            trace,
        )
        self.config = config or RuntimeConfig()
        self.config.validate()
        self.contact_probe = contact_probe
        if contact_probe is not None:
            if (
                self.config.control_hz != 50
                or tuple(self.config.joint_names) != ("gripper",)
                or self.config.arm_intent_required
                or student is not None
                or rl_control is not None
                or sensor.config.sample_rate_hz != 400
            ):
                raise ValueError("Contact probe needs the 50 Hz gripper-only Teacher and 400 Hz native force")
            contact_probe.profile.check_controller(controller.config, safety.config)
        self._cached_feedback = (
            getattr(getattr(device, "config", None), "command_feedback_mode", None) == "cached"
        )
        self._period_ns = round(1e9 / self.config.control_hz)
        self._late_tick_streak = 0
        self._active_decision_deadline_ns = None
        if self._cached_feedback:
            self.safety.config = replace(self.safety.config, decision_max_age_ms=2 * self._period_ns / 1e6)
        if hasattr(trace, "metadata"):
            trace.metadata["capture_annotation_schema"] = ANNOTATION_SCHEMA
        validate_profile(controller.config, safety.config, controller.close_sign)
        for key in (self.config.left_feature, self.config.right_feature):
            feature = sensor.features.get(key)
            if feature is None or feature.unit != "N" or feature.shape != ():
                raise ValueError(f"{key} must be a calibrated scalar semantic force in N")
        self.clock = clock
        self.owner = None
        self.mailbox = LatestMailbox()
        self.arm_mailbox = ArmMailbox()
        self._metadata_intent = None
        self._metadata_json = None
        self._metadata_value = None
        self._leader_input_cache = None
        self._leader_sample_cache = None
        self._stop = threading.Event() if stop_event is None else stop_event
        self._priority_stop_reason = None
        self._fv04_stop_request_ns = None
        self.epoch = 0
        self.segment_id = 0
        self.tick_id = 0
        self.last_sent = None
        self.last_success_tick = None
        self.last_send_start = None
        self.last_tick_start = None
        self._last_feedback_sequence = None
        self._last_feedback_receive_ns = None
        self._joint_evidence = {}
        self.latest_joint_snapshot = None
        self.last_submitted = {}
        self.mode = "TEACHER"
        self.student = student
        self.student_mode = student_mode
        self._causal_student = False
        self._fv04 = None
        self.opening_guard = None
        self.gripper_sequence = None
        if student is not None or observation_context is not None:
            self.set_student(student, observation_context=observation_context)
        self.rl_control = rl_control
        self._rl_fault_time = None
        self._rl_fault_sample = None
        self._rl_fault_reason = None
        self._shadow_error = None
        self._handover_after_ns = None
        self._fault_disposition = None
        self.latest_row = None
        self.event = None
        self.command_version = None
        self._started = False
        self.shutdown_evidence = None
        self._parameter_update = None
        self._startup_performed = False
        self._hybrid_leader_required = False
        self._force_subscription = None
        self._validation_parameter_pin = (
            (asdict(controller.config), asdict(safety.config))
            if getattr(device, "full_arm_validation_config", None) is not None
            else None
        )
        self._check_validation_target()

    def set_student(self, student, *, observation_context=None):
        """Attach a loaded model before startup; causal history requires an explicit context."""
        if getattr(self, "_started", False):
            raise RuntimeError("Attach student before owner startup")
        if self._fv04 is not None:
            raise RuntimeError("Frozen FV04 attempts cannot change controller")
        contract = getattr(student, "contract", None)
        if contract == "b601.fv04.delta/1":
            from lerobot.force_student.fv04_online import FrozenFeedback

            if not isinstance(student, FrozenFeedback) or self.student_mode not in ("student", "shadow"):
                raise ValueError("Frozen FV04 requires an explicit learned or shadow attempt")
            student.bind_context(observation_context)
            self.student, self._causal_student, self._fv04 = student, True, student
            return
        if contract not in (None, "legacy", "causal_contact_observation_v1"):
            raise ValueError(f"Unknown student history contract: {contract}")
        causal = contract == "causal_contact_observation_v1"
        if causal != (observation_context is not None):
            raise ValueError("Causal checkpoint requires its explicit matching observation context")
        if causal:
            positive("contact_force_threshold_N", self.controller.config.contact_force_threshold_N)
            student.bind_context(observation_context)
        self.student, self._causal_student = student, causal

    def set_fv04_comparison(self, comparison, *, context):
        """Select a named classical arm. It is never a backup for a learner."""
        from lerobot.force_student.fv04_online import ClassicalFeedback

        if (
            self._started
            or self.student is not None
            or self._fv04 is not None
            or not isinstance(comparison, ClassicalFeedback)
        ):
            raise ValueError("Attach a single comparison before startup")
        comparison.bind_context(context)
        self._fv04 = comparison

    def _check_validation_target(self, *, teacher=None, safety=None, target=None):
        """Keep short validation bound to its reviewed force, gains and protections."""
        validation = getattr(self.device, "full_arm_validation_config", None)
        if validation is not None:
            requested = (teacher or self.controller.config).force_target_N if target is None else target
            if requested != validation.target_force_N:
                raise RuntimeError("full_arm_validation_force_target_changed")
            if asdict(teacher or self.controller.config) != self._validation_parameter_pin[0]:
                raise RuntimeError("full_arm_validation_teacher_config_changed")
            if asdict(safety or self.safety.config) != self._validation_parameter_pin[1]:
                raise RuntimeError("full_arm_validation_safety_config_changed")

    def _validation_leader_sample(self):
        """Expose fresh complete leader evidence without reading its serial port here."""
        intent = self._arm_intent(self.clock(), None)
        if intent is None:
            raise RuntimeError("full_arm_validation_requires_leader")
        cached = self._leader_sample_cache
        if cached is not None and cached[0] is intent and cached[1] == intent.metadata_json:
            return cached[2]
        metadata = self._intent_metadata(intent)
        sample = FullArmLeaderSample(
            positions_deg=tuple((key.removesuffix(".pos"), value) for key, value in intent.goals),
            captured_ns=intent.captured_ns,
            response_completed_ns=metadata.get("leader_response_completed_ns"),
            sequence=metadata.get("leader_sequence"),
            source_config_sha256=metadata.get("leader_config_sha256"),
            epoch=intent.epoch,
        )
        self._leader_sample_cache = (intent, intent.metadata_json, sample)
        return sample

    def open(self):
        """Claim and connect the bus only on the thread that will execute all ticks."""
        if self._started:
            raise RuntimeError("Owner already opened")
        if self._stop.is_set():
            raise RuntimeError("user_stop_before_connect")
        # Programmatic callers pass the same no-I/O capability gate as the CLI.
        # Never accidentally use legacy B601.connect(calibrate=True).
        if self._fv04 is not None:
            self._fv04.preflight(self)
        self.device.preflight_control()
        self.owner = threading.get_ident()
        self.device.bind_io_owner()
        try:
            self.device.connect()
            self._reset_force_subscription()
        except BaseException as connection_error:
            errors = [connection_error]
            try:
                self._fault("owner_connection_failed")
            except BaseException as fault_error:
                errors.append(fault_error)
            try:
                self.device.disconnect()
            except BaseException as cleanup_error:
                errors.append(cleanup_error)
            self._capture_shutdown_evidence()
            if len(errors) > 1:
                raise BaseExceptionGroup("Owner connection and cleanup failed", errors) from None
            raise
        self._started = True

    def _assert_owner(self):
        if not self._started or self.owner != threading.get_ident():
            raise RuntimeError("Runtime operation must run in the active bus owner")

    def request_stop(self, reason=None):
        """Latch a priority user stop, independently of the ordinary mailbox."""
        if not self._stop.is_set():
            if self._fv04 is not None and self._fv04_stop_request_ns is None:
                self._fv04_stop_request_ns = self.clock()
            if reason is not None and self._priority_stop_reason is None:
                self._priority_stop_reason = reason
        self._stop.set()

    def post(self, kind, *, version, epoch, value=None):
        """Submit explicit arm/start/release/target/reset/segment intent from another context."""
        if not isinstance(kind, str) or kind not in _OWNER_COMMANDS:
            raise ValueError("Unsupported owner event")
        if kind in ("probe_lock", "contact_probe") and self.contact_probe is None:
            raise ValueError("Contact probe mode has not been configured")
        return self.mailbox.put(
            OwnerCommand(kind, version, epoch, self.clock(), int(self.config.command_ttl_ms * 1e6), value)
        )

    def post_arm_intent(self, intent: ArmIntent):
        """Accept only configured joints, preserving the leader gripper as trace intent."""
        if set(dict(intent.goals)) - {f"{name}.pos" for name in self.config.joint_names}:
            raise ValueError("Unknown joint in arm intent")
        return self.arm_mailbox.put(intent)

    def _invalidate_reference(self, *, preserve_last_sent=False):
        self.epoch += 1
        self.segment_id += 1
        self.mailbox.invalidate(self.epoch)
        self.arm_mailbox.invalidate(self.epoch)
        if not preserve_last_sent:
            self.last_sent = None
        self.last_success_tick = self.last_send_start = None
        self._last_feedback_sequence = self._last_feedback_receive_ns = None
        self._joint_evidence.clear()
        self._feedback_reuse_counts = {}
        self._late_tick_streak = 0

    def _fault(self, reason):
        if self._fault_disposition is None:
            if self.rl_control is not None:
                self._rl_fault_time = self.clock()
                self._rl_fault_reason = reason
            self.controller.fault(reason)
            self.safety.latch_fault(reason)
            try:
                self._fault_disposition = self.device.emergency_stop(reason)
            except Exception as exc:
                self._fault_disposition = {
                    "action": self.safety.config.fault_action,
                    "status": "unknown",
                    "hardware_ack": "unknown",
                    "error": repr(exc),
                    "reason": reason,
                }
            try:
                self._close_force_subscription()
            except Exception as exc:
                self._fault_disposition["force_unsubscribe_error"] = repr(exc)
            self._invalidate_reference(preserve_last_sent=True)

    def _close_force_subscription(self):
        if self._force_subscription is not None:
            self.sensor.unsubscribe(self._force_subscription)
            self._force_subscription = None

    def _reset_force_subscription(self):
        # Independent of recording and short history; overflow must stop control.
        self._close_force_subscription()
        self._force_subscription = self.sensor.subscribe(capacity=128)
        if self._fv04 is not None and self._fv04.context.supported is not None:
            self._fv04.bridge_subscription(self, self._force_subscription.start_sequence)
        if self.opening_guard is not None:
            self.opening_guard.bind_native(self, self._force_subscription.start_sequence)
        if self.gripper_sequence is not None:
            self.gripper_sequence.stroke.bind_native(self, self._force_subscription.start_sequence)

    def _check_force_peaks(self):
        """Check every published valid sample, without replacing the tick's observation."""
        subscription = self._force_subscription
        if subscription is None:
            return
        if subscription.closed or subscription.overflowed:
            raise RuntimeError("force_peak_subscription_incomplete")
        # Bound each pass even while acquisition keeps publishing. An observed peak
        # remains an event: it must not expire just because a newer sample is low.
        for _ in range(subscription.queue.qsize()):
            try:
                sample = subscription.get_nowait()
            except queue.Empty:
                break
            if self.rl_control is not None:
                self.rl_control.observe_raw(sample)
            if self._fv04 is not None and self._fv04.context.supported is not None:
                self._fv04.guard_native(sample, self)
            if self.opening_guard is not None:
                self.opening_guard.observe(sample, self)
            if self.gripper_sequence is not None:
                self.gripper_sequence.observe(sample, self)
            if not sample.is_valid:
                if self.contact_probe is not None:
                    self.contact_probe.guard_force(False, None, None)
                continue
            now = self.clock()
            if max(sample.timestamp_ns, sample.arrival_timestamp_ns) > now:
                raise RuntimeError("noncausal_force_peak_sample")
            left = finite_number("left_N", sample.values[self.config.left_feature])
            right = finite_number("right_N", sample.values[self.config.right_feature])
            if left >= self.safety.config.hard_force_limit_left_N:
                raise _NativeForceLimitError("left_force_hard_limit", sample)
            if right >= self.safety.config.hard_force_limit_right_N:
                raise _NativeForceLimitError("right_force_hard_limit", sample)
            if self.contact_probe is not None:
                self.contact_probe.guard_force(True, left, right)
        if subscription.overflowed:
            raise RuntimeError("force_peak_subscription_incomplete")

    def _startup_guard(self):
        """Recheck force/stop throughout startup and active guarded transport I/O."""
        if self._fv04 is not None:
            self._fv04.guard_live(self.clock())
        if (
            self._active_decision_deadline_ns is not None
            and self.clock() >= self._active_decision_deadline_ns
        ):
            raise RuntimeError("frozen_decision_expired")
        if self._stop.is_set():
            raise RuntimeError(
                "user_stop_during_startup" if self.controller.phase == ControlPhase.ARMED else "user_stop"
            )
        self._check_validation_target()
        if self._hybrid_leader_required:
            self._arm_intent(self.clock(), None)
        self.trace.check_health()
        self.sensor._check_recorder_fault()
        self._check_force_peaks()
        sample = self.sensor.read_latest_before(
            self.clock(),
            max_age_ms=self.safety.config.force_max_age_ms,
            minimum_sequence=getattr(self.trace, "start_sequence", 0),
        )
        if not sample.is_valid or sample.sequence < getattr(self.trace, "start_sequence", 0):
            raise RuntimeError("invalid_startup_force")
        left = finite_number("left_N", sample.values[self.config.left_feature])
        right = finite_number("right_N", sample.values[self.config.right_feature])
        if left >= self.safety.config.hard_force_limit_left_N:
            raise RuntimeError("left_force_hard_limit")
        if right >= self.safety.config.hard_force_limit_right_N:
            raise RuntimeError("right_force_hard_limit")
        return sample

    def _apply_parameters(self, bundle, now):
        """Validate the whole live update before committing either configuration."""
        if not isinstance(bundle, dict) or set(bundle) != {"teacher", "safety"}:
            raise ValueError("parameters requires a complete teacher/safety bundle")
        teacher, safety = bundle["teacher"], bundle["safety"]
        self._check_validation_target(teacher=teacher, safety=safety)
        validate_profile(teacher, safety, self.controller.close_sign)
        live_teacher = {
            "force_target_N",
            "kp_deg_per_N",
            "ki_deg_per_N_s",
            "setpoint_gain_deg_per_N",
            "p_force_filter_tau_s",
            "integral_deadband_N",
            "gripper_follow_speed_deg_s",
            "contact_force_threshold_N",
        }
        live_safety = {"max_close_speed_deg_s", "max_open_speed_deg_s", "acceleration_limit_deg_s2"}
        teacher_values, safety_values = asdict(teacher), asdict(safety)
        if any(
            teacher_values[key] != value
            for key, value in asdict(self.controller.config).items()
            if key not in live_teacher
        ) or any(
            safety_values[key] != value
            for key, value in asdict(self.safety.config).items()
            if key not in live_safety
        ):
            raise ValueError("device and protection settings require a stopped session")
        self.controller.update_config(teacher)
        self.safety.config = safety
        self._parameter_update = {
            "timestamp_ns": now,
            "teacher": teacher_values,
            "safety": safety_values,
        }

    def _apply_event(self, now, measured, force=None, *, row=None):
        command = self.mailbox.take(anchor_ns=now)
        sequence = self.gripper_sequence
        if sequence is not None and force is not None:
            if command is not None and command.kind not in ("arm", "start"):
                raise RuntimeError("unexpected_gripper_command")
            if command is None and self.controller.phase not in (ControlPhase.DISABLED, ControlPhase.ARMED):
                intent = sequence.advance(self, row, force)
                if intent is not None:
                    kind, value = intent
                    command = OwnerCommand(
                        kind,
                        self.command_version + 1,
                        self.epoch,
                        now,
                        int(self.config.command_ttl_ms * 1e6),
                        value,
                    )
        if command is None:
            return False
        if command.epoch != self.epoch:
            return False
        if command.ttl_ns <= 0 or not 0 <= now - command.created_ns <= command.ttl_ns:
            self._fault("command_ttl_expired")
            return True
        if self.controller.phase == ControlPhase.FAULT and command.kind != "reset":
            return False
        if self.opening_guard is not None and command.kind not in ("arm", "start"):
            raise RuntimeError("opening_session_does_not_accept_mode_changes")
        self.command_version = command.version
        self.event = command.kind
        if self._fv04 is not None:
            self._fv04.guard_command(command, self, now, measured)
        if self.contact_probe is not None and self.contact_probe.command(self, command, now, measured, force):
            return True
        if command.kind == "reset":
            # An explicit reset starts DISABLED, never resumes a cached closing command.
            self.controller.reset_fault()
            self.safety.reset_fault()
            self._stop.clear()
            self._priority_stop_reason = None
            self._fv04_stop_request_ns = None
            self._fault_disposition = None
            self._invalidate_reference()
            self._reset_force_subscription()
            if self.rl_control is not None:
                self.rl_control.reset_reference(now, "operator_reset")
                self._rl_fault_time = self._rl_fault_reason = None
                self._rl_fault_sample = None
            if self._cached_feedback:
                self.device._latest_snapshot = None
                session = getattr(self.device, "_full_validation_session", None)
                if session is not None:
                    session.pipeline.retire()
            self.mode = "TEACHER"
        elif command.kind == "teleop":
            if self.config.handover_tolerance_deg is None:
                raise ValueError("TELEOP handover requires an explicit synchronization tolerance")
            if self.controller.phase != ControlPhase.DISABLED:
                raise RuntimeError("TELEOP return requires completed explicit RELEASE first")
            self._invalidate_reference()
            self.safety.reset_motion_reference()
            self.mode = "HANDOVER_PENDING"
            self._handover_after_ns = now
        elif command.kind == "takeover":
            if self.mode not in ("TELEOP", "HANDOVER_PENDING"):
                raise RuntimeError("takeover requires TELEOP or HANDOVER_PENDING")
            self.controller.disable()
            self.controller.arm()
            self.safety.reset_motion_reference()
            self._invalidate_reference()
            self.mode = "TEACHER"
        elif command.kind == "arm":
            if self.mode in ("TELEOP", "HANDOVER_PENDING"):
                raise RuntimeError("Explicit takeover is required before Teacher arming")
            self.controller.arm()
        elif command.kind == "start":
            if self.controller.phase != ControlPhase.ARMED:
                raise RuntimeError("start requires explicit arm")
            request = {"mode": "force", "position_deg": None} if command.value is None else command.value
            if not isinstance(request, dict) or set(request) not in (
                {"mode", "position_deg"},
                {"mode", "position_deg", "position_speed_deg_s"},
            ):
                raise ValueError("start requires mode, position_deg and optional position_speed_deg_s")
            validate_motion_request(self.controller.config, self.safety.config, **request)
            if self.opening_guard is not None:
                limits = self.opening_guard.limits
                if request != {
                    "mode": "position",
                    "position_deg": limits.goal_deg,
                    "position_speed_deg_s": limits.speed_deg_s,
                }:
                    raise RuntimeError("invalid_return_position")
                self.opening_guard.start(measured, self.clock())
            if sequence is not None:
                sequence.start(self, measured, now)
            if request["mode"] == "hybrid":
                if self._hybrid_leader_required:
                    raise RuntimeError("hybrid_restart_requires_new_session")
                # Validate the actual leader sample before any startup enable/write.
                self._hybrid_leader_required = True
                self._arm_intent(now, {})
            self._startup_performed = tuple(self.config.joint_names) == ("gripper",) and hasattr(
                self.device, "start_gripper"
            )
            if self._startup_performed:
                preload = self.opening_guard if sequence is None else sequence.stroke
                if preload is not None:
                    measured = self.device.start_gripper(
                        self.latest_joint_snapshot, self._startup_guard, opening=preload
                    )
                else:
                    measured = self.device.start_gripper(self.latest_joint_snapshot, self._startup_guard)
            elif getattr(self.device, "full_arm_validation_config", None) is not None:
                if request["mode"] != "hybrid":
                    raise RuntimeError("full_arm_validation_requires_hybrid")
                self._check_validation_target()
                self.latest_joint_snapshot = self.device.start_full_arm_validation(
                    guard=self._startup_guard, leader_sample=self._validation_leader_sample
                )
                measured = self.latest_joint_snapshot.get("gripper").position_deg
                self._startup_performed = True
            elif getattr(self.device, "operator_teleoperation_config", None) is not None:
                if request["mode"] != "hybrid":
                    raise RuntimeError("operator_teleoperation_requires_hybrid")
                self.latest_joint_snapshot = self.device.start_operator_teleoperation(
                    guard=self._startup_guard, leader_sample=self._validation_leader_sample
                )
                measured = self.latest_joint_snapshot.get("gripper").position_deg
                self._startup_performed = True
            if self._startup_performed:
                sample = self._startup_guard()
                force = ForceObservation(
                    sample.values[self.config.left_feature],
                    sample.values[self.config.right_feature],
                    sample.timestamp_ns,
                    sample.arrival_timestamp_ns,
                    sample.sequence,
                    sample.is_valid,
                    sample.status,
                    calibration_id=self.config.software_calibration_id,
                )
            if self.opening_guard is not None:
                self.opening_guard.check_pose(measured)
            if sequence is not None:
                sequence.stroke.check_pose(measured)
            self.controller.start(
                now_ns=self.clock(), q_measured_deg=measured, force_N=force.mean_N, **request
            )
            self.safety.reset_motion_reference()
            self.last_sent = measured
            self.last_success_tick = self.last_send_start = None
            self.last_tick_start = self.clock()
            if self.rl_control is not None:
                self.rl_control.reset_reference(self.last_tick_start, "start")
        elif command.kind == "resume":
            self.controller.resume(now, measured, force_N=force.mean_N)
            self.safety.reset_motion_reference(preserve_budget=True)
            self.last_sent = measured
            self.last_success_tick = None
            self.last_tick_start = self.clock()
        elif command.kind in ("approach", "position"):
            if command.kind == "approach":
                request = canonicalize_teacher_fields(command.value)
                if set(request) != {
                    "gripper_follow_speed_deg_s",
                    "contact_force_threshold_N",
                }:
                    raise ValueError("approach requires explicit speed and force threshold")
                teacher = replace(self.controller.config, **request)
                self._check_validation_target(teacher=teacher)
                validate_profile(teacher, self.safety.config, self.controller.close_sign)
                validate_motion_request(teacher, self.safety.config, "approach")
                self.controller.update_config(teacher)
                self.controller.approach(now, measured)
                self._parameter_update = {
                    "timestamp_ns": now,
                    "teacher": asdict(teacher),
                    "safety": asdict(self.safety.config),
                }
            else:
                request = command.value
                if isinstance(request, dict):
                    if set(request) != {"position_deg", "position_speed_deg_s"}:
                        raise ValueError("position requires one position/speed bundle")
                    positive("position_speed_deg_s", request["position_speed_deg_s"])
                else:
                    request = {"position_deg": request}  # Legacy callers retain the global rate limits.
                validate_motion_request(self.controller.config, self.safety.config, "position", **request)
                self.controller.move_to(now, measured, **request)
            self.safety.reset_motion_reference(preserve_budget=True)
            # Retain the last successful wire position so a mode change cannot bypass slew limits.
            self.last_success_tick = None
            self.last_tick_start = self.clock()
        elif command.kind == "parameters":
            self._apply_parameters(command.value, now)
        elif command.kind == "release":
            self.controller.release(now_ns=now, q_measured_deg=measured)
            self.last_success_tick = None
        elif command.kind == "disable" and sequence is not None and sequence.finish_requested:
            # The final unloaded position has been saved. Stop proposals now.
            # The Owner performs and records the physical disposition in close().
            self.controller.disable()
        elif command.kind in ("disable", "end_episode", "discard"):
            self._fault(command.kind)
        elif command.kind == "target":
            self._check_validation_target(target=command.value)
            self.controller.set_target(command.value)
            # A scheduled setpoint changes no physical reference or grasp history.
            if sequence is None:
                self.last_success_tick = None
        elif command.kind == "rl_command":
            if self.rl_control is None:
                raise ValueError("RL Teacher session is unavailable")
            result = self.rl_control.request(command.value, row=row)
            if result is None and command.value == "mark_disturbance":
                self.event = "contact_change_recovery"
        elif command.kind == "student_mode":
            if command.value not in ("teacher", "shadow", "student") or (
                command.value != "teacher" and self.student is None
            ):
                raise ValueError("Invalid student mode or no loaded checkpoint")
            preserve_history = (
                self._causal_student and self.student_mode == "shadow" and command.value == "student"
            )
            self.student_mode = command.value
            self._shadow_error = None
            if self.student is not None and not preserve_history:
                self.student.reset("student_mode")
        elif command.kind == "student_episode":
            if self.student is not None:
                self.student.reset("student_episode")
        elif command.kind == "segment":
            if command.value not in (
                "stable_hold",
                "low_force_recovery",
                "high_force_recovery",
                "contact_change_recovery",
            ):
                raise ValueError("Unknown supported bench segment")
            self.segment_id += 1
            self.last_success_tick = None
            self.event = str(command.value)
        else:
            raise ValueError("Unsupported owner event")
        return True

    def _intent_metadata(self, intent):
        """Decode immutable mailbox metadata once; all live safety checks still run."""
        if self._metadata_intent is not intent or self._metadata_json != intent.metadata_json:
            value = json.loads(intent.metadata_json)
            self._metadata_intent, self._metadata_json, self._metadata_value = (
                intent,
                intent.metadata_json,
                value,
            )
        return self._metadata_value

    def _arm_intent(self, anchor, row):
        intent = self.arm_mailbox.latest()
        active = self.controller.phase not in (ControlPhase.DISABLED, ControlPhase.ARMED)
        required = self._hybrid_leader_required or (
            self.config.arm_intent_required and (active or self.mode == "TELEOP")
        )
        if intent is None:
            if required:
                raise RuntimeError("arm_intent_missing")
            return None
        if intent.epoch != self.epoch or not 0 <= anchor - intent.captured_ns <= intent.ttl_ns:
            raise RuntimeError("arm_intent_ttl_expired")
        if self._hybrid_leader_required:
            self._leader_inputs(intent)
        if row is not None:
            row.update(
                arm_command_version=intent.version,
                arm_command_timestamp_ns=intent.captured_ns,
                arm_command_ttl_ns=intent.ttl_ns,
                arm_intent=dict(intent.goals),
                arm_intent_metadata=copy.deepcopy(self._intent_metadata(intent)),
                arm_filtered_keys=[] if self.mode == "TELEOP" else ["gripper.pos"],
            )
        return intent

    def _leader_inputs(self, intent):
        """Extract the sampled leader evidence; mailbox versions are not sample sequences."""
        if intent is None or not self._hybrid_leader_required:
            return {}
        cached = self._leader_input_cache
        if (
            cached is not None
            and cached[0] is intent
            and cached[1] == intent.metadata_json
            and cached[2] == self.config.joint_names
        ):
            return dict(cached[3])
        metadata = self._intent_metadata(intent)
        if metadata.get("source") == "policy":
            expected = {f"{name}.pos" for name in self.config.joint_names}
            goals = dict(intent.goals)
            if set(goals) != expected:
                raise RuntimeError("hybrid_requires_complete_joint_intent")
            finite_number("policy_gripper_deg", goals["gripper.pos"])
            sequence = metadata.get("policy_sequence")
            if type(sequence) is not int or sequence < 0:
                raise RuntimeError("hybrid_requires_policy_sequence")
            values = {
                "policy_intent": PolicyGripperIntent(goals["gripper.pos"], sequence, intent.captured_ns)
            }
            self._leader_input_cache = (intent, intent.metadata_json, self.config.joint_names, dict(values))
            return values
        if not isinstance(metadata, dict) or not isinstance(metadata.get("raw_action_deg"), dict):
            raise RuntimeError("hybrid_requires_leader_metadata")
        expected = {f"{name}.pos" for name in self.config.joint_names}
        if set(dict(intent.goals)) != expected or set(metadata["raw_action_deg"]) != expected:
            raise RuntimeError("hybrid_requires_complete_joint_intent")
        for name in expected:
            finite_number(f"leader_raw_{name}", metadata["raw_action_deg"][name])
        values = {
            "leader_gripper_deg": dict(intent.goals).get("gripper.pos"),
            "leader_raw_gripper_deg": metadata.get("raw_action_deg", {}).get("gripper.pos"),
            "leader_sequence": metadata.get("leader_sequence"),
            "leader_captured_ns": intent.captured_ns,
        }
        finite_number("leader_gripper_deg", values["leader_gripper_deg"])
        finite_number("leader_raw_gripper_deg", values["leader_raw_gripper_deg"])
        if type(values["leader_sequence"]) is not int or values["leader_sequence"] < 0:
            raise RuntimeError("hybrid_requires_leader_sample_sequence")
        if metadata.get("leader_request_started_ns") != intent.captured_ns:
            raise RuntimeError("hybrid_leader_capture_mismatch")
        self._leader_input_cache = (intent, intent.metadata_json, self.config.joint_names, dict(values))
        return values

    def tick(self, *, communication_only=False, io_error=None):
        """Read fresh joints, select force once, propose, limit, submit, then publish evidence."""
        self._assert_owner()
        self.event = None
        self._parameter_update = None
        start = self.clock()
        # The scheduled wake-up may have had a full slot while the actual tick no longer does.
        # Re-enter only the monitored end of an already active, explicitly bounded grasp.
        if (
            not communication_only
            and io_error is None
            and not self._stop.is_set()
            and self._fv04 is not None
            and self.controller.phase == ControlPhase.FORCE_TRACK
            and self._fv04.terminal_boundary(start, start) is not None
        ):
            tail = self.wait_for_next_tick(start)
            if tail is None:
                return self.tick(communication_only=True, io_error="unconfirmed_terminal_watch")
            return tail
        dt = (
            1 / self.config.control_hz
            if self.last_tick_start is None
            else (start - self.last_tick_start) / 1e9
        )
        if not communication_only:
            self.last_tick_start = start
        row = {
            "tick_id": self.tick_id,
            "run_uid": getattr(self.trace, "run_uid", "test"),
            "segment_id": self.segment_id,
            "epoch": self.epoch,
            "mode": self.mode,
            "student_mode_before": self.student_mode,
            "phase_at_tick_start": str(self.controller.phase),
            "phase_before": str(self.controller.phase),
            "controller_id": self.controller.config.controller_id,
            "profile_id": self.controller.config.profile_id,
            "object_id": self.config.object_id,
            "contact_condition_id": self.config.contact_condition_id,
            "decision_anchor_ns": start,
            "dt_control_s": dt,
            "tick_start_ns": start,
            "deadline_miss": False,
            "feedback_valid": False,
            "teacher_active": False,
            "label_valid": False,
            "hybrid_transition": None,
            "contact_reference_candidate": None,
            "safety_override": False,
            "close_sign": self.controller.close_sign,
            "q_prev_sent_deg": self.last_sent,
            "q_measured_deg": None,
            "q_candidate_deg": None,
            "q_after_safety_deg": None,
            "q_sent_deg": None,
            "send_status": "none",
            "hardware_ack": "unknown",
            "send_start_ns": None,
            "send_end_ns": None,
            "dt_send_s": None,
            "prev_successful_tick_id": self.last_success_tick,
            "u_label_deg_s": None,
            "force_sequence": None,
            "force_hardware_sequence": None,
            "force_status": "unavailable",
            "force_valid": False,
            "force_max_age_ms": self.safety.config.force_max_age_ms,
            "joint_feedback_max_age_ms": self.safety.config.joint_feedback_max_age_ms,
            "force_timestamp_ns": None,
            "force_arrival_timestamp_ns": None,
            "force_left_N": None,
            "force_right_N": None,
            "force_mean_N": None,
            "force_target_requested_N": self.controller.config.force_target_N,
            "force_target_effective_N": None,
            "failure_reason": None,
            "clip_flags": [],
            "calibration_id": self.config.software_calibration_id,
            "filter_id": "none",
            "force_metric": "mean_normal",
            "target_source": "explicit_profile_or_event",
            "controller_algorithm": "ip",
            "main_frame_id": None,
            "arm_command_version": None,
            "mode_transition": False,
            "candidate_source": self.controller.config.controller_id,
            "submitted_action": {},
            "arm_intent": {},
            "arm_intent_metadata": {},
            "arm_filtered_keys": [],
            "arm_command_timestamp_ns": None,
            "arm_command_ttl_ns": None,
            "communication_only": communication_only,
            "intertick_receive_work_ns": getattr(self, "_intertick_receive_work_ns", 0),
            "command_feedback_mode": "cached" if self._cached_feedback else "legacy",
            "soft_deadline_ns": start + self._period_ns if self._cached_feedback else None,
            "hard_deadline_ns": start + 2 * self._period_ns if self._cached_feedback else None,
            "feedback_reused": {},
            "feedback_reuse_counts": {},
            "soft_deadline_miss": False,
            "soft_deadline_streak": self._late_tick_streak,
        }
        self._intertick_receive_work_ns = 0
        try:
            if isinstance(io_error, _NativeForceLimitError):
                raise io_error
            if io_error is not None:
                raise RuntimeError(io_error)
            if communication_only:
                if self.controller.phase != ControlPhase.FAULT:
                    self._check_force_peaks()
                return self._finish_tick(row, start, 1 / self.config.control_hz)
            reset_applied = False
            if self._stop.is_set():
                self._fault(self._priority_stop_reason or "user_stop")
            # Reset is an explicit owner event, accepted even while normal reads are blocked.
            # It only enters DISABLED; the following tick must reacquire valid inputs.
            if self.controller.phase == ControlPhase.FAULT:
                reset_applied = self._apply_event(start, 0.0)
                if reset_applied and self.controller.phase == ControlPhase.DISABLED:
                    row.update(
                        mode_transition=True,
                        epoch=self.epoch,
                        segment_id=self.segment_id,
                        prev_successful_tick_id=None,
                        q_prev_sent_deg=None,
                    )
            self.trace.check_health()
            self._check_validation_target()
            self.sensor._check_recorder_fault()
            if not self.sensor.is_connected:
                raise RuntimeError("force_sensor_disconnected")
            if self.controller.phase == ControlPhase.FAULT:
                row["safety_override"] = True
            elif reset_applied:
                # Reset is a masked ownership boundary. Fresh feedback is required next tick;
                # no old reference, long operator pause or second mailbox event can command here.
                pass
            else:
                request_deadline = start + (
                    2 * self._period_ns
                    if self._cached_feedback
                    else int(self.config.feedback_budget_ms * 1e6)
                )
                snapshot = self.device.read_joint_snapshot(
                    tuple(self.config.joint_names), deadline_ns=request_deadline
                )
                self.latest_joint_snapshot = snapshot
                anchor = self.clock()
                row["decision_anchor_ns"] = anchor
                feedback = snapshot.get("gripper")
                row.update(
                    q_measured_deg=feedback.position_deg,
                    feedback_valid=snapshot.is_valid,
                    joint_receive_timestamp_ns=feedback.receive_timestamp_ns,
                    joint_receive_sequence=feedback.receive_sequence,
                    feedback_sequence=feedback.receive_sequence,
                    feedback_received_ns=feedback.receive_timestamp_ns,
                    feedback_age_ns=None
                    if feedback.receive_timestamp_ns is None
                    else anchor - feedback.receive_timestamp_ns,
                    feedback_time_source=feedback.time_source,
                    joint_age_ns=None
                    if feedback.receive_timestamp_ns is None
                    else anchor - feedback.receive_timestamp_ns,
                    joint_time_source=feedback.time_source,
                    joint_error=feedback.error,
                    joint_snapshot=snapshot.as_dict(),
                )
                if not snapshot.is_valid or feedback.position_deg is None:
                    raise RuntimeError("invalid_joint_feedback")
                if {item.name for item in snapshot.joints} != set(self.config.joint_names) or len(
                    snapshot.joints
                ) != len(self.config.joint_names):
                    raise RuntimeError("joint_feedback_names_mismatch")
                if (
                    snapshot.deadline_ns != request_deadline
                    or snapshot.completed_ns > request_deadline
                    or anchor > request_deadline
                ):
                    raise RuntimeError("joint_feedback_deadline")
                # A reused receive sequence is not new evidence even if a cache accessor reports now.
                if (
                    not self._cached_feedback
                    and self._last_feedback_sequence is not None
                    and (
                        feedback.receive_sequence is None
                        or feedback.receive_sequence <= self._last_feedback_sequence
                        or feedback.receive_timestamp_ns < self._last_feedback_receive_ns
                    )
                ):
                    raise RuntimeError("joint_feedback_not_updated")
                self._last_feedback_sequence = feedback.receive_sequence
                self._last_feedback_receive_ns = feedback.receive_timestamp_ns
                for joint in snapshot.joints:
                    finite_number("position_deg", joint.position_deg)
                    if (
                        type(joint.receive_timestamp_ns) is not int
                        or type(joint.receive_sequence) is not int
                        or joint.receive_sequence < 0
                        or not 0
                        <= anchor - joint.receive_timestamp_ns
                        <= self.safety.config.joint_feedback_max_age_ms * 1e6
                    ):
                        raise RuntimeError(f"invalid_joint_receive_evidence:{joint.name}")
                    previous = self._joint_evidence.get(joint.name)
                    identity = (
                        joint.receive_timestamp_ns,
                        joint.position_deg,
                        joint.is_valid,
                        joint.time_source,
                        joint.error,
                    )
                    if previous and (
                        joint.receive_sequence < previous[0]
                        or joint.receive_timestamp_ns < previous[1]
                        or (joint.receive_sequence == previous[0] and identity != previous[1:])
                        or (not self._cached_feedback and joint.receive_sequence == previous[0])
                    ):
                        raise RuntimeError(f"joint_feedback_not_updated:{joint.name}")
                    row["feedback_reused"][joint.name] = bool(
                        previous and joint.receive_sequence == previous[0]
                    )
                    counts = getattr(self, "_feedback_reuse_counts", {})
                    counts[joint.name] = (
                        counts.get(joint.name, 0) + 1 if row["feedback_reused"][joint.name] else 0
                    )
                    self._feedback_reuse_counts = counts
                    row["feedback_reuse_counts"][joint.name] = counts[joint.name]
                    self._joint_evidence[joint.name] = (joint.receive_sequence, *identity)
                sample = self.sensor.read_latest_before(
                    anchor,
                    max_age_ms=self.safety.config.force_max_age_ms,
                    minimum_sequence=getattr(self.trace, "start_sequence", 0),
                )
                if sample.sequence < getattr(self.trace, "start_sequence", 0):
                    raise RuntimeError("force_sample_precedes_recording_subscription")
                force = ForceObservation(
                    sample.values[self.config.left_feature],
                    sample.values[self.config.right_feature],
                    sample.timestamp_ns,
                    sample.arrival_timestamp_ns,
                    sample.sequence,
                    sample.is_valid,
                    sample.status,
                    calibration_id=self.config.software_calibration_id,
                )
                row.update(
                    force_sequence=sample.sequence,
                    force_hardware_sequence=sample.hardware_sequence,
                    force_timestamp_ns=sample.timestamp_ns,
                    force_arrival_timestamp_ns=sample.arrival_timestamp_ns,
                    force_age_ns=anchor - sample.timestamp_ns,
                    force_left_N=force.left_N,
                    force_right_N=force.right_N,
                    force_mean_N=force.mean_N,
                    force_valid=sample.is_valid,
                    force_status=sample.status,
                )
                self._check_force_peaks()
                if self.contact_probe is not None:
                    self.contact_probe.guard_unloading_angle(feedback.position_deg, self.safety.config)
                changed = self._apply_event(anchor, feedback.position_deg, force, row=row)
                row["phase_before"] = str(self.controller.phase)
                if changed and self.event == "start" and self._startup_performed:
                    # Startup may outlast a leader publication. Its later cache entry
                    # must be tested against completion time, never the old anchor.
                    anchor = self.clock()
                    # Keep the original receive evidence; its derived ages must
                    # use this same final anchor rather than the pre-start time.
                    row.update(
                        decision_anchor_ns=anchor,
                        feedback_age_ns=anchor - row["feedback_received_ns"],
                        joint_age_ns=anchor - row["joint_receive_timestamp_ns"],
                        force_age_ns=anchor - row["force_timestamp_ns"],
                    )
                intent = self._arm_intent(anchor, row)
                if self.mode == "HANDOVER_PENDING" and intent is not None:
                    leader_gripper = dict(intent.goals).get("gripper.pos")
                    if (
                        intent.captured_ns >= self._handover_after_ns
                        and leader_gripper is not None
                        and abs(leader_gripper - feedback.position_deg) <= self.config.handover_tolerance_deg
                    ):
                        self.mode = "TELEOP"
                        self.last_sent = self.last_success_tick = self.last_send_start = None
                        self.safety.reset_motion_reference()
                        row["arm_filtered_keys"] = []
                        self.event = "teleop_synchronized"
                        changed = True
                row["mode_transition"] = changed
                row.update(epoch=self.epoch, segment_id=self.segment_id, mode=self.mode)
                row["prev_successful_tick_id"] = self.last_success_tick
                if changed and self.event == "start" and self._startup_performed:
                    row.update(
                        q_prev_sent_deg=self.last_sent,
                        force_target_effective_N=self.controller.config.force_target_N,
                        startup_evidence=getattr(self.device, "startup_receipt", None),
                    )
                    return self._finish_tick(row, start, dt, startup=True)
                q_prev = self.last_sent if self.last_sent is not None else feedback.position_deg
                row["q_prev_sent_deg"] = q_prev
                inputs = ControlInputs(
                    anchor,
                    dt,
                    feedback.position_deg,
                    q_prev,
                    force,
                    feedback.receive_timestamp_ns,
                    feedback.receive_sequence,
                    snapshot.is_valid,
                    **self._leader_inputs(intent),
                )
                if self.rl_control is not None and self.controller.phase in (
                    ControlPhase.APPROACH,
                    ControlPhase.FORCE_TRACK,
                ):
                    self.rl_control.before_proposal(self, anchor, force)
                    if self.rl_control.has_student:
                        self.student_mode = (
                            "student" if self.rl_control.stage == "evaluate_student" else "teacher"
                        )
                if self.mode == "TELEOP":
                    self.controller.reset_feedback_extensions()
                if self._fv04 is not None and getattr(self._fv04, "cycle", None) is not None:
                    self._fv04.advance_target(self, anchor)
                proposal = self.controller.propose(
                    inputs, force_feedback=self.student is None or self.student_mode != "student"
                )
                probing = self.contact_probe is not None and self.contact_probe.locked
                if probing and proposal.failure_reason is None:
                    proposal = self.contact_probe.propose(self, inputs, proposal, row)
                if self.mode == "TELEOP":
                    if intent is None or "gripper.pos" not in dict(intent.goals):
                        raise RuntimeError("teleop_requires_fresh_gripper_intent")
                    q_teleop = dict(intent.goals)["gripper.pos"]
                    proposal = replace(
                        proposal,
                        command_enabled=True,
                        q_candidate_deg=q_teleop,
                        u_raw_deg_s=self.controller.close_sign * (q_teleop - q_prev) / dt,
                        delta_raw_deg=self.controller.close_sign * (q_teleop - q_prev),
                        delta_i_deg=0.0,
                        delta_p_deg=0.0,
                        delta_contact_deg=0.0,
                        delta_setpoint_deg=0.0,
                        p_force_N=None,
                        p_filter_active=False,
                        setpoint_reference_N=None,
                        teacher_feedback_active=False,
                        tracking_tag="teleop",
                    )
                row.update(
                    q_candidate_deg=proposal.q_candidate_deg,
                    force_target_requested_N=proposal.target_N,
                    force_target_effective_N=proposal.target_N,
                    target_version=proposal.target_version,
                    teacher_active=proposal.command_enabled
                    and self.mode != "TELEOP"
                    and proposal.next_phase not in (ControlPhase.FOLLOW, ControlPhase.FOLLOW_WAIT_CLEAR)
                    and proposal.feedback_stage not in (FeedbackStage.PRE_CONTACT, FeedbackStage.RESET),
                    error_N=proposal.error_N,
                    delta_i_deg=proposal.delta_i_deg,
                    delta_p_deg=proposal.delta_p_deg,
                    delta_contact_deg=proposal.delta_contact_deg,
                    delta_setpoint_deg=proposal.delta_setpoint_deg,
                    p_force_N=proposal.p_force_N,
                    p_filter_active=proposal.p_filter_active,
                    setpoint_reference_N=proposal.setpoint_reference_N,
                    delta_raw_deg=proposal.delta_raw_deg,
                    u_raw_deg_s=proposal.u_raw_deg_s,
                    tracking_tag=proposal.tracking_tag,
                    transition=proposal.transition,
                    phase_before=str(proposal.phase),
                    contact_alignment_before=self.controller.contact_alignment_pending,
                    contact_reference_candidate=None
                    if proposal.contact_reference is None
                    else asdict(proposal.contact_reference),
                )
                if proposal.feedback_stage is not None and self.mode != "TELEOP":
                    row.update(
                        handoff_contract=HANDOFF_CONTRACT,
                        feedback_stage=str(proposal.feedback_stage),
                        delta_student_deg=proposal.delta_student_deg,
                    )
                if probing:
                    row.update(
                        teacher_active=False,
                        gripper_action_source="contact_probe",
                        candidate_source="operator_contact_probe",
                        controller_algorithm="contact_probe",
                    )
                else:
                    proposal = self._select_gripper_candidate(row, proposal)
                if self.controller.hybrid_active:
                    row["arm_filtered_keys"] = (
                        []
                        if proposal.next_phase in (ControlPhase.FOLLOW, ControlPhase.FOLLOW_WAIT_CLEAR)
                        else ["gripper.pos"]
                    )
                decision = self.safety.apply(inputs, proposal, now_ns=self.clock())
                row.update(
                    q_after_safety_deg=decision.q_after_safety_deg,
                    u_limited_deg_s=decision.u_limited_deg_s,
                    clip_flags=list(decision.clip_flags),
                    safety_override=decision.safety_override,
                    i_blocked=decision.i_blocked,
                    blocked_direction=decision.blocked_direction,
                )
                if decision.fault_reason or proposal.failure_reason:
                    if self.rl_control is not None and decision.fault_reason:
                        row["rl_safety_rejection"] = decision.fault_reason
                    self._fault(decision.fault_reason or proposal.failure_reason)
                elif probing and (
                    decision.safety_override
                    or decision.clip_flags
                    or not math.isclose(
                        decision.q_after_safety_deg, proposal.q_candidate_deg, rel_tol=0, abs_tol=1e-10
                    )
                ):
                    self._fault("probe_reference_blocked_by_safety")
                elif self.rl_control is not None and self.rl_control.finished:
                    # Keep the final observation for Replay without submitting another action.
                    row["teacher_active"] = False
                elif proposal.command_enabled:
                    self._submit_proposal(
                        row, inputs, proposal, decision, snapshot, intent, probing=probing, changed=changed
                    )
                else:
                    self.controller.commit(proposal, software_success=False)
        except Exception as exc:
            if row["send_status"] == "unknown" and row["send_end_ns"] is None:
                row["send_end_ns"] = self.clock()
                row["adapter_return_ns"] = row["send_end_ns"]
                if isinstance(exc, SubmissionExpiredError):
                    row.update(send_status="not_attempted", submission_deadline_miss=True)
            if isinstance(exc, _NativeForceLimitError):
                self._rl_fault_sample = exc.sample
            row["failure_reason"] = repr(exc)
            self._fault(str(exc))
        finally:
            self._active_decision_deadline_ns = None
        return self._finish_tick(row, start, dt)

    def _submit_proposal(self, row, inputs, proposal, decision, snapshot, intent, *, probing, changed):
        """Guard the frozen inputs and record actual submission before changing any reference."""
        dt, q_prev = inputs.dt_control_s, inputs.q_prev_sent_deg
        tick_deadline = row["tick_start_ns"] + (
            2 * self._period_ns if self._cached_feedback else int(self.config.tick_deadline_ms * 1e6)
        )
        if self._stop.is_set():
            return self._fault(self._priority_stop_reason or "user_stop_before_send")
        if self.clock() >= tick_deadline:
            return self._fault("tick_deadline_before_send")
        self.trace.check_health()
        self._check_validation_target()
        self._check_force_peaks()
        age_check = self.safety.check_inputs(inputs, now_ns=self.clock())
        if age_check is not None:
            return self._fault(age_check.fault_reason)
        if self._stop.is_set():
            return self._fault(self._priority_stop_reason or "user_stop_before_send")
        if self.clock() >= tick_deadline:
            return self._fault("stop_or_tick_deadline_at_submission")

        # An exception after entering an adapter may have followed a real send.
        # Until its receipt returns, execution is unknown and last-sent cannot advance.
        goals = (
            {}
            if intent is None
            else {name.removesuffix(".pos"): value for name, value in intent.goals if name != "gripper.pos"}
        )
        goals["gripper"] = decision.q_after_safety_deg
        if intent is not None and not 0 <= self.clock() - intent.captured_ns <= intent.ttl_ns:
            raise RuntimeError("arm_intent_expired_before_send")
        submission_ns = self.clock()
        probe_deadline = row["probe"]["send_by_ns"] if probing else None
        if probe_deadline is not None and submission_ns >= probe_deadline:
            raise RuntimeError("probe_registered_deadline_before_send")
        if not 0 <= submission_ns - inputs.now_ns <= self.safety.config.decision_max_age_ms * 1e6:
            raise RuntimeError("decision_expired")
        if not 0 <= submission_ns - inputs.force.timestamp_ns <= self.safety.config.force_max_age_ms * 1e6:
            raise RuntimeError("stale_force")
        if any(
            not 0
            <= submission_ns - item.receive_timestamp_ns
            <= self.safety.config.joint_feedback_max_age_ms * 1e6
            for item in snapshot.joints
        ):
            raise RuntimeError("joint_feedback_expired_before_send")
        send_deadline_ns = self._submission_deadline(tick_deadline, inputs, snapshot, intent, probe_deadline)
        if self._fv04 is not None:
            send_deadline_ns = min(send_deadline_ns, self._fv04.deadline_ns)
        if self.opening_guard is not None:
            self.opening_guard.before_send(inputs, proposal, decision, inputs.joint_received_ns)
            if self.opening_guard.end_ns is not None:
                send_deadline_ns = min(send_deadline_ns, self.opening_guard.end_ns)
            row["opening_return_confirmations"] = self.opening_guard.confirmed
            row["opening_last_native"] = self.opening_guard.next_seq - 1
            if self.opening_guard.reached:
                row["opening_observed_endpoint"] = True
                self.request_stop("fv04_open_position_reached")
                return self._fault(self._priority_stop_reason or "return_stop_requested")
        if self.gripper_sequence is not None:
            self.gripper_sequence.before_send(row, inputs, proposal, decision)
        row["effective_send_deadline_ns"] = send_deadline_ns
        self._active_decision_deadline_ns = send_deadline_ns
        call_ns = self.clock()
        if call_ns >= send_deadline_ns:
            row["send_status"] = "not_attempted"
            row["submission_deadline_miss"] = True
            if intent is not None and call_ns >= intent.captured_ns + intent.ttl_ns:
                raise TimeoutError("arm_intent_ttl_expired")
            raise TimeoutError("submission_deadline_before_adapter")
        if self._fv04 is not None:
            self._fv04.before_write(row, self.clock())
        if self.opening_guard is not None:
            self.opening_guard.guard_wire(self.clock())
        row.update(send_status="unknown", send_start_ns=call_ns, adapter_call_ns=call_ns)
        if tuple(self.config.joint_names) == ("gripper",):
            receipt = self.device.send_gripper_position(
                decision.q_after_safety_deg,
                feedback_snapshot=snapshot,
                deadline_ns=send_deadline_ns,
            )
        else:
            receipt = self.device.send_joint_positions_partial(
                goals, feedback_snapshot=snapshot, deadline_ns=send_deadline_ns
            )
        row["adapter_return_ns"] = self.clock()
        result = self._record_send_receipt(row, goals, receipt)
        success = receipt.all_submitted and result.submitted_deg is not None
        if success:
            finite_number("submitted_deg", result.submitted_deg)
        row.update(
            send_status="submitted" if success else row["send_status"],
            q_sent_deg=result.submitted_deg if success else None,
            delta_final_deg=None
            if not success
            else self.controller.close_sign * (result.submitted_deg - q_prev),
            command_lead_deg=None
            if not success
            else self.controller.close_sign * (result.submitted_deg - inputs.q_measured_deg),
            dt_send_s=None
            if self.last_send_start is None
            else (receipt.send_start_ns - self.last_send_start) / 1e9,
        )
        if self.opening_guard is not None and success:
            self.opening_guard.check_receipt(q_prev, result.submitted_deg)
        if self.gripper_sequence is not None and success and proposal.phase == ControlPhase.POSITION_HOLD:
            self.gripper_sequence.stroke.check_receipt(q_prev, result.submitted_deg)
        if probing and success:
            self.contact_probe.check_receipt(row, result)
        fault = self._submission_fault(row, success, dt)
        if fault is not None:
            return self._fault(fault)

        if self._fv04 is not None:
            self._fv04.after_write(row)
        row["u_label_deg_s"] = self.controller.close_sign * (result.submitted_deg - q_prev) / dt
        row["label_valid"] = (
            self.last_success_tick is not None
            and not changed
            and not decision.safety_override
            and proposal.phase == ControlPhase.FORCE_TRACK
            and proposal.next_phase == ControlPhase.FORCE_TRACK
            and proposal.delta_contact_deg == 0
            and self.mode != "TELEOP"
            and row["gripper_action_source"] not in ("student", "force_rl", "fixed_ip", "adaptive_ip")
        )
        if result.clipped_deg != decision.q_after_safety_deg:
            row["clip_flags"].append("driver_clip")
        self.last_sent, self.last_success_tick = result.submitted_deg, self.tick_id
        self.last_send_start = receipt.send_start_ns
        if self.mode != "TELEOP":
            self.controller.commit(
                proposal,
                q_sent_deg=result.submitted_deg,
                software_success=True,
                safety_override=decision.safety_override,
                q_accepted_deg=result.clipped_deg,
                i_blocked=decision.i_blocked,
            )
            if self.controller.hybrid_active and proposal.transition is not None:
                row["mode_transition"] = True
                row["label_valid"] = False
                row["hybrid_transition"] = proposal.transition
        self.safety.commit(q_prev, result.submitted_deg, dt, software_success=True)

    def _submission_deadline(self, tick_deadline, inputs, snapshot, intent, probe_deadline):
        """Carry the earliest frozen input expiry through every motion adapter."""
        limits = self.safety.config
        deadline = min(
            tick_deadline,
            inputs.now_ns + int(limits.decision_max_age_ms * 1e6),
            inputs.force.timestamp_ns + int(limits.force_max_age_ms * 1e6),
            min(joint.receive_timestamp_ns for joint in snapshot.joints)
            + int(limits.joint_feedback_max_age_ms * 1e6),
        )
        if intent is not None:
            deadline = min(deadline, intent.captured_ns + intent.ttl_ns)
        return deadline if probe_deadline is None else min(deadline, probe_deadline)

    def _submission_fault(self, row, success, dt):
        """A position write can be real evidence but too late to advance the next reference."""
        deadline = row["effective_send_deadline_ns"]
        timing_ok = all(valid_write_timing(item, deadline, fault=False) for item in row["per_joint_results"])
        now = row["commit_check_ns"] = self.clock()
        expired = row["submission_deadline_miss"] = max(row["send_end_ns"], now) >= deadline
        if self._stop.is_set():
            return self._priority_stop_reason or "user_stop"
        if failure := getattr(self.device, "failure", None):
            return failure
        if not success:
            if expired and row["send_status"] == "not_attempted":
                return "submission_deadline_before_write"
            return "send_failed_or_unknown"
        if expired:
            return "submission_deadline_after_send"
        if not timing_ok:
            return "write_deadline_or_timing"
        if not 0 < dt <= self.safety.config.max_dt_s:
            return "dt_out_of_budget"
        if (
            self._cached_feedback
            and self._late_tick_streak >= 2
            and now > row["tick_start_ns"] + self._period_ns
        ):
            row.update(soft_deadline_miss=True, soft_deadline_streak=self._late_tick_streak + 1)
            return "consecutive_soft_deadline_misses"
        return None

    def _record_send_receipt(self, row, goals, receipt: SendReceipt) -> JointSendResult:
        """Keep the complete receipt even when a later check rejects a joint."""
        row.update(
            send_start_ns=receipt.send_start_ns,
            send_end_ns=receipt.send_end_ns,
            per_joint_results=[vars(item).copy() for item in receipt.results],
        )
        if {item.name for item in receipt.results} != set(goals) or len(receipt.results) != len(goals):
            raise RuntimeError("partial_receipt_names_mismatch")
        if all(item.status == "not_attempted" for item in receipt.results):
            row["send_status"] = "not_attempted"
        for item in receipt.results:
            finite_number("candidate_deg", item.candidate_deg)
            finite_number("clipped_deg", item.clipped_deg)
            if item.candidate_deg != goals[item.name]:
                raise RuntimeError("partial_receipt_candidate_mismatch")
            if item.status == "success":
                finite_number("submitted_deg", item.submitted_deg)
                row["submitted_action"][f"{item.name}.pos"] = item.submitted_deg
                self.last_submitted[item.name] = item.submitted_deg
                if item.name != "gripper" and item.clipped_deg != item.candidate_deg:
                    row["clip_flags"].append(f"driver_clip:{item.name}")
        return receipt.get("gripper")

    def _select_gripper_candidate(self, row, proposal):
        """Observe contact entry and let Student act only on a force feedback decision."""
        if not proposal.command_enabled:
            return proposal
        source = "teacher"
        if self.mode == "TELEOP" or proposal.next_phase in (
            ControlPhase.FOLLOW,
            ControlPhase.FOLLOW_WAIT_CLEAR,
        ):
            source = row.get("arm_intent_metadata", {}).get("source", "teleop")
        elif proposal.phase != ControlPhase.FORCE_TRACK or self.controller.contact_alignment_pending:
            source = "transition" if proposal.next_phase == ControlPhase.FORCE_TRACK else "teacher"
        row["gripper_action_source"] = source
        if self._fv04 is not None:
            self._fv04.check(row, proposal, self)
            if not self._fv04.learned:
                return self._fv04.propose(row, proposal)
        if self.rl_control is not None:
            aligned = (
                source == "teacher"
                and proposal.phase == proposal.next_phase == ControlPhase.FORCE_TRACK
                and not self.controller.contact_alignment_pending
                and proposal.delta_contact_deg == 0
            )
            proposal = self.rl_control.propose(row, proposal, aligned)
            if self.rl_control.stage != "evaluate_student":
                return proposal
        if self.student is None or self.student_mode == "teacher":
            return proposal
        from lerobot.force_student.data import student_decision

        row.update(
            phase_after=str(proposal.next_phase),
            event=self.event,
            contact_force_threshold_N=self.controller.config.contact_force_threshold_N,
        )
        holding = student_decision(row)
        if not self._causal_student and not holding:
            return proposal
        if self._shadow_error is not None and self.student_mode == "shadow":
            return proposal
        try:
            if self._causal_student:
                row["student_observation"] = self.student.observe(row, owner=self)
                if not holding:
                    return proposal
            if self.student_mode == "student":
                row["gripper_action_source"] = "student"
                row["candidate_source"] = "force_student"
                row["teacher_active"] = False
            suggestion = self.student.predict(row) if self._causal_student else self.student.step(row)
        except Exception as exc:
            row["student_error"] = f"{type(exc).__name__}: {exc}"
            if self.student_mode == "student":
                row.update(
                    controller_algorithm="student",
                    q_candidate_deg=None,
                    u_raw_deg_s=None,
                    delta_raw_deg=None,
                    delta_i_deg=None,
                    delta_p_deg=None,
                )
                raise
            self._shadow_error = row["student_error"]
            self.student.reset("inference_error")
            return proposal
        row["student_prediction"] = suggestion
        if self.student_mode == "shadow":
            return proposal
        rate = suggestion["rate_deg_s"]
        dt = proposal.inputs.dt_control_s
        if self._fv04 is not None:
            # The feedback action is already a displacement. Only Safety needs its rate equivalent.
            delta = suggestion["delta_close_deg"]
            candidate = proposal.inputs.q_prev_sent_deg + self.controller.close_sign * delta
            if suggestion["unit"] != "delta_deg_per_decision" or candidate != suggestion["candidate_deg"]:
                raise ValueError("Feedback action convention changed")
        elif self.rl_control is not None and self.rl_control.stage == "evaluate_student":
            limit = self.rl_control.settings.proposal_limit_deg_s
            delta = min(limit, max(-limit, rate)) * self.rl_control.learned_period(proposal.inputs)
            rate = delta / dt
            candidate = proposal.inputs.q_prev_sent_deg + self.controller.close_sign * delta
        else:
            delta = rate * dt
            candidate = suggestion["candidate_deg"]
        row.update(
            q_candidate_deg=candidate,
            u_raw_deg_s=rate,
            delta_raw_deg=delta,
            delta_student_deg=delta,
            delta_i_deg=0.0,
            delta_p_deg=0.0,
            delta_setpoint_deg=0.0,
            p_force_N=None,
            p_filter_active=False,
            setpoint_reference_N=None,
            tracking_tag="student",
            controller_algorithm="student",
        )
        return replace(
            proposal,
            q_candidate_deg=candidate,
            u_raw_deg_s=rate,
            delta_raw_deg=delta,
            delta_student_deg=delta,
            delta_i_deg=0.0,
            delta_p_deg=0.0,
            delta_setpoint_deg=0.0,
            p_force_N=None,
            p_filter_active=False,
            setpoint_reference_N=None,
            teacher_feedback_active=False,
            tracking_tag="student",
        )

    def _finish_tick(self, row, start, dt, *, startup=False):
        """Publish every transition and retain failed/disabled evidence."""
        if self.rl_control is not None and not startup and self.controller.phase != ControlPhase.FAULT:
            try:
                self._check_force_peaks()
            except Exception as exc:
                if isinstance(exc, _NativeForceLimitError):
                    self._rl_fault_sample = exc.sample
                self._fault(str(exc))
        elapsed = (self.clock() - start) / 1e9
        if (
            self._cached_feedback
            and not startup
            and not row.get("communication_only")
            and row.get("send_status") == "submitted"
            and self.controller.phase != ControlPhase.FAULT
        ):
            row["soft_deadline_miss"] = self.clock() > start + self._period_ns
            self._late_tick_streak = self._late_tick_streak + 1 if row["soft_deadline_miss"] else 0
            row["soft_deadline_streak"] = self._late_tick_streak
            if self._late_tick_streak >= 3 and row.get("send_status") == "submitted":
                self._fault("consecutive_soft_deadline_misses")
        row["loop_elapsed_s"] = elapsed
        row["deadline_miss"] = not startup and (
            (
                elapsed * 1e9 > 2 * self._period_ns
                if self._cached_feedback
                else elapsed * 1000 > self.config.tick_deadline_ms
            )
            or dt > self.safety.config.max_dt_s
        )
        if row["deadline_miss"] and (
            self.controller.phase not in (ControlPhase.DISABLED, ControlPhase.FAULT) or self.mode == "TELEOP"
        ):
            self._fault("tick_deadline_after_send")
        if self.controller.phase == ControlPhase.FAULT:
            row["label_valid"] = False
            row["safety_override"] = True
            row["failure_reason"] = row["failure_reason"] or self.controller.fault_reason
        row.update(
            phase=str(self.controller.phase),
            student_mode=self.student_mode,
            mode=self.mode,
            event=self.event,
            command_version=self.command_version,
            fault_disposition=self._fault_disposition,
            parameter_update=self._parameter_update,
            hold_target_deg=self.controller.hold_target_deg,
            hold_speed_deg_s=self.controller.hold_speed_deg_s,
            contact_alignment_pending=self.controller.contact_alignment_pending,
            hybrid_state=str(self.controller.phase) if self.controller.hybrid_active else None,
            contact_reference=None
            if self.controller.contact_reference is None
            else asdict(self.controller.contact_reference),
            gripper_follow_speed_deg_s=self.controller.config.gripper_follow_speed_deg_s,
            contact_force_threshold_N=self.controller.config.contact_force_threshold_N,
            control_reference_reset_ns=self.last_tick_start
            if self.event in ("start", "resume", "approach", "position")
            else None,
            event_timestamp_ns=row["decision_anchor_ns"] if self.event else None,
            event_kind="reference_change"
            if self.event == "target"
            else (
                "segment_annotation"
                if self.event
                in ("stable_hold", "low_force_recovery", "high_force_recovery", "contact_change_recovery")
                else self.event
            ),
        )
        if self.student is not None:
            if not self._causal_student and (
                row.get("student_prediction") is None or row["phase"] != "FORCE_TRACK"
            ):
                self.student.reset(row["phase"] if not row.get("student_error") else "inference_error")
            row["student_shadow_error"] = self._shadow_error
        row["action_sources"] = {
            name: row.get("gripper_action_source")
            if name == "gripper.pos"
            else row.get("arm_intent_metadata", {}).get("source", "teleop")
            for name in row["submitted_action"]
        }
        if hasattr(self.device, "take_io_evidence"):
            row["device_io_evidence"] = self.device.take_io_evidence()
            if not row["device_io_evidence"]["complete"]:
                self._fault("device_io_evidence_incomplete")
                row.update(
                    phase=str(ControlPhase.FAULT),
                    label_valid=False,
                    safety_override=True,
                    failure_reason="device_io_evidence_incomplete",
                    fault_disposition=self._fault_disposition,
                )
        if self.contact_probe is not None:
            self.contact_probe.finish(row)
        row.update(annotate_capture(row))
        previous = self.latest_row
        if (
            previous is not None
            and previous.get("epoch") == row["epoch"]
            and previous.get("phase") == row["phase"] == "FORCE_TRACK"
            and previous.get("contact_estimate_valid")
            and row["contact_estimate_valid"]
            and previous["contact_estimate"] != row["contact_estimate"]
        ):
            row["contact_event"] = (
                "contact_lost" if row["contact_estimate"] == "no_contact" else "contact_restored"
            )
        rl_messages = []
        if self.rl_control is not None:
            sample = self._rl_fault_sample
            if sample is not None:
                row["rl_native_fault"] = {
                    "sequence": sample.sequence,
                    "source_ns": sample.timestamp_ns,
                    "arrival_ns": sample.arrival_timestamp_ns,
                }
            try:
                rl_messages = self.rl_control.finish_tick(
                    row, self.clock(), self._rl_fault_time, self._rl_fault_reason
                )
            except Exception as exc:
                self._fault(f"rl_evidence_error: {exc}")
                row.update(
                    phase=str(ControlPhase.FAULT),
                    label_valid=False,
                    safety_override=True,
                    failure_reason=self.controller.fault_reason,
                    fault_disposition=self._fault_disposition,
                )
            row["rl_cycle_ns"] = self.clock() - start
        if self._fv04 is not None and self._fv04_stop_request_ns is not None:
            row["fv04_stop_request_ns"] = self._fv04_stop_request_ns
            row["fv04_first_stop_cause"] = self._priority_stop_reason or "user_stop"
        if self._fv04 is not None and self._fv04.terminal_watch is not None:
            row["fv04_terminal_watch"] = self._fv04.terminal_watch.copy()
        if self._fv04 is not None and self._fv04.native_fault is not None:
            row["fv04_first_native_failure"] = self._fv04.native_fault.copy()
        if self._causal_student or self._fv04 is not None:
            active = self._fv04 if self._fv04 is not None else self.student
            try:
                active.finish(row)
            except Exception as exc:
                row["student_error"] = f"finish: {type(exc).__name__}: {exc}"
                if self.student_mode == "student" or self._fv04 is not None:
                    self._fault("student_finish_error")
                    row.update(
                        phase=str(ControlPhase.FAULT),
                        label_valid=False,
                        safety_override=True,
                        failure_reason=self.controller.fault_reason,
                        fault_disposition=self._fault_disposition,
                    )
                    row.update(annotate_capture(row))
                else:
                    self._shadow_error = row["student_error"]
                    row["student_shadow_error"] = self._shadow_error
                active.reset("finish_error")
        if not self.trace.submit(row):
            self._fault("control_trace_incomplete")
            # Consumers must never bind a frame to an unpersistable successful-looking tick.
            row.update(
                phase=str(ControlPhase.FAULT),
                label_valid=False,
                safety_override=True,
                failure_reason="control_trace_incomplete",
                fault_disposition=self._fault_disposition,
            )
            row.update(annotate_capture(row))
        else:
            for kind, value in rl_messages:
                try:
                    self.rl_control.learner.submit(kind, value)
                except Exception as exc:
                    self._fault(f"rl_learner_transport: {exc}")
                    row = {
                        **row,
                        "phase": str(ControlPhase.FAULT),
                        "label_valid": False,
                        "safety_override": True,
                        "failure_reason": self.controller.fault_reason,
                        "fault_disposition": self._fault_disposition,
                    }
                    break
        if self._fv04 is not None and row["phase"] == "FAULT":
            self._fv04.reset("final_fault")
        elif self._causal_student and row["phase"] == "FAULT":
            self.student.reset("final_fault")
        self.latest_row = row
        self.tick_id += 1
        return row

    def _guard_fv04_watch(self, now, end):
        """No new command. Retain live authority, trace, sensor, joint age and peak checks."""
        self._check_force_peaks()
        active = self._fv04
        if now < end:
            active.guard_live(now)
        elif (
            active.ended
            or not active.permission
            or not active.permission.allowed
            or active.consumed != active.permission
            or active.context.stamp.valid_until_ns < end
        ):
            raise RuntimeError("withdrawn_terminal_authority")
        rx = (self.latest_row or {}).get("feedback_received_ns")
        if type(rx) is not int or not 0 <= now - rx <= self.safety.config.joint_feedback_max_age_ms * 1e6:
            raise RuntimeError("stale_terminal_joint")
        self.trace.check_health()
        self.sensor._check_recorder_fault()
        sample = self.sensor.read_latest_before(
            self.clock(),
            max_age_ms=self.safety.config.force_max_age_ms,
            minimum_sequence=getattr(self.trace, "start_sequence", 0),
        )
        if not sample.is_valid:
            raise RuntimeError("invalid_terminal_force")

    def wait_for_next_tick(self, deadline_ns, *, shutdown=None, on_service=None):
        """Service RX and safety on the same owner during the absolute-period wait."""
        self._assert_owner()
        scheduled_ns = deadline_ns
        watch = None
        if self._fv04 is not None and self.controller.phase == ControlPhase.FORCE_TRACK:
            watch = self._fv04.terminal_boundary(deadline_ns, self.clock())
            if watch is not None:
                deadline_ns = watch
        while self.clock() < deadline_ns and not (shutdown is not None and shutdown.is_set()):
            started = self.clock()
            try:
                if self.controller.phase != ControlPhase.FAULT:
                    if watch is not None:
                        self._guard_fv04_watch(started, watch)
                    else:
                        self._check_force_peaks()
                    service = getattr(self.device, "service_pending_io", None)
                    if service is not None:
                        service()
            except Exception as exc:
                if watch is not None:
                    self._fv04.terminal_watch.update(terminal_error=str(exc), terminal_error_ns=self.clock())
                self._intertick_receive_work_ns = (
                    getattr(self, "_intertick_receive_work_ns", 0) + self.clock() - started
                )
                return self.tick(
                    communication_only=True,
                    io_error=exc
                    if isinstance(exc, _NativeForceLimitError)
                    else f"intertick_io: {type(exc).__name__}: {exc}",
                )
            self._intertick_receive_work_ns = (
                getattr(self, "_intertick_receive_work_ns", 0) + self.clock() - started
            )
            if on_service is not None:
                on_service()
            # The bounded gripper has already latched and disposed this stop. Do not spin
            # and republish it while the supervisor closes the single-use session.
            disposed = (
                self.controller.phase == ControlPhase.FAULT
                and (
                    self.opening_guard is not None
                    or self.gripper_sequence is not None
                    or (self._fv04 is not None and self._fv04.context.supported is not None)
                )
                and self._fault_disposition is not None
            )
            if self._stop.is_set() and not disposed:
                if watch is not None and self.clock() >= watch:
                    break
                return self.tick(communication_only=True, io_error=self._priority_stop_reason or "user_stop")
            remaining = (deadline_ns - self.clock()) / 1e9
            if remaining > 0:
                interval = (
                    0.0002
                    if getattr(self.device, "command_feedback_pending", False)
                    else self.config.scheduler_sleep_slice_ms / 1000
                )
                if watch is not None:
                    # Keep servicing the queue and stop requests during the omitted final decision.
                    if self.clock() >= scheduled_ns:
                        interval = min(interval, 0.001)
                    else:
                        interval = min(interval, max(0, (scheduled_ns - self.clock()) / 1e9))
                time.sleep(min(interval, remaining))
        if watch is not None and self.clock() >= watch:
            try:
                self._guard_fv04_watch(self.clock(), watch)
            except Exception as exc:
                self._fv04.terminal_watch.update(terminal_error=str(exc), terminal_error_ns=self.clock())
                return self.tick(
                    communication_only=True,
                    io_error=exc
                    if isinstance(exc, _NativeForceLimitError)
                    else f"intertick_io: {type(exc).__name__}: {exc}",
                )
            if not self._stop.is_set() and not (shutdown is not None and shutdown.is_set()):
                self.request_stop("fv04_supported_window_end")
            return self.tick(communication_only=True, io_error=self._priority_stop_reason or "user_stop")
        return None

    def run_for(self, duration_s, *, stop_on_disabled=False):
        """Use absolute deadlines and skip missed slots; never replay catch-up commands."""
        self._assert_owner()
        positive("duration_s", duration_s)
        period_ns = round(1e9 / self.config.control_hz)
        until = self.clock() + int(duration_s * 1e9)
        deadline = self.clock()
        while self.clock() < until:
            self.tick()
            if self.controller.phase == ControlPhase.FAULT:
                break
            if stop_on_disabled and self.controller.phase == ControlPhase.DISABLED:
                break
            deadline += period_ns
            now = self.clock()
            if now >= deadline:
                deadline += ((now - deadline) // period_ns + 1) * period_ns
            if self.wait_for_next_tick(deadline) is not None:
                break
        return self.latest_row

    def close(self):
        """Stop ordinary motion before transport teardown, always from the same owner."""
        self._assert_owner()
        errors = []
        try:
            if (
                self.controller.phase not in (ControlPhase.DISABLED, ControlPhase.FAULT)
                or self.mode == "TELEOP"
            ):
                self._fault(self._priority_stop_reason or "owner_teardown_while_active")
            elif (
                self.controller.phase == ControlPhase.DISABLED
                and self.gripper_sequence is not None
                and self.gripper_sequence.finish_requested
            ):
                self._fault_disposition = self.device.emergency_stop("capture_complete")
        except BaseException as exc:
            errors.append(exc)
        try:
            self.device.disconnect()
        except BaseException as exc:
            errors.append(exc)
        finally:
            self._started = False
            try:
                self._close_force_subscription()
            except BaseException as exc:
                errors.append(exc)
            finally:
                self._capture_shutdown_evidence()
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise BaseExceptionGroup("Owner fault disposition and cleanup failed", errors)

    def _capture_shutdown_evidence(self):
        """Retain transport and disposition facts without performing more bus I/O."""
        self.shutdown_evidence = {
            "transport_closed": not bool(getattr(self.device, "has_resources", False)),
            "fault_disposition": getattr(self.device, "fault_receipt", self._fault_disposition),
            "device_io_evidence": self.device.take_io_evidence()
            if hasattr(self.device, "take_io_evidence")
            else None,
            "completed_ns": self.clock(),
        }
