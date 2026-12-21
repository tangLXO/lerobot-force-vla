#!/usr/bin/env python
# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Run the shared I-P owner with bounded asynchronous control/raw evidence."""

# SI unit N remains explicit in configuration dimensions.
# ruff: noqa: N815

import gc
import json
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import draccus

from lerobot.force_control.b601_factory import B601HardwareConfig, validate_b601_sensor
from lerobot.force_control.capture_process import ProcessDemonstrationController as DemonstrationController
from lerobot.force_control.config import (
    SafetyConfig,
    TeacherConfig,
    finite_number,
    positive,
    validate_motion_request,
    validate_profile,
)
from lerobot.force_control.demonstration import TeacherRecordConfig
from lerobot.force_control.fake_hardware import FAKE_B601_JOINT_NAMES, FakeForceSensor, FakeGripper, FakePlant
from lerobot.force_control.leader import FakeReadonlyLeader, LeaderSamplerWorker
from lerobot.force_control.owner import OwnerService
from lerobot.force_control.runtime import ForceRuntime, RuntimeConfig
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_control.trace import BenchTrace, validate_trace
from lerobot.force_control.types import ControlPhase
from lerobot.robots.rebot_b601_follower import control_backend
from lerobot.robots.rebot_b601_follower.full_arm_control_types import leader_configuration_digest
from lerobot.sensors import SensorConfig, make_sensors_from_configs
from lerobot.teleoperators.rebot_102_leader import RebotArm102Leader, RebotArm102LeaderTeleopConfig

_UNSTOPPED_BENCHES: list[tuple] = []


@dataclass(frozen=True)
class StudentDeploymentConfig:
    """Optional checkpoint and initial force action source for a deployment session."""

    checkpoint: Path | None = None
    mode: str = "teacher"
    history_contract: str = "legacy"
    coordinate_token: str | None = None
    history_max_gap_ms: float | None = None
    isolated_forward: bool = False
    checkpoint_sha256: str | None = None

    def validate(self):
        """Reject an unavailable checkpoint before hardware startup."""
        if self.mode not in ("teacher", "shadow", "student"):
            raise ValueError("Invalid student deployment mode")
        if self.checkpoint is None and self.mode != "teacher":
            raise ValueError("Shadow and student control require a checkpoint")
        if self.checkpoint is not None and not self.checkpoint.is_file():
            raise ValueError(f"Checkpoint not found: {self.checkpoint}")
        if self.checkpoint_sha256 is not None and (
            self.checkpoint is None
            or not isinstance(self.checkpoint_sha256, str)
            or len(self.checkpoint_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.checkpoint_sha256)
        ):
            raise ValueError("Invalid checkpoint SHA256 pin")
        if self.history_contract not in ("legacy", "causal_contact_observation_v1", "b601.fv04.delta/1"):
            raise ValueError("Unknown student history contract")
        if self.history_contract == "b601.fv04.delta/1" and (
            self.mode not in ("shadow", "student")
            or self.isolated_forward
            or self.checkpoint_sha256 is None
            or self.history_max_gap_ms != 60
        ):
            raise ValueError("FV04 needs a pinned native delta checkpoint and a 60 ms history ceiling")
        if type(self.isolated_forward) is not bool or (
            self.isolated_forward and (self.history_contract == "legacy" or self.checkpoint is None)
        ):
            raise ValueError("Isolated forward requires an explicit causal checkpoint")
        if self.history_contract == "legacy":
            if self.coordinate_token is not None or self.history_max_gap_ms is not None:
                raise ValueError("Causal context requires explicit causal history contract")
        else:
            if (
                self.checkpoint is None
                or not isinstance(self.coordinate_token, str)
                or not self.coordinate_token.strip()
            ):
                raise ValueError("Causal history requires checkpoint and explicit coordinate identity")
            positive("history_max_gap_ms", self.history_max_gap_ms)
            if round(self.history_max_gap_ms * 1e6) < 1:
                raise ValueError("history_max_gap_ms must resolve to at least one nanosecond")

    def attach(self, runtime, *, fv04_context=None, fv04_permission=None):
        """Load and bind a policy. A static file cannot grant a live one-grasp permission."""
        self.validate()
        if self.checkpoint is None:
            return
        from lerobot.force_student.inference import load_inference

        if self.history_contract in ("causal_contact_observation_v1", "b601.fv04.delta/1"):
            # Configure the small CPU GRU before warmup and device connection.
            import torch

            torch.set_num_threads(1)
            runtime.trace.metadata["student_cpu_threads"] = torch.get_num_threads()
        from lerobot.force_student.fv05_online import LearningFeedback, LearningWindow
        from lerobot.force_student.fv05_online_v3b import JointDeployment, JointWindow

        window = getattr(fv04_context, "supported", None)
        if isinstance(window, JointWindow):
            backend = runtime.trace.metadata["backend"]
            if (
                self.history_contract != "b601.fv04.delta/1"
                or self.mode != "student"
                or (backend, window.evidence) not in (("fake", "mock"), ("b601", "physical"))
            ):
                raise ValueError("Wrong v3b evidence or deployment mode")
            student = JointDeployment(self.checkpoint, window)
        elif isinstance(window, LearningWindow):
            if (
                self.history_contract != "b601.fv04.delta/1"
                or self.mode != "student"
                or (runtime.trace.metadata["backend"] == "b601" and window.evidence != "physical")
            ):
                raise ValueError("FV05 window, backend or deployment mode mismatch")
            student = LearningFeedback(self.checkpoint, window)
        else:
            student = load_inference(self.checkpoint, history_contract=self.history_contract)
            if getattr(student, "origin", {}).get("source", "").startswith("fv05_"):
                raise ValueError("FV05 weights need an explicit FV05 scope")
        if self.checkpoint_sha256 is not None and student.identity["sha256"] != self.checkpoint_sha256:
            raise ValueError("Student checkpoint changed after model inspection")
        if self.history_contract == "b601.fv04.delta/1":
            from lerobot.force_student.fv04_online import Grasp, Permission

            if (
                not isinstance(fv04_context, Grasp)
                or self.coordinate_token != fv04_context.coordinate_token
                or not isinstance(fv04_permission, Permission)
                or not fv04_permission.active(fv04_context.stamp.attempt, runtime.clock())
                or runtime.student_mode != self.mode
            ):
                raise ValueError("FV04 requires an explicit, live and scoped grasp permission")
            runtime.set_student(student, observation_context=fv04_context)
            student.authorize(fv04_permission)
            student.preflight(runtime)
            student.guard_live(runtime.clock())
            runtime.trace.metadata["student_observation_context"] = asdict(fv04_context)
            runtime.trace.metadata["student_grasp_permission"] = asdict(fv04_permission)
        elif self.history_contract == "legacy":
            runtime.set_student(student)
        else:
            from lerobot.force_student.causal import OwnerObservationContext

            context = OwnerObservationContext(
                runtime.trace.run_uid, self.coordinate_token, round(self.history_max_gap_ms * 1e6)
            )
            runtime.set_student(student, observation_context=context)
            runtime.trace.metadata["student_observation_context"] = asdict(context)
        runtime.trace.metadata["student_checkpoint"] = runtime.student.identity
        if self.isolated_forward:
            from lerobot.force_student.forward_process import CausalForwardProcess

            student.forward_process = CausalForwardProcess(
                self.checkpoint,
                student.identity["sha256"],
                decision_budget_ms=runtime.safety.config.decision_max_age_ms,
            )
            runtime.trace.metadata["student_forward_backend"] = "isolated_cpu_process_v1"


def _close_student_forward(runtime):
    forward = getattr(runtime.student, "forward_process", None)
    if forward is not None:
        forward.close()


@dataclass(frozen=True)
class RLDeploymentConfig:
    """Reviewed RL settings and policy artifacts for the stationary-arm gripper owner."""

    settings: Path
    bc_checkpoint: Path | None = None
    deployment_checkpoint: Path | None = None
    resume_checkpoint: Path | None = None
    adaptive_settings: Path | None = None
    legacy_deployment_sha256: str | None = None

    def validate(self, profile):
        from lerobot.force_rl.config import RLConfig

        for path in (
            self.settings,
            self.bc_checkpoint,
            self.deployment_checkpoint,
            self.resume_checkpoint,
            self.adaptive_settings,
        ):
            if path is not None and not path.is_file():
                raise ValueError(f"RL settings or checkpoint file not found: {path}")
        if self.legacy_deployment_sha256 is not None and (
            self.deployment_checkpoint is None
            or len(self.legacy_deployment_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.legacy_deployment_sha256)
        ):
            raise ValueError("Provide the reviewed SHA256 of the selected legacy deployment")
        RLConfig.load(self.settings).validate_profile(profile)


def _remember_exit_errors(trace, errors):
    """Retain earlier failures while resource cleanup needs another observation."""
    recorded = trace.metadata.setdefault("cleanup_errors", [])
    for error in errors:
        message = f"{type(error).__name__}: {error}"
        if message not in recorded:
            recorded.append(message)
    return recorded


def _close_trace_then_sensor(sensor, trace, *, terminal_state, complete, started, errors):
    """Drain recording and release its lease before acquisition is disconnected."""
    if started or trace.has_resources:
        try:
            trace.close(terminal_state=terminal_state, complete=False)
        except BaseException as exc:
            errors.append(exc)
    # A timeout retains the writer and lease, so its Sensor must stay alive.
    if not trace.has_resources and sensor.has_resources:
        try:
            sensor.disconnect()
        except BaseException as exc:
            errors.append(exc)
    recorded = _remember_exit_errors(trace, errors)
    if trace.closed:
        try:
            trace.finish_cleanup(
                complete=complete and not errors and not sensor.has_resources, errors=recorded
            )
        except BaseException as exc:
            errors.append(exc)
            _remember_exit_errors(trace, [exc])


def finalize_retained_benches() -> list[dict]:
    """Finish deferred log/Sensor cleanup only after the motor owner relinquishes resources.

    This never sends a motor command, retries a fault disposition or treats an
    earlier timeout as successful execution. Completed traces remain incomplete.
    """
    completed = []
    for session in tuple(_UNSTOPPED_BENCHES):
        service, sensor, trace = session[:3]
        leader = session[3] if len(session) >= 4 else None
        capture = session[4] if len(session) >= 5 else None
        rl_session = session[5] if len(session) >= 6 else None
        if service.has_resources or (leader is not None and leader.has_resources):
            continue
        _close_student_forward(service.runtime)
        if capture is not None:
            try:
                capture.close(timeout_s=0.1)
            except Exception as exc:
                _remember_exit_errors(trace, [exc])
                continue
        if rl_session is not None and rl_session.has_resources:
            try:
                rl_session.close(timeout_s=0.1)
            except Exception as exc:
                _remember_exit_errors(trace, [exc])
                if rl_session.has_resources:
                    continue
        if rl_session is not None:
            trace.metadata["rl_final"] = rl_session.status_row(service.runtime.latest_row or {})
        if leader is not None:
            trace.metadata["leader_shutdown"] = {
                "resources_retained": False,
                "status": leader.latest().error,
            }
        # A pre-owner preparation failure has no runtime receipt. Preserve the
        # explicit unopened/closed observation recorded by the startup caller.
        shutdown = service.runtime.shutdown_evidence or trace.metadata.get("shutdown_evidence")
        trace.metadata["shutdown_evidence"] = shutdown
        errors = []
        _close_trace_then_sensor(
            sensor,
            trace,
            terminal_state=str(service.runtime.controller.phase),
            complete=False,
            started=False,
            errors=errors,
        )
        if sensor.has_resources or trace.has_resources:
            continue
        _UNSTOPPED_BENCHES.remove(session)
        completed.append(
            {
                "trace_root": str(trace.root.resolve()),
                "shutdown_evidence": shutdown,
                "cleanup_errors": list(trace.metadata.get("cleanup_errors", [])),
                "valid": False,
                **({"rl_final": trace.metadata["rl_final"]} if rl_session is not None else {}),
                **({"recording": capture.status()} if capture is not None else {}),
            }
        )
    return completed


@dataclass
class ForceTeacherRunConfig:
    """Explicit experiment settings; hardware critical values have no implicit defaults."""

    backend: str = "fake"
    dry_run: bool = True
    observe_only: bool = False
    allow_motion: bool = False
    explicit_arm: bool = False
    initial_mode: str = "force"
    initial_position_deg: float | None = None
    initial_position_speed_deg_s: float | None = None
    leader_backend: str | None = None
    leader_port: str | None = None
    leader_readonly_transport: str = "protocol_v1"
    leader_baudrate: int = 1_000_000
    leader_frequency_hz: float = 50.0
    leader_max_age_s: float = 0.15
    leader_read_budget_s: float = 0.1
    leader_joint_ids: dict[str, int] | None = None
    leader_joint_directions: dict[str, int] | None = None
    leader_joint_ranges: dict[str, list[float]] | None = None
    close_sign: int | None = None
    b601: B601HardwareConfig | None = None
    sensors: dict[str, SensorConfig] = field(default_factory=dict)
    teacher: TeacherConfig = field(default_factory=TeacherConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    trace_root: Path = field(default_factory=lambda: Path("outputs/force_teacher") / uuid.uuid4().hex)
    queue_capacity: int = 2048
    duration_s: float | None = 3.0
    startup_timeout_s: float = 2.0
    shutdown_timeout_s: float = 2.0
    raw_queue_capacity: int = 4096
    trace_join_timeout_s: float = 2.0
    recording: TeacherRecordConfig | None = None
    student: StudentDeploymentConfig | None = None
    rl: RLDeploymentConfig | None = None
    fake_sample_rate_hz: float = 200.0
    fake_response_time_s: float = 0.03
    fake_relaxation_N_s: float = 0.0

    def validate(self, *, sensors=None, joint_names=None):
        """Validate intent and profile before any transport may be opened."""
        if self.student is not None:
            self.student.validate()
        if self.rl is not None:
            self.rl.validate(self)
        if self.recording is not None:
            self.recording.validate()
            if self.runtime.control_hz != 50:
                raise ValueError("Teacher capture requires 50 Hz control and recording")
            if tuple(self.runtime.joint_names) != FAKE_B601_JOINT_NAMES:
                raise ValueError("Demonstration recording requires the complete seven-joint owner")
        if self.backend not in ("fake", "b601"):
            raise ValueError("backend must be fake or b601")
        for name in ("dry_run", "observe_only", "allow_motion", "explicit_arm"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        if self.dry_run and self.backend != "fake":
            raise ValueError("dry_run requires backend=fake and never opens real hardware")
        if self.observe_only and (self.allow_motion or self.explicit_arm):
            raise ValueError("observe_only cannot authorize motion or arm")
        if self.initial_mode == "hybrid":
            scope = tuple(joint_names or self.runtime.joint_names)
            if scope != ("gripper",) and set(scope) != set(FAKE_B601_JOINT_NAMES):
                raise ValueError("Hybrid scope must be calibrated ID-7 or all seven B601 joints")
            if not self.explicit_arm:
                raise ValueError("Hybrid sessions require explicit_arm")
            if self.leader_backend not in ("fake", "rebot_102"):
                raise ValueError("Hybrid sessions require an explicit leader_backend")
            if self.dry_run and self.leader_backend != "fake":
                raise ValueError("dry_run cannot connect a physical leader")
            if self.backend == "b601" and self.leader_backend != "rebot_102":
                raise ValueError("Physical gripper hybrid control requires a real 102 leader")
            if self.leader_backend == "rebot_102":
                if not isinstance(self.leader_port, str) or not self.leader_port.strip():
                    raise ValueError("leader_port must be explicitly configured")
                if (
                    self.b601 is not None
                    and isinstance(self.b601.port, str)
                    and self.leader_port.strip().casefold() == self.b601.port.strip().casefold()
                ):
                    raise ValueError("Leader and follower cannot use the same serial port")
            elif self.leader_port is not None:
                raise ValueError("Fake leader cannot use a physical leader_port")
            if self.leader_readonly_transport not in ("protocol_v1", "sdk"):
                raise ValueError("leader_readonly_transport must be protocol_v1 or sdk")
            if type(self.leader_baudrate) is not int or self.leader_baudrate <= 0:
                raise ValueError("leader_baudrate must be a positive integer")
            for name in ("leader_frequency_hz", "leader_max_age_s", "leader_read_budget_s"):
                positive(name, getattr(self, name))
            if self.leader_read_budget_s >= self.leader_max_age_s:
                raise ValueError("Leader read budget must leave freshness margin")
            mapping = (self.leader_joint_ids, self.leader_joint_directions, self.leader_joint_ranges)
            if any(item is not None for item in mapping):
                if any(item is None or set(item) != set(scope) for item in mapping):
                    raise ValueError("Explicit leader mapping must cover exactly the selected joints")
                ids = tuple(self.leader_joint_ids.values())
                if any(type(value) is not int or not 0 <= value <= 253 for value in ids) or len(
                    set(ids)
                ) != len(ids):
                    raise ValueError("Leader joint IDs must be unique integers in 0..253")
                if any(
                    type(value) is not int or value == 0 for value in self.leader_joint_directions.values()
                ):
                    raise ValueError("Leader directions must be explicit nonzero integer scales")
                for name, bounds in self.leader_joint_ranges.items():
                    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                        raise ValueError(f"Leader range for {name} requires two bounds")
                    finite_number(f"{name}.minimum", bounds[0])
                    finite_number(f"{name}.maximum", bounds[1])
                    if bounds[0] >= bounds[1]:
                        raise ValueError(f"Leader range for {name} must increase")
            elif scope != ("gripper",) and self.leader_backend == "rebot_102":
                raise ValueError("Physical full-arm hybrid requires explicit leader joint mapping")
        elif any(
            item is not None
            for item in (
                self.leader_backend,
                self.leader_port,
                self.leader_joint_ids,
                self.leader_joint_directions,
                self.leader_joint_ranges,
            )
        ):
            raise ValueError("Leader configuration requires initial_mode=hybrid")
        if self.backend == "b601":
            if tuple(joint_names or self.runtime.joint_names) != ("gripper",):
                operator = None if self.b601 is None else self.b601.operator_teleoperation
                if operator is not None:
                    operator.validate()
                    if self.initial_mode != "hybrid":
                        raise ValueError("Operator full-arm teleoperation requires hybrid leader control")
                    if leader_configuration_digest(leader_configuration_projection(self)) != (
                        operator.leader_config_sha256
                    ):
                        raise ValueError("Operator teleoperation leader configuration changed")
                    if self.leader_max_age_s != operator.leader_max_age_s:
                        raise ValueError("Use the same explicit leader age in the run and operator profile")
                elif self.b601 is None or self.b601.validation is None:
                    control_backend.require_b601_control_acceptance()
                else:
                    capability = self.b601.validation
                    capability.validate()
                    if self.initial_mode != "hybrid":
                        raise ValueError("Bounded full-arm validation requires hybrid leader control")
                    if self.teacher.force_target_N != capability.target_force_N:
                        raise ValueError("Bounded full-arm validation requires its reviewed explicit force")
                    if leader_configuration_digest(leader_configuration_projection(self)) != (
                        capability.leader_config_sha256
                    ):
                        raise ValueError("Bounded full-arm validation leader configuration changed")
                    if self.duration_s is None or not 0 < self.duration_s <= capability.max_duration_s:
                        raise ValueError("Bounded full-arm validation requires an explicit bounded duration")
                    if self.b601.control is None:
                        raise ValueError("Bounded full-arm validation requires explicit control budgets")
                    self.b601.control.validate()
                    positive("shutdown_timeout_s", self.shutdown_timeout_s)
                    positive("control_hz", self.runtime.control_hz)
                    margin = (
                        self.b601.control.startup_budget_s
                        + self.shutdown_timeout_s
                        + 1 / self.runtime.control_hz
                    )
                    if self.duration_s + margin >= capability.max_duration_s:
                        raise ValueError("Bounded full-arm duration must leave startup and shutdown margin")
            if self.observe_only or not (self.allow_motion and self.explicit_arm):
                raise ValueError("Hardware motion requires allow_motion and explicit_arm")
        self.runtime.validate()
        validate_profile(self.teacher, self.safety, self.close_sign)
        validate_motion_request(
            self.teacher,
            self.safety,
            self.initial_mode,
            self.initial_position_deg,
            self.initial_position_speed_deg_s,
        )
        resolved_sensors = self.sensors if sensors is None else sensors
        if self.backend == "b601":
            if self.b601 is None:
                raise ValueError("An explicit b601 hardware session is required")
            self.b601.validate(self.safety, self.runtime, joint_names or self.runtime.joint_names)
            validate_b601_sensor(resolved_sensors, self.runtime)
        elif self.b601 is not None:
            raise ValueError("A B601 session cannot be silently ignored by backend=fake")
        if self.dry_run and resolved_sensors:
            raise ValueError("dry_run cannot open configured physical sensors")
        if self.duration_s is not None:
            positive("duration_s", self.duration_s)
        for name in ("startup_timeout_s", "shutdown_timeout_s", "trace_join_timeout_s"):
            positive(name, getattr(self, name))
        positive("fake_sample_rate_hz", self.fake_sample_rate_hz)
        positive("fake_response_time_s", self.fake_response_time_s)
        finite_number("fake_relaxation_N_s", self.fake_relaxation_N_s, minimum=0)
        for name in ("queue_capacity", "raw_queue_capacity"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")


def leader_configuration_projection(config: ForceTeacherRunConfig) -> dict:
    """Describe the native absolute leader mapping; no cached offset file is applied."""
    return {
        "backend": config.leader_backend,
        "port": config.leader_port,
        "baudrate": config.leader_baudrate,
        "readonly_transport": config.leader_readonly_transport,
        "joint_ids": config.leader_joint_ids,
        "joint_directions": config.leader_joint_directions,
        "joint_ranges": config.leader_joint_ranges,
        "action_space": "rebot_b601_absolute_degrees_v1",
        "calibration_source": "native_absolute_mapping_no_offset_file",
    }


def _leader_worker(config: ForceTeacherRunConfig) -> LeaderSamplerWorker | None:
    """Construct a read-only leader only for an explicitly configured hybrid session."""
    if config.initial_mode != "hybrid":
        return None
    if config.leader_backend == "fake":
        source = FakeReadonlyLeader(goals_deg={f"{name}.pos": 0.0 for name in config.runtime.joint_names})
    else:
        source = RebotArm102Leader(
            RebotArm102LeaderTeleopConfig(
                port=config.leader_port,
                baudrate=config.leader_baudrate,
                readonly_transport=config.leader_readonly_transport,
                joint_ids=config.leader_joint_ids or {"gripper": 6},
                joint_directions=config.leader_joint_directions or {"gripper": -6},
                joint_ranges=config.leader_joint_ranges or {"gripper": [-270, 0]},
            )
        )
    guard, digest = None, None
    capability = (
        None
        if config.b601 is None
        else (getattr(config.b601, "operator_teleoperation", None) or config.b601.validation)
    )
    if capability is not None:
        digest = leader_configuration_digest(leader_configuration_projection(config))
        if digest != capability.leader_config_sha256:
            raise ValueError("Full-arm leader configuration changed")
        source_pin = asdict(source.config)

        def guard():
            # Both the reviewed run mapping and actual producer must remain fixed.
            if (
                leader_configuration_digest(leader_configuration_projection(config)) != digest
                or asdict(source.config) != source_pin
            ):
                raise RuntimeError("full_arm_validation_leader_configuration_changed")

    return LeaderSamplerWorker(
        source,
        frequency_hz=config.leader_frequency_hz,
        max_read_duration_s=config.leader_read_budget_s,
        configuration_guard=guard,
        source_config_sha256=digest,
    )


def _publish_leader(config, worker, service, previous):
    """Forward each measured leader attempt once per owner epoch, retaining its actual age."""
    if worker is None:
        return previous
    intent = worker.latest(max_age_s=config.leader_max_age_s)
    if not intent.is_valid:
        raise RuntimeError(f"leader_input_invalid: {intent.error}")
    if type(intent.source_sequence) is not int or intent.source_sequence <= 0:
        raise RuntimeError("leader_input_invalid: missing source sequence")
    mapped, raw = dict(intent.action_deg), dict(intent.raw_action_deg)
    expected = {f"{name}.pos" for name in config.runtime.joint_names}
    if set(mapped) != expected or set(raw) != expected:
        raise RuntimeError("leader_input_invalid: selected joint coverage mismatch")
    for name in expected:
        finite_number(f"leader_mapped_{name}", mapped[name])
        finite_number(f"leader_raw_{name}", raw[name])
    key = (intent.sequence, service.runtime.epoch)
    if key == previous:
        return previous
    service.submit_arm_intent(
        mapped,
        captured_ns=intent.request_started_ns,
        ttl_ms=min(config.runtime.command_ttl_ms, config.leader_max_age_s * 1000),
        metadata={
            "raw_action_deg": raw,
            "leader_sequence": intent.source_sequence,
            "leader_request_started_ns": intent.request_started_ns,
            "leader_response_completed_ns": intent.response_completed_ns,
            "leader_timestamp_source": intent.timestamp_source,
            "leader_joint_diagnostics": [asdict(item) for item in intent.joint_diagnostics],
            "leader_config_sha256": getattr(worker, "source_config_sha256", None),
        },
    )
    return key


def _validate_fv04_comparison(config, policy, context, permission, live):
    """Only a separately selected, pre-bound I-P comparator can own a single supported window."""
    from lerobot.force_student.fv04_online import ClassicalFeedback, Grasp, Permission, TeacherApproachWindow

    if (
        type(policy) is not ClassicalFeedback
        or policy.learned
        or policy.ended
        or policy.context is not None
        or config.student is not None
        or config.teacher != policy.config
        or config.leader_backend is not None
        or tuple(config.runtime.joint_names) != ("gripper",)
        or not config.explicit_arm
        or not isinstance(context, Grasp)
        or not isinstance(context.supported, TeacherApproachWindow)
        or context.supported.approach_ns is None
        or context.target.target_force_N != config.teacher.force_target_N
        or context.stamp.attempt.object_id != config.runtime.object_id
        or context.checkpoint_sha256 != policy.identity["sha256"]
        or not isinstance(permission, Permission)
        or not permission.active(context.stamp.attempt, time.perf_counter_ns())
    ):
        raise ValueError("Require one authorized stationary FV04 comparison with exact settings and target")
    if config.backend == "b601" and (
        live is None
        or not config.allow_motion
        or config.dry_run
        or permission.stamp.producer != "station_operator"
        or config.b601.control.fault_action != "disable_gripper"
        or config.b601.startup_mode != "prepare_disabled_gripper"
        or (policy.adaptive is not None and policy.adaptive.config.source != "onsite_development")
    ):
        raise ValueError("Unverified physical FV04 comparison, live stop or calibration")
    if policy.adaptive is not None and (
        policy.adaptive.estimated_at is not None
        or policy.adaptive.position
        or policy.adaptive.command
        or policy.adaptive.slope is not None
    ):
        raise ValueError("A fresh adaptive comparison cannot inherit any contact state")
    if config.backend == "b601":
        from lerobot.force_student.fv04_station import claim_comparison

        claim_comparison(config, policy, context, live)


def run(
    config: ForceTeacherRunConfig,
    *,
    live=None,
    adaptive_estimator=None,
    pilot_preload=None,
    fv04_context=None,
    fv04_permission=None,
    fv04_comparison=None,
    opening=None,
    gripper_sequence=None,
) -> dict:
    """Use one owner for CLI, GUI and recording; never run an alternate bench loop."""
    config.validate()
    fv04 = config.student is not None and config.student.history_contract == "b601.fv04.delta/1"
    if fv04_comparison is not None:
        _validate_fv04_comparison(config, fv04_comparison, fv04_context, fv04_permission, live)
        fv04 = True
    if fv04 and (
        fv04_context is None
        or fv04_permission is None
        or config.rl is not None
        or pilot_preload is not None
        or config.recording is not None
        or config.initial_mode != "approach"
    ):
        raise ValueError("FV04 bench requires a single authorized approach without an alternate controller")
    supported = fv04 and getattr(fv04_context, "supported", None) is not None
    if fv04 and config.backend == "b601" and not supported:
        raise ValueError("Physical FV04 bench requires a preconfirmed supported contact")
    if not fv04 and (fv04_context is not None or fv04_permission is not None):
        raise ValueError("FV04 permission cannot target a legacy bench")
    development = (
        config.backend == "b601"
        and config.runtime.object_id in ("development_bottle_A", "development_bottle_B")
        and fv04
    )
    if supported and config.backend == "b601":
        from lerobot.force_student.fv05_online import LearningWindow
        from lerobot.force_student.fv05_online_v3b import JointWindow

        if isinstance(fv04_context.supported, (LearningWindow, JointWindow)) and (
            not development or fv04_context.supported.evidence != "physical"
        ):
            raise ValueError("A mock or unscoped FV05 session cannot be deployed")
    if (
        development
        and fv04_comparison is None
        and (
            live is None
            or config.student.mode != "student"
            or config.leader_backend is not None
            or config.runtime.joint_names != ("gripper",)
            or not config.explicit_arm
            or not config.allow_motion
            or config.dry_run
            or fv04_permission.stamp.producer != "station_operator"
            or config.b601.control.fault_action != "disable_gripper"
            or config.b601.startup_mode != "prepare_disabled_gripper"
        )
    ):
        raise ValueError("Missing attended development scope for this student")
    contact_probe = getattr(live, "contact_probe", None)
    if contact_probe is not None and (
        config.initial_mode != "force"
        or config.recording is not None
        or config.student is not None
        or config.rl is not None
        or (config.backend == "b601") != (contact_probe.profile.source == "onsite_calibration")
    ):
        raise ValueError("Contact probe uses the single-gripper Teacher bench trace")
    first_position = config.runtime.object_id == "fv05_initial_position"
    if first_position != (config.trace_root.parent.name == "initial-01"):
        raise ValueError("First positioning must use its own trace and profile")
    if opening is None and (
        first_position
        or config.runtime.object_id == "fv04_attended_unload"
        or config.trace_root.parent.name == "opening-01"
    ):
        raise ValueError("Dedicated opening session requires an explicit opening guard")
    if opening is not None:
        from lerobot.force_control.opening import FirstPosition, OpeningPosition

        if (
            type(opening) is not (FirstPosition if first_position else OpeningPosition)
            or pilot_preload is not None
            or config.initial_mode != "position"
            or config.initial_position_deg != opening.goal_deg
            or config.initial_position_speed_deg_s != opening.speed_deg_s
            or config.duration_s != opening.max_seconds
            or live is None
            or not callable(getattr(live, "start_site_monitor", None))
            or config.student is not None
            or config.rl is not None
            or config.recording is not None
            or config.leader_backend is not None
            or fv04
            or contact_probe is not None
            or config.close_sign != 1
            or not config.explicit_arm
            or tuple(config.runtime.joint_names) != ("gripper",)
        ):
            raise ValueError("One attended stationary position command required")
        if config.backend == "b601" and first_position:
            from lerobot.force_student.fv05_station import claim_first_position

            claim_first_position(config, opening, live)
        elif config.backend == "b601":
            from lerobot.force_student.fv04_station import claim_opening

            claim_opening(config, opening, live)
    if _UNSTOPPED_BENCHES:
        raise RuntimeError("Earlier owner shutdown was not confirmed; resources remain retained")
    if config.initial_mode == "hybrid":
        config = replace(config, runtime=replace(config.runtime, arm_intent_required=True))
    plant = (
        None
        if config.backend == "b601"
        else FakePlant(
            close_sign=config.close_sign,
            contact_position_deg=float(config.close_sign),
            response_time_s=config.fake_response_time_s,
            relaxation_N_s=config.fake_relaxation_N_s,
        )
    )
    sensor = (
        make_sensors_from_configs(config.sensors)[config.runtime.force_instance]
        if config.sensors
        else FakeForceSensor(plant, config.fake_sample_rate_hz)
    )
    device = config.b601.make_device() if config.backend == "b601" else FakeGripper(plant)
    controller = ForceTeacher(config.teacher, config.close_sign)
    trace = BenchTrace(
        config.trace_root,
        sensor,
        {
            "config": asdict(config),
            "controller_algorithm": "ip",
            "software_status": "software_tested",
            "hardware_status": "hardware_not_tested",
            "backend": config.backend,
            "force_instance": config.runtime.force_instance,
            "left_feature": config.runtime.left_feature,
            "right_feature": config.runtime.right_feature,
            "force_max_age_ms": config.safety.force_max_age_ms,
            "joint_feedback_max_age_ms": config.safety.joint_feedback_max_age_ms,
        },
        capacity=config.queue_capacity,
        raw_capacity=config.raw_queue_capacity,
        join_timeout_s=config.trace_join_timeout_s,
    )
    runtime = ForceRuntime(
        device,
        sensor,
        controller,
        SafetySupervisor(config.safety, config.close_sign),
        trace,
        config.runtime,
        stop_event=None if live is None else live.stop,
        student_mode=config.student.mode if config.student is not None else "teacher",
        contact_probe=contact_probe,
    )
    if opening is not None:
        from lerobot.force_control.opening import OpeningGuard

        runtime.opening_guard = OpeningGuard(opening)
        runtime.opening_guard.stop = live.stop
        trace.metadata["opening_position"] = asdict(opening)
    if gripper_sequence is not None:
        if (
            live is None
            or config.initial_mode != "position"
            or not config.explicit_arm
            or tuple(config.runtime.joint_names) != ("gripper",)
            or any(
                x is not None for x in (config.student, config.rl, config.recording, opening, contact_probe)
            )
        ):
            raise ValueError("A gripper sequence requires a standalone position-mode Teacher")
        runtime.gripper_sequence = gripper_sequence
    service = OwnerService(runtime)
    # Optional bounded desktop subscriber. The Owner never waits for plotting or pipe I/O.
    display = service.subscribe() if getattr(live, "stream_ticks", False) is True else None
    if display is not None:
        live.display_ticks = display
    leader = _leader_worker(config)
    leader_version = None
    capture = None
    rl_session = None
    preview_at = 0.0
    gc_callback = None
    gc_events = deque(maxlen=64)

    def publish_leader():
        nonlocal leader_version
        leader_version = _publish_leader(config, leader, service, leader_version)

    def wait_command(version):
        """Keep leader input fresh while startup/parameter commands are acknowledged."""
        if leader is None:
            return service.wait_for_command(version, timeout_s=config.startup_timeout_s)
        deadline = time.monotonic() + config.startup_timeout_s
        while True:
            if live is not None and live.stop.is_set():
                runtime.request_stop()
                raise RuntimeError("user_stop_during_command")
            publish_leader()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out waiting for owner evidence")
            try:
                return service.wait_for_command(
                    version, timeout_s=min(remaining, 1 / config.runtime.control_hz)
                )
            except TimeoutError as exc:
                if str(exc) != "Timed out waiting for owner evidence":
                    raise

    def wait_fresh_sample(*, not_before_ns=None):
        ready_by = time.monotonic() + config.startup_timeout_s
        while True:
            if live is not None and live.stop.is_set():
                raise RuntimeError("user_stop_before_owner_start")
            anchor_ns = time.perf_counter_ns()
            try:
                sample = sensor.read_latest_before(anchor_ns, max_age_ms=config.safety.force_max_age_ms)
            except (RuntimeError, TimeoutError):
                sample = None
            if (
                sample is not None
                and sample.sequence >= trace.start_sequence
                and (
                    not_before_ns is None
                    or (sample.timestamp_ns >= not_before_ns and sample.arrival_timestamp_ns >= not_before_ns)
                )
            ):
                return sample, anchor_ns
            if time.monotonic() >= ready_by:
                stage = "post-subscription" if not_before_ns is None else "post-GC"
                raise TimeoutError(f"No fresh {stage} force sample")
            time.sleep(min(1 / config.runtime.control_hz, max(0, ready_by - time.monotonic())))

    errors, started, complete = [], False, False
    owner_start_attempted = False
    monitor = (
        live
        if (supported or opening is not None) and callable(getattr(live, "start_site_monitor", None))
        else None
    )

    def check_site_stop(stage):
        if monitor is not None and monitor.check_site_stop():
            raise RuntimeError(f"user_stop_before_{stage}")

    try:
        if monitor is not None:
            monitor.start_site_monitor(runtime.request_stop)
        if live is not None and live.stop.is_set():
            raise RuntimeError("user_stop_before_connect")
        if fv04_comparison is not None:
            runtime.set_fv04_comparison(fv04_comparison, context=fv04_context)
            fv04_comparison.authorize(fv04_permission)
            fv04_comparison.preflight(runtime)
            fv04_comparison.guard_live(runtime.clock())
            trace.metadata["fv04_comparison"] = fv04_comparison.identity
            trace.metadata["fv04_comparison_context"] = asdict(fv04_context)
            trace.metadata["fv04_comparison_permission"] = asdict(fv04_permission)
            if fv04_comparison.adaptive is not None:
                trace.metadata["fv04_adaptive_config"] = asdict(fv04_comparison.adaptive.config)
        if config.student is not None and config.student.checkpoint is not None:
            if fv04:
                config.student.attach(runtime, fv04_context=fv04_context, fv04_permission=fv04_permission)
                if development:
                    from lerobot.force_student.fv04_station import claim_comparison

                    claim_comparison(config, runtime.student, fv04_context, live)
            else:
                config.student.attach(runtime)
        if config.rl is not None:
            from lerobot.force_rl.session import RLSession

            rl_session = (
                RLSession(config, adaptive_estimator=adaptive_estimator)
                if config.rl.adaptive_settings is not None
                else RLSession(config)
            )
            runtime.rl_control = rl_session.start(lambda: live is not None and live.stop.is_set())
            if pilot_preload is not None:
                if not rl_session.frozen or not rl_session.config.stage10:
                    raise ValueError("Pilot preload requires a frozen Stage 10 session")
                runtime.rl_control.pilot_preload = pilot_preload
            trace.metadata["rl_config"] = rl_session.config.document()
            trace.metadata["rl_checkpoint"] = {
                "bc": None if rl_session.bc is None else rl_session.bc.version,
                "deployment": None if rl_session.deployment is None else rl_session.deployment.version,
                "resume": config.rl.resume_checkpoint,
            }
            if rl_session.config.stage10:
                trace.metadata["rl_interaction_contract"] = rl_session.interaction_contract
        if live is not None and live.stop.is_set():
            raise RuntimeError("user_stop_before_connect")
        if config.recording is not None:
            if live is not None:
                live.recording = {"state": "preparing", "active": False, "file_complete": False}
            capture = DemonstrationController(
                service,
                sensor,
                force_instance=config.runtime.force_instance,
                provenance={"run_config": asdict(config), "bench_trace_root": str(config.trace_root)},
            )
            # First camera/codec initialization can also starve the read-only
            # leader's serial deadline. Prepare before either sampling worker.
            capture.prepare_before_control(config.recording, stop=live.stop if live is not None else None)
            if live is not None:
                live.recording = capture.status()
        if live is not None and live.stop.is_set():
            raise RuntimeError("user_stop_before_owner_start")
        if leader is not None:
            leader.start()
            deadline = time.monotonic() + config.startup_timeout_s
            while not leader.latest(max_age_s=config.leader_max_age_s).is_valid:
                if live is not None and live.stop.is_set():
                    raise RuntimeError("user_stop_before_owner_start")
                if time.monotonic() >= deadline or not leader.has_resources:
                    raise TimeoutError(f"102 has no valid snapshot: {leader.latest().error}")
                time.sleep(min(0.005, max(0, deadline - time.monotonic())))
        check_site_stop("sensor_connect")
        sensor.connect()
        trace.start()
        started = True
        first_force, witnessed_at = wait_fresh_sample()
        if supported:
            window_controller = runtime.student if fv04_comparison is None else fv04_comparison
            window_controller.supported_start(runtime, first_force, witnessed_at)
        if rl_session is not None:
            rl_session.start_evidence(
                sensor,
                service,
                force_instance=config.runtime.force_instance,
                timeout_s=config.startup_timeout_s,
            )
        if live is not None and live.stop.is_set():
            raise RuntimeError("user_stop_before_owner_start")
        if rl_session is not None:

            def record_gc(phase, info):
                gc_events.append(
                    {
                        "phase": phase,
                        "perf_ns": time.perf_counter_ns(),
                        "generation": info["generation"],
                        "collected": info["collected"],
                    }
                )

            gc_callback = record_gc
            gc.callbacks.append(gc_callback)
            # Finish the cold RL/Sidecar object graph before the Owner starts
            # its feedback deadlines. Automatic GC remains enabled afterwards.
            preflight_gc = {"generation": 2, "start_ns": time.perf_counter_ns()}
            trace.metadata["gc_preflight"] = preflight_gc
            try:
                preflight_gc["collected"] = gc.collect(2)
            finally:
                preflight_gc["end_ns"] = time.perf_counter_ns()
            sample, anchor_ns = wait_fresh_sample(not_before_ns=preflight_gc["end_ns"])
            preflight_gc["fresh_sample"] = {
                "timestamp_ns": sample.timestamp_ns,
                "arrival_timestamp_ns": sample.arrival_timestamp_ns,
                "sequence": sample.sequence,
                "decision_anchor_ns": anchor_ns,
            }
        if live is not None and live.stop.is_set():
            raise RuntimeError("user_stop_before_owner_start")
        check_site_stop("owner_connect")
        owner_start_attempted = True
        service.start(timeout_s=config.startup_timeout_s)
        if config.explicit_arm:
            publish_leader()
            check_site_stop("arm")
            wait_command(service.post("arm"))
            publish_leader()
            check_site_stop("start")
            wait_command(
                service.post(
                    "start",
                    value={
                        "mode": config.initial_mode,
                        "position_deg": config.initial_position_deg,
                        "position_speed_deg_s": config.initial_position_speed_deg_s,
                    },
                ),
            )
            if live is not None:
                live.startup = getattr(device, "startup_receipt", None)
        until = (
            None if config.duration_s is None or opening is not None else time.monotonic() + config.duration_s
        )
        finish_deadline = None
        capture_finish_requested = False
        release_quiesced = False
        while finish_deadline is not None or until is None or time.monotonic() < until:
            if monitor is not None and monitor.check_site_stop():
                break
            if (
                opening is not None
                and runtime.opening_guard.end_ns is not None
                and time.perf_counter_ns() >= runtime.opening_guard.end_ns
            ):
                runtime.request_stop("return_time_exhausted")
                break
            if supported and time.perf_counter_ns() >= window_controller.end_ns:
                runtime.request_stop("fv04_supported_window_end")
                break
            if live is not None and live.stop.is_set():
                break
            if not release_quiesced:
                publish_leader()
            snapshot = service.snapshot()
            if rl_session is not None:
                if (
                    snapshot.row["phase"] != "FAULT"
                    and snapshot.row.get("rl", {}).get("requested_stage") == "finished"
                ):
                    if live is not None:
                        live.latest = rl_session.status_row(snapshot.row)
                    break
                try:
                    rl_session.poll()
                except Exception as exc:
                    runtime.request_stop(f"rl_background_failure: {exc}")
                    raise
            if live is not None:
                live.latest = snapshot.row if rl_session is None else rl_session.status_row(snapshot.row)
                if capture is not None:
                    recording_status = capture.status()
                    live.recording = recording_status
                    if recording_status.get("state") == "error":
                        raise RuntimeError(recording_status.get("error") or "Capture recorder failed")
                    if time.monotonic() >= preview_at:
                        live.preview = capture.preview()
                        preview_at = time.monotonic() + 0.25
                if snapshot.row.get("parameter_update") is not None:
                    live.applied = snapshot.row["parameter_update"]
                if live.stop.is_set():
                    break
                pending = None
                if gripper_sequence is not None:
                    if live.save_if_ready(snapshot.row, trace):
                        gripper_sequence.finish_requested = True
                        service.wait_for_phase(ControlPhase.DISABLED, timeout_s=config.shutdown_timeout_s)
                        service.quiesce_after_release(timeout_s=config.shutdown_timeout_s)
                        break
                elif finish_deadline is None and opening is None:
                    pending = live.take()
                if pending is not None:
                    kind, value = pending
                    if rl_session is not None:
                        try:
                            rl_session.validate_request(kind, value, snapshot.row)
                        except ValueError as exc:
                            live.latest = {
                                **snapshot.row,
                                "rl": {
                                    **snapshot.row.get("rl", {}),
                                    "request_error": str(exc),
                                },
                            }
                            continue
                    if kind.startswith("record_"):
                        if capture is None:
                            live.recording = {
                                "state": "error",
                                "active": False,
                                "error": "Prepare recording settings and a seven-joint session before recording",
                            }
                        else:
                            if kind == "record_start" and not value:
                                value = {"config": asdict(config.recording)}
                            if kind == "record_start" and runtime.student is not None:
                                wait_command(service.post("student_episode"))
                            capture.submit(kind, value)
                        continue
                    if kind == "release_and_finish":
                        if value is not None:
                            raise ValueError("release_and_finish uses the configured gripper release")
                        if snapshot.row["phase"] not in (
                            "FORCE_TRACK",
                            "POSITION_HOLD",
                            "APPROACH",
                            "FOLLOW",
                            "FOLLOW_WAIT_CLEAR",
                        ):
                            raise RuntimeError("release_and_finish requires an active non-faulted controller")
                        requested_ns = time.perf_counter_ns()
                        version = service.post("release")
                        trace.metadata["finish_request"] = {
                            "kind": kind,
                            "requested_ns": requested_ns,
                            "command_version": version,
                        }
                    else:
                        version = service.post(kind, value=value)
                    applied = wait_command(version)
                    snapshot = applied
                    if (
                        kind == "rl_command"
                        and applied.row.get("rl", {}).get("requested_stage") == "finished"
                    ):
                        live.latest = rl_session.status_row(applied.row)
                        break
                    if kind == "parameters":
                        live.applied = applied.row.get("parameter_update")
                    elif kind == "release_and_finish":
                        # Keep polling and forwarding fresh leader observations while the
                        # existing bounded release runs. Stop always remains a priority event.
                        finish_deadline = (
                            time.monotonic() + config.teacher.max_release_time_s + config.shutdown_timeout_s
                        )
            if snapshot.row["phase"] == "FAULT":
                raise RuntimeError(snapshot.row.get("failure_reason") or "owner fault")
            if finish_deadline is not None:
                if snapshot.row["phase"] == "DISABLED":
                    trace.metadata["release_and_finish_completed"] = True
                    if not release_quiesced:
                        # Stop the physical session before encoding/saving can
                        # consume its watchdog or bounded validation deadline.
                        # Controller RELEASE has completed normally, so this
                        # close does not turn the episode into a user-stop fault.
                        service.quiesce_after_release(timeout_s=config.shutdown_timeout_s)
                        release_quiesced = True
                        trace.metadata["release_stopped_before_save"] = True
                    if capture is not None:
                        recording_status = capture.status()
                        if not capture_finish_requested and recording_status.get("active"):
                            capture.submit(
                                "record_finish",
                                {"task_result": recording_status.get("task_result", "unknown")},
                            )
                            capture_finish_requested = True
                            finish_deadline = time.monotonic() + 30
                        if capture_finish_requested:
                            if recording_status.get("state") == "error":
                                raise RuntimeError(
                                    "Released demonstration could not be saved: "
                                    + str(recording_status.get("error"))
                                )
                            if recording_status.get("state") != "saved":
                                if time.monotonic() >= finish_deadline:
                                    raise TimeoutError(
                                        "Released demonstration did not finish saving within 30 seconds"
                                    )
                                live.stop.wait(1 / config.runtime.control_hz)
                                continue
                    break
                if time.monotonic() >= finish_deadline:
                    raise TimeoutError("release_and_finish did not reach DISABLED within its release budget")
            # Wake on user stop; control cadence remains solely in OwnerService.
            delay = 1 / config.runtime.control_hz
            if opening is not None and runtime.opening_guard.end_ns is not None:
                delay = min(delay, max(0.0, (runtime.opening_guard.end_ns - time.perf_counter_ns()) * 1e-9))
            if supported:
                delay = min(delay, max(0.0, (window_controller.end_ns - time.perf_counter_ns()) * 1e-9))
            if live is not None:
                live.stop.wait(delay)
            else:
                time.sleep(delay)
        # A supported FV04 bench has no release grant. Preserve the existing Owner stop disposition.
        if (
            not fv04
            and live is None
            and leader is None
            and controller.phase
            in (
                ControlPhase.FORCE_TRACK,
                ControlPhase.POSITION_HOLD,
                ControlPhase.APPROACH,
            )
        ):
            service.wait_for_command(service.post("release"), timeout_s=config.startup_timeout_s)
            service.wait_for_phase(
                ControlPhase.DISABLED, timeout_s=config.teacher.max_release_time_s + config.shutdown_timeout_s
            )
        complete = True
    except BaseException as exc:
        origin = service.fault_origin
        if origin is not None:
            row = origin.row
            trace.metadata["fault_origin"] = {
                **{
                    key: row.get(key)
                    for key in (
                        "tick_id",
                        "failure_reason",
                        "joint_error",
                        "joint_snapshot",
                        "tick_start_ns",
                        "decision_anchor_ns",
                        "loop_elapsed_s",
                    )
                },
                "epoch": origin.epoch,
            }
            if row.get("feedback_valid") is False and row.get("joint_error"):
                note = f"joint_error: {row['joint_error']}"
                if note not in getattr(exc, "__notes__", ()):
                    exc.add_note(note)
        errors.append(exc)
    finally:
        if capture is not None:
            try:
                capture.request_shutdown(error=str(errors[0]) if errors else None)
            except BaseException as exc:
                errors.append(exc)
                complete = False
        try:
            service.stop(timeout_s=config.shutdown_timeout_s)
        except BaseException as exc:
            if not any(exc is existing for existing in errors):
                errors.append(exc)
            complete = False
        if display is not None:
            service.unsubscribe(display)
        if monitor is not None:
            try:
                monitor.close_site_monitor()
                if monitor.observed_stop_ns is not None:
                    trace.metadata["fv04_operator_stop"] = {
                        "observed_ns": monitor.observed_stop_ns,
                        "reason": monitor.observed_reason,
                    }
                    errors.append(RuntimeError(monitor.observed_reason))
                    complete = False
            except BaseException as exc:
                errors.append(exc)
                complete = False
        shutdown = runtime.shutdown_evidence
        if opening is not None:
            trace.metadata["opening_reached"] = runtime.opening_guard.reached
            trace.metadata["opening_deadline_ns"] = runtime.opening_guard.end_ns
            trace.metadata["opening_startup"] = getattr(device, "startup_receipt", None)
            trace.metadata["opening_observations"] = runtime.opening_guard.observations
        if not service.has_resources:
            try:
                _close_student_forward(runtime)
            except BaseException as exc:
                errors.append(exc)
                complete = False
        if not owner_start_attempted and not service.has_resources:
            shutdown = {
                "transport_closed": True,
                "owner_start_attempted": False,
                "fault_disposition": None,
                "completed_ns": time.perf_counter_ns(),
            }
        trace.metadata["shutdown_evidence"] = shutdown
        if capture is not None:
            try:
                capture.close(timeout_s=config.shutdown_timeout_s, error=str(errors[0]) if errors else None)
            except BaseException as exc:
                errors.append(exc)
                complete = False
            if live is not None:
                live.recording = capture.status()
        if leader is not None:
            try:
                leader.stop(timeout_s=config.shutdown_timeout_s)
            except BaseException as exc:
                errors.append(exc)
                complete = False
            trace.metadata["leader_shutdown"] = {
                "resources_retained": leader.has_resources,
                "status": leader.latest().error,
            }
        if rl_session is not None and not service.has_resources:
            try:
                rl_session.close(timeout_s=rl_session.config.session.save_timeout_s)
            except BaseException as exc:
                errors.append(exc)
                complete = False
            if rl_session.sidecar is not None:
                trace.metadata["rl_sidecar"] = rl_session.sidecar.status
            trace.metadata["rl_final"] = rl_session.status_row(runtime.latest_row or {})
            if live is not None:
                live.latest = trace.metadata["rl_final"]
        if gc_callback is not None:
            gc.callbacks.remove(gc_callback)
            trace.metadata["gc_events"] = list(gc_events)
        retained = (
            (service, sensor, trace, leader, capture, rl_session)
            if rl_session is not None
            else (service, sensor, trace, leader, capture)
            if capture is not None
            else (service, sensor, trace, leader)
            if leader is not None
            else (service, sensor, trace)
        )
        if (
            service.has_resources
            or (leader is not None and leader.has_resources)
            or (capture is not None and capture.has_resources)
            or (rl_session is not None and rl_session.has_resources)
        ):
            if live is not None:
                live.latest = {
                    **(runtime.latest_row or {}),
                    "cleanup_pending": True,
                    "cleanup_error": "; ".join(str(error) for error in errors),
                }
            _UNSTOPPED_BENCHES.append(retained)
            errors.append(RuntimeError("Owner or leader shutdown unconfirmed; dependent resources retained"))
            _remember_exit_errors(trace, errors)
        else:
            _close_trace_then_sensor(
                sensor,
                trace,
                terminal_state=str(controller.phase),
                complete=complete,
                started=started,
                errors=errors,
            )
            if sensor.has_resources or trace.has_resources:
                _UNSTOPPED_BENCHES.append(retained)
        if live is not None:
            # The supervisor must retain closure facts even if preparation failed
            # before trace.start() could create a manifest. This is no motor-off claim.
            live.shutdown = shutdown
            if supported or opening is not None or gripper_sequence is not None:
                live.resources_released = not (
                    service.has_resources or sensor.has_resources or trace.has_resources or _UNSTOPPED_BENCHES
                )
    if errors:
        if len(errors) == 1:
            raise errors[0]
        raise BaseExceptionGroup("I-P session failed, including cleanup evidence", errors)
    # A continuous capture has per-grasp checkpoints. Do not materialize an entire
    # batch of 400 Hz observations in RAM on exit. Its reader verifies each grasp.
    if gripper_sequence is not None:
        if trace.failed or not trace.closed:
            raise RuntimeError(trace.failure_reason or "Trace did not close")
        return {"shutdown_evidence": runtime.shutdown_evidence}
    report = validate_trace(config.trace_root)
    report.update(
        hardware_status="hardware_not_tested",
        trace_root=str(config.trace_root.resolve()),
        shutdown_evidence=runtime.shutdown_evidence,
    )
    if capture is not None:
        report["recording"] = capture.status()
    if rl_session is not None:
        report["rl_final"] = trace.metadata.get("rl_final")
    return report


def main():
    """Parse the repository's standard dataclass/draccus CLI and report actual evidence."""
    config = draccus.parse(ForceTeacherRunConfig)
    report = run(config)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
