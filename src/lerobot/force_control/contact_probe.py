"""Operator-authorized one-step contact diagnostics for the existing gripper Owner."""

# ruff: noqa: N815

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING

from .config import finite_number, positive
from .types import ControlPhase

if TYPE_CHECKING:
    from .hardware_types import JointSendResult
    from .runtime import ForceRuntime
    from .types import ControlInputs, ForceObservation, TeacherProposal

NS_PER_MS = 1_000_000
START_KEYS = ("left_N", "right_N", "measured_close_deg", "trend_left_N_s", "trend_right_N_s", "lead_deg")
DIRECTIONS = {"open": -1, "hold": 0, "close": 1}


@dataclass(frozen=True)
class ContactProbeProfile:
    """Calibrated limits for one object, one support fixture, one preload and one step size."""

    source: str
    calibration_id: str
    object_id: str
    condition_id: str
    grasp_point: str
    support: str
    preload_N: float
    start_limits: dict[str, tuple[float, float]]
    match_max_span: dict[str, float]
    motor_angle_deg: tuple[float, float]
    ceiling_left_N: float
    ceiling_right_N: float
    step_deg: float
    minimum_distinct_command_deg: float
    receipt_tolerance_deg: float
    angle_resolution_deg: float
    force_label_tolerance_ms: float
    position_label_tolerance_ms: float
    hold_ms: float
    dispatch_ms: float
    settle_ms: float
    recovery_timeout_ms: float
    start_by_unloading: bool = False

    def validate(self):
        """Reject incomplete or internally inconsistent calibration limits."""
        if self.source not in ("onsite_calibration", "mock"):
            raise ValueError("Specify onsite_calibration or mock as the profile source")
        if type(self.start_by_unloading) is not bool:
            raise ValueError("start_by_unloading must be boolean")
        for name in ("calibration_id", "object_id", "condition_id", "grasp_point", "support"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must identify this setup")
        if set(self.start_limits) != set(START_KEYS) or set(self.match_max_span) != set(START_KEYS):
            raise ValueError("Specify limits and matching spans for all six start measurements")
        for name, (low, high) in (*self.start_limits.items(), ("motor_angle_deg", self.motor_angle_deg)):
            if finite_number(name, low) >= finite_number(name, high):
                raise ValueError(f"{name} needs an increasing pair of bounds")
        for key, value in self.match_max_span.items():
            positive(key, value)
        for name in (
            "preload_N",
            "ceiling_left_N",
            "ceiling_right_N",
            "step_deg",
            "minimum_distinct_command_deg",
            "receipt_tolerance_deg",
            "angle_resolution_deg",
            "force_label_tolerance_ms",
            "position_label_tolerance_ms",
            "hold_ms",
            "dispatch_ms",
            "settle_ms",
            "recovery_timeout_ms",
        ):
            positive(name, getattr(self, name))
        for key, ceiling in (("left_N", self.ceiling_left_N), ("right_N", self.ceiling_right_N)):
            low, high = self.start_limits[key]
            if not 0 <= low < high < ceiling:
                raise ValueError(f"{key} start band must fit below its probe ceiling")
        if (
            not 2 * self.receipt_tolerance_deg
            < self.minimum_distinct_command_deg
            <= self.step_deg - self.receipt_tolerance_deg
        ):
            raise ValueError("Probe steps must remain distinct after submission tolerance")
        if not self.hold_ms > self.dispatch_ms or self.recovery_timeout_ms <= self.settle_ms:
            raise ValueError("Provide time to observe after dispatch and to settle during recovery")

    def check_controller(self, teacher, safety):
        """Check compatibility without changing the existing safety profile."""
        if self.preload_N != teacher.force_target_N:
            raise ValueError("Probe preload must match the current Teacher target")
        positive("contact_force_threshold_N", teacher.contact_force_threshold_N)
        low_left, high_left = self.start_limits["left_N"]
        low_right, high_right = self.start_limits["right_N"]
        if not (low_left + low_right) / 2 <= self.preload_N <= (high_left + high_right) / 2:
            raise ValueError("The preload must fit inside the calibrated two-finger start bands")
        if (high_left + high_right) / 2 < teacher.contact_force_threshold_N:
            raise ValueError("The two-finger bands must admit the original Teacher contact threshold")
        low = safety.soft_q_min_deg if safety.soft_q_min_deg is not None else safety.q_min_deg
        high = safety.soft_q_max_deg if safety.soft_q_max_deg is not None else safety.q_max_deg
        if not low <= self.motor_angle_deg[0] < self.motor_angle_deg[1] <= high:
            raise ValueError("Probe angle limits must lie inside the existing working range")
        if (
            self.ceiling_left_N > safety.hard_force_limit_left_N
            or self.ceiling_right_N > safety.hard_force_limit_right_N
        ):
            raise ValueError("Probe force ceilings must fit under existing per-finger protection")


class PilotPreload:
    """Track consecutive completed Owner ticks, independent of display refreshes."""

    def __init__(self, profile: ContactProbeProfile, max_gap_s: float):
        """Use the registered dwell and the Owner's existing maximum control interval."""
        self.profile = profile
        self.max_gap_ns = round(max_gap_s * 1e9)
        self.settle_ns = round(profile.settle_ms * NS_PER_MS)
        self.margin = min(profile.match_max_span[k] for k in ("left_N", "right_N")) / 3
        self.reset()

    def reset(self):
        """Discard prior contact evidence on reset or a change of control stage."""
        self.last = self.since_ns = None

    def _in_band(self, row, reference):
        angle = row.get("q_measured_deg")
        if not row.get("force_valid") or not row.get("feedback_valid") or angle is None or reference is None:
            return False
        sign = row["close_sign"]
        measured = {
            "left_N": row["force_left_N"],
            "right_N": row["force_right_N"],
            "measured_close_deg": sign * angle,
            "lead_deg": sign * (reference - angle),
        }
        return abs(row["force_mean_N"] - self.profile.preload_N) <= self.margin and all(
            self.profile.start_limits[k][0] <= v <= self.profile.start_limits[k][1]
            for k, v in measured.items()
        )

    def _next(self, row):
        if self.last is None:
            return False
        epoch, tick, at = self.last
        return (
            row["epoch"] == epoch
            and row["tick_id"] == tick + 1
            and 0 < row["decision_anchor_ns"] - at <= self.max_gap_ns
        )

    def observe(self, row):
        """Return the start of this uninterrupted span, or None outside it."""
        identity = row.get("epoch"), row.get("tick_id"), row.get("decision_anchor_ns")
        if (
            not all(type(v) is int for v in identity)
            or row.get("phase") != "FORCE_TRACK"
            or row.get("contact_alignment_pending")
            or row.get("send_status") != "submitted"
            or row.get("clip_flags")
            or row.get("safety_override")
            or not self._in_band(row, row.get("q_sent_deg"))
        ):
            self.reset()
        elif identity != self.last:
            if not self._next(row):
                self.since_ns = row["decision_anchor_ns"]
            self.last = identity
        return self.since_ns

    def permits(self, row):
        """Recheck the next measurement against the last submitted reference before switching."""
        return (
            row is not None
            and self._next(row)
            and self.last[2] - self.since_ns >= self.settle_ns
            and self._in_band(row, row.get("q_prev_sent_deg"))
        )


@dataclass(frozen=True)
class ProbeRequest:
    """One absolute reference plan preregistered on the host monotonic clock."""

    request_id: str
    action: str
    known_at_ns: int
    start_by_ns: int
    hold_until_ns: int
    q_base_deg: float
    q_target_deg: float
    candidate_delta_deg: float
    match_group: str

    @classmethod
    def issue(cls, profile, *, request_id, action, now_ns, base_deg, close_sign, match_group):
        """Create the whole absolute-reference plan before posting it to Owner."""
        delta = DIRECTIONS[action] * profile.step_deg
        return cls(
            request_id,
            action,
            now_ns,
            now_ns + round(profile.dispatch_ms * NS_PER_MS),
            now_ns + round(profile.hold_ms * NS_PER_MS),
            base_deg,
            base_deg + close_sign * delta,
            delta,
            match_group,
        )


class ContactProbe:
    """State touched only on the sole Owner thread. It proposes targets and never sends them."""

    def __init__(self, profile: ContactProbeProfile):
        """Create a disarmed probe, available only by explicit command."""
        profile.validate()
        self.profile = profile
        self.baseline: float | None = None
        self.pending: ProbeRequest | None = None
        self.active: ProbeRequest | None = None
        self.registered_start_state: dict | None = None
        self.wire_reference: float | None = None
        self.restoring = False
        self.stable_since: int | None = None
        self.event: dict | None = None

    @property
    def locked(self):
        """Whether the probe is responsible for the gripper reference."""
        return self.baseline is not None

    def command(self, runtime: ForceRuntime, command, now_ns: int, measured: float, force: ForceObservation):
        """Consume explicit lock/probe intents and guard mode changes during a diagnostic."""
        if (
            command.kind == "start"
            and self.profile.start_by_unloading
            and (force is None or not force.is_valid or force.mean_N <= self.profile.preload_N)
        ):
            raise RuntimeError("probe_unloading_start_requires_loaded_contact")
        if command.kind == "probe_lock":
            reference = runtime.last_sent
            prior = runtime.latest_row or {}
            if (
                self.locked
                or runtime.controller.phase != ControlPhase.FORCE_TRACK
                or runtime.mode != "TEACHER"
                or runtime.last_success_tick is None
                or reference is None
                or prior.get("clip_flags")
                or prior.get("safety_override")
            ):
                self.event = {"status": "lock_rejected", "reason": "require_unmodified_teacher_preload"}
                return True
            self.profile.check_controller(runtime.controller.config, runtime.safety.config)
            low, high = self.profile.motor_angle_deg
            margin = self.profile.step_deg + self.profile.receipt_tolerance_deg
            if (
                not low + margin <= reference <= high - margin
                or not low <= measured <= high
                or not force.is_valid
                or force.mean_N < runtime.controller.config.contact_force_threshold_N
                or not all(
                    self.in_start_band(key, value)
                    for key, value in (
                        ("left_N", force.left_N),
                        ("right_N", force.right_N),
                        ("measured_close_deg", runtime.controller.close_sign * measured),
                        ("lead_deg", runtime.controller.close_sign * (reference - measured)),
                    )
                )
            ):
                self.event = {"status": "lock_rejected", "reason": "initial_contact_or_motion_envelope"}
                return True
            runtime.controller.move_to(now_ns, measured, reference)
            self.baseline = reference
            return True
        if command.kind == "contact_probe":
            if not isinstance(command.value, ProbeRequest):
                raise ValueError("Contact probe requires a preregistered request")
            request = command.value
            if not self.locked or self.active is not None:
                self.event = {
                    "status": "rejected",
                    "request_id": request.request_id,
                    "reason": "not_idle_locked",
                }
            else:
                self.pending = request
            return True
        if self.locked:
            if command.kind == "release" or (command.kind == "resume" and self.active is None):
                self.event = {
                    "status": "interrupted" if self.active else "unlocked",
                    "request_id": self.active.request_id if self.active else None,
                    "reason": f"operator_{command.kind}",
                }
                self.clear()
                return False
            if command.kind not in ("disable", "end_episode", "discard"):
                self.event = {"status": "command_rejected", "reason": f"locked:{command.kind}"}
                return True
        return False

    def clear(self):
        """Forget pending and active references on exit or fault."""
        self.baseline = self.pending = self.active = self.wire_reference = self.stable_since = None
        self.restoring = False
        self.registered_start_state = None

    def in_start_band(self, key, value):
        """Test a start measurement in its calibrated coordinates."""
        low, high = self.profile.start_limits[key]
        return low <= value <= high

    def guard_unloading_angle(self, measured, safety):
        """Use the site working bounds before enabling and throughout an unloading-start trial."""
        if not self.profile.start_by_unloading:
            return
        resolution = self.profile.angle_resolution_deg
        if safety.soft_q_min_deg is None or safety.soft_q_max_deg is None:
            raise RuntimeError("probe_unloading_requires_reviewed_working_bounds")
        if not safety.soft_q_min_deg - resolution <= measured <= safety.soft_q_max_deg + resolution:
            raise RuntimeError("probe_measured_angle_outside_reviewed_working_bounds")

    def guard_force(self, valid: bool, left: float | None, right: float | None):
        """Enforce local supplemental ceilings on every native sample while locked."""
        if not self.locked:
            return
        if not valid:
            raise RuntimeError("probe_invalid_native_force")
        if left >= self.profile.ceiling_left_N:
            raise RuntimeError("probe_left_force_ceiling")
        if right >= self.profile.ceiling_right_N:
            raise RuntimeError("probe_right_force_ceiling")

    def start_state(self, inputs, runtime):
        """Estimate the two last-20-ms trends from causal native samples."""
        force = inputs.force
        sign = runtime.controller.close_sign
        samples = runtime.sensor.read_window(inputs.now_ns - 20 * NS_PER_MS, inputs.now_ns)
        origin = min(
            (sample for sample in samples if sample.is_valid and sample.timestamp_ns < force.timestamp_ns),
            key=lambda sample: (sample.timestamp_ns, sample.sequence),
            default=None,
        )
        trend_left = trend_right = None
        if origin is not None:
            per_second = 1e9 / (force.timestamp_ns - origin.timestamp_ns)
            trend_left = (force.left_N - origin.values[runtime.config.left_feature]) * per_second
            trend_right = (force.right_N - origin.values[runtime.config.right_feature]) * per_second
        return dict(
            zip(
                START_KEYS,
                (
                    force.left_N,
                    force.right_N,
                    sign * inputs.q_measured_deg,
                    trend_left,
                    trend_right,
                    sign * (inputs.q_prev_sent_deg - inputs.q_measured_deg),
                ),
                strict=True,
            )
        )

    def propose(self, runtime: ForceRuntime, inputs: ControlInputs, proposal: TeacherProposal, row):
        """Take ownership of only the proposal, with normal Safety still deciding every send."""
        request, self.pending = self.pending, None
        if request is not None:
            row["probe_registration"] = asdict(request)
        low, high = self.profile.motor_angle_deg
        if not low <= inputs.q_measured_deg <= high:
            raise RuntimeError("probe_measured_angle_outside_envelope")
        now = inputs.now_ns
        active = self.active
        if active is not None and now >= active.hold_until_ns and not self.restoring:
            self.restoring = True
            self.stable_since = None
        ready, state, out_of_band = False, None, []
        if active is None or self.restoring:
            state = self.start_state(inputs, runtime)
            out_of_band = [
                key for key, value in state.items() if value is None or not self.in_start_band(key, value)
            ]
            if inputs.force.mean_N < runtime.controller.config.contact_force_threshold_N:
                out_of_band.append("contact_threshold")
            if inputs.q_prev_sent_deg != self.baseline:
                out_of_band.append("baseline_reference")
            if out_of_band:
                self.stable_since = None
            elif self.stable_since is None:
                self.stable_since = now
            ready = (
                self.stable_since is not None
                and now - self.stable_since >= self.profile.settle_ms * NS_PER_MS
            )
        if request is not None:
            expected = ProbeRequest.issue(
                self.profile,
                request_id=request.request_id,
                action=request.action,
                now_ns=request.known_at_ns,
                base_deg=self.baseline,
                close_sign=runtime.controller.close_sign,
                match_group=request.match_group,
            )
            if request != expected or not 0 <= request.known_at_ns < now <= request.start_by_ns:
                self.event = {
                    "status": "rejected",
                    "request_id": request.request_id,
                    "reason": "stale_or_changed_plan",
                }
            elif not ready:
                self.event = {
                    "status": "rejected",
                    "request_id": request.request_id,
                    "reason": "start_state_not_settled",
                }
            else:
                self.active = active = request
                self.registered_start_state = state
                self.stable_since = None
        stage = "idle"
        target = self.baseline
        if active is not None and not self.restoring:
            stage = "hold"
            target = active.q_target_deg if self.wire_reference is None else self.wire_reference
        elif active is not None:
            stage = "recovered" if ready else "restore"
            if (
                now >= active.hold_until_ns + round(self.profile.recovery_timeout_ms * NS_PER_MS)
                and not ready
            ):
                raise RuntimeError("probe_recovery_timeout")
        row["probe"] = {
            "stage": stage,
            "request_id": None if active is None else active.request_id,
            "ready": stage in ("idle", "recovered") and ready,
            "start_state": state,
            "registered_start_state": self.registered_start_state,
            "out_of_band": out_of_band,
            "q_base_deg": self.baseline,
            "q_planned_deg": target,
            "hold_until_ns": None if active is None else active.hold_until_ns,
            "send_by_ns": (active.start_by_ns if self.wire_reference is None else active.hold_until_ns)
            if stage == "hold"
            else None,
        }
        delta = runtime.controller.close_sign * (target - inputs.q_prev_sent_deg)
        return replace(
            proposal,
            q_candidate_deg=target,
            delta_raw_deg=delta,
            u_raw_deg_s=delta / inputs.dt_control_s,
            tracking_tag="contact_probe",
            teacher_feedback_active=False,
        )

    def check_receipt(self, row, result: JointSendResult):
        """Stop at any clipped, altered or unconfirmed reference."""
        probe = row["probe"]
        reference = result.submitted_deg
        if (
            result.clipped_deg != result.candidate_deg
            or abs(reference - probe["q_planned_deg"]) > self.profile.receipt_tolerance_deg
            or not self.profile.motor_angle_deg[0] <= reference <= self.profile.motor_angle_deg[1]
            or result.write_completed_ns is None
            or not result.send_start_ns <= result.write_completed_ns <= result.send_end_ns
        ):
            raise RuntimeError("probe_submission_changed_or_unverified")
        if probe["stage"] == "hold":
            if result.write_completed_ns >= probe["send_by_ns"]:
                raise RuntimeError("probe_write_after_registered_deadline")
            if self.wire_reference is None:
                self.wire_reference = reference
            elif reference != self.wire_reference:
                raise RuntimeError("probe_held_wire_reference_changed")
        elif reference != self.baseline:
            raise RuntimeError("probe_baseline_submission_changed")

    def finish(self, row):
        """Attach outcomes to the Owner row before the recorder receives it."""
        if self.event is not None:
            row["probe_event"], self.event = self.event, None
        active = self.active
        if row["phase"] == str(ControlPhase.FAULT) and (self.locked or active):
            row["probe_terminal"] = {
                "status": "failed",
                "request_id": active.request_id if active else None,
                "reason": row["failure_reason"],
            }
            self.clear()
        elif active is not None and row.get("probe", {}).get("stage") == "recovered":
            row["probe_terminal"] = {"status": "recovered", "request_id": active.request_id}
            self.active = self.wire_reference = None
            self.registered_start_state = None
            self.restoring = False
