"""Pure incremental I-P candidates; hardware submission belongs to the owner."""

# SI force symbols match the public control schema.
# ruff: noqa: N803

import math
from dataclasses import replace

from .config import TeacherConfig, finite_number, positive, validate_close_sign
from .types import (
    ContactReference,
    ControlInputs,
    ControlPhase,
    FeedbackStage,
    TeacherProposal,
    contact_feedback_stage,
)

_ACTIVE_PHASES = (
    ControlPhase.FORCE_TRACK,
    ControlPhase.POSITION_HOLD,
    ControlPhase.APPROACH,
    ControlPhase.FOLLOW,
    ControlPhase.FOLLOW_WAIT_CLEAR,
)


class ForceTeacher:
    """Accumulate position once, using only the owner's final submitted reference.

    There is no separate error integral or private force-control position target.
    ``propose`` is pure; only a successful ``commit`` advances force history.
    """

    def __init__(self, config: TeacherConfig, close_sign: int):
        """Validate explicit gains and initialize an inert controller."""
        config.validate()
        validate_close_sign(close_sign)
        self.config = config
        self.close_sign = close_sign
        self.phase = ControlPhase.DISABLED
        self.target_version = 0
        self.fault_reason: str | None = None
        self._revision = 0
        self._last_force_N: float | None = None
        self._filtered_force_N: float | None = None
        self._last_target_N: float | None = None
        self._feedback_rebase = True
        self._first_force_submission = True
        self._release_endpoint_encoded = False
        self._hold_target_deg: float | None = None
        self._hold_speed_deg_s: float | None = None
        self._hybrid_active = False
        self._contact_triggered = False
        self._contact_reference: ContactReference | None = None
        self._last_leader_inputs: ControlInputs | None = None
        self._phase_start_ns: int | None = None
        self._phase_start_q: float | None = None

    @property
    def hold_target_deg(self) -> float | None:
        """Expose the single explicit frozen/manual position goal."""
        return self._hold_target_deg

    @property
    def hold_speed_deg_s(self) -> float | None:
        """Requested speed for the current absolute-position move, if specified."""
        return self._hold_speed_deg_s

    @property
    def contact_alignment_pending(self) -> bool:
        """Retain the log/API field; one-shot contact resets never leave pending work."""
        return False

    @property
    def hybrid_active(self) -> bool:
        """Whether this explicit start selected contact-triggered human following."""
        return self._hybrid_active

    @property
    def contact_reference(self) -> ContactReference | None:
        """Return only the contact reference accepted by a successful submission."""
        return self._contact_reference

    def _reset(self) -> None:
        self._last_force_N = None
        self.reset_feedback_extensions()
        self._first_force_submission = True
        self._release_endpoint_encoded = False
        self._hold_target_deg = None
        self._hold_speed_deg_s = None
        self._hybrid_active = False
        self._contact_triggered = False
        self._contact_reference = None
        self._last_leader_inputs = None
        self._phase_start_ns = self._phase_start_q = None
        self._revision += 1

    def reset_feedback_extensions(self) -> None:
        """Rebase optional feedback on ownership changes without touching hybrid/history contracts."""
        self._filtered_force_N = None
        self._last_target_N = None
        self._feedback_rebase = True

    @staticmethod
    def _validate_reference(now_ns: int, q_measured_deg: float, force_N: float | None = None) -> None:
        if isinstance(now_ns, bool) or not isinstance(now_ns, int) or now_ns < 0:
            raise ValueError("now_ns must be a nonnegative monotonic timestamp")
        finite_number("q_measured_deg", q_measured_deg)
        if force_N is not None:
            finite_number("force_N", force_N)

    def arm(self) -> None:
        """Arming never produces a motion candidate."""
        if self.phase != ControlPhase.DISABLED:
            raise RuntimeError("arm requires DISABLED; a fault needs explicit reset first")
        self._reset()
        self.phase = ControlPhase.ARMED

    def start(
        self,
        now_ns: int,
        q_measured_deg: float,
        *,
        force_N: float | None = None,
        mode: str = "force",
        position_deg: float | None = None,
        position_speed_deg_s: float | None = None,
    ) -> None:
        """Enter the explicitly requested trajectory from the owner's fresh reference."""
        if self.phase != ControlPhase.ARMED:
            raise RuntimeError("start requires explicit arm")
        if mode not in ("force", "approach", "position", "hybrid"):
            raise ValueError("unknown start mode")
        if mode in ("approach", "hybrid") and self.config.gripper_follow_speed_deg_s is None:
            raise ValueError("approach/hybrid requires explicit speed and force threshold")
        if mode == "position":
            finite_number("position_deg", position_deg)
        if position_speed_deg_s is not None:
            if mode != "position":
                raise ValueError("position speed requires position mode")
            positive("position_speed_deg_s", position_speed_deg_s)
        self._validate_reference(now_ns, q_measured_deg, force_N)
        self._reset()
        self.phase = ControlPhase.FORCE_TRACK
        self._contact_triggered = mode in ("approach", "hybrid")
        if not self._contact_triggered:
            self._last_force_N = force_N
        if mode == "approach":
            self.phase = ControlPhase.APPROACH
        elif mode == "hybrid":
            self.phase = ControlPhase.FOLLOW
            self._hybrid_active = True
        elif mode == "position":
            self.phase = ControlPhase.POSITION_HOLD
            self._hold_target_deg = float(position_deg)
            self._hold_speed_deg_s = position_speed_deg_s

    def approach(self, now_ns: int, q_measured_deg: float) -> None:
        """Explicitly re-enter constant-speed closure; force loss never re-enters it."""
        if self.phase not in _ACTIVE_PHASES:
            raise RuntimeError("approach requires an active non-faulted controller")
        if self.config.gripper_follow_speed_deg_s is None:
            raise ValueError("approach requires explicit speed and force threshold")
        self._validate_reference(now_ns, q_measured_deg)
        self._reset()
        self.phase = ControlPhase.APPROACH
        self._contact_triggered = True

    def move_to(
        self,
        now_ns: int,
        q_measured_deg: float,
        position_deg: float,
        position_speed_deg_s: float | None = None,
    ) -> None:
        """Set one absolute hold goal; the owner checks calibration and Safety limits it."""
        finite_number("position_deg", position_deg)
        if position_speed_deg_s is not None:
            positive("position_speed_deg_s", position_speed_deg_s)
        if self.phase not in _ACTIVE_PHASES:
            raise RuntimeError("position requires an active non-faulted controller")
        self._validate_reference(now_ns, q_measured_deg)
        self._reset()
        self.phase = ControlPhase.POSITION_HOLD
        self._hold_target_deg = float(position_deg)
        self._hold_speed_deg_s = position_speed_deg_s

    def resume(self, now_ns: int, q_measured_deg: float, *, force_N: float | None = None) -> None:
        """Resume from fresh inputs, with no integration during the position hold."""
        if self.phase != ControlPhase.POSITION_HOLD:
            raise RuntimeError("resume requires POSITION_HOLD")
        self._validate_reference(now_ns, q_measured_deg, force_N)
        self._reset()
        self.phase = ControlPhase.FORCE_TRACK
        self._last_force_N = force_N

    def release(self, now_ns: int, q_measured_deg: float) -> None:
        """Start an explicit opening trajectory bounded by configured travel and time."""
        if self.phase not in _ACTIVE_PHASES:
            raise RuntimeError("release requires an active non-faulted controller")
        self._validate_reference(now_ns, q_measured_deg)
        self._reset()
        self.phase = ControlPhase.RELEASE
        self._phase_start_ns = now_ns
        self._phase_start_q = q_measured_deg

    def disable(self) -> None:
        """Disable candidates; the owner remains responsible for physical disposition."""
        if self.phase == ControlPhase.FAULT:
            raise RuntimeError("disable cannot clear a latched fault; explicit reset is required")
        self._reset()
        self.phase = ControlPhase.DISABLED

    def fault(self, reason: str) -> None:
        """Latch the first fault and invalidate outstanding candidates."""
        self._reset()
        self.phase = ControlPhase.FAULT
        self.fault_reason = self.fault_reason or reason

    def reset_fault(self) -> None:
        """Reset enters DISABLED and never re-arms hardware."""
        if self.phase != ControlPhase.FAULT:
            raise RuntimeError("reset_fault requires FAULT")
        self._reset()
        self.phase = ControlPhase.DISABLED
        self.fault_reason = None

    def set_target(self, target_N: float) -> None:
        """Preserve measurement history; an independent reference increment is submitted once."""
        self.config.validate_target(target_N)
        if self.phase == ControlPhase.FAULT:
            raise RuntimeError("a target update cannot clear a fault")
        self.config = replace(self.config, force_target_N=float(target_N))
        self.target_version += 1
        self._revision += 1

    def update_config(self, config: TeacherConfig) -> None:
        """Apply one validated bundle; gain changes align the next P increment to zero."""
        config.validate()
        if self.phase == ControlPhase.FAULT:
            raise RuntimeError("a parameter update cannot clear a fault")
        if (
            self.phase == ControlPhase.APPROACH or self._hybrid_active
        ) and config.gripper_follow_speed_deg_s is None:
            raise ValueError("cannot remove approach parameters during closure")
        gains_changed = (
            config.kp_deg_per_N,
            config.ki_deg_per_N_s,
            config.setpoint_gain_deg_per_N,
            config.p_force_filter_tau_s,
        ) != (
            self.config.kp_deg_per_N,
            self.config.ki_deg_per_N_s,
            self.config.setpoint_gain_deg_per_N,
            self.config.p_force_filter_tau_s,
        )
        target_changed = config.force_target_N != self.config.force_target_N
        self.config = config
        if gains_changed:
            self._last_force_N = None
            self.reset_feedback_extensions()
        if target_changed:
            self.target_version += 1
        self._revision += 1

    def _invalid_reason(self, inputs: ControlInputs) -> str | None:
        try:
            for name in ("dt_control_s", "q_measured_deg", "q_prev_sent_deg"):
                finite_number(name, getattr(inputs, name))
            finite_number("left_N", inputs.force.left_N)
            finite_number("right_N", inputs.force.right_N)
        except ValueError:
            return "invalid_numeric_input"
        if inputs.dt_control_s <= 0:
            return "dt_out_of_budget"
        if isinstance(inputs.now_ns, bool) or not isinstance(inputs.now_ns, int) or inputs.now_ns < 0:
            return "invalid_timestamp"
        if not inputs.joint_valid or not inputs.force.is_valid or inputs.force.unit != "N":
            return "invalid_feedback"
        if self._hybrid_active:
            try:
                finite_number("gripper_intent_deg", inputs.intent_position_deg)
                if inputs.policy_intent is None:
                    finite_number("leader_raw_gripper_deg", inputs.leader_raw_gripper_deg)
            except ValueError:
                return "invalid_hybrid_leader"
            if (
                type(inputs.intent_sequence) is not int
                or inputs.intent_sequence < 0
                or type(inputs.intent_captured_ns) is not int
                or not 0 <= inputs.intent_captured_ns <= inputs.now_ns
            ):
                return "invalid_hybrid_leader_evidence"
            previous = self._last_leader_inputs
            if previous is not None and (
                inputs.intent_sequence < previous.intent_sequence
                or inputs.intent_captured_ns < previous.intent_captured_ns
            ):
                return "nonmonotonic_hybrid_leader"
        return None

    def _new_leader_sample(self, inputs: ControlInputs, reference: ControlInputs | ContactReference) -> bool:
        # Distinct planned steps may share one source observation; measured leader
        # samples retain their original strict time-and-sequence rule.
        later_time = (
            inputs.intent_captured_ns >= reference.intent_captured_ns
            if inputs.policy_intent is not None and reference.policy_intent is not None
            else inputs.intent_captured_ns > reference.intent_captured_ns
        )
        return inputs.intent_sequence > reference.intent_sequence and later_time

    def _opening_past_contact(self, inputs: ControlInputs) -> bool:
        reference = self._contact_reference
        previous = self._last_leader_inputs
        if (
            reference is None
            or previous is None
            or not self._new_leader_sample(inputs, reference)
            or not self._new_leader_sample(inputs, previous)
            or self.close_sign * (inputs.intent_position_deg - previous.intent_position_deg) >= -1e-8
        ):
            return False
        leader = self.close_sign * inputs.intent_position_deg
        return (
            leader
            < min(
                self.close_sign * reference.intent_position_deg,
                self.close_sign * reference.follower_gripper_deg,
                self.close_sign * inputs.q_measured_deg,
            )
            - 1e-8
        )

    def propose(self, inputs: ControlInputs, *, force_feedback: bool = True) -> TeacherProposal:
        """Compute an immutable candidate without advancing any controller state."""
        proposal = TeacherProposal(
            revision=self._revision,
            phase=self.phase,
            next_phase=self.phase,
            inputs=inputs,
            command_enabled=False,
            target_N=self.config.force_target_N,
            target_version=self.target_version,
            error_N=0.0,
            delta_i_deg=0.0,
            delta_p_deg=0.0,
            delta_raw_deg=0.0,
            u_raw_deg_s=0.0,
            q_candidate_deg=inputs.q_prev_sent_deg,
            failure_reason=self.fault_reason,
            contact_reference=self._contact_reference,
        )
        if self.phase in (ControlPhase.DISABLED, ControlPhase.FAULT):
            return proposal
        reason = self._invalid_reason(inputs)
        if reason:
            return replace(proposal, next_phase=ControlPhase.FAULT, failure_reason=reason)
        if self.phase == ControlPhase.ARMED:
            return proposal
        cfg = self.config
        error = cfg.force_target_N - inputs.force.mean_N
        delta_i = delta_p = delta_contact = delta_setpoint = delta = 0.0
        next_phase = self.phase
        contact_reference = self._contact_reference
        tag = "inactive"
        if self.phase == ControlPhase.APPROACH and inputs.force.mean_N >= cfg.contact_force_threshold_N:
            next_phase = ControlPhase.FORCE_TRACK
        elif self.phase == ControlPhase.FOLLOW and inputs.force.mean_N >= cfg.contact_force_threshold_N:
            next_phase = ControlPhase.FORCE_TRACK
            contact_reference = ContactReference(
                timestamp_ns=inputs.now_ns,
                leader_gripper_deg=inputs.leader_gripper_deg,
                leader_raw_gripper_deg=inputs.leader_raw_gripper_deg,
                leader_sequence=inputs.leader_sequence,
                leader_captured_ns=inputs.leader_captured_ns,
                follower_gripper_deg=inputs.q_measured_deg,
                q_prev_sent_deg=inputs.q_prev_sent_deg,
                policy_intent=inputs.policy_intent,
            )
        elif (
            self._hybrid_active
            and self.phase == ControlPhase.FORCE_TRACK
            and self._opening_past_contact(inputs)
        ):
            next_phase = ControlPhase.FOLLOW_WAIT_CLEAR
        elif self.phase == ControlPhase.FOLLOW_WAIT_CLEAR:
            previous = self._last_leader_inputs
            if (
                inputs.force.mean_N < cfg.contact_force_threshold_N
                and previous is not None
                and self._new_leader_sample(inputs, previous)
                and self.close_sign * (inputs.intent_position_deg - previous.intent_position_deg) > 1e-8
            ):
                next_phase = ControlPhase.FOLLOW
                contact_reference = None
        stage = contact_feedback_stage(self.phase, next_phase) if self._contact_triggered else None
        settled_tracking = self.phase == next_phase == ControlPhase.FORCE_TRACK
        feedback_active = settled_tracking and force_feedback
        p_force = inputs.force.mean_N
        p_filter_active = feedback_active and cfg.p_force_filter_tau_s > 0
        previous_p_force = self._last_force_N
        if p_filter_active and self._filtered_force_N is not None:
            alpha = -math.expm1(-inputs.dt_control_s / cfg.p_force_filter_tau_s)
            p_force = self._filtered_force_N + alpha * (p_force - self._filtered_force_N)
            previous_p_force = self._filtered_force_N
        extensions_enabled = cfg.setpoint_gain_deg_per_N > 0 or cfg.p_force_filter_tau_s > 0
        if (
            feedback_active
            and extensions_enabled
            and self._feedback_rebase
            and self._filtered_force_N is None
        ):
            previous_p_force = None
        reference = cfg.force_target_N if self._last_target_N is None else self._last_target_N
        if not settled_tracking or self._feedback_rebase:
            reference = cfg.force_target_N
        if feedback_active and cfg.setpoint_gain_deg_per_N > 0:
            delta_setpoint = cfg.setpoint_gain_deg_per_N * (cfg.force_target_N - reference)
        if feedback_active and previous_p_force is not None and not self._first_force_submission:
            delta_p = -cfg.kp_deg_per_N * (p_force - previous_p_force)
        if stage == FeedbackStage.RESET:
            delta_contact = -max(0.0, self.close_sign * (inputs.q_prev_sent_deg - inputs.q_measured_deg))
            delta = delta_contact
            tag = "contact_reference_reset"
        elif next_phase == ControlPhase.FORCE_TRACK:
            if feedback_active and abs(error) > cfg.integral_deadband_N:
                delta_i = cfg.ki_deg_per_N_s * inputs.dt_control_s * error
            delta = delta_i + delta_p + delta_setpoint
            tag = (
                "deadband"
                if abs(error) <= cfg.integral_deadband_N
                else ("low_force_recovery" if error > 0 else "high_force_recovery")
            )
        elif next_phase in (ControlPhase.FOLLOW, ControlPhase.FOLLOW_WAIT_CLEAR):
            delta = self.close_sign * (inputs.intent_position_deg - inputs.q_prev_sent_deg)
            step = cfg.gripper_follow_speed_deg_s * inputs.dt_control_s
            delta = max(-step, min(step, delta))
            tag = "follow" if next_phase == ControlPhase.FOLLOW else "follow_wait_clear"
        elif self.phase == ControlPhase.APPROACH:
            delta = cfg.gripper_follow_speed_deg_s * inputs.dt_control_s
            tag = "position_approach"
        elif self.phase == ControlPhase.POSITION_HOLD:
            delta = self.close_sign * (self._hold_target_deg - inputs.q_prev_sent_deg)
            if self._hold_speed_deg_s is not None:
                step = self._hold_speed_deg_s * inputs.dt_control_s
                delta = max(-step, min(step, delta))
            tag = "position_hold"
        elif self.phase == ControlPhase.RELEASE:
            elapsed = (inputs.now_ns - self._phase_start_ns) / 1e9
            # Compare to one representable endpoint. Subtracting two positions
            # to recompute total travel can leave a sub-ULP remainder forever.
            endpoint = self._phase_start_q - self.close_sign * cfg.release_travel_deg
            remaining = self.close_sign * (inputs.q_prev_sent_deg - endpoint)
            if elapsed < 0:
                reason = "nonmonotonic_phase_time"
            elif self._release_endpoint_encoded or remaining <= 0:
                next_phase = ControlPhase.DISABLED
            elif elapsed >= cfg.max_release_time_s:
                reason = "release_budget_exhausted"
            else:
                delta = -min(cfg.release_speed_deg_s * inputs.dt_control_s, remaining)
            tag = "release"
        candidate = inputs.q_prev_sent_deg + self.close_sign * delta
        rate = delta / inputs.dt_control_s
        if not all(
            math.isfinite(value)
            for value in (
                error,
                delta_i,
                delta_p,
                delta_contact,
                delta_setpoint,
                p_force,
                delta,
                candidate,
                rate,
            )
        ):
            reason = "nonfinite_control_arithmetic"
        if reason:
            next_phase = ControlPhase.FAULT
            error = delta_i = delta_p = delta_contact = delta_setpoint = delta = rate = 0.0
            candidate = inputs.q_prev_sent_deg
        report_p_reference = feedback_active or (stage is None and force_feedback)
        return replace(
            proposal,
            next_phase=next_phase,
            command_enabled=next_phase not in (ControlPhase.DISABLED, ControlPhase.FAULT),
            error_N=error,
            delta_i_deg=delta_i,
            delta_p_deg=delta_p,
            delta_contact_deg=delta_contact,
            delta_setpoint_deg=delta_setpoint,
            p_force_N=p_force if report_p_reference else None,
            p_filter_active=p_filter_active,
            setpoint_reference_N=reference if report_p_reference else None,
            teacher_feedback_active=feedback_active,
            feedback_stage=stage,
            delta_raw_deg=delta,
            u_raw_deg_s=rate,
            q_candidate_deg=candidate,
            tracking_tag=tag,
            failure_reason=reason,
            transition=None if next_phase == self.phase else f"{self.phase}->{next_phase}",
            contact_reference=contact_reference,
        )

    def commit(
        self,
        proposal: TeacherProposal,
        *,
        q_sent_deg: float | None = None,
        q_accepted_deg: float | None = None,
        software_success: bool = False,
        safety_override: bool = False,
        i_blocked: bool = False,
    ) -> None:
        """Advance history only after the owner reports a successful final wire submission."""
        if proposal.revision != self._revision or proposal.phase != self.phase:
            raise ValueError("stale or already committed Teacher proposal")
        if proposal.next_phase == ControlPhase.FAULT:
            self.fault(proposal.failure_reason or "controller_fault")
            return
        if safety_override:
            self.fault("safety_override")
            return
        if proposal.command_enabled:
            if not software_success or q_sent_deg is None:
                self.fault("send_failed_or_unknown")
                return
            finite_number("q_sent_deg", q_sent_deg)
            if q_accepted_deg is not None:
                finite_number("q_accepted_deg", q_accepted_deg)
            if self._hybrid_active:
                self._contact_reference = proposal.contact_reference
                self._last_leader_inputs = proposal.inputs
            if proposal.phase == ControlPhase.RELEASE:
                endpoint = self._phase_start_q - self.close_sign * self.config.release_travel_deg
                # The accepted endpoint must survive both safety and driver
                # clipping. Only then does a repeated identical wire target
                # establish that this endpoint has no finer encoded step.
                self._release_endpoint_encoded = (
                    proposal.q_candidate_deg == endpoint
                    and q_accepted_deg == endpoint
                    and q_sent_deg == proposal.inputs.q_prev_sent_deg
                    and q_sent_deg != proposal.q_candidate_deg
                )
            if proposal.teacher_feedback_active:
                self._last_force_N = proposal.inputs.force.mean_N
                self._filtered_force_N = proposal.p_force_N
                self._last_target_N = proposal.target_N
                self._feedback_rebase = False
                self._first_force_submission = False
            elif proposal.feedback_stage == FeedbackStage.RESET:
                # A submitted pure reset seeds measurement-P for the next tick.
                # Keep setpoint rebasing until the first actual feedback decision.
                self.reset_feedback_extensions()
                self._last_force_N = proposal.inputs.force.mean_N
                self._filtered_force_N = proposal.inputs.force.mean_N
                self._first_force_submission = False
            else:
                # Non-feedback ownership does not retain Teacher feedback history.
                # Preserve the historical measurement reference in direct force runs.
                self._last_force_N = None if self._contact_triggered else proposal.inputs.force.mean_N
                self._first_force_submission = self._contact_triggered
                self.reset_feedback_extensions()
        self.phase = proposal.next_phase
        if self.phase == ControlPhase.DISABLED:
            self._reset()
        else:
            self._revision += 1
