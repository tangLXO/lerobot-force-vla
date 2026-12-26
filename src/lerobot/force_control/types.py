"""Immutable, hardware-independent inputs and I-P position candidates."""

# Unit symbols identify control diagnostics, not Sensor feature keys.
# ruff: noqa: N802, N815

from dataclasses import dataclass
from enum import StrEnum


class ControlPhase(StrEnum):
    """Operator motion and the explicitly started hybrid grasp lifecycle."""

    DISABLED = "DISABLED"
    ARMED = "ARMED"
    APPROACH = "APPROACH"
    FOLLOW = "FOLLOW"
    FORCE_TRACK = "FORCE_TRACK"
    FOLLOW_WAIT_CLEAR = "FOLLOW_WAIT_CLEAR"
    POSITION_HOLD = "POSITION_HOLD"
    RELEASE = "RELEASE"
    FAULT = "FAULT"


HANDOFF_CONTRACT = "reset_then_feedback_v1"


class FeedbackStage(StrEnum):
    """Decision-time stages of a contact-triggered control session."""

    PRE_CONTACT = "pre_contact"
    RESET = "reset"
    FORCE_FEEDBACK = "force_feedback"
    INACTIVE = "inactive"


def contact_feedback_stage(phase: str, next_phase: str) -> FeedbackStage:
    """Classify the selected transition even when the reset increment is zero."""
    if phase in (ControlPhase.APPROACH, ControlPhase.FOLLOW):
        if next_phase == ControlPhase.FORCE_TRACK:
            return FeedbackStage.RESET
        if next_phase == phase:
            return FeedbackStage.PRE_CONTACT
    if phase == ControlPhase.FOLLOW_WAIT_CLEAR and next_phase == ControlPhase.FOLLOW:
        return FeedbackStage.PRE_CONTACT
    if phase == next_phase == ControlPhase.FORCE_TRACK:
        return FeedbackStage.FORCE_FEEDBACK
    return FeedbackStage.INACTIVE


def logged_feedback_stage(row: dict) -> FeedbackStage | None:
    """Validate the new decision evidence without interpreting historical rows anew."""
    contract, stage = row.get("handoff_contract"), row.get("feedback_stage")
    if contract is None and stage is None:
        return None
    if contract != HANDOFF_CONTRACT or row.get("mode") == "TELEOP":
        raise ValueError("Invalid contact handoff contract")
    phase = row["phase_before"]
    transition = row.get("transition")
    before, after = transition.split("->") if transition else (phase, phase)
    expected = contact_feedback_stage(phase, after)
    if before != phase or stage != expected:
        raise ValueError("Contact feedback stage disagrees with decision phase")
    return expected


@dataclass(frozen=True)
class ForceObservation:
    """One causal semantic sample, without a second calibration/filter."""

    left_N: float
    right_N: float
    timestamp_ns: int
    arrival_timestamp_ns: int
    sequence: int
    is_valid: bool = True
    status: str = "ok"
    unit: str = "N"
    calibration_id: str = "driver_semantic"
    filter_id: str = "none"

    @property
    def mean_N(self) -> float:
        """Return the signed mean without overflowing the sum."""
        return self.left_N / 2 + self.right_N / 2


@dataclass(frozen=True)
class PolicyGripperIntent:
    """A policy action step, carrying its original local observation time."""

    position_deg: float
    sequence: int
    captured_ns: int


class _IntentFields:
    """Resolve controller intent without relabelling policy output as leader measurement."""

    policy_intent: PolicyGripperIntent | None
    leader_gripper_deg: float | None
    leader_sequence: int | None
    leader_captured_ns: int | None

    @property
    def intent_position_deg(self):
        return self.policy_intent.position_deg if self.policy_intent is not None else self.leader_gripper_deg

    @property
    def intent_sequence(self):
        return self.policy_intent.sequence if self.policy_intent is not None else self.leader_sequence

    @property
    def intent_captured_ns(self):
        return self.policy_intent.captured_ns if self.policy_intent is not None else self.leader_captured_ns


@dataclass(frozen=True)
class ControlInputs(_IntentFields):
    """Inputs actually visible at one host-monotonic decision anchor."""

    now_ns: int
    dt_control_s: float
    q_measured_deg: float
    q_prev_sent_deg: float
    force: ForceObservation
    joint_received_ns: int | None
    joint_sequence: int | None
    joint_valid: bool = True
    leader_gripper_deg: float | None = None
    leader_raw_gripper_deg: float | None = None
    leader_sequence: int | None = None
    leader_captured_ns: int | None = None
    policy_intent: PolicyGripperIntent | None = None


@dataclass(frozen=True)
class ContactReference(_IntentFields):
    """Contact evidence in follower coordinates, committed only after submission."""

    timestamp_ns: int
    leader_gripper_deg: float | None
    leader_raw_gripper_deg: float | None
    leader_sequence: int | None
    leader_captured_ns: int | None
    follower_gripper_deg: float
    q_prev_sent_deg: float
    policy_intent: PolicyGripperIntent | None = None


@dataclass(frozen=True)
class TeacherProposal:
    """Uncommitted closing-coordinate increments and an absolute physical target."""

    revision: int
    phase: ControlPhase
    next_phase: ControlPhase
    inputs: ControlInputs
    command_enabled: bool
    target_N: float
    target_version: int
    error_N: float
    delta_i_deg: float
    delta_p_deg: float
    delta_raw_deg: float
    u_raw_deg_s: float
    q_candidate_deg: float
    tracking_tag: str = "inactive"
    transition: str | None = None
    failure_reason: str | None = None
    delta_contact_deg: float = 0.0
    contact_reference: ContactReference | None = None
    delta_student_deg: float = 0.0
    delta_setpoint_deg: float = 0.0
    p_force_N: float | None = None
    p_filter_active: bool = False
    setpoint_reference_N: float | None = None
    teacher_feedback_active: bool = True
    feedback_stage: FeedbackStage | None = None


@dataclass(frozen=True)
class SafetyDecision:
    """Final restriction and explicit integral-blocking diagnostics."""

    q_after_safety_deg: float | None
    u_limited_deg_s: float
    clip_flags: tuple[str, ...] = ()
    safety_override: bool = False
    fault_reason: str | None = None
    i_blocked: bool = False
    blocked_direction: int = 0

    @property
    def needs_fault_disposition(self) -> bool:
        """Withholding a command cannot stop a previously submitted target."""
        return self.fault_reason is not None
