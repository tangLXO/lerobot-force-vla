"""No-motor research candidate for tracking a time-indexed remote reference on a local Owner tick."""

import math
from dataclasses import dataclass

from .async_plan import PERIOD_NS, ArmSlot, AsyncExecution


@dataclass(frozen=True)
class ArmFeedback:
    """Six measured axes, each with its original host receive time and sequence."""

    positions: tuple[float, ...]
    received_ns: tuple[int, ...]
    sequences: tuple[int, ...]
    valid: bool = True


@dataclass(frozen=True)
class LocalCommand:
    """A new feedback-dependent command; the remote source stays independently identifiable."""

    slot: ArmSlot
    feedback: ArmFeedback
    decision_ns: int
    expires_ns: int
    positions: tuple[float, ...]
    max_residual_deg: float
    max_raw_jump_deg: float


class LocalArmTracker:
    """Follow the current plan slot subject to measured pose, command continuity and local deadlines."""

    def __init__(
        self,
        queue: AsyncExecution,
        profiles,
        *,
        feedback_age_ns: int,
        decision_age_ns: int,
        ttl_ns: int,
        speed_deg_s=60.0,
        pose_error_deg=20.0,
        gain_s=8.0,
        command_offset_deg=None,
        measured_lead_deg=None,
        source_reference=False,
    ):
        """Use recorded joint limits; speed, discrepancy and tracking gain are offline candidate settings."""
        self.queue = queue
        self.limits = tuple((p["minimum_deg"], p["maximum_deg"]) for p in profiles)
        if len(self.limits) != 6 or not all(
            math.isfinite(a) and math.isfinite(b) and a < b for a, b in self.limits
        ):
            raise ValueError("Expected six ordered joint ranges")
        if not all(
            math.isfinite(v) and v > 0
            for v in (speed_deg_s, pose_error_deg, gain_s, feedback_age_ns, decision_age_ns, ttl_ns)
        ):
            raise ValueError("Invalid local tracking limits")
        self.speed, self.discrepancy, self.gain = speed_deg_s, pose_error_deg, gain_s
        self.command_offset = None if command_offset_deg is None else tuple(command_offset_deg)
        self.source_reference = source_reference
        if source_reference and self.command_offset is not None:
            raise ValueError("Select one expected-posture model")
        self.measured_lead_deg = measured_lead_deg
        if measured_lead_deg is not None and (not math.isfinite(measured_lead_deg) or measured_lead_deg <= 0):
            raise ValueError("Invalid measured-position command lead")
        if self.command_offset is not None and (
            len(self.command_offset) != 6
            or not all(math.isfinite(v) and abs(v) < pose_error_deg for v in self.command_offset)
        ):
            raise ValueError("Invalid training-side command offset")
        self.feedback_age_ns, self.decision_age_ns, self.ttl_ns = feedback_age_ns, decision_age_ns, ttl_ns
        self.last_command = None
        self.last_feedback = None
        self.last_submit_ns = None
        self.pending = None
        self.diagnostic = {}

    def _command(self, slot, first, now_ns, feedback, diagnostic):
        if slot is None:
            return None, "no_current_plan"
        if not feedback.valid or not all(
            len(v) == 6 for v in (feedback.positions, feedback.received_ns, feedback.sequences)
        ):
            return None, "invalid_feedback"
        if (
            not all(math.isfinite(q) for q in feedback.positions)
            or not all(type(s) is int and s >= 0 for s in feedback.sequences)
            or not all(
                type(t) is int and 0 <= now_ns - t <= self.feedback_age_ns for t in feedback.received_ns
            )
        ):
            return None, "invalid_or_old_feedback"
        if self.last_feedback:
            for i, seq in enumerate(feedback.sequences):
                previous = self.last_feedback
                if (
                    seq < previous.sequences[i]
                    or feedback.received_ns[i] < previous.received_ns[i]
                    or (
                        seq == previous.sequences[i]
                        and (feedback.received_ns[i], feedback.positions[i])
                        != (previous.received_ns[i], previous.positions[i])
                    )
                ):
                    return None, "inconsistent_feedback"
        old = self.last_command or feedback.positions
        diagnostic.update(
            {
                "remote_source_ns": slot.source.captured_ns,
                "plan_sequence": slot.source.sequence,
                "plan_slot": slot.slot,
                "planned_ns": slot.planned_ns,
                "reference_deg": slot.arm_deg,
                "previous_submitted_or_initial_deg": old,
                "measured_deg": feedback.positions,
                "raw_jump_deg": max(abs(x - y) for x, y in zip(slot.arm_deg, old, strict=True)),
                "pose_residual_deg": max(
                    abs(x - y) for x, y in zip(slot.arm_deg, feedback.positions, strict=True)
                ),
            }
        )
        dt = PERIOD_NS if self.last_submit_ns is None else min(PERIOD_NS, now_ns - self.last_submit_ns)
        if dt <= 0:
            return None, "non_increasing_tick"
        step = self.speed * dt / 1e9
        age_s = (now_ns - slot.source.captured_ns) / 1e9
        offsets = self.command_offset or (0.0,) * 6
        if self.source_reference:
            offsets = tuple(r - q for r, q in zip(first, slot.source.arm_deg, strict=True))
            if any(abs(v) > self.discrepancy for v in offsets):
                return None, "source_reference_offset_outside_envelope"
        diagnostic["expected_measured_deg"] = tuple(
            ref - b for ref, b in zip(slot.arm_deg, offsets, strict=True)
        )
        residual, jump, command = 0.0, 0.0, []
        for axis, (ref, q, origin, last, (low, high)) in enumerate(
            zip(slot.arm_deg, feedback.positions, slot.source.arm_deg, old, self.limits, strict=True)
        ):
            diagnostic["checked_axis"] = axis
            if not (low <= ref <= high and low <= q <= high):
                return None, "joint_range"
            offset = offsets[axis]
            residual = max(residual, abs(ref - offset - q))
            jump = max(jump, abs(ref - last))
            if abs(q - origin) > self.discrepancy + self.speed * age_s:
                return None, "source_pose_mismatch"
            if residual > self.discrepancy:
                return None, "plan_pose_mismatch"
            # Both the last successful command and current measured joint constrain this tick.
            lead_bound = step if self.measured_lead_deg is None else self.measured_lead_deg
            lo, hi = max(low, q - lead_bound, last - step), min(high, q + lead_bound, last + step)
            if lo > hi:
                return None, "discontinuous_feedback"
            local = q + offset + min(1.0, self.gain * dt / 1e9) * (ref - offset - q)
            command.append(min(hi, max(lo, local)))
        expires = min(
            slot.planned_ns + PERIOD_NS - 1,
            now_ns + self.decision_age_ns,
            min(feedback.received_ns) + min(self.feedback_age_ns, self.ttl_ns),
        )
        return LocalCommand(slot, feedback, now_ns, expires, tuple(command), residual, jump), "local_tracking"

    def replacement_check(self, now_ns, feedback):
        """Admit a replacement only if its due slot is usable with the current local evidence."""

        def check(slot, first):
            cmd, reason = self._command(slot, first, now_ns, feedback, {})
            return None if cmd is not None else reason

        return check

    def propose(self, now_ns: int, feedback: ArmFeedback):
        """A skipped slot changes the reference, never the source joint anchor or a local speed bound."""
        self.diagnostic = {}
        slot = self.queue.arm_at(now_ns)
        first = self.queue.reference_start(slot) if slot is not None else None
        self.pending, status = self._command(slot, first, now_ns, feedback, self.diagnostic)
        return self.pending, status

    def valid_for_submit(self, command, now_ns: int, feedback: ArmFeedback):
        """Recheck the live task, slot and the exact measurement used to generate this proposal."""
        return (
            self.pending is command
            and command is not None
            and feedback == command.feedback
            and command.decision_ns <= now_ns <= command.expires_ns
            and self.queue.plan_current(command.slot, now_ns)
        )

    def finish(self, command, actual, submission_ns: int):
        """Commit actual software receipt positions only. Ambiguous submission closes the attempt."""
        if command is None or self.pending is not command:
            raise ValueError("No matching local command")
        self.pending = None
        if (
            actual is None
            or not command.decision_ns <= submission_ns <= command.expires_ns
            or not self.queue.plan_current(command.slot, submission_ns)
            or len(actual) != 6
            or not all(math.isfinite(q) for q in actual)
        ):
            self.queue.invalidate()
            return False
        self.last_command, self.last_feedback, self.last_submit_ns = (
            tuple(actual),
            command.feedback,
            submission_ns,
        )
        return True
