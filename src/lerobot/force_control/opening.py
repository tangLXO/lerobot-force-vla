"""Guard one monotonic gripper position session for unloading or an unloaded first start."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .types import ControlPhase


@dataclass(frozen=True)
class OpeningPosition:
    """An absolute position in the same device coordinates used for the passive readback."""

    measured_deg: float
    goal_deg: float
    speed_deg_s: float
    max_seconds: float
    unloaded_n: float
    tolerance_deg: float
    max_travel_deg: float

    @property
    def direction(self):
        """A post-grasp return can only open the gripper."""
        return -1

    def __post_init__(self):
        """Validate the entire planned stroke before enabling the drive."""
        if (
            not all(math.isfinite(x) for x in vars(self).values())
            or min(
                self.speed_deg_s, self.unloaded_n, self.tolerance_deg, self.max_seconds, self.max_travel_deg
            )
            <= 0
            or not self.tolerance_deg
            < self.direction * (self.goal_deg - self.measured_deg)
            <= self.max_travel_deg
            or self.max_travel_deg / self.speed_deg_s >= self.max_seconds
        ):
            raise ValueError("Position does not describe a bounded move in the permitted direction")


@dataclass(frozen=True)
class FirstPosition(OpeningPosition):
    """First grasp only. Both pads must stay unloaded even during startup and motion."""

    @property
    def direction(self):
        """Freeze the direction using the independent disabled read, never an in-flight correction."""
        return 1 if self.goal_deg > self.measured_deg else -1


class OpeningGuard:
    """Observe the original Owner's inputs and receipt path. This guard never produces an action."""

    wire_epsilon = 1e-4

    def __init__(self, limits: OpeningPosition):
        """Start without assuming a successful approach or a release."""
        self.limits = limits
        self.end_ns = None
        self.confirmed = 0
        self.observations = 0
        self.stop = None
        self.next_seq = None
        self.last_time = -1
        self.last_angle = None
        self.reached = False

    def check_pose(self, q: float):
        """Do not arm from the other side of the endpoint or a changed support condition."""
        x = self.limits
        if (
            not math.isfinite(q)
            or not x.tolerance_deg < x.direction * (x.goal_deg - q) <= x.max_travel_deg
            or abs(q - x.measured_deg) > x.tolerance_deg
        ):
            raise RuntimeError("return_pose_changed_before_start")

    def start(self, q: float, now: int):
        """Start a new budget only after the ordinary pre-enable alignment has completed."""
        if self.end_ns is not None:
            raise RuntimeError("return_already_started")
        self.check_pose(q)
        self.end_ns = now + round(self.limits.max_seconds * 1e9)

    def bind_native(self, owner, first_queued):
        """Bridge the recorder start to the single Owner's subscription boundary."""
        if self.next_seq is not None:
            raise RuntimeError("return_subscription_reused")
        begin = owner.trace.start_sequence
        self.next_seq = begin
        if begin is None or first_queued < begin:
            raise RuntimeError("return_unobserved_native")
        if first_queued > begin:
            now = owner.clock()
            for sample in owner.sensor.read_window(
                now - int(owner.sensor.config.history_duration_s * 1e9), now
            ):
                if begin <= sample.sequence < first_queued:
                    self.observe(sample, owner)
            if self.next_seq != first_queued:
                raise RuntimeError("return_unobserved_native")
        owner.trace.metadata["opening_bridge"] = {
            "from_sequence": begin,
            "to_exclusive": first_queued,
            "checked": first_queued - begin,
        }

    def observe(self, sample, owner):
        """Require consecutive, valid native pairs throughout startup and unloading."""
        cfg = owner.config
        left, right = (sample.values[k] for k in (cfg.left_feature, cfg.right_feature))
        safe = owner.safety.config
        if (
            not sample.is_valid
            or sample.sequence != self.next_seq
            or not self.last_time < sample.timestamp_ns <= sample.arrival_timestamp_ns <= owner.clock()
            or not math.isfinite(left)
            or not math.isfinite(right)
            or left >= safe.hard_force_limit_left_N
            or right >= safe.hard_force_limit_right_N
        ):
            raise RuntimeError("return_invalid_force_or_limit")
        self.last_time = sample.timestamp_ns
        self.next_seq += 1
        if max(abs(left), abs(right)) < self.limits.unloaded_n:
            self.confirmed += 1
        elif isinstance(self.limits, FirstPosition):
            raise RuntimeError("首抓定位检测到接触，已中止定位")
        else:
            self.confirmed = 0

    def guard_wire(self, now: int):
        """Check the same stop latch and absolute deadline at each non-fault write."""
        if self.stop is not None and self.stop.is_set():
            raise RuntimeError("return_stop_requested")
        if self.end_ns is None or now >= self.end_ns:
            raise RuntimeError("return_time_exhausted")

    def guard_preload(self, measured: float, wire: float):
        """Reject any change away from the goal during preload, enable and the first target."""
        self.check_pose(measured)
        step = self.limits.direction * (wire - measured)
        if not -self.wire_epsilon <= step <= self.limits.speed_deg_s * 0.02:
            raise RuntimeError("return_preload_changed")

    def before_send(self, inputs, proposal, decision, angle_time: int):
        """Compare to the latest real angle as well as the prior wire reference."""
        self.guard_wire(inputs.now_ns)
        if self.end_ns - inputs.now_ns < 5_000_000:
            raise RuntimeError("return_insufficient_remaining_time")
        x = self.limits
        eps = self.wire_epsilon
        before, q, command = inputs.q_prev_sent_deg, inputs.q_measured_deg, decision.q_after_safety_deg
        direction = x.direction
        if isinstance(x, FirstPosition) and not (
            abs(inputs.force.left_N) < x.unloaded_n and abs(inputs.force.right_N) < x.unloaded_n
        ):
            raise RuntimeError("首抓定位检测到接触，已中止定位")
        if (
            proposal.phase != ControlPhase.POSITION_HOLD
            or proposal.next_phase != ControlPhase.POSITION_HOLD
            or proposal.tracking_tag != "position_hold"
            or proposal.teacher_feedback_active
            or decision.safety_override
            or not all(math.isfinite(a) for a in (before, q, command, proposal.q_candidate_deg))
            or direction * (x.goal_deg - command) < -eps
            or direction * (before - x.measured_deg) < -x.tolerance_deg
            or not -eps <= direction * (command - before) <= x.speed_deg_s * inputs.dt_control_s + eps
            or abs(command - proposal.q_candidate_deg) > eps
            or direction * (q - x.measured_deg) < -x.tolerance_deg
            or direction * (x.goal_deg - q) < -x.tolerance_deg
            or angle_time is None
            or angle_time > inputs.now_ns
        ):
            raise RuntimeError("return_direction_or_scope")
        self.observations += 1
        # At the endpoint the Owner stops without transmitting another position.
        # Count native pairs, not polls of the same observation. The stopped readback is separate.
        if (
            abs(before - x.goal_deg) <= eps
            and -x.tolerance_deg <= direction * (x.goal_deg - q) <= min(0.25, x.tolerance_deg)
            and self.confirmed >= 5
            and self.last_angle is not None
            and angle_time > self.last_angle
            and max(abs(inputs.force.left_N), abs(inputs.force.right_N)) < x.unloaded_n
        ):
            self.reached = True
            return
        if not -eps <= direction * (command - q) <= 4.5:
            raise RuntimeError("return_would_close_or_excessive_lag")
        self.last_angle = angle_time

    def check_receipt(self, previous: float, sent: float):
        """The wire reference must stay on the approved segment."""
        d = self.limits.direction
        if not (
            d * (self.limits.goal_deg - sent) >= -self.wire_epsilon
            and d * (sent - previous) >= -self.wire_epsilon
        ):
            raise RuntimeError("return_wire_out_of_scope")
