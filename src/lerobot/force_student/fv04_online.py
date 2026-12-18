"""Bounded decision-time FV04 adapter. It can observe Owner evidence and propose, never write."""

from __future__ import annotations

import hashlib
import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import ClassVar

import numpy as np

from lerobot.force_control.hardware_types import valid_write_timing
from lerobot.force_control.types import FeedbackStage

from .fv04 import CONTRACT, INPUT, TARGET, UNIT, WIDTH, features, load_policy
from .fv05_live import live_features
from .multiscale_feedback import FeedbackBatch
from .pilot_data import sha256_file
from .portable_feedback import FORCE_DEFINITION, PortableCondition, SourceStamp, SupportEvidence
from .task_condition import FeedbackAction

WINDOW_NS = 200_000_000


@dataclass(frozen=True)
class SupportedWindow:
    """One supported attempt, either at established contact or starting with a bounded approach."""

    duration_ns: int
    minimum_contact_n: float
    speed_deg_s: float
    scoring_sha256: str
    approach_ns: int | None = None
    last_slot_min_ns: int = 0

    def __post_init__(self):
        """Require explicit session limits. No simulated force or angle defaults."""
        if (
            type(self.duration_ns) is not int
            or type(self.last_slot_min_ns) is not int
            or not 0 <= self.last_slot_min_ns <= 10_000_000
            or self.duration_ns <= 0
            or (self.approach_ns is not None and (type(self.approach_ns) is not int or self.approach_ns <= 0))
            or not all(np.isfinite(v) and v > 0 for v in (self.minimum_contact_n, self.speed_deg_s))
            or len(self.scoring_sha256) != 64
        ):
            raise ValueError("Missing bench envelope")


@dataclass(frozen=True)
class TeacherApproachWindow(SupportedWindow):
    """Use the Teacher entry threshold during an approach. Keep the first raw edge for scoring."""

    stop_on_loss: ClassVar[bool] = False
    minimum_write_ns: ClassVar[int] = 0
    contact_policy: str = "teacher_approach"

    def __post_init__(self):
        """Reject a preloaded start or an unrecognized transition policy."""
        super().__post_init__()
        if self.contact_policy != "teacher_approach" or not self.approach_ns:
            raise ValueError("Teacher approach semantics require a timed open start")


@dataclass(frozen=True)
class Grasp:
    """Bind a single explicit target to one Owner epoch, object and grasp."""

    target: PortableCondition
    stamp: SourceStamp
    received_ns: int
    checkpoint_sha256: str
    coordinate_token: str
    supported: SupportedWindow | None = None

    def __post_init__(self):
        """A new grasp requires a new contract. No implicit default force."""
        a = self.stamp.attempt
        if (
            self.target.kind not in ("C0", "C1")
            or self.target.force_definition != FORCE_DEFINITION
            or self.target.target_force_N is None
            or self.target.target_force_N <= 0
            or not self.stamp.valid_at(self.received_ns, a)
            or not a.task
            or not a.grasp
            or not a.object_id
            or not self.coordinate_token
            or len(self.checkpoint_sha256) != 64
        ):
            raise ValueError("Invalid FV04 target binding")


@dataclass(frozen=True)
class Permission:
    """Permission receipt time is local. Re-reading it must not renew its source time."""

    stamp: SourceStamp
    received_ns: int
    allowed: bool

    def active(self, attempt, now):
        """Check local availability, identity, and independently expiring authorization."""
        return (
            self.allowed is True
            and self.stamp.source_ns <= self.received_ns <= now < self.stamp.valid_until_ns
            and self.stamp.valid_at(now, attempt)
        )


@dataclass(frozen=True)
class Release:
    """Separate intent, authorization and independent support evidence for the opening decision."""

    intent: SourceStamp
    permission: Permission
    support: SupportEvidence
    received_ns: int


def valid_observation(row):
    """Match flattened Owner fields to the joint receipt and recompute the two-finger mean."""
    try:
        snapshot = row["joint_snapshot"]
        (grip,) = (j for j in snapshot["joints"] if j["name"] == "gripper")
        t = row["decision_anchor_ns"]
        sample = row["force_timestamp_ns"]
        receive = grip["receive_timestamp_ns"]
        return bool(
            row["force_valid"] is True
            and row["feedback_valid"] is True
            and grip["is_valid"] is True
            and not grip.get("error")
            and not snapshot.get("error")
            and type(receive) is int
            and type(grip["receive_sequence"]) is int
            and grip["receive_sequence"] == row["feedback_sequence"]
            and receive == row["feedback_received_ns"]
            and np.isfinite(grip["position_deg"])
            and grip["position_deg"] == row["q_measured_deg"]
            and 0 <= t - receive <= row["joint_feedback_max_age_ms"] * 1e6
            and sample <= row["force_arrival_timestamp_ns"] <= t
            and 0 <= t - sample <= row["force_max_age_ms"] * 1e6
            and np.isfinite(row["force_mean_N"])
            and abs((row["force_left_N"] + row["force_right_N"]) * 0.5 - row["force_mean_N"]) < 1e-6
        )
    except (ValueError, KeyError, TypeError):
        return False


def _current_receipt(row, results, deadline):
    """Require the current FV04 transport evidence without reinterpreting archived receipts."""
    times = [
        row.get(key)
        for key in (
            "decision_anchor_ns",
            "send_start_ns",
            "send_end_ns",
            "adapter_return_ns",
            "commit_check_ns",
        )
    ]
    expires = row["fv04"].get("expires_ns")
    if (
        not all(type(t) is int for t in (*times, deadline, expires))
        or times != sorted(times)
        or not times[-1] < deadline <= expires
    ):
        return False
    for item in results:
        seq = [
            item.get(key)
            for key in ("send_start_ns", "write_entered_ns", "write_completed_ns", "send_end_ns")
        ]
        limit = item.get("write_deadline_ns")
        if (
            not all(type(t) is int for t in (*seq, limit))
            or seq != sorted(seq)
            or not (times[1] <= seq[0] <= seq[-1] <= times[2] and seq[2] < limit <= deadline)
        ):
            return False
    return True


def successful_write(row):
    """Return the original write timestamp only for an acknowledged software submission."""
    if (
        row.get("send_status") != "submitted"
        or row.get("phase") == "FAULT"
        or row.get("deadline_miss")
        or row.get("submission_deadline_miss")
        or row.get("failure_reason")
        or row.get("safety_override")
        or row.get("q_sent_deg") is None
    ):
        return None
    results = row.get("per_joint_results") or []
    grip = [r for r in results if r.get("name") == "gripper"]
    required = set((row.get("fv04") or {}).get("axes", ()))
    deadline = row.get("effective_send_deadline_ns")
    if row.get("fv04") and not _current_receipt(row, results, deadline):
        return None
    if (
        len(grip) != 1
        or (required and (len(required) != len(results) or required != {r["name"] for r in results}))
        or not all(
            r.get("status") == "success"
            and valid_write_timing(r, deadline, fault=False)
            and row.get("submitted_action", {}).get(r["name"] + ".pos") == r.get("submitted_deg")
            and r.get("submitted_deg") is not None
            and (r.get("write_deadline_ns") is None or deadline is None or r["write_deadline_ns"] <= deadline)
            for r in results
        )
    ):
        return None
    joint = grip[0]
    io = (
        ((row.get("device_io_evidence") or {}).get("command_feedback_group") or {}).get("commands") or {}
    ).get("gripper") or {}
    if io and io.get("submission") != "complete":
        return None
    write = joint.get("write_completed_ns")
    if write is None:
        write = io.get("write_completed_ns")
    if (
        type(write) is not int
        or joint.get("submitted_deg") != row["q_sent_deg"]
        or not row["decision_anchor_ns"]
        <= joint["send_start_ns"]
        <= write
        <= joint["send_end_ns"]
        <= row["send_end_ns"]
        or (io.get("write_completed_ns") is not None and io["write_completed_ns"] != write)
    ):
        return None
    until = row.get("effective_send_deadline_ns")
    if until is not None and max(write, row["send_end_ns"], row.get("commit_check_ns") or 0) >= until:
        return None
    return write


class History:
    """Keep deduplicated positions and only previously committed command events."""

    def __init__(self):
        """Start without synthetic samples."""
        self.positions = deque(maxlen=64)
        self.commands = deque(maxlen=64)
        self.last_anchor = -1
        self.last_tick = None
        self.start = None
        self.identity = None

    def target_edge(self, version):
        """Advance only the registered target version, keeping measured pre-step history."""
        if self.identity is None or self.identity[-1] + 1 != version:
            raise ValueError("Skipped or replayed target transition")
        self.identity = (*self.identity[:-1], version)

    def observe(self, row):
        """Take a fresh position before selecting the action. A cached packet retains its original age."""
        anchor = row["decision_anchor_ns"]
        identity = (row["run_uid"], row["epoch"], row["segment_id"], row["target_version"])
        if self.last_tick is not None and (
            row["tick_id"] != self.last_tick + 1
            or identity != self.identity
            or not 0 < anchor - self.last_anchor <= 60_000_000
        ):
            raise ValueError("Discontinuous decision history")
        self.identity = identity
        self.previous = self.last_anchor
        self.last_anchor = anchor
        self.last_tick = row["tick_id"]
        if self.start is None:
            self.start = anchor
        rx, seq = row["feedback_received_ns"], row["feedback_sequence"]
        if (
            not row["feedback_valid"]
            or not row["force_valid"]
            or type(rx) is not int
            or type(seq) is not int
            or not 0 <= anchor - rx <= 50_000_000
        ):
            raise ValueError("Missing or stale gripper readback")
        if not valid_observation(row):
            raise ValueError("Joint, freshness or force receipt disagrees with current observation")
        position = (rx, seq, row["q_measured_deg"])
        if self.positions and self.positions[-1][1] == seq:
            if self.positions[-1] != position:
                raise ValueError("Reused observation changed")
        else:
            if self.positions and (self.positions[-1][1] > seq or self.positions[-1][0] > rx):
                raise ValueError("Nonmonotonic joint identity")
            self.positions.append(position)
        for stream in (self.positions, self.commands):
            while stream and stream[0][0] <= anchor - WINDOW_NS:
                stream.popleft()

    def commit(self, row):
        """An unknown, partial or late return is never the origin of a new prediction."""
        write = successful_write(row)
        if write is None or self.last_tick != row["tick_id"]:
            raise ValueError("Missing successful write in current feedback history")
        if self.commands and write <= self.commands[-1][0]:
            raise ValueError("Nonmonotonic write time")
        self.commands.append((write, row["tick_id"], row["q_sent_deg"]))

    def batch(self, row, raw, *, validate_only=False):
        """Encode native samples already published to the Owner, with no changes to the peak queue."""
        t = self.last_anchor
        lower = max(t - WINDOW_NS, self.start - 1)
        by_id = {}
        for seq, source, arrival, left, right in raw:
            if lower < source <= arrival <= t and np.isfinite(left) and np.isfinite(right):
                v = (source, arrival, left, right)
                if seq in by_id and by_id[seq] != v:
                    raise ValueError("Changed native sequence")
                by_id[seq] = v
        ordered = sorted(by_id, key=lambda k: (by_id[k][0], k))
        if not ordered or ordered[-1] != row["force_sequence"]:
            raise ValueError("Owner and raw current force identities differ")
        if by_id[ordered[-1]][:2] != (row["force_timestamp_ns"], row["force_arrival_timestamp_ns"]):
            raise ValueError("Changed current force timestamps")
        if (
            not self.commands
            or self.commands[-1][1] != row["prev_successful_tick_id"]
            or self.commands[-1][2] != row["q_prev_sent_deg"]
            or self.commands[-1][0] > t
        ):
            raise ValueError("Last reference is not a previous successful command")
        if validate_only:
            return None
        f = np.asarray([by_id[k][2:] for k in ordered], dtype=np.float32)[None]
        ft = np.asarray([[by_id[k][0] for k in ordered]], dtype=np.int64)
        arrival = np.asarray([[by_id[k][1] for k in ordered]], dtype=np.int64)
        sign = row["close_sign"]
        q = np.array([[sign * v for _, _, v in self.positions]])
        u = np.array([[sign * v for _, _, v in self.commands]])
        return FeedbackBatch(
            anchor_ns=np.array([t]),
            dt_s=np.array([row["dt_control_s"]]),
            target_n=np.array([row["force_target_effective_N"]]),
            mode_feedback=np.ones(1),
            measured_close_deg=np.array([sign * row["q_measured_deg"]]),
            prev_command_close_deg=np.array([sign * row["q_prev_sent_deg"]]),
            prev_feedback_delta_deg=np.zeros(1),
            force_now=np.array([[row["force_left_N"], row["force_right_N"]]]),
            force=f,
            force_time_ns=ft,
            force_arrival_ns=arrival,
            force_mask=np.ones(ft.shape, dtype=bool),
            position=q,
            position_time_ns=np.array([[v[0] for v in self.positions]]),
            position_mask=np.ones_like(q, bool),
            command=u,
            command_delta=np.zeros_like(u),
            command_time_ns=np.array([[v[0] for v in self.commands]]),
            command_mask=np.ones_like(u, bool),
            command_delta_mask=np.zeros_like(u, bool),
            previous_anchor_ns=np.array([self.previous]),
        )


def native_samples(owner, anchor):
    """The existing Sensor cache is non-consuming. Sampling, calibration and protection stay independent."""
    minimum = getattr(owner.trace, "start_sequence", 0)
    return [
        (
            s.sequence,
            s.timestamp_ns,
            s.arrival_timestamp_ns,
            s.values[owner.config.left_feature],
            s.values[owner.config.right_feature],
        )
        for s in owner.sensor.read_window(anchor - WINDOW_NS, anchor)
        if s.is_valid and s.sequence >= minimum
    ]


def digest(x):
    """Identify the raw feature vector without duplicating raw Sensor history in a frame."""
    return hashlib.sha256(x.tobytes()).hexdigest()


class SingleTarget:
    """One-grasp evaluator, used by both learned and explicitly named classical controllers."""

    def __init__(self):
        """No authorization, reference or estimate is inherited from another attempt."""
        self.history = History()
        self.context = None
        self.permission = None
        self.release = None
        self.aligned = None
        self.ended = False
        self.opening = False
        self.deadline_ns = None
        self.batch = None
        self.decision = None
        self.owner_identity = None
        self.validate_history_only = False
        self.first_touch = None
        self.consumed = None
        self.granted = None
        self.end_ns = None
        self.native_fault = None
        self.native_next = None
        self.accepted_feedback = 0
        self.approach_deadline_ns = None
        self.terminal_watch = None
        self.cycle = None
        self.plateau = 0

    def bind_context(self, context):
        """A context must name the already loaded policy by digest."""
        if (
            not isinstance(context, Grasp)
            or self.context is not None
            or context.checkpoint_sha256 != self.identity["sha256"]
        ):
            raise ValueError("Bind one new target and its exact policy digest")
        if getattr(context.supported, "cycle", None) is not None:
            from .fv01a import CaptureWindow
            from .fv04_scoring import CaptureSequence
            from .fv05_online import LearningWindow

            w = context.supported
            if type(w) is CaptureWindow:
                if (
                    type(self) is not ClassicalFeedback
                    or self.adaptive is not None
                    or type(w.cycle) is not CaptureSequence
                    or not w.stop_on_loss
                    or w.cycle.at(0) != context.target.target_force_N
                    or w.duration_ns != w.cycle.deadlines_ns[-1]
                    or context.stamp.sequence != 1
                ):
                    raise ValueError("Unbound 01-A I-P targets")
                for goal in w.cycle.goals:
                    self.config.validate_target(goal)
            elif (
                not isinstance(w, LearningWindow)
                or w.cycle.initial != context.target.target_force_N
                or context.stamp.sequence != 1
                or w.parent_sha256 != self.identity["sha256"]
            ):
                raise ValueError("Unbound FV05 staircase")
            self.cycle = w.cycle
        self.context = context

    def advance_target(self, owner, anchor):
        """Consume an internal scheduled edge before proposal, with no rearm or renewal."""
        c = self.context
        if self.cycle is None or not self.accepted_feedback:
            return
        self.guard_live(anchor)
        elapsed = anchor - (self.end_ns - c.supported.duration_ns)
        stage = self.cycle.stage(elapsed)
        ctrl = owner.controller
        if (
            self.opening
            or not self.aligned
            or self.consumed is not self.permission
            or ctrl.target_version != self.plateau
            or ctrl.config.force_target_N != self.cycle.at(self.plateau)
            or c.target.target_force_N != ctrl.config.force_target_N
            or stage not in (self.plateau, self.plateau + 1)
        ):
            raise ValueError("Discontinuous target program")
        if stage == self.plateau:
            return
        goal = self.cycle.at(stage)
        owner._check_validation_target(target=goal)
        updated = replace(
            c,
            target=replace(c.target, target_force_N=goal),
            stamp=replace(c.stamp, sequence=stage + 1),
            received_ns=anchor,
        )
        self.history.target_edge(stage)
        ctrl.set_target(goal)
        self.context = updated
        self.plateau = stage

    def authorize(self, permission: Permission):
        """Accept a decision on the Owner thread; a revoked permission cannot start a grasp."""
        if (
            self.ended
            or self.context is None
            or permission.stamp.attempt != self.context.stamp.attempt
            or (self.permission and permission.stamp.sequence <= self.permission.stamp.sequence)
            or permission.received_ns < permission.stamp.source_ns
        ):
            raise ValueError("Wrong scope, reused or backdated permission")
        if self.consumed is not None and permission.allowed:
            raise ValueError("A consumed grasp grant cannot be renewed")
        self.permission = permission
        if not permission.allowed:
            self.ended = True

    def offer_release(self, evidence: Release):
        """Supply a separately observed support event and an explicit release request."""
        if self.ended or self.aligned is None or evidence.received_ns <= self.aligned:
            raise ValueError("Release request outside this hold")
        attempt = self.context.stamp.attempt
        negative = (
            (evidence.permission.stamp.attempt == attempt and not evidence.permission.allowed)
            or (evidence.support.stamp.attempt == attempt and evidence.support.state != "supported")
            or (evidence.intent.attempt == attempt and not evidence.intent.is_valid)
        )
        if self.release is not None and negative:
            # An observed withdrawal must not leave an older permission usable on the next tick.
            self.ended = True
            self.release = None
            raise ValueError("FV04 release withdrawn or no longer supported")
        if self.opening:
            raise ValueError("Release is already active")
        if self.release and evidence.intent.sequence <= self.release.intent.sequence:
            raise ValueError("A release request cannot be replayed")
        self.release = evidence

    def preflight(self, owner):
        """Validate fixed identities and the available read-only native history before opening a device."""
        c = self.context
        if (
            c is None
            or owner.config.control_hz != 50
            or owner.sensor.config.sample_rate_hz != 400
            or owner.sensor.config.history_duration_s < 0.2
            or owner.config.object_id != c.stamp.attempt.object_id
            or owner.epoch != c.stamp.attempt.owner_epoch
            or owner.controller.config.force_target_N != c.target.target_force_N
            or owner.contact_probe is not None
            or owner.rl_control is not None
            or self.ended
        ):
            raise ValueError("FV04 requires matching object, epoch, force, 50 Hz Owner and 400 Hz history")
        if self.learned:
            if owner.student is not self or owner.student_mode not in ("shadow", "student"):
                raise ValueError("FV04 learned control requires its own frozen checkpoint")
        elif owner.student is not None or owner.student_mode != "teacher":
            raise ValueError("Classical controller cannot share a learner")
        self.owner_identity = (owner.trace.run_uid, owner.student_mode, owner.controller.close_sign)

    def supported_start(self, owner, sample, now):
        """Bound the test by the first available valid contact, including any startup delay."""
        c = self.context
        w = c.supported
        if not w or self.end_ns is not None or tuple(owner.config.joint_names) != ("gripper",):
            raise ValueError("Unexpected supported session or repeated start")
        cfg = owner.safety.config
        learned = self.learned and owner.student_mode == "student"
        comparison = (
            type(self) is ClassicalFeedback
            and isinstance(w, TeacherApproachWindow)
            and owner.student_mode == "teacher"
            and owner.student is None
            and owner._fv04 is self
        )
        if not (
            (learned or comparison)
            and cfg.supported_object_bench
            and max(cfg.max_open_speed_deg_s, cfg.max_close_speed_deg_s) <= w.speed_deg_s
            and w.minimum_contact_n >= owner.controller.config.contact_force_threshold_N
            and self.permission is not None
            and self.permission.active(c.stamp.attempt, now)
        ):
            raise ValueError("Unverified supported feedback profile")
        if isinstance(w, TeacherApproachWindow) and (
            w.minimum_contact_n != owner.controller.config.contact_force_threshold_N
            or w.speed_deg_s != max(cfg.max_open_speed_deg_s, cfg.max_close_speed_deg_s)
        ):
            raise ValueError("Teacher and supported timing profiles differ")
        self.guard_live(now)
        low = getattr(owner.trace, "start_sequence", 0)
        history = owner.sensor.read_window(now - int(owner.sensor.config.history_duration_s * 1e9), now)
        available = [s for s in history if s.sequence >= low and s.arrival_timestamp_ns <= now]
        if (
            not available
            or available[0].sequence != low
            or not any(
                s.sequence == sample.sequence and s.arrival_timestamp_ns == sample.arrival_timestamp_ns
                for s in available
            )
        ):
            raise ValueError("No initial native evidence from this subscription")
        self.native_next = low
        for s in available:
            self.guard_native(s, owner)
        first = available[0]
        arrival, source = first.arrival_timestamp_ns, first.timestamp_ns
        if not (
            self.permission.received_ns < source <= arrival <= now
            and arrival - source <= cfg.force_max_age_ms * 1e6
        ):
            raise ValueError("Contact must be witnessed after permission")
        if w.approach_ns is not None:
            if self.first_touch is not None:
                raise ValueError("A bounded approach requires an initially unloaded gripper")
            self.end_ns = now + w.approach_ns
            self.approach_deadline_ns = self.end_ns
            if self.end_ns + w.duration_ns > c.stamp.valid_until_ns:
                raise ValueError("Grant shorter than approach and hold")
        else:
            self.first_touch = (arrival, source, first.sequence)
            self.end_ns = max(arrival, c.received_ns, self.permission.received_ns) + w.duration_ns
        if not now < self.end_ns <= c.stamp.valid_until_ns:
            raise ValueError("Target grant does not cover the supported window")
        self.deadline_ns = self.end_ns
        owner.trace.metadata["fv04_supported"] = {
            "approach_deadline_ns": self.approach_deadline_ns,
            "hold_deadline_ns": self.end_ns if self.first_touch else None,
            "contact_sequence": first.sequence if self.first_touch else None,
            "first_observed_ns": arrival,
            "contact_onset_left_censored": w.approach_ns is None,
            "contract": asdict(w),
        }

    def bridge_subscription(self, owner, first_queued):
        """Cover the exact interval between preflight history and the Owner subscription barrier."""
        begin = self.native_next
        if begin is None or first_queued < begin:
            raise ValueError("Missing or reversed force subscription boundary")
        if first_queued > begin:
            now = owner.clock()
            history = owner.sensor.read_window(now - int(owner.sensor.config.history_duration_s * 1e9), now)
            for item in history:
                if begin <= item.sequence < first_queued:
                    self.guard_native(item, owner)
            if self.native_next != first_queued:
                self.ended = True
                raise ValueError("Unobserved native data before Owner startup")
        owner.trace.metadata["fv04_supported"]["startup_bridge"] = {
            "from_sequence": begin,
            "to_exclusive": first_queued,
            "checked": first_queued - begin,
        }

    def terminal_boundary(self, planned_ns, now_ns):
        """Request a monitored tail only for an opted-in bounded trial that already has real feedback."""
        w = self.context.supported if self.context else None
        if (
            not w
            or not w.last_slot_min_ns
            or self.first_touch is None
            or self.end_ns is None
            or self.ended
            or not self.accepted_feedback
            or self.deadline_ns != self.end_ns
            or self.opening
        ):
            return None
        available = self.end_ns - max(planned_ns, now_ns)
        if available >= w.last_slot_min_ns:
            return None
        self.terminal_watch = {
            "scheduled_ns": planned_ns,
            "examined_ns": now_ns,
            "end_ns": self.end_ns,
            "available_ns": available,
            "required_ns": w.last_slot_min_ns,
            "accepted_before": self.accepted_feedback,
        }
        return self.end_ns

    def guard_native(self, sample, owner):
        """Latch the first failure before considering another sample. Do not use later recovery to undo it."""
        if self.native_fault is not None:
            raise ValueError(self.native_fault["reason"])
        if self.context is None or self.context.supported is None or self.ended:
            return
        try:
            if self.native_next is not None and sample.sequence != self.native_next:
                raise ValueError("Missing or repeated native force during a supported trial")
            self._check_native(sample, owner)
            if self.native_next is not None:
                self.native_next += 1
        except (ValueError, TypeError, KeyError) as error:
            self.ended = True
            clock = getattr(owner, "clock", time.perf_counter_ns)
            values = getattr(sample, "values", {}) or {}
            left = values.get(owner.config.left_feature)
            right = values.get(owner.config.right_feature)

            def finite(x):
                return float(x) if isinstance(x, (int, float)) and np.isfinite(x) else None

            stage = (
                "feedback"
                if self.accepted_feedback
                else "before_first_submission"
                if self.granted
                else "after_reset"
                if self.aligned
                else "first_contact"
                if self.first_touch
                else "approach"
            )
            self.native_fault = {
                "reason": str(error),
                "decision_ns": clock(),
                "sequence": getattr(sample, "sequence", None),
                "source_ns": getattr(sample, "timestamp_ns", None),
                "arrival_ns": getattr(sample, "arrival_timestamp_ns", None),
                "left_N": finite(left),
                "right_N": finite(right),
                "stage": stage,
                "mean_N": (float(left) + float(right)) * 0.5
                if finite(left) is not None and finite(right) is not None
                else None,
                "minimum_contact_N": self.context.supported.minimum_contact_n,
                "physical_detachment": None,
                "contact": self.first_touch,
                "reset_submit_ns": self.aligned,
                "grant_ns": self.granted,
                "accepted_feedback": self.accepted_feedback,
            }
            if hasattr(owner, "trace") and hasattr(owner.trace, "metadata"):
                owner.trace.metadata["fv04_first_native_failure"] = self.native_fault.copy()
            raise

    def _check_native(self, sample, owner):
        """Apply the original instantaneous conditions, independent of the 50 Hz decision clock."""
        if not sample.is_valid or sample.timestamp_ns > sample.arrival_timestamp_ns:
            raise ValueError("Invalid force during supported trial")
        left = sample.values[owner.config.left_feature]
        right = sample.values[owner.config.right_feature]
        safety = owner.safety.config
        w = self.context.supported
        if w.approach_ns is not None:
            if (
                not np.isfinite(left + right)
                or left >= safety.hard_force_limit_left_N
                or right >= safety.hard_force_limit_right_N
            ):
                raise ValueError("Unsupported native force")
            if (
                self.native_next is not None
                and owner.controller.phase in ("DISABLED", "ARMED")
                and max(abs(left), abs(right)) >= w.minimum_contact_n
            ):
                raise ValueError("Not unloaded before starting approach")
            if self.first_touch is None:
                if (left + right) * 0.5 >= w.minimum_contact_n:
                    if self.end_ns is None or sample.arrival_timestamp_ns >= self.end_ns:
                        raise ValueError("Unexpected contact before start or after approach timeout")
                    self.first_touch = (sample.arrival_timestamp_ns, sample.timestamp_ns, sample.sequence)
                    self.end_ns = sample.arrival_timestamp_ns + w.duration_ns
                    self.deadline_ns = self.end_ns
                    self._publish_contact(owner)
                return
            if isinstance(w, TeacherApproachWindow) and not w.stop_on_loss:
                # The Teacher latches FORCE_TRACK. Never resume the approach after the reset.
                # Keep low pairs in the trace and in the original strict independent score.
                return
            if (left + right) * 0.5 < w.minimum_contact_n or (
                self.aligned is not None and min(left, right) <= 0
            ):
                raise ValueError("Native force below supported contact criterion")
            return
        if not (
            self.context.supported.minimum_contact_n <= left < safety.hard_force_limit_left_N
            and self.context.supported.minimum_contact_n <= right < safety.hard_force_limit_right_N
        ):
            raise ValueError("Supported contact lost or out of range")

    def _publish_contact(self, owner):
        if hasattr(owner, "trace") and hasattr(owner.trace, "metadata"):
            witness = owner.trace.metadata.get("fv04_supported")
            if witness is not None:
                arrival, source, sequence = self.first_touch
                witness.update(
                    contact_sequence=sequence,
                    contact_source_ns=source,
                    contact_available_ns=arrival,
                    hold_deadline_ns=self.end_ns,
                )

    def guard_command(self, command, owner, now, measured=None):
        """Prohibit direct force entry, preloads, role switches, or changing the frozen target."""
        if command.kind in {"disable", "end_episode", "discard"}:
            return
        if self.ended or self.context is None or self.aligned is not None:
            raise ValueError("A frozen FV04 attempt cannot be restarted or retargeted")
        if self.context.supported is not None:
            cfg = owner.safety.config
            if (
                self.end_ns is None
                or now >= self.end_ns
                or measured is None
                or (self.context.supported.approach_ns and self.first_touch is not None)
                or not cfg.soft_q_min_deg < measured < cfg.soft_q_max_deg
                or (
                    hasattr(self.context.supported, "start_deg")
                    and abs(measured - self.context.supported.start_deg)
                    > self.context.supported.start_tolerance_deg
                )
            ):
                raise ValueError("Unconfirmed support or outside reviewed angle")
        if command.kind == "arm":
            return
        if command.kind != "start" or self.history.last_tick is not None:
            raise ValueError("Only explicit single-target approach is permitted")
        expected = "approach" if tuple(owner.config.joint_names) == ("gripper",) else "hybrid"
        if (
            not isinstance(command.value, dict)
            or command.value.get("mode") != expected
            or not self.context.stamp.valid_at(now, self.context.stamp.attempt)
            or now >= self.context.stamp.valid_until_ns
            or now < self.context.received_ns
            or self.permission is None
            or not self.permission.active(self.context.stamp.attempt, now)
        ):
            raise ValueError("Missing current FV04 grasp permission or invalid approach")

    def _opening(self, row, proposal, t):
        e = self.release
        attempt = self.context.stamp.attempt
        if (
            e is None
            or self.aligned is None
            or not e.intent.valid_at(t, attempt)
            or not e.permission.active(attempt, t)
            or e.support.stamp.producer in (e.intent.producer, e.permission.stamp.producer)
            or e.support.state != "supported"
            or not e.support.stamp.valid_at(t, attempt)
            or not self.aligned
            < min(e.intent.source_ns, e.permission.stamp.source_ns, e.support.stamp.source_ns)
            or not max(e.intent.source_ns, e.permission.received_ns, e.support.stamp.source_ns)
            <= e.received_ns
            <= t
            or row["close_sign"] * (proposal.q_candidate_deg - row["q_prev_sent_deg"]) >= 0
        ):
            raise ValueError("Missing current release intent, authorization, support or opening direction")
        self.deadline_ns = min(
            self.deadline_ns,
            e.intent.valid_until_ns,
            e.permission.stamp.valid_until_ns,
            e.support.stamp.valid_until_ns,
        )
        row["fv04"]["release"] = asdict(e)
        self.opening = True

    def guard_live(self, now):
        """Revalidate after scheduling or inference without extending a consumed permission."""
        c = self.context
        if (
            self.ended
            or not c
            or now < c.received_ns
            or not c.stamp.valid_at(now, c.stamp.attempt)
            or now >= c.stamp.valid_until_ns
            or self.permission is None
            or not self.permission.allowed
            or (self.aligned is None and not self.permission.active(c.stamp.attempt, now))
            or (self.consumed is not None and self.consumed != self.permission)
            or (self.deadline_ns is not None and now >= self.deadline_ns)
        ):
            raise ValueError("FV04 authorization expired or revoked")

    def before_write(self, row, now):
        """Block a withdrawn authorization or non-opening protected command at the last Owner check."""
        self.guard_live(now)
        if self.decision != row["tick_id"]:
            raise ValueError("Unmatched FV04 decision")
        w = self.context.supported
        if (
            isinstance(w, TeacherApproachWindow)
            and w.minimum_write_ns
            and row.get("feedback_stage") == "force_feedback"
            # The reserve is for the terminal window, not for ordinary 20 ms freshness deadlines.
            and row["effective_send_deadline_ns"] == self.end_ns
            and self.end_ns - now < w.minimum_write_ns
        ):
            raise TimeoutError("Insufficient remaining FV05 submission time")
        if (
            self.context.supported
            and not isinstance(self.context.supported, TeacherApproachWindow)
            and row.get("feedback_stage") == "pre_contact"
            and self.first_touch
        ):
            raise ValueError("Contact arrived while preparing approach submission")
        if self.opening and row["close_sign"] * (row["q_after_safety_deg"] - row["q_prev_sent_deg"]) >= 0:
            raise ValueError("FV04 release blocked by protected direction")

    def after_write(self, row):
        """Keep evidence but reject a non-opening delivery before committing any new reference."""
        if self.ended or (self.consumed is not None and self.consumed != self.permission):
            raise ValueError("FV04 authority lost during submission")
        if self.opening and row["close_sign"] * (row["q_sent_deg"] - row["q_prev_sent_deg"]) >= 0:
            raise ValueError("FV04 release write did not open")

    def check(self, row, proposal, owner):
        """Authorize only the matching contact reset and subsequent timed feedback."""
        t = row["decision_anchor_ns"]
        c = self.context
        identity = (row["run_uid"], owner.student_mode, owner.controller.close_sign)
        stage = proposal.feedback_stage
        if (
            self.ended
            or self.owner_identity != identity
            or owner.rl_control is not None
            or owner.student is not (self if self.learned else None)
            or c is None
            or row["epoch"] != c.stamp.attempt.owner_epoch
            or row["object_id"] != c.stamp.attempt.object_id
            or not c.stamp.valid_at(t, c.stamp.attempt)
            or t >= c.stamp.valid_until_ns
            or not c.received_ns <= t
            or row["force_target_effective_N"] != c.target.target_force_N
            or not row["feedback_valid"]
            or not row["force_valid"]
            or self.permission is None
            or self.permission.allowed is not True
        ):
            raise ValueError("Invalid FV04 state or expired target")
        if len(owner.config.joint_names) > 1:
            arm = row.get("arm_intent_metadata") or {}
            if (
                arm.get("source") != "policy"
                or arm.get("attempt") != asdict(c.stamp.attempt)
                or arm.get("object_id") != c.stamp.attempt.object_id
                or arm.get("target_N") != c.target.target_force_N
            ):
                raise ValueError("FV04 arm intent does not match grasp, object and target")
        self.deadline_ns = self.end_ns if self.end_ns is not None else c.stamp.valid_until_ns
        if c.supported and (
            self.end_ns is None
            or t >= self.end_ns
            or (
                stage == FeedbackStage.PRE_CONTACT
                and (
                    c.supported.approach_ns is None
                    or (self.first_touch is not None and not isinstance(c.supported, TeacherApproachWindow))
                )
            )
        ):
            raise ValueError("Motion outside the permitted approach or hold")
        row["fv04"] = {
            "method": self.identity["method"],
            "sha256": self.identity["sha256"],
            "attempt": asdict(c.stamp.attempt),
            "target_N": c.target.target_force_N,
            "target_origin": c.target.origin,
            "target_effective_ns": c.received_ns,
            "target_expiry_ns": c.stamp.valid_until_ns,
            "grant_ns": self.permission.received_ns,
            "grant_source_ns": self.permission.stamp.source_ns,
            "grant_until_ns": self.permission.stamp.valid_until_ns,
            "grant_producer": self.permission.stamp.producer,
            "alignment_ns": self.aligned,
            "source": self.source,
            "shadow": owner.student_mode == "shadow",
            "axes": list(owner.config.joint_names),
            "coordinate_token": c.coordinate_token,
            "normalization": self.identity.get("normalization"),
            "grant_sequence": self.permission.stamp.sequence,
            "target_source_ns": c.stamp.source_ns,
            "target_sequence": c.stamp.sequence,
            "target_producer": c.stamp.producer,
            "supported_end_ns": self.end_ns if self.first_touch else None,
        }
        if stage in (FeedbackStage.PRE_CONTACT, FeedbackStage.RESET):
            if self.aligned is not None or not self.permission.active(c.stamp.attempt, t) or self.opening:
                raise ValueError("Expired, consumed or missing FV04 grasp permission")
            self.deadline_ns = min(self.deadline_ns, self.permission.stamp.valid_until_ns)
            if self.first_touch is None:
                threshold = owner.controller.config.contact_force_threshold_N
                # Distinguish the raw edge, its first availability and the selected 50 Hz reset decision.
                touches = [
                    (a, s, seq)
                    for seq, s, a, lft, rgt in native_samples(owner, t)
                    if max(self.history.last_anchor, c.stamp.source_ns - 1) < a <= t
                    and 0 <= a - s <= owner.safety.config.force_max_age_ms * 1e6
                    and (lft + rgt) * 0.5 >= threshold
                ]
                if touches:
                    if c.supported:
                        raise ValueError("Unwitnessed supported contact outside the native guard")
                    self.first_touch = min(touches)
            if self.first_touch:
                arrival, edge, seq = self.first_touch
                row["fv04"].update(contact_source_ns=edge, contact_arrival_ns=arrival, contact_sequence=seq)
            if stage == FeedbackStage.RESET:
                if (
                    self.first_touch is None
                    or self.permission.received_ns >= self.first_touch[1]
                    or row["force_mean_N"] < owner.controller.config.contact_force_threshold_N
                ):
                    raise ValueError("Permission did not precede a valid contact edge")
                self.consumed = self.permission
                row["fv04"]["joint_start_ns"] = max(
                    c.received_ns, self.permission.received_ns, self.first_touch[0]
                )
                row["fv04"]["reset_decision_ns"] = t
        elif stage == FeedbackStage.FORCE_FEEDBACK:
            if self.aligned is None or t <= self.aligned or self.opening:
                raise ValueError("Feedback before successful reset or after release")
            if owner.student_mode != "shadow":
                if self.granted is None:
                    self.granted = t
                row["fv04"]["control_granted_ns"] = self.granted
        elif str(proposal.next_phase) == "FOLLOW_WAIT_CLEAR":
            self._opening(row, proposal, t)
        else:
            raise ValueError("Unexpected FV04 command path")
        row["fv04"]["expires_ns"] = self.deadline_ns
        if self.cycle is not None and row["target_version"] != self.plateau:
            raise ValueError("Unexpected target version")
        self.history.observe(row)
        self.decision = row["tick_id"]
        if stage == FeedbackStage.FORCE_FEEDBACK:
            self.batch = self.history.batch(
                row, native_samples(owner, t), validate_only=self.validate_history_only
            )

    def finish(self, row):
        """Advance alignment and history only after the actual final per-axis receipt."""
        if self.decision != row["tick_id"]:
            return
        self.batch = None
        self.decision = None
        if row["phase"] == "FAULT" or successful_write(row) is None:
            self.ended = True
            if row["phase"] != "FAULT":
                raise ValueError("FV04 lost control or submission evidence")
            return
        self.history.commit(row)
        if row.get("feedback_stage") == FeedbackStage.RESET:
            if row["gripper_action_source"] != "transition" or row.get("teacher_active"):
                raise ValueError("Reset was not pure")
            row["fv04"].update(
                reset_requested_deg=row["q_candidate_deg"] - row["q_prev_sent_deg"],
                reset_sent_deg=row["q_sent_deg"] - row["q_prev_sent_deg"],
                reset_signed_lead_deg=row["close_sign"] * (row["q_sent_deg"] - row["q_measured_deg"]),
                reset_clips=list(row["clip_flags"]),
            )
            self.aligned = row["send_end_ns"]
            self.deadline_ns = self.end_ns if self.end_ns is not None else self.context.stamp.valid_until_ns
            row["fv04"]["reset_submitted_ns"] = self.aligned
        elif (
            row.get("feedback_stage") == FeedbackStage.FORCE_FEEDBACK
            and row.get("gripper_action_source") == self.source
        ):
            self.accepted_feedback += 1

    def reset(self, reason):
        """This adapter is deliberately single-use across changes in physical context."""
        self.history = History()
        self.decision = self.batch = None
        self.ended = True


class FrozenFeedback(SingleTarget):
    """Load an explicit degree-increment controller and keep the old velocity checkpoint path untouched."""

    contract = CONTRACT
    source = "student"
    learned = True
    single_features = staticmethod(features)

    def __init__(self, path):
        """Check artifact identity, disable gradients and warm the CPU kernel without a device."""
        super().__init__()
        path = Path(path)
        checksum = sha256_file(path)
        self.net, self.feedback, self.origin = load_policy(path)
        if sha256_file(path) != checksum:
            raise ValueError("FV04 checkpoint changed during load")
        self.net.requires_grad_(False)
        self.identity = {
            "sha256": checksum,
            "method": self.net.method,
            "training_source": self.origin["source"],
            "contract": CONTRACT,
            "unit": UNIT,
            "input": INPUT,
            "normalization": self.net.normalization,
            "epoch": self.origin["epoch"],
            "seed": self.origin["seed"],
        }
        self.net.predict(np.zeros((1, WIDTH), dtype=np.float32))

    def observe(self, row, *, owner):
        """Report the actual action boundary, without exposing a future label."""
        if self.decision != row["tick_id"]:
            raise ValueError("Missing FV04 gate decision")
        return {
            "input": INPUT,
            "position_events": len(self.history.positions),
            "command_events": len(self.history.commands),
            "aligned": self.aligned is not None,
        }

    def predict(self, row):
        """An angle increment receives no additional time integration."""
        if self.batch is None or self.decision != row["tick_id"]:
            raise ValueError("No decision-matched FV04 history")
        start = time.perf_counter_ns()
        x = live_features(self.batch) if self.cycle else self.single_features(self.batch)
        encoded = time.perf_counter_ns()
        target = self.feedback.input_value(self.context.target)
        if self.batch.target_n[0] != target or x[0, TARGET] != np.float32(target):
            raise ValueError("Network target differs from authority")
        value = float(self.net.predict(x)[0])
        predicted = time.perf_counter_ns()
        action = FeedbackAction(value)
        candidate = action.absolute_target(row["q_prev_sent_deg"], row["close_sign"])
        return {
            **self.identity,
            "decision_ns": row["decision_anchor_ns"],
            "feature_sha256": digest(x),
            "native_samples": int(self.batch.force_mask.sum()),
            "target_N": float(target),
            "delta_close_deg": value,
            "candidate_deg": candidate,
            "rate_deg_s": value / row["dt_control_s"],
            **(
                {"features_ms": (encoded - start) / 1e6, "forward_ms": (predicted - encoded) / 1e6}
                if self.cycle
                else {}
            ),
            "inference_ms": (time.perf_counter_ns() - start) / 1e6,
        }


class ClassicalFeedback(SingleTarget):
    """Explicit independent I-P comparison. Never called when a frozen learner controls the gripper."""

    learned = False

    def __init__(self, controller_config, adaptive=None):
        """Pin the fixed gains and optional estimator used by the run."""
        super().__init__()
        self.adaptive = adaptive
        self.config = controller_config
        self.source = "fixed_ip" if adaptive is None else "adaptive_ip"
        self.identity = {
            "method": self.source,
            "sha256": hashlib.sha256(
                repr((controller_config, None if adaptive is None else adaptive.config)).encode()
            ).hexdigest(),
        }

    def preflight(self, owner):
        """Refuse a changed control law."""
        super().preflight(owner)
        if owner.controller.config != self.config:
            raise ValueError("Classical I-P does not match frozen settings")
        # 01-A uses raw observations and the I-P controller. Only offline readers need model arrays.
        if self.adaptive is None:
            from .fv01a import CaptureWindow

            self.validate_history_only = type(self.context.supported) is CaptureWindow

    def propose(self, row, proposal):
        """Use the actual I-P proposal; log every effective estimate, multiplier and fallback."""
        from types import SimpleNamespace

        if proposal.feedback_stage != FeedbackStage.FORCE_FEEDBACK:
            return proposal
        row.update(
            gripper_action_source=self.source,
            candidate_source=self.source,
            controller_algorithm=self.source,
            teacher_active=False,
        )
        if self.adaptive is None:
            return proposal
        b = self.batch
        observation = SimpleNamespace(
            history=np.column_stack((b.force[0], b.force_mask[0])),
            timestamps_ns=b.force_time_ns[0],
            arrival_timestamps_ns=b.force_arrival_ns[0],
        )
        updated = self.adaptive.propose(row, proposal, observation)
        row["adaptive_ip"]["new_estimate"] = self.adaptive.estimated_at == row["decision_anchor_ns"]
        return updated

    def finish(self, row):
        """Update the separate adaptive reference ledger on actual success only."""
        handled = self.decision == row["tick_id"]
        super().finish(row)
        if handled and not self.ended and self.adaptive is not None:
            self.adaptive.commit(successful_write(row), row["q_sent_deg"])
