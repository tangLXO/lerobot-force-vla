"""Reconstruct causal 200 ms feedback from native samples and successful Owner receipts."""

from collections import deque

import numpy as np

from lerobot.force_control.hardware_types import valid_write_timing

from .multiscale_feedback import FeedbackBatch

WINDOW_NS = 200_000_000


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
    deadline = row.get("effective_send_deadline_ns")
    if len(grip) != 1 or not all(
        r.get("status") == "success"
        and valid_write_timing(r, deadline, fault=False)
        and row.get("submitted_action", {}).get(r["name"] + ".pos") == r.get("submitted_deg")
        and r.get("submitted_deg") is not None
        and (r.get("write_deadline_ns") is None or deadline is None or r["write_deadline_ns"] <= deadline)
        for r in results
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

    write_time = staticmethod(successful_write)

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
        write = self.write_time(row)
        if write is None or self.last_tick != row["tick_id"]:
            raise ValueError("Missing successful write in current feedback history")
        if self.commands and write <= self.commands[-1][0]:
            raise ValueError("Nonmonotonic write time")
        self.commands.append((write, row["tick_id"], row["q_sent_deg"]))

    def batch(self, row, raw):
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
        f = np.asarray([by_id[k][2:] for k in ordered], dtype=np.float32)[None]
        ft = np.asarray([[by_id[k][0] for k in ordered]], dtype=np.int64)
        arrival = np.asarray([[by_id[k][1] for k in ordered]], dtype=np.int64)
        if ft[0, -1] != row["force_timestamp_ns"] or arrival[0, -1] != row["force_arrival_timestamp_ns"]:
            raise ValueError("Changed current force timestamps")
        if (
            not self.commands
            or self.commands[-1][1] != row["prev_successful_tick_id"]
            or self.commands[-1][2] != row["q_prev_sent_deg"]
            or self.commands[-1][0] > t
        ):
            raise ValueError("Last reference is not a previous successful command")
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
