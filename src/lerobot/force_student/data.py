"""Feature extraction and causal window construction for Teacher traces."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from lerobot.force_control.types import FeedbackStage, logged_feedback_stage

FEATURES = (
    "force_left_N",
    "force_right_N",
    "force_mean_N",
    "force_target_N",
    "force_error_N",
    "q_measured_close_deg",
    "q_previous_close_deg",
    "reference_lead_deg",
    "dt_control_s",
    "force_age_s",
    "feedback_age_s",
    "contact_estimate",
)
RELATIVE_FEATURES = tuple(
    name for name in FEATURES if name not in ("q_measured_close_deg", "q_previous_close_deg")
)
ACTION = "close_sign * (q_sent_deg - q_prev_sent_deg) / dt_control_s"
RECOVERY_EVENTS = ("low_force_recovery", "high_force_recovery", "contact_change_recovery")
SEGMENT_EVENTS = ("stable_hold", *RECOVERY_EVENTS)
REFERENCE_EVENTS = ("start", "resume", "approach", "position", "reset", "student_mode", "student_episode")


def model_features(use_absolute_position=True, use_feedback_age=True):
    """Resolve the ordered inputs while keeping the recorded observation schema intact."""
    if type(use_absolute_position) is not bool or type(use_feedback_age) is not bool:
        raise ValueError("use_absolute_position and use_feedback_age must be booleans")
    features = FEATURES if use_absolute_position else RELATIVE_FEATURES
    return features if use_feedback_age else tuple(name for name in features if name != "feedback_age_s")


def history_boundary(previous, row):
    """Identify discontinuities without treating target or contact changes as resets."""
    if previous is None:
        return "start"
    for key in ("run_uid", "epoch", "gripper_action_source"):
        if previous.get(key) != row.get(key):
            return key
    if previous["tick_id"] + 1 != row["tick_id"]:
        return "tick_gap"
    if row.get("control_reference_reset_ns") is not None or row.get("event") in REFERENCE_EVENTS:
        return row.get("event") or "reference_reset"
    return None


def position_candidate(row, rate):
    """Apply model motion after an explicit contact reset, without rewriting sent history."""
    reset = 0.0
    if row.get("student_contact_reset") is True:
        if row.get("transition") not in ("APPROACH->FORCE_TRACK", "FOLLOW->FORCE_TRACK"):
            raise ValueError("Student contact reset requires a contact transition")
        reset = -max(0.0, row["close_sign"] * (row["q_prev_sent_deg"] - row["q_measured_deg"]))
    return row["q_prev_sent_deg"] + row["close_sign"] * (reset + rate * row["dt_control_s"])


def student_decision(row):
    """Select feedback decisions, including historical same-tick contact takeovers."""
    stage = logged_feedback_stage(row)
    if stage is not None:
        return stage == FeedbackStage.FORCE_FEEDBACK
    return holding_decision(row) or (
        row.get("student_contact_reset") is True
        and row.get("transition") in ("APPROACH->FORCE_TRACK", "FOLLOW->FORCE_TRACK")
        and row.get("mode") != "TELEOP"
    )


def holding_decision(row):
    """Select the same post-alignment force decisions for deployment and replay."""
    return (
        row.get("phase_before") == "FORCE_TRACK"
        and row.get("phase_after", row.get("phase")) == "FORCE_TRACK"
        and not row.get("contact_alignment_before", row.get("contact_alignment_pending"))
        and row.get("delta_contact_deg", 0) == 0
        and row.get("mode") != "TELEOP"
    )


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def observation(row):
    """Extract only inputs known at the control decision anchor."""
    if row.get("force_valid") is not True or row.get("feedback_valid") is not True:
        return None
    times = [
        row.get(key)
        for key in (
            "decision_anchor_ns",
            "force_timestamp_ns",
            "force_arrival_timestamp_ns",
            "feedback_received_ns",
        )
    ]
    if not all(type(value) is int and value >= 0 for value in times):
        return None
    anchor, force_time, arrival, feedback_time = times
    if max(force_time, arrival, feedback_time) > anchor:
        return None

    values = [
        row.get(key)
        for key in (
            "force_left_N",
            "force_right_N",
            "force_target_effective_N",
            "q_measured_deg",
            "q_prev_sent_deg",
            "dt_control_s",
            "close_sign",
            "contact_force_threshold_N",
        )
    ]
    if not all(map(_finite, values)):
        return None
    left, right, target, measured, previous, dt, sign, contact_threshold = values
    if dt <= 0 or sign not in (-1, 1) or contact_threshold <= 0:
        return None
    force_age = (anchor - force_time) / 1e9
    feedback_age = (anchor - feedback_time) / 1e9
    for age, key in ((force_age, "force_max_age_ms"), (feedback_age, "joint_feedback_max_age_ms")):
        limit = row.get(key)
        if not _finite(limit) or age * 1000 > limit + 1e-9:
            return None
    mean = (left + right) / 2
    return (
        left,
        right,
        mean,
        target,
        target - mean,
        sign * measured,
        sign * previous,
        sign * (previous - measured),
        dt,
        force_age,
        feedback_age,
        float(mean >= contact_threshold),
    )


def _label_matches(row):
    label, sent, previous, dt, sign = (
        row.get(key)
        for key in ("u_label_deg_s", "q_sent_deg", "q_prev_sent_deg", "dt_control_s", "close_sign")
    )
    return (
        all(map(_finite, (label, sent, previous, dt, sign)))
        and dt > 0
        and sign in (-1, 1)
        and math.isclose(label, sign * (sent - previous) / dt, rel_tol=1e-8, abs_tol=1e-8)
    )


def encode_episode(rows, frames):
    """Preserve one row per control tick with independent observation and loss masks."""
    count = len(rows)
    if not count:
        raise ValueError("Empty control timeline")
    features = np.full((count, len(FEATURES)), np.nan)
    starts = np.arange(count, dtype=np.int64)
    labels = np.full(count, np.nan)
    supervised = np.zeros(count, dtype=bool)
    observable = np.zeros(count, dtype=bool)
    events, segments, reasons = [], [], []
    segment = ""
    excluded = Counter()
    for i, row in enumerate(rows):
        previous = rows[i - 1] if i else None
        phase = row.get("phase")
        frame = frames.get(row["tick_id"])
        values = observation(row)
        event = row.get("event") or ""
        reset = history_boundary(previous, row) is not None
        if reset or phase != "FORCE_TRACK":
            segment = ""
        if event in SEGMENT_EVENTS:
            segment = event
        events.append(event)
        segments.append(segment)
        if values is not None:
            features[i] = values
            observable[i] = holding_decision(row) if "phase_before" in row else phase == "FORCE_TRACK"
            if observable[i] and not reset and observable[i - 1]:
                starts[i] = starts[i - 1]
        if _finite(row.get("u_label_deg_s")):
            labels[i] = row["u_label_deg_s"]

        invalid = []
        if phase != "FORCE_TRACK" or (values is not None and not observable[i]):
            invalid.append("outside_force_track")
        if row.get("gripper_action_source") == "student":
            invalid.append("student_action")
        if frame is None:
            invalid.append("no_aligned_frame")
        if values is None:
            invalid.append("unusable_observation")
        if row.get("label_valid") is not True:
            invalid.append("force_label_invalid")
        if row.get("action_label_valid") is not True:
            invalid.append("action_label_invalid")
        if not _label_matches(row):
            invalid.append("label_difference_invalid")
        supervised[i] = not invalid
        excluded.update(invalid)
        reasons.append("|".join(invalid))

    ticks = np.array([row["tick_id"] for row in rows], dtype=np.int64)
    time_ns = np.array([row["tick_start_ns"] for row in rows], dtype=np.int64)

    def force_column(key):
        return np.array([row[key] if _finite(row.get(key)) else np.nan for row in rows])

    timeline = {
        "force_target": force_column("force_target_effective_N"),
        "force_measured": force_column("force_mean_N"),
        "tick": ticks,
        "time_s": (time_ns - time_ns[0]) / 1e9,
        "frame_index": np.array([frames.get(tick, {}).get("frame_index", -1) for tick in ticks]),
        "phase": np.array([row.get("phase") or "" for row in rows]),
        "event": np.array(events),
        "segment": np.array(segments),
        "exclusion": np.array(reasons),
        "features": features,
        "label": labels,
        "supervised": supervised,
        "observable": observable,
        "history_start": starts,
    }
    return timeline, dict(excluded)


def fit_normalization(episodes, history, features=FEATURES):
    """Fit feature statistics on unique observations in training windows."""
    inputs, labels = [], []
    for episode in episodes:
        indices = np.flatnonzero(episode["supervised"])
        if not len(indices):
            continue
        start = np.maximum(episode["history_start"][indices], indices - history + 1)
        used = np.zeros(len(episode["supervised"]) + 1, dtype=np.int64)
        np.add.at(used, start, 1)
        np.add.at(used, indices + 1, -1)
        inputs.append(episode["features"][used.cumsum()[:-1] > 0])
        labels.append(episode["label"][indices])
    if not labels:
        raise ValueError("No valid supervised training samples")
    x = np.concatenate(inputs)[:, [FEATURES.index(name) for name in features]]
    y = np.concatenate(labels)
    x_std, y_std = x.std(axis=0), y.std()
    return {
        "feature_mean": x.mean(axis=0).tolist(),
        "feature_scale": np.where(x_std > 1e-12, x_std, 1.0).tolist(),
        "action_mean_deg_s": float(y.mean()),
        "action_scale_deg_s": float(y_std if y_std > 1e-12 else 1.0),
    }


def normalized_window(values, valid, normalization):
    """Normalize and append the validity bit used by both trained models."""
    values = (values - normalization["feature_mean"]) / normalization["feature_scale"]
    return np.concatenate((np.where(valid[..., None], values, 0), valid[..., None]), axis=-1).astype(
        np.float32
    )


def windows(episode, indices, history, normalization, features=FEATURES):
    """Build normalized left-padded windows without using future observations."""
    positions = indices[:, None] + np.arange(1 - history, 1)
    valid = positions >= episode["history_start"][indices, None]
    values = episode["features"][np.maximum(positions, 0)]
    values = values[..., [FEATURES.index(name) for name in features]]
    return normalized_window(values, valid, normalization)
