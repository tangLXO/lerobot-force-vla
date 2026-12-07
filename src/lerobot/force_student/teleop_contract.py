"""Offline teleoperation contracts; no devices, training or controller side effects.

Inputs are causal. Outputs describe submitted references, not measured motion.
The legacy training and deployment contracts remain unchanged.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from lerobot.force_control.capture_annotations import annotate_capture
from lerobot.force_control.types import HANDOFF_CONTRACT, FeedbackStage, logged_feedback_stage

from .data import observation

BASE_FEATURES = (
    "force_mean_N",
    "force_target_N",
    "force_difference_N",
    "intent_error_deg",
    "reference_lead_deg",
)
TREND_FEATURES = (*BASE_FEATURES, "force_slope_N_s", "intent_velocity_deg_s")
PHASES = frozenset(("FOLLOW", "FORCE_TRACK", "FOLLOW_WAIT_CLEAR"))
RESET_EVENTS = frozenset(("start", "resume", "position", "reset", "student_mode", "student_episode"))


def number(value):
    """Reject absent, boolean and nonfinite scalar evidence."""
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("missing or nonfinite numeric evidence")
    return value


@dataclass(frozen=True)
class TeleopContract:
    """Explicit new feature/action identity, unsuitable for legacy checkpoints."""

    inputs: str = "base5"
    output: str = "reference_velocity"
    history: int = 20
    leader_max_age_ms: float = 150.0
    max_gap_ms: float = 60.0
    supervision: str = "legacy"

    def __post_init__(self):
        """Validate the versioned feature and output choices."""
        if self.inputs not in ("base5", "trend7"):
            raise ValueError("inputs must be base5 or trend7")
        if self.output not in ("reference_velocity", "measured_offset"):
            raise ValueError("unknown output reference")
        if self.supervision not in ("legacy", HANDOFF_CONTRACT):
            raise ValueError("unknown teleop supervision policy")
        if type(self.history) is not int or self.history not in (5, 20, 40):
            raise ValueError("teleop history must be 5, 20 or 40")
        for value in (self.leader_max_age_ms, self.max_gap_ms):
            if number(value) <= 0:
                raise ValueError("age budgets must be positive")

    @property
    def features(self):
        """Return the fixed input order."""
        return BASE_FEATURES if self.inputs == "base5" else TREND_FEATURES

    @property
    def identity(self):
        """Describe units, timing and reference semantics for persisted consumers."""
        identity = {
            "contract": "teleop_contact_v1" if self.history == 20 else "teleop_contact_history_v2",
            "inputs": self.inputs,
            "features": list(self.features),
            "output": self.output,
            "action_unit": "deg/s" if self.output == "reference_velocity" else "deg",
            "positive_direction": "close",
            "history": self.history,
            "leader_max_age_ms": self.leader_max_age_ms,
            "max_gap_ms": self.max_gap_ms,
            "trend": "least_squares_last_5_unique_source_timestamps;singleton_zero",
        }
        if self.supervision == HANDOFF_CONTRACT:
            identity["supervision"] = self.supervision
        return identity

    def validate_identity(self, identity):
        """Refuse accidental reuse of incompatible caches or checkpoints."""
        if identity != self.identity:
            raise ValueError("teleop feature/action contract mismatch")

    def action(self, row, value=None):
        """Encode a successful target, or decode a model scalar to an absolute target."""
        sign = number(row["close_sign"])
        dt = number(row["dt_control_s"])
        if sign not in (-1, 1) or dt <= 0:
            raise ValueError("invalid sign or interval")
        velocity = self.output == "reference_velocity"
        anchor = number(row["q_prev_sent_deg"] if velocity else row["q_measured_deg"])
        scale = dt if velocity else 1.0
        if value is None:
            if row.get("send_status") != "submitted":
                raise ValueError("label requires successful submission")
            result = sign * (number(row["q_sent_deg"]) - anchor) / scale
        else:
            result = anchor + sign * number(value) * scale
        return number(result)


class TeleopHistory:
    """Causal twenty-frame raw windows; final outcomes are supplied separately."""

    def __init__(self, contract):
        """Allocate bounded observation and derivative histories."""
        self.contract = contract
        self.reset()

    def reset(self):
        """Forget observations at actual discontinuities."""
        self.previous = None
        self.values = deque(maxlen=self.contract.history)
        self.force = deque(maxlen=5)
        self.intent = deque(maxlen=5)

    @staticmethod
    def _slope(samples, timestamp, value):
        if samples and timestamp < samples[-1][0]:
            raise ValueError("source clock regression")
        if samples and timestamp == samples[-1][0]:
            if value != samples[-1][1]:
                raise ValueError("changed value at identical source timestamp")
        else:
            samples.append((timestamp, value))
        if len(samples) < 2:
            return 0.0
        t = np.array([(x[0] - samples[-1][0]) / 1e9 for x in samples])
        y = np.array([x[1] for x in samples])
        t -= t.mean()
        return number(float(t @ (y - y.mean()) / (t @ t)))

    def observe(self, row):
        """Ignore current send/label outcomes when constructing model inputs."""
        try:
            return self._observe(row)
        except (KeyError, TypeError, ValueError, OverflowError):
            self.reset()
            raise ValueError("invalid teleop observation; history cleared") from None

    def _observe(self, row):
        raw = observation(row)
        if self.contract.supervision == HANDOFF_CONTRACT:
            stage = logged_feedback_stage(row)
            eligible = stage is not None and stage != FeedbackStage.INACTIVE
        else:
            eligible = row.get("phase_before") in PHASES
        if raw is None or not eligible:
            raise ValueError("outside valid observation domain")
        meta = row["arm_intent_metadata"]
        target = number(row["arm_intent"]["gripper.pos"])
        start, end, now = (
            meta["leader_request_started_ns"],
            meta["leader_response_completed_ns"],
            row["decision_anchor_ns"],
        )
        sequence = meta["leader_sequence"]
        if any(type(x) is not int or x < 0 for x in (start, end, now, sequence, row["tick_id"])):
            raise ValueError("invalid source timestamp/sequence")
        if not start <= end <= now or now - start > self.contract.leader_max_age_ms * 1e6:
            raise ValueError("noncausal or stale intent")
        identity = tuple(
            row.get(k)
            for k in (
                "run_uid",
                "epoch",
                "close_sign",
                "calibration_id",
                "profile_id",
                "controller_id",
                "mode",
            )
        ) + (meta["leader_config_sha256"],)
        if any(x is None for x in identity) or not meta["leader_config_sha256"]:
            raise ValueError("missing observation identity")
        current = (identity, row["tick_id"], now, sequence, start, target)
        if self.previous is not None:
            old = self.previous
            if (
                identity != old[0]
                or row["tick_id"] != old[1] + 1
                or not 0 < now - old[2] <= self.contract.max_gap_ms * 1e6
                or row.get("event") in RESET_EVENTS
                or row.get("control_reference_reset_ns") is not None
            ):
                self.reset()
            elif sequence < old[3] or start < old[4] or (sequence == old[3] and current[4:] != old[4:]):
                raise ValueError("inconsistent leader sequence")
        if row["dt_control_s"] * 1000 > self.contract.max_gap_ms:
            raise ValueError("control gap")
        sign = row["close_sign"]
        force_slope = self._slope(self.force, row["force_timestamp_ns"], raw[2])
        intent_slope = self._slope(self.intent, start, sign * target)
        features = (raw[2], raw[3], raw[0] - raw[1], sign * (target - row["q_measured_deg"]), raw[7])
        if self.contract.inputs == "trend7":
            features += (force_slope, intent_slope)
        self.values.append(features)
        self.previous = current
        window = np.zeros((self.contract.history, len(features) + 1), dtype=np.float64)
        window[-len(self.values) :, :-1] = self.values
        window[-len(self.values) :, -1] = 1
        if not np.isfinite(window).all():
            raise ValueError("nonfinite features")
        return window

    def finish(self, row):
        """Failed actions and lifecycle exits affect only subsequent observations."""
        if self.contract.supervision == HANDOFF_CONTRACT:
            stage = logged_feedback_stage(row)
            active = stage is not None and stage != FeedbackStage.INACTIVE and row.get("phase") != "FAULT"
        else:
            active = row.get("phase") in PHASES
        if row.get("send_status") != "submitted" or not active:
            self.reset()


def encode_rows(rows, contract, *, history_factory=TeleopHistory):
    """Build independent observation and supervised masks without rewriting old labels."""
    history = history_factory(contract)
    windows, labels, supervised, reasons = [], [], [], []
    previous = None
    reset_committed = False
    post_reset = contract.supervision == HANDOFF_CONTRACT
    for row in rows:
        reason = ""
        stage = logged_feedback_stage(row) if post_reset else None
        if previous is not None and row.get("control_reference_reset_ns") is None:
            continuous = (
                previous.get("send_status") == "submitted"
                and previous.get("tick_id") == row.get("tick_id", -2) - 1
                and previous.get("run_uid") == row.get("run_uid")
                and previous.get("q_sent_deg") == row.get("q_prev_sent_deg")
            )
            if not continuous:
                history.reset()
                reason = "submitted_reference_discontinuity"
                reset_committed = False
        elif previous is not None:
            reset_committed = False
        try:
            window = history.observe(row)
        except ValueError as exc:
            window, reason = np.zeros((contract.history, len(contract.features) + 1)), str(exc)
        valid = not reason and annotate_capture(row)["action_label_valid"]
        valid = (
            valid
            and row.get("phase") in PHASES
            and row.get("gripper_action_source") not in ("student", "force_rl", "contact_alignment")
        )
        if post_reset:
            supervised_stage = stage == FeedbackStage.FORCE_FEEDBACK and reset_committed
            if not supervised_stage:
                reason = reason or "outside_post_reset_feedback"
            valid = (
                valid
                and supervised_stage
                and row.get("label_valid") is True
                and row.get("gripper_action_source") == "teacher"
            )
            if stage == FeedbackStage.RESET:
                # The reset can be the very first submission; a prior send is not required.
                reset_committed = (
                    row.get("send_status") == "submitted"
                    and row.get("phase") == "FORCE_TRACK"
                    and row.get("safety_override") is False
                    and row.get("deadline_miss") is False
                    and row.get("failure_reason") is None
                    and row.get("gripper_action_source") == "transition"
                    and all(row.get(k) == 0 for k in ("delta_i_deg", "delta_p_deg", "delta_setpoint_deg"))
                    and row.get("delta_student_deg", 0) == 0
                )
            elif stage != FeedbackStage.FORCE_FEEDBACK or row.get("phase") != "FORCE_TRACK":
                reset_committed = False
        label = float("nan")
        if valid:
            try:
                label = contract.action(row)
            except (ValueError, KeyError):
                valid = False
        windows.append(window)
        labels.append(label)
        supervised.append(bool(valid))
        reasons.append(reason or ("" if valid else "invalid_action_evidence"))
        history.finish(row)
        previous = row
    return {
        "windows": np.asarray(windows),
        "labels": np.asarray(labels),
        "supervised": np.asarray(supervised, dtype=bool),
        "reasons": reasons,
    }
