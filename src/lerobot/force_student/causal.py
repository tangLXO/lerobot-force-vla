"""Opt-in contact observation history for the offline scalar regression checkpoint.

The owner supplies one pre-decision snapshot. In a contact-triggered session the
observer keeps approach and reset frames, and prediction starts during force feedback.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from lerobot.force_control.types import FeedbackStage, logged_feedback_stage

from . import data
from .model import ForceStudent

CONTRACT = "causal_contact_observation_v1"
FEATURES = data.model_features(use_absolute_position=False, use_feedback_age=False)
HISTORY = 20
FEATURE_INDICES = tuple(data.FEATURES.index(key) for key in FEATURES)
RESET_EVENTS = frozenset(data.REFERENCE_EVENTS) | {
    "teleop",
    "teleop_synchronized",
    "takeover",
    "disable",
    "end_episode",
    "discard",
    "release",
}
PREDECISION_FIELDS = (
    "tick_id",
    "run_uid",
    "epoch",
    "decision_anchor_ns",
    "dt_control_s",
    "force_timestamp_ns",
    "force_arrival_timestamp_ns",
    "feedback_received_ns",
    "force_valid",
    "feedback_valid",
    "force_left_N",
    "force_right_N",
    "force_target_effective_N",
    "q_measured_deg",
    "q_prev_sent_deg",
    "close_sign",
    "contact_force_threshold_N",
    "force_max_age_ms",
    "joint_feedback_max_age_ms",
    "calibration_id",
    "force_metric",
    "filter_id",
    "profile_id",
    "controller_id",
    "mode",
    "student_mode_before",
    "student_mode",
    "event",
    "control_reference_reset_ns",
    "phase_before",
    "transition",
    "contact_alignment_before",
    "delta_contact_deg",
    "student_contact_reset",
    "handoff_contract",
    "feedback_stage",
    "gripper_action_source",
)


@dataclass(frozen=True)
class OwnerObservationContext:
    """Explicit physical coordinate identity and continuity budget for one owner session."""

    session_token: str
    coordinate_token: str
    max_gap_ns: int

    def __post_init__(self):
        """Reject missing identities or a gap budget without integer nanoseconds."""
        if (
            not isinstance(self.session_token, str)
            or not self.session_token.strip()
            or not isinstance(self.coordinate_token, str)
            or not self.coordinate_token.strip()
            or type(self.max_gap_ns) is not int
            or self.max_gap_ns <= 0
        ):
            raise ValueError("Explicit session, coordinate identity and positive gap budget required")


@dataclass(frozen=True)
class ObservationPacket:
    """Inputs available before Safety, send, labels and the final phase are known."""

    tick: int
    anchor_ns: int
    dt_s: float
    force_ns: int | None
    feedback_ns: int | None
    identity: tuple
    role: str | None
    event: str | None
    reference_reset: bool
    eligible: bool
    features: tuple | None
    max_gap_ns: int


def observation_packet(row, context, policy_token):
    """Project logged pre-decision fields without consulting an action outcome."""
    phase = row["phase_before"]
    planned = phase
    if row.get("transition"):
        before, planned = row["transition"].split("->")
        if before != phase:
            raise ValueError("Pre-decision transition disagrees with phase_before")
    values = data.observation(row)
    stage = logged_feedback_stage(row)
    eligible = stage != FeedbackStage.INACTIVE if stage is not None else planned == "FORCE_TRACK"
    event = row.get("event")
    if (
        event == "student_mode"
        and row.get("student_mode_before") == "shadow"
        and row.get("student_mode") == "student"
    ):
        # Only the authority change is exempt. Identity/time/validity and actual
        # reference resets still apply. Older logs without both modes still reset.
        event = None
    identity = (
        context.session_token,
        row["run_uid"],
        row["epoch"],
        context.coordinate_token,
        row["close_sign"],
        row["calibration_id"],
        row["force_metric"],
        row["filter_id"],
        row["profile_id"],
        row["controller_id"],
        policy_token,
        row["mode"],
    )
    return ObservationPacket(
        row["tick_id"],
        row["decision_anchor_ns"],
        row["dt_control_s"],
        row.get("force_timestamp_ns"),
        row.get("feedback_received_ns"),
        identity,
        row.get("gripper_action_source"),
        event,
        row.get("control_reference_reset_ns") is not None,
        eligible and row["mode"] != "TELEOP",
        None if values is None else tuple(values[i] for i in FEATURE_INDICES),
        context.max_gap_ns,
    )


class ObservationHistory:
    """Retain at most twenty valid contact observations, including alignment ticks."""

    def __init__(self, normalization):
        """Allocate one bounded, left-padded observation window."""
        self.normalization = normalization
        self.values = deque(maxlen=HISTORY)
        self.previous = None
        self.pending_reason = "start"

    def reset(self, reason):
        """Drop context at explicit boundaries and failed or exited control ticks."""
        self.values.clear()
        self.previous = None
        self.pending_reason = reason

    def observe(self, packet):
        """Return a normalized snapshot; role category changes alone retain history."""
        previous, reason = self.previous, self.pending_reason
        if previous is not None:
            if packet.identity != previous.identity:
                reason = "identity_change"
            elif packet.reference_reset or packet.event in RESET_EVENTS:
                reason = "explicit_reference_or_mode_reset"
            elif packet.tick != previous.tick + 1:
                reason = "tick_gap"
            elif not (
                0 < packet.anchor_ns - previous.anchor_ns <= packet.max_gap_ns
                and 0 < packet.dt_s * 1e9 <= packet.max_gap_ns
            ):
                reason = "time_discontinuity"
            elif (
                packet.force_ns is not None
                and previous.force_ns is not None
                and packet.force_ns < previous.force_ns
            ):
                reason = "force_clock_regression"
            elif (
                packet.feedback_ns is not None
                and previous.feedback_ns is not None
                and packet.feedback_ns < previous.feedback_ns
            ):
                reason = "feedback_clock_regression"
        if reason is not None:
            self.values.clear()
        if not packet.eligible or packet.features is None:
            self.reset(
                "outside_observation_domain" if not packet.eligible else "invalid_or_noncausal_observation"
            )
            return None, {"count": 0, "reset": self.pending_reason}
        self.values.append(packet.features)
        self.previous, self.pending_reason = packet, None
        count = len(self.values)
        values = np.zeros((HISTORY, len(FEATURES)))
        valid = np.zeros(HISTORY, dtype=bool)
        values[-count:], valid[-count:] = self.values, True
        return data.normalized_window(values, valid, self.normalization), {"count": count, "reset": reason}

    def finish(self, row):
        """Apply outcomes only after the current observation and prediction exist."""
        stage = logged_feedback_stage(row)
        continuous = stage != FeedbackStage.INACTIVE if stage is not None else row["phase"] == "FORCE_TRACK"
        if row["phase"] == "FAULT":
            self.reset("final_fault")
        elif row.get("send_status") != "submitted" or not continuous:
            self.reset("post_action_failure_or_exit")


def window_digest(window):
    """Bind replay to the exact normalized model input, without hashing files per tick."""
    return None if window is None else hashlib.sha256(window.tobytes()).hexdigest()


class CausalRegressionInference:
    """CPU regression only; incompatible and flow checkpoints are rejected explicitly."""

    contract = CONTRACT

    def __init__(self, path):
        """Validate the explicit checkpoint contract and warm up on CPU."""
        content = Path(path).read_bytes()
        checkpoint = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
        if (
            checkpoint.get("contract") != CONTRACT
            or checkpoint.get("model") != "regression"
            or tuple(checkpoint.get("features", ())) != FEATURES
            or type(checkpoint.get("history")) is not int
            or checkpoint["history"] != HISTORY
            or checkpoint.get("action_unit") != "deg/s"
            or checkpoint.get("positive_direction") != "close"
        ):
            raise ValueError("Expected matching causal regression checkpoint contract")
        self.normalization = checkpoint["normalization"]
        for key in ("feature_mean", "feature_scale"):
            values = np.asarray(self.normalization[key], dtype=float)
            if values.shape != (len(FEATURES),) or not np.isfinite(values).all():
                raise ValueError(f"Invalid checkpoint {key}")
        if (
            np.any(np.asarray(self.normalization["feature_scale"]) <= 0)
            or not math.isfinite(self.normalization["action_mean_deg_s"])
            or not math.isfinite(self.normalization["action_scale_deg_s"])
            or self.normalization["action_scale_deg_s"] <= 0
        ):
            raise ValueError("Invalid checkpoint normalization")
        self.model = ForceStudent("gru", features=FEATURES).eval()
        self.model.load_state_dict(checkpoint["state_dict"])
        self.identity = {
            "path": str(Path(path).resolve()),
            "sha256": hashlib.sha256(content).hexdigest(),
            "contract": CONTRACT,
            "model": "regression",
            "features": list(FEATURES),
            "history": HISTORY,
            "normalization": self.normalization,
            "action_unit": "deg/s",
            "positive_direction": "close",
            "device": "cpu",
        }
        self.observer = ObservationHistory(self.normalization)
        self.context = None
        self.pending_tick = self.window = self.evidence = None
        self.external_reset = None
        self._policy_configs = self._policy_token = None
        self.forward_process = None
        self._forward(np.zeros((HISTORY, len(FEATURES) + 1), dtype=np.float32))

    def bind_context(self, context):
        """Bind during model attachment, including attachment after owner construction."""
        if not isinstance(context, OwnerObservationContext):
            raise ValueError("OwnerObservationContext must be explicit")
        self.context = context
        self.reset("context_bound")

    def reset(self, reason):
        """Record external resets so replay does not guess the owner's lifecycle."""
        self.observer.reset(reason)
        self.pending_tick = self.window = self.evidence = None
        self.external_reset = reason

    def _policy_identity(self, owner):
        configs = (owner.controller.config, owner.safety.config)
        if self._policy_configs is None or any(
            a is not b for a, b in zip(configs, self._policy_configs, strict=True)
        ):
            teacher = asdict(configs[0])
            teacher.pop("force_target_N")
            payload = {
                "teacher_except_target": teacher,
                "safety": asdict(configs[1]),
                "model_sha256": self.identity["sha256"],
            }
            self._policy_token = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            self._policy_configs = configs
        return self._policy_token

    def observe(self, row, *, owner):
        """Read only the owner's already-selected snapshot, including alignment frames."""
        if self.context is None:
            raise ValueError("Observation context is not bound")
        if self.pending_tick is not None:
            raise RuntimeError("Previous observation was not finished")
        pre = {key: row.get(key) for key in PREDECISION_FIELDS}
        pre.update(
            epoch=owner.epoch,
            mode=owner.mode,
            student_mode=owner.student_mode,
            event=owner.event,
            controller_id=owner.controller.config.controller_id,
            profile_id=owner.controller.config.profile_id,
            close_sign=owner.controller.close_sign,
            calibration_id=owner.config.software_calibration_id,
            force_metric=owner.config.force_metric,
            contact_force_threshold_N=owner.controller.config.contact_force_threshold_N,
            force_max_age_ms=owner.safety.config.force_max_age_ms,
            joint_feedback_max_age_ms=owner.safety.config.joint_feedback_max_age_ms,
            control_reference_reset_ns=owner.last_tick_start
            if owner.event in ("start", "resume", "approach", "position")
            else None,
        )
        policy = self._policy_identity(owner)
        self.window, self.evidence = self.observer.observe(observation_packet(pre, self.context, policy))
        self.pending_tick = row["tick_id"]
        evidence = {
            **self.evidence,
            "contract": CONTRACT,
            "predecision": pre,
            "policy_token": policy,
            "context": asdict(self.context),
            "checkpoint_sha256": self.identity["sha256"],
            "external_reset": self.external_reset,
            "window_sha256": window_digest(self.window),
        }
        self.external_reset = None
        return evidence

    @torch.inference_mode()
    def _forward(self, window):
        start = time.perf_counter_ns()
        value = self.model(torch.from_numpy(window[None])).item()
        rate = value * self.normalization["action_scale_deg_s"] + self.normalization["action_mean_deg_s"]
        if not math.isfinite(rate):
            raise ValueError("Model produced a nonfinite action")
        return rate, (time.perf_counter_ns() - start) / 1e6

    def predict(self, row):
        """Predict from this tick's observation without appending another history entry."""
        if self.pending_tick != row["tick_id"] or self.window is None:
            raise ValueError("Prediction requires this tick's valid observed window")
        start = time.perf_counter_ns()
        rate, model_ms = (
            self._forward(self.window)
            if self.forward_process is None
            else self.forward_process.predict(self.window, anchor_ns=row["decision_anchor_ns"])
        )
        candidate = data.position_candidate(row, rate)
        if not math.isfinite(candidate):
            raise ValueError("Model produced a nonfinite candidate")
        return {
            "history_count": self.evidence["count"],
            "history_reset": self.evidence["reset"],
            "rate_deg_s": rate,
            "candidate_deg": candidate,
            "model_ms": model_ms,
            "inference_ms": (time.perf_counter_ns() - start) / 1e6,
            "observation_contract": CONTRACT,
        }

    def finish(self, row):
        """Close the observation after final device evidence and before trace submission."""
        if self.pending_tick is not None and self.pending_tick != row["tick_id"]:
            raise RuntimeError("Finish tick does not match observed tick")
        self.observer.finish(row)
        if self.external_reset is not None:
            # Unobserved startup/disabled ticks can supersede a bind or mode reset.
            # Log the effective reason so replay starts from the same state.
            self.external_reset = self.observer.pending_reason
        self.pending_tick = self.window = None
