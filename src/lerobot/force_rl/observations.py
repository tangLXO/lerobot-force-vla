"""Causal native force inputs shared by Teacher reconstruction and the control Owner."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from lerobot.sensors import SensorSample
from lerobot.sensors.synchronization import causal_samples_in_interval

FORCE_FEATURES = ("left.normal_force", "right.normal_force")
HISTORY_FEATURES = (*FORCE_FEATURES, "dt_s", "age_s", "is_valid")
STATE_FEATURES = (
    "target_N",
    "error_N",
    "reference_lead_deg",
    "previous_speed_deg_s",
    "dt_s",
    "target_age_s",
    "in_contact",
    "covered_s",
    "valid_fraction",
    "feedback_age_s",
)

_NS_PER_S = 1_000_000_000
_FLOAT32_MAX = np.finfo(np.float32).max
_INT64_MAX = np.iinfo(np.int64).max


def _finite(value: float) -> bool:
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.floating, np.integer))
        and math.isfinite(value)
        and abs(value) <= _FLOAT32_MAX
    )


def _is_timestamp(value: int) -> bool:
    return type(value) is int and 0 <= value <= _INT64_MAX


@dataclass(frozen=True)
class ObservationConfig:
    """Input settings saved with the policy."""

    window_s: float = 0.4
    use_feedback_age: bool = False

    def __post_init__(self) -> None:
        """Check that the duration can be represented in the monotonic clock."""
        if not _finite(self.window_s) or not 1 <= self.window_s * _NS_PER_S <= _INT64_MAX:
            raise ValueError("window_s must be a finite positive duration of at least one nanosecond")
        if type(self.use_feedback_age) is not bool:
            raise ValueError("use_feedback_age must be a boolean")


@dataclass(frozen=True)
class DecisionState:
    """Control evidence already known at the decision anchor."""

    anchor_ns: int
    target_N: float  # noqa: N815
    q_measured_deg: float
    q_prev_sent_deg: float
    previous_speed_deg_s: float
    dt_s: float
    target_changed_ns: int
    close_sign: int
    in_contact: bool
    feedback_received_ns: int
    feedback_max_age_ms: float
    force_max_age_ms: float


@dataclass(frozen=True)
class Observation:
    """One ragged observation and the exact rows that were available at its anchor."""

    history: np.ndarray
    state: np.ndarray
    anchor_ns: int = 0
    window_start_ns: int = 0
    timestamps_ns: np.ndarray | None = None
    sequences: np.ndarray | None = None
    arrival_timestamps_ns: np.ndarray | None = None
    latest_valid_age_s: float = 0.0
    reset_reason: str = ""

    @property
    def window_count(self) -> int:
        """Return the number of native records before batch padding."""
        return len(self.history)


class ObservationBuilder:
    """Keep a moving Raw horizon, with resets independent of action-source switches."""

    def __init__(self, config: ObservationConfig = ObservationConfig()):
        """Initialize an empty history in the current host clock domain."""
        self.config = config
        self._window_ns = int(config.window_s * _NS_PER_S)
        self._samples: deque[SensorSample] = deque()
        self._last_sample: SensorSample | None = None
        self._last_anchor_ns = -1
        self._reset_ns = -1
        self._reset_reason = "session_start"

    def append(self, sample: SensorSample) -> None:
        """Accept one original sample in framework publication order."""
        arrival = sample.arrival_timestamp_ns
        if not all(map(_is_timestamp, (sample.timestamp_ns, arrival, sample.sequence))):
            raise ValueError("Raw sample timestamps and sequence must be nonnegative integers")
        previous = self._last_sample
        if previous is not None and (
            arrival < previous.arrival_timestamp_ns or sample.sequence <= previous.sequence
        ):
            raise ValueError("Raw samples must arrive in framework publication order")
        if sample.is_valid and not all(_finite(sample.values.get(name)) for name in FORCE_FEATURES):
            raise ValueError("Valid Raw sample must contain two finite normal forces")
        self._last_sample = sample
        if sample.timestamp_ns >= self._reset_ns:
            self._samples.append(sample)

    def extend(self, samples: Iterable[SensorSample]) -> None:
        """Accept a batch without modifying record timing or validity."""
        for sample in samples:
            self.append(sample)

    def reset(self, anchor_ns: int, reason: str) -> None:
        """Start a new history epoch and discard measurements from before the boundary."""
        if not _is_timestamp(anchor_ns) or anchor_ns < self._reset_ns or not reason:
            raise ValueError("Invalid history reset boundary or reason")
        self._reset_ns = anchor_ns
        self._reset_reason = reason
        # A reconnect may reset the framework publication sequence. Retain queued
        # measurements on or after the boundary, but accept a fresh sequence if empty.
        self._samples = deque(
            sample
            for sample in self._samples
            if sample.timestamp_ns >= anchor_ns and sample.arrival_timestamp_ns >= anchor_ns
        )
        self._last_sample = self._samples[-1] if self._samples else None

    def advance(self, anchor_ns: int) -> int:
        """Discard expired measurements even when a control tick cannot build an input."""
        if not _is_timestamp(anchor_ns) or anchor_ns < max(self._last_anchor_ns, self._reset_ns):
            raise ValueError("Decision inputs must use a causal monotonic anchor")
        self._last_anchor_ns = anchor_ns
        lower = max(anchor_ns - self._window_ns, self._reset_ns - 1)
        self._samples = deque(sample for sample in self._samples if sample.timestamp_ns > lower)
        return lower

    def build(self, decision: DecisionState) -> Observation:
        """Build a measurement-ordered sequence. Only future padding is masked by the batch."""
        anchor = decision.anchor_ns
        if not all(
            map(_is_timestamp, (anchor, decision.feedback_received_ns, decision.target_changed_ns))
        ) or anchor < max(decision.feedback_received_ns, decision.target_changed_ns):
            raise ValueError("Decision inputs must use a causal monotonic anchor")
        lower = self.advance(anchor)
        if (
            not all(
                map(
                    _finite,
                    (
                        decision.target_N,
                        decision.q_measured_deg,
                        decision.q_prev_sent_deg,
                        decision.previous_speed_deg_s,
                        decision.dt_s,
                        decision.feedback_max_age_ms,
                        decision.force_max_age_ms,
                    ),
                )
            )
            or decision.dt_s <= 0
            or min(decision.feedback_max_age_ms, decision.force_max_age_ms) < 0
            or type(decision.close_sign) is not int
            or decision.close_sign not in (-1, 1)
            or type(decision.in_contact) is not bool
        ):
            raise ValueError("Decision state contains invalid values")
        feedback_age_ns = anchor - decision.feedback_received_ns
        if feedback_age_ns > int(decision.feedback_max_age_ms * 1_000_000):
            raise ValueError("Joint feedback is stale at the decision anchor")
        samples = sorted(
            causal_samples_in_interval(self._samples, lower, anchor),
            key=lambda sample: (sample.timestamp_ns, sample.sequence),
        )
        latest = next((sample for sample in reversed(samples) if sample.is_valid), None)
        if latest is None or anchor - latest.timestamp_ns > int(decision.force_max_age_ms * 1_000_000):
            raise ValueError("No fresh causal force sample in the native window")

        timestamps = np.fromiter((sample.timestamp_ns for sample in samples), dtype=np.int64)
        arrival = np.fromiter((sample.arrival_timestamp_ns for sample in samples), dtype=np.int64)
        sequences = np.fromiter((sample.sequence for sample in samples), dtype=np.int64)
        history = np.asarray(
            [
                (*[sample.values[key] for key in FORCE_FEATURES], 0, 0, 1)
                if sample.is_valid
                else (0, 0, 0, 0, 0)
                for sample in samples
            ],
            dtype=np.float32,
        )
        history[1:, 2] = np.diff(timestamps) / _NS_PER_S
        history[:, 3] = (anchor - timestamps) / _NS_PER_S
        left, right = (float(latest.values[key]) for key in FORCE_FEATURES)
        features = (
            decision.target_N,
            decision.target_N - (left + right) / 2,
            decision.close_sign * (decision.q_prev_sent_deg - decision.q_measured_deg),
            decision.previous_speed_deg_s,
            decision.dt_s,
            (anchor - decision.target_changed_ns) / _NS_PER_S,
            float(decision.in_contact),
            int(timestamps[-1] - timestamps[0]) / _NS_PER_S,
            float(history[:, 4].mean()),
            feedback_age_ns / _NS_PER_S if self.config.use_feedback_age else 0.0,
        )
        if not all(map(_finite, features)):
            raise ValueError("Relative state exceeds the representable feature range")
        state = np.asarray(features, dtype=np.float32)
        for array in (history, state, timestamps, arrival, sequences):
            array.setflags(write=False)
        return Observation(
            history=history,
            state=state,
            anchor_ns=anchor,
            window_start_ns=lower,
            timestamps_ns=timestamps,
            sequences=sequences,
            arrival_timestamps_ns=arrival,
            latest_valid_age_s=(anchor - latest.timestamp_ns) / _NS_PER_S,
            reset_reason=self._reset_reason,
        )
