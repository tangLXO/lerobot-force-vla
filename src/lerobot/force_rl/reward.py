"""Native-rate force tracking rewards and termination accounting."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields
from decimal import Decimal
from itertools import pairwise

from lerobot.force_control.config import finite_number, positive
from lerobot.force_control.types import ForceObservation

_NS_PER_S = 1_000_000_000
_MAX_FLOAT = sys.float_info.max


@dataclass(frozen=True)
class RewardConfig:
    """Immutable reward contract shared by the recorder and learner."""

    reference_dt_s: float = 0.02
    error_band_n: float = 0.2
    settle_deadline_s: float = 0.5
    hold_duration_s: float = 1.0
    overshoot_scale_n: float = 0.5
    sample_max_age_s: float = 0.025
    band_weight: float = 1.0
    error_weight: float = 1.0
    overshoot_weight: float = 2.0
    late_weight: float = 1.0
    action_weight: float = 0.02
    smoothness_weight: float = 0.05
    safety_weight: float = 0.5
    hold_weight: float = 5.0
    normal_negative_bound: float = 20.0
    normal_positive_cap: float = 3.0
    gamma: float = 0.99
    entropy_backup_bound: float = 0.1
    entropy_backup_enabled: bool = True
    fault_margin: float = 20.0
    manual_fault_penalty: float | None = None
    force_damping_weight: float = 0.0
    force_damping_window_s: float = 0.05
    force_damping_band_n: float = 0.25
    force_damping_rate_n_s: float = 1.0
    interval_clock: str = "send_v1"

    def __post_init__(self) -> None:
        """Validate both inputs and the representability of the derived bound."""
        if type(self.entropy_backup_enabled) is not bool:
            raise ValueError("entropy_backup_enabled must be a boolean")
        if self.interval_clock not in ("send_v1", "decision_v2", "decision_v3"):
            raise ValueError("interval_clock must identify a supported replay contract")
        for parameter in fields(self):
            name = parameter.name
            value = getattr(self, name)
            if name in ("entropy_backup_enabled", "interval_clock") or (
                value is None and name == "manual_fault_penalty"
            ):
                continue
            object.__setattr__(self, name, finite_number(name, value))
        for name in (
            "error_band_n",
            "overshoot_scale_n",
            "normal_negative_bound",
            "fault_margin",
            "force_damping_band_n",
            "force_damping_rate_n_s",
        ):
            positive(name, getattr(self, name))
        for name in (
            "reference_dt_s",
            "settle_deadline_s",
            "hold_duration_s",
            "sample_max_age_s",
            "force_damping_window_s",
        ):
            if not 1e-9 <= getattr(self, name) <= (2**63 - 1) / _NS_PER_S:
                raise ValueError(f"{name} must be positive and representable in nanoseconds")
        for parameter in fields(self):
            if parameter.name.endswith("_weight"):
                finite_number(parameter.name, getattr(self, parameter.name), minimum=0.0)
        finite_number("normal_positive_cap", self.normal_positive_cap, minimum=0.0)
        finite_number("normal_positive_cap + hold_weight", self.normal_positive_cap + self.hold_weight)
        finite_number("entropy_backup_bound", self.entropy_backup_bound, minimum=0.0)
        if not 0.0 <= self.gamma < 1.0:
            raise ValueError("gamma must be in [0, 1)")
        if not math.isfinite(self.return_floor) or not math.isfinite(self.fault_reward):
            raise ValueError("return floor and fault reward must be finite")
        if self.fault_reward >= self.return_floor:
            raise ValueError(
                f"fault reward {self.fault_reward:g} must be strictly below return floor {self.return_floor:g}"
            )

    @property
    def effective_entropy_bound(self) -> float:
        """Return the bound on the complete entropy backup term."""
        return self.entropy_backup_bound if self.entropy_backup_enabled else 0.0

    @property
    def return_floor(self) -> float:
        """Return the lower bound on infinite normal return, including entropy."""
        # Preserve the nominal decimal result without understating the binary backup bound.
        decimal_cost = Decimal(str(self.normal_negative_bound)) + Decimal(str(self.effective_entropy_bound))
        nominal = float(decimal_cost / (1 - Decimal(str(self.gamma))))
        binary = (self.normal_negative_bound + self.effective_entropy_bound) / (1 - self.gamma)
        return -max(nominal, binary)

    @property
    def fault_reward(self) -> float:
        """Return the complete reward of an attributable fault transition."""
        if self.manual_fault_penalty is not None:
            return self.manual_fault_penalty
        return self.return_floor - self.fault_margin

    @property
    def version(self) -> str:
        """Fingerprint the algorithm version and all effective configuration fields."""
        config = asdict(self)
        if not self.force_damping_weight:
            # Historical checkpoints and traces predate this optional term.
            config = {key: value for key, value in config.items() if not key.startswith("force_damping_")}
        if self.interval_clock == "send_v1":
            del config["interval_clock"]
        encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
        version = self.interval_clock.rsplit("_", 1)[-1]
        return f"force-rl-reward-{version}:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @property
    def sample_lookback_ns(self) -> int:
        """Include rate history for the oldest usable predecessor."""
        rate_ns = round(self.force_damping_window_s * _NS_PER_S) if self.force_damping_weight else 0
        return round(self.sample_max_age_s * _NS_PER_S) + rate_ns


@dataclass(frozen=True)
class RewardTerms:
    """Raw statistics and time-scaled additive terms of the normal reward."""

    valid_fraction: float
    band_fraction: float
    late_fraction: float
    mean_huber: float
    overshoot_n: float
    time_scale: float
    band: float
    error: float
    overshoot: float
    late: float
    action: float
    smoothness: float
    safety: float
    raw: float
    clipped: float
    hold: float
    damping: float = 0.0


@dataclass(frozen=True)
class RewardResult:
    """Scored transition or a diagnostic with no trainable reward."""

    start_ns: int
    end_ns: int
    target_n: float
    reward_version: str
    reward: float | None
    terms: RewardTerms | None
    terminated: bool
    truncated: bool
    bootstrap: bool
    fault_reason: str | None = None
    fault_timestamp_ns: int | None = None
    fault_override: float | None = None
    diagnostic: str | None = None


@dataclass
class RewardAudit:
    """Streaming totals that can be serialized with session diagnostics."""

    reward_version: str
    normal_count: int = 0
    normal_clip_count: int = 0
    fault_count: int = 0
    diagnostic_count: int = 0
    cumulative_reward: float = 0.0
    contributions: dict[str, float] = field(default_factory=dict)

    @property
    def normal_clip_rate(self) -> float:
        """Return the fraction of trainable normal rewards that were clipped."""
        return self.normal_clip_count / self.normal_count if self.normal_count else 0.0

    def add(self, result: RewardResult) -> None:
        """Accumulate only the terms actually used by the learning reward."""
        if result.reward_version != self.reward_version:
            raise ValueError("cannot combine different reward contracts")
        self.fault_count += result.terminated
        if result.reward is None:
            self.diagnostic_count += 1
            return
        self.cumulative_reward += result.reward
        if result.terminated:
            self.contributions["fault"] = self.contributions.get("fault", 0.0) + result.reward
            return
        terms = result.terms
        self.normal_count += 1
        self.normal_clip_count += terms.raw != terms.clipped
        for name in (
            "band",
            "error",
            "overshoot",
            "late",
            "action",
            "smoothness",
            "safety",
            "hold",
            "damping",
        ):
            self.contributions[name] = self.contributions.get(name, 0.0) + getattr(terms, name)
        self.contributions["clip_adjustment"] = self.contributions.get("clip_adjustment", 0.0) + (
            terms.clipped - terms.raw
        )


@dataclass(frozen=True)
class _Segment:
    target_n: float
    start_ns: int
    direction: int


@dataclass(frozen=True)
class _Interval:
    covered_ns: int
    band_ns: int
    late_ns: int
    mean_huber: float
    overshoot_n: float
    band_since_ns: int | None
    earned_hold: bool
    mean_damping: float


def _validate_time(name: str, time_ns: int) -> None:
    if isinstance(time_ns, bool) or not isinstance(time_ns, int) or not 0 <= time_ns < 2**63:
        raise ValueError(f"{name} must be a nonnegative monotonic timestamp in nanoseconds")


def _available_samples(
    samples: Iterable[ForceObservation], start_ns: int, end_ns: int
) -> list[ForceObservation]:
    predecessor = None
    interval = []
    for sample in samples:
        timestamp = sample.timestamp_ns
        arrival = sample.arrival_timestamp_ns
        if start_ns < timestamp <= end_ns and arrival <= end_ns:
            interval.append(sample)
        elif (
            timestamp <= start_ns
            and arrival <= start_ns
            and (
                predecessor is None
                or (timestamp, sample.sequence) > (predecessor.timestamp_ns, predecessor.sequence)
            )
        ):
            predecessor = sample
    interval.sort(key=lambda sample: (sample.timestamp_ns, sample.sequence))
    if predecessor is not None:
        interval.insert(0, predecessor)
    return interval


def _force_rate(
    sample: ForceObservation, history: list[ForceObservation], window_ns: int, max_age_ns: int
) -> float:
    """Estimate the measured-force slope using only history visible at this sample."""
    times, forces = [], []
    previous_ns = sample.timestamp_ns
    cutoff = previous_ns - window_ns
    for point in reversed(history):
        if point.timestamp_ns < cutoff:
            break
        if (point.timestamp_ns, point.sequence) > (
            sample.timestamp_ns,
            sample.sequence,
        ) or point.arrival_timestamp_ns > sample.arrival_timestamp_ns:
            continue
        if (
            not point.is_valid
            or not math.isfinite(point.mean_N)
            or previous_ns - point.timestamp_ns > max_age_ns
        ):
            break
        times.append((point.timestamp_ns - sample.timestamp_ns) / _NS_PER_S)
        forces.append(point.mean_N - sample.mean_N)
        previous_ns = point.timestamp_ns
    if len(times) < 2 or times[-1] == 0.0:
        return 0.0
    mean_t = sum(times) / len(times)
    centered_t = [time - mean_t for time in times]
    return sum(t * f for t, f in zip(centered_t, forces, strict=True)) / sum(t * t for t in centered_t)


def _force_interval(
    config: RewardConfig,
    segment: _Segment,
    start_ns: int,
    end_ns: int,
    samples: Iterable[ForceObservation],
    band_since_ns: int | None,
) -> _Interval:
    """Integrate measured values using bounded zero-order hold on sample timestamps."""
    history = (
        sorted(samples, key=lambda point: (point.timestamp_ns, point.sequence))
        if config.force_damping_weight
        else []
    )
    points = _available_samples(history if config.force_damping_weight else samples, start_ns, end_ns)
    deadline_ns = segment.start_ns + round(config.settle_deadline_s * _NS_PER_S)
    hold_ns = round(config.hold_duration_s * _NS_PER_S)
    max_age_ns = round(config.sample_max_age_s * _NS_PER_S)
    low, high = segment.target_n - config.error_band_n, segment.target_n + config.error_band_n
    covered_ns = band_ns = late_ns = 0
    weighted_huber = weighted_damping = overshoot_n = 0.0
    damping_window_ns = round(config.force_damping_window_s * _NS_PER_S)
    earned_hold = False
    cursor_ns = start_ns
    for sample, next_sample in pairwise([*points, None]):
        lower_ns = max(start_ns, sample.timestamp_ns)
        upper_ns = end_ns if next_sample is None else next_sample.timestamp_ns
        if lower_ns > cursor_ns:
            band_since_ns = None
        mean_n = sample.mean_N
        if not sample.is_valid or not math.isfinite(mean_n):
            continue
        support_end_ns = min(upper_ns, sample.timestamp_ns + max_age_ns)
        if support_end_ns < lower_ns:
            continue
        duration_ns = support_end_ns - lower_ns
        error_n = mean_n - segment.target_n
        if segment.direction:
            overshoot_n = min(_MAX_FLOAT, max(overshoot_n, segment.direction * error_n))
        in_band = low <= mean_n <= high
        if duration_ns:
            error_scaled = abs(error_n) / config.error_band_n
            huber = 0.5 * error_scaled * error_scaled if error_scaled <= 1.0 else error_scaled - 0.5
            fraction = duration_ns / (end_ns - start_ns)
            weighted_huber += fraction * huber
            if history:
                distance = abs(error_n) / config.force_damping_band_n
                proximity = math.exp(-distance * distance)
                if proximity:
                    rate = abs(_force_rate(sample, history, damping_window_ns, max_age_ns))
                    rate /= config.force_damping_rate_n_s
                    loss = 0.5 * rate * rate if rate <= 1.0 else rate - 0.5
                    weighted_damping += fraction * proximity * loss
            covered_ns += duration_ns
            if in_band:
                band_ns += duration_ns
            else:
                late_ns += max(0, support_end_ns - max(lower_ns, deadline_ns))
        if in_band:
            if band_since_ns is None:
                band_since_ns = lower_ns
            earned_hold |= support_end_ns - band_since_ns >= hold_ns
        else:
            band_since_ns = None
        cursor_ns = support_end_ns
    if cursor_ns < end_ns:
        band_since_ns = None
    mean_huber = min(_MAX_FLOAT, weighted_huber * ((end_ns - start_ns) / covered_ns)) if covered_ns else 0.0
    mean_damping = (
        min(_MAX_FLOAT, weighted_damping * ((end_ns - start_ns) / covered_ns)) if covered_ns else 0.0
    )
    return _Interval(
        covered_ns, band_ns, late_ns, mean_huber, overshoot_n, band_since_ns, earned_hold, mean_damping
    )


def _score_terms(
    config: RewardConfig,
    interval: _Interval,
    duration_ns: int,
    applied_action: float,
    previous_action: float,
    safety_intervened: bool,
    grant_hold: bool,
) -> RewardTerms:
    time_scale = (duration_ns / _NS_PER_S) / config.reference_dt_s
    valid_fraction = interval.covered_ns / duration_ns
    band_fraction = interval.band_ns / duration_ns
    late_fraction = interval.late_ns / duration_ns
    relative_peak = interval.overshoot_n / config.overshoot_scale_n
    action_change = applied_action - previous_action
    band = config.band_weight * band_fraction
    error = -config.error_weight * interval.mean_huber
    overshoot = -config.overshoot_weight * relative_peak * relative_peak if config.overshoot_weight else 0.0
    late = -config.late_weight * late_fraction
    action = -config.action_weight * applied_action * applied_action
    smoothness = (
        -config.smoothness_weight * action_change * action_change if config.smoothness_weight else 0.0
    )
    safety = -config.safety_weight * float(safety_intervened)
    damping = -config.force_damping_weight * interval.mean_damping

    def scale(value: float) -> float:
        return max(-_MAX_FLOAT, min(_MAX_FLOAT, time_scale * value))

    raw = scale(band + error + overshoot + late + action + smoothness + safety + damping)
    clipped = min(config.normal_positive_cap, max(-config.normal_negative_bound, raw))
    return RewardTerms(
        valid_fraction=valid_fraction,
        band_fraction=band_fraction,
        late_fraction=late_fraction,
        mean_huber=interval.mean_huber,
        overshoot_n=interval.overshoot_n,
        time_scale=time_scale,
        band=scale(band),
        error=scale(error),
        overshoot=scale(overshoot),
        late=scale(late),
        action=scale(action),
        smoothness=scale(smoothness),
        safety=scale(safety),
        raw=raw,
        clipped=clipped,
        hold=config.hold_weight if grant_hold else 0.0,
        damping=scale(damping),
    )


class RewardTracker:
    """Score chronological, nonoverlapping action intervals on one control owner."""

    def __init__(self, config: RewardConfig) -> None:
        """Freeze the contract for this run."""
        self.config = config
        self._version = config.version
        self._fault_reward = config.fault_reward
        self.reset_episode()

    def reset_episode(self) -> None:
        """Establish a new boundary after disarming, fault reset, or reconnection."""
        self._segment: _Segment | None = None
        self._last_end_ns: int | None = None
        self._band_since_ns: int | None = None
        self._hold_awarded = False
        self._fault_latched = False

    def start_segment(self, target_n: float, timestamp_ns: int, direction: int) -> None:
        """Begin at detected contact or at the actual target activation timestamp."""
        if self._fault_latched:
            raise RuntimeError("reset the episode before scoring a new target after a fault")
        target_n = finite_number("target_n", target_n, minimum=0.0)
        _validate_time("timestamp_ns", timestamp_ns)
        if type(direction) is not int or direction not in (-1, 0, 1):
            raise ValueError("direction must be -1, 0, or 1")
        if self._segment is not None and timestamp_ns < self._segment.start_ns:
            raise ValueError("target activations must be chronological")
        self._segment = _Segment(target_n, timestamp_ns, direction)
        self._band_since_ns = None
        self._hold_awarded = False

    def score(
        self,
        start_ns: int,
        end_ns: int,
        samples: Iterable[ForceObservation],
        *,
        applied_action: float | None,
        previous_action: float,
        safety_intervened: bool,
        fault_reason: str | None = None,
        fault_timestamp_ns: int | None = None,
        truncated: bool = False,
        observation_available: bool = True,
        attributed: bool = True,
    ) -> RewardResult | None:
        """Score one action and consume at most one fault per episode.

        Speeds are normalized using the fixed physical action mapping. Pass an
        available predecessor as well as Raw samples measured in the interval.
        `observation_available` describes the next observation. `attributed`
        asserts evidence of the originating valid state and proposed action.
        """
        if self._fault_latched:
            return None
        _validate_time("start_ns", start_ns)
        _validate_time("end_ns", end_ns)
        if end_ns < start_ns or self._last_end_ns is not None and start_ns < self._last_end_ns:
            raise ValueError("action intervals must be chronological and nonoverlapping")
        segment = self._segment
        if segment is None or start_ns < segment.start_ns:
            raise ValueError("the action must belong to an active target segment")
        terminated = fault_reason is not None
        if terminated:
            if not isinstance(fault_reason, str) or not fault_reason.strip():
                raise ValueError("fault_reason must identify the first fault")
            _validate_time("fault_timestamp_ns", fault_timestamp_ns)
            if not start_ns <= fault_timestamp_ns <= end_ns:
                raise ValueError("fault timestamp falls outside its attributed action interval")
            end_ns = fault_timestamp_ns
            truncated = False
        elif fault_timestamp_ns is not None or start_ns == end_ns:
            raise ValueError("a normal interval needs positive duration and no fault timestamp")

        terms = None
        interval = None
        if applied_action is not None and end_ns > start_ns:
            applied_action = finite_number("applied_action", applied_action)
            previous_action = finite_number("previous_action", previous_action)
            band_since_ns = self._band_since_ns if start_ns == self._last_end_ns else None
            interval = _force_interval(self.config, segment, start_ns, end_ns, samples, band_since_ns)
            grant_hold = interval.earned_hold and not self._hold_awarded and not terminated
            if self.config.interval_clock != "send_v1":
                grant_hold &= (
                    attributed and observation_available and interval.covered_ns == end_ns - start_ns
                )
            terms = _score_terms(
                self.config,
                interval,
                end_ns - start_ns,
                applied_action,
                previous_action,
                safety_intervened,
                grant_hold,
            )

        reward = None
        diagnostic = None
        if not attributed:
            diagnostic = "missing_source_state_or_action"
        elif terminated:
            reward = self._fault_reward
        elif not observation_available:
            diagnostic = "missing_final_observation"
        elif interval is None:
            diagnostic = "missing_applied_action"
        elif interval.covered_ns != end_ns - start_ns:
            diagnostic = "incomplete_native_force_coverage"
        else:
            reward = terms.clipped + terms.hold

        self._last_end_ns = end_ns
        self._fault_latched = terminated
        self._band_since_ns = interval.band_since_ns if interval is not None and not truncated else None
        if self.config.interval_clock == "decision_v3" and reward is None:
            self._band_since_ns = None
        if terms is not None and terms.hold > 0:
            self._hold_awarded = True
        return RewardResult(
            start_ns=start_ns,
            end_ns=end_ns,
            target_n=segment.target_n,
            reward_version=self._version,
            reward=reward,
            terms=terms,
            terminated=terminated,
            truncated=truncated,
            bootstrap=reward is not None and not terminated,
            fault_reason=fault_reason,
            fault_timestamp_ns=fault_timestamp_ns,
            fault_override=self._fault_reward if terminated else None,
            diagnostic=diagnostic,
        )
