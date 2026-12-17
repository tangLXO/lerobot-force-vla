"""Measured, bounded utility on registered FV05 events. No actuator or learner dependencies."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lerobot.force_student.fv05_cycle import HOLD_NS, NS, Cycle

from .fv05_continuous import CONTINUOUS_FORCE_GAP_NS, LEGACY_FORCE_GAP_NS, RandomCycle

MS = 1_000_000
BIN = 20 * MS
PRECISION = 0.03


def closeness(error, scale):
    """Strictly prefer smaller errors even inside the precision band."""
    return scale / (scale + np.abs(error))


def _integral(t, values, points):
    """Piecewise constant only between two receipts; never extrapolate the final reading."""
    area = np.cumsum(np.diff(t) * values[:-1], dtype=np.float64)
    origin = t[0]
    return np.interp(np.asarray(points) - origin, t - origin, np.r_[0.0, area])


def _bins(t, f, lo, hi):
    edges = np.arange(lo, hi + 1, BIN, dtype=np.int64)
    n = np.diff(np.clip(edges, t[0], t[-1]))
    if not len(n) or np.min(n) < BIN / 2:
        raise ValueError("No valid 20 ms force estimate")
    return edges[1:], np.diff(_integral(t, f, edges)) / n


def precision(t, f, goal, lo, hi):
    """Report physical metrics in their original units for a prespecified time span."""
    t0 = np.maximum(t[:-1], lo)
    width = np.maximum(0, np.minimum(t[1:], hi) - t0)
    e = np.abs(f[:-1] - goal)
    valid = width.sum()
    if valid <= 0:
        raise ValueError("Unobserved precision window")
    active = width > 0
    good = e <= PRECISION
    return {
        "valid_ms": float(valid / MS),
        "mae_N": float(width @ e / valid),
        "within_003": float(width @ good / valid),
        "max_error_N": float(np.max(e[active])),
        "bias_N": float(width @ (f[:-1] - goal) / valid),
        "sd_N": float(np.sqrt(width @ ((f[:-1] - (width @ f[:-1] / valid)) ** 2) / valid)),
    }


@dataclass(frozen=True)
class Utility:
    """Retain raw support so matched start times can be recomputed, not approximated by a tick."""

    edges: np.ndarray
    target: float
    probe: int
    first_write: int
    source: np.ndarray
    arrival: np.ndarray
    force: np.ndarray
    max_gap_ns: int = field(default=LEGACY_FORCE_GAP_NS, kw_only=True)

    def __post_init__(self):
        """Require fully observed plateaus and a valid first feedback receipt."""
        n = len(self.source)
        if (
            self.edges.shape != (4,)
            or self.edges[-1] - self.edges[0] != HOLD_NS
            or not np.all(
                (self.edges[1:3] - self.edges[0] - np.array([5, 10]) * NS >= 0)
                & (self.edges[1:3] - self.edges[0] - np.array([5, 10]) * NS <= 40 * MS)
            )
            or self.target not in (2.0, 3.0)
            or self.probe not in (-1, 0, 1, 2)
            or not self.edges[0] < self.first_write < self.edges[0] + NS
            or not n
            or self.force.shape != (n,)
            or self.arrival.shape != (n,)
            or np.any(np.diff(self.source) <= 0)
            or np.any(self.source > self.arrival)
            or not np.isfinite(self.force).all()
        ):
            raise ValueError("Invalid stepped reward trace")
        for i in range(3):
            self.samples(i)

    def samples(self, index):
        """Select only readings observed before the next effective target."""
        lo, hi = self.edges[index : index + 2]
        take = (self.source > lo) & (self.arrival <= hi)
        t = self.source[take]
        if self.max_gap_ns not in (LEGACY_FORCE_GAP_NS, CONTINUOUS_FORCE_GAP_NS):
            raise ValueError("Unregistered force coverage limit")
        if not len(t) or np.diff(np.r_[lo, t, hi]).max() > self.max_gap_ns:
            raise ValueError("Unobserved transition cannot enter a scored sequence")
        return t, self.force[take]

    def component(self, index, *, after=None, until=None):
        """Return integrated scores and the time of each contribution for decision_v3."""
        cycle = self.cycle if isinstance(self, RandomUtility) else Cycle(self.target, "none")
        goal = cycle.at(index)
        sign = cycle.direction(index)
        begin, end = self.edges[index : index + 2]
        t, f = self.samples(index)
        if until is not None:
            end = min(end, begin + until)
        start = max(begin, self.first_write, begin + after if after is not None else begin)
        cutoff = begin + NS
        steady = max(cutoff, start)
        if steady >= end - 2 * BIN:
            raise ValueError("Insufficient post-action measurements")
        e = f - goal
        parts = []

        # Each continuous reward is integrated exactly at the requested decision boundaries.
        def continuous(lo, hi, density):
            def cumulative(points):
                return (_integral(t, density, np.clip(points, lo, hi)) - _integral(t, density, lo)) / (
                    hi - lo
                )

            return cumulative

        def discrete(times, values):
            sums = np.r_[0.0, np.cumsum(values)]

            def cumulative(points):
                return sums[np.searchsorted(times, points, side="right")]

            return cumulative

        record = {"target_N": goal, "start_ns": int(begin), "end_ns": int(end)}
        if start < cutoff:
            signed = sign * e
            late = np.maximum(0.0, -signed)
            excess = np.maximum(0.0, signed)
            peak = float(np.max(excess[(t >= start) & (t < cutoff)]))
            _, short = _bins(t, f, start, cutoff)
            rise = float(max(0.0, np.max(sign * np.diff(short))))
            build = continuous(start, cutoff, closeness(late, 0.25))
            area = continuous(start, cutoff, 0.4 * closeness(excess, 0.25))
            # Extrema appear exactly once when the observation window closes.
            peaks = discrete([cutoff], [0.4 * closeness(peak, 0.25) + 0.2 * closeness(rise, 0.25)])
            parts.extend([build, area, peaks])
            record.update(
                build=float(build(end)),
                quality=float(area(end) + peaks(end)),
                directional_overshoot_N=peak,
                directional_rise_N_s=rise / 0.02,
            )
        tail = continuous(steady, end, 0.50 * closeness(e, PRECISION) + 0.25 * (np.abs(e) <= PRECISION))
        stamps, means = _bins(t, f, steady, end)
        # A score cannot be earned by skipping or timing out of another plateau.
        variation = discrete(stamps[1:], 0.25 * closeness(np.diff(means), 0.02) / (len(means) - 1))
        parts.extend([tail, variation])
        record["steady"] = float(tail(end) + variation(end))
        count = 3 if start < cutoff else 1

        def cumulative(points):
            return sum(term(points) for term in parts) / count

        record["utility"] = float(cumulative(end))
        if after is None:
            record["late"] = precision(t, f, goal, end - 2 * NS, end)
            record["seconds_2_3"] = precision(t, f, goal, begin + 2 * NS, begin + 3 * NS)
        return record, cumulative

    def rewards(self, anchors):
        """Split each plateau's utility at successive causal anchors. No cross-goal bootstrap."""
        ends = np.r_[anchors[1:], self.edges[-1]]
        out = np.zeros(len(anchors))
        for i in range(len(self.edges) - 1):
            _, acc = self.component(i)
            out += (acc(ends) - acc(anchors)) / (len(self.edges) - 1)
        return np.maximum(0, out)

    def score_after(self, relative, until):
        """Score the same witnessed part of a probe for both signs."""
        if self.probe < 0:
            raise ValueError("Frozen evaluation cannot provide paired labels")
        return self.component(self.probe, after=relative, until=until)[0]["utility"]

    def metrics(self):
        """Return one summary per actual plateau."""
        return [self.component(k)[0] for k in range(len(self.edges) - 1)]


@dataclass(frozen=True)
class RandomUtility(Utility):
    """Bind a variable-length contact ledger to a predeclared list of targets and durations."""

    goals: np.ndarray
    dwell_s: np.ndarray

    @property
    def cycle(self):
        """The per-stage trigger kind is immaterial to the independent integral."""
        return RandomCycle(self.goals.tolist(), self.dwell_s.tolist(), "build")

    def __post_init__(self):
        """Reject missing edges, excessive delays, truncated holds or noncausal raw timestamps."""
        cycle = self.cycle
        n = len(cycle.goals)
        if (
            self.edges.shape != (n + 1,)
            or self.edges.dtype.kind != "i"
            or self.edges[-1] - self.edges[0] != cycle.duration_ns
            or self.target != cycle.initial
            or not 0 <= self.probe < n
            or not self.edges[0] < self.first_write < self.edges[0] + NS
            or self.source.ndim != 1
            or len(self.source) == 0
            or self.force.shape != self.source.shape
            or self.arrival.shape != self.source.shape
            or np.any(np.diff(self.source) <= 0)
            or np.any(self.source > self.arrival)
            or not np.isfinite(self.force).all()
        ):
            raise ValueError("Invalid randomized contact trace")
        delay = self.edges[1:] - self.edges[0] - np.asarray(cycle.deadlines_ns)
        if np.any((delay < 0) | (delay > 40 * MS)):
            raise ValueError("Incorrect randomized target boundaries")
        for i in range(n):
            self.samples(i)


def same_schedule(left, right):
    """Compare the entire scheduled trajectory, allowing normal decision-time jitter."""
    if isinstance(left, RandomUtility) or isinstance(right, RandomUtility):
        return (
            isinstance(left, RandomUtility)
            and isinstance(right, RandomUtility)
            and np.array_equal(left.goals, right.goals)
            and np.array_equal(left.dwell_s, right.dwell_s)
        )
    return left.target == right.target


def recovery(t, arrival, f, goal, on, off, *, source, max_gap_ns=LEGACY_FORCE_GAP_NS):
    """Only externally timestamped or separately identified action-response probes may enter here."""
    if source not in ("external", "action_probe") or not on < off:
        raise ValueError("Missing independent event markers")
    finish = off + 3400 * MS
    ok = (t > on) & (t <= arrival) & (arrival <= finish)
    times = t[ok]
    error = np.abs(f[ok] - goal)
    if not len(times) or np.diff(np.r_[on, times, finish]).max() > max_gap_ns:
        raise ValueError("Incomplete recovery record")
    start = None
    confirmed = None
    for s, x in zip(times, error, strict=True):
        if s < off:
            continue
        if x > 0.25:
            start = None
        elif start is None:
            start = s
        elif s - start >= 400 * MS:
            confirmed = start
            break
    wait = 3 * NS if confirmed is None else min(3 * NS, confirmed - off)
    resisted = bool(np.all(error <= 0.25))
    if resisted:
        wait = 0
    during, following = np.diff(_integral(times, closeness(error, 0.25), [on, off, off + 3 * NS]))
    return {
        "kind": source,
        "resisted": resisted,
        "peak_error_N": float(error.max()),
        "recovered": bool(confirmed is not None and confirmed <= off + 3 * NS),
        "delay_ms": float(wait / MS) if confirmed is not None and confirmed <= off + 3 * NS else None,
        "score": float((during / (off - on) + following / (3 * NS) + 1 - wait / (3 * NS)) / 3),
    }
