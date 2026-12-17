"""FV05 v3a offline, stage-local reward. All clocks use signed integer nanoseconds."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from lerobot.force_student.fv05_cycle_v3 import HOLD_NS, Cycle

from .fv05_continuous import LEGACY_FORCE_GAP_NS, RandomCycle

MS = 1_000_000
SEC = 1000 * MS
BIN = 20 * MS
KEYS = ("B_speed", "P_overshoot", "S_precision", "V_quiet")
WEIGHTS = np.array([0.25, 0.20, 0.40, 0.15])
PHYSICAL_FAILURES = ("lost_contact", "physical_protection")
INTERRUPTIONS = ("timeout", "decision_expired", "missing", "communication", "manual_abort")


def _ns(value):
    if not isinstance(value, Integral) or isinstance(value, bool) or not -(2**63) <= value < 2**63:
        raise ValueError("Expected integer nanoseconds")
    return int(value)


def _series(values):
    x = np.asarray(values)
    if x.ndim != 1 or x.size and x.dtype.kind != "i":
        raise ValueError("Expected a vector of signed integer nanoseconds")
    return x.astype(np.int64, copy=False)


def confirm_time(t, f, goal, band=0.10, hold=400 * MS, *, max_gap_ns=LEGACY_FORCE_GAP_NS):
    """First witnessed continuous dwell, reported in physical time. A source gap resets dwell."""
    good = np.abs(f - goal) <= band
    reset = ~good | np.r_[True, ~good[:-1] | (np.diff(t) > max_gap_ns)]
    starts = np.maximum.accumulate(np.where(reset, np.arange(len(t)), 0))
    hits = np.flatnonzero(good & (t - t[starts] >= hold))
    return int(t[hits[0]]) if hits.size else None


def steady_loss(error):
    """Continuous precision loss, including near-zero deviations."""
    z = np.abs(error)
    return 0.8 * np.minimum(z / 0.25, 1) + 0.2 * z / (0.03 + z)


@dataclass(frozen=True)
class StageClock:
    """One segment only. No bootstrap at switches, final stops, failures or unavailable tails."""

    anchor_ns: np.ndarray
    reward_end_ns: np.ndarray
    successor_ns: np.ndarray
    reward: np.ndarray
    usable: np.ndarray
    stage_end: bool
    episode_end: bool
    timeout: bool
    failure: bool


def terminate(anchors, writes, stop, reason):
    """Settle a prematurely interrupted stage using only successful, causally attributable writes.

    An interrupted stage has no complete utility. Quarantine its partial rewards. Preserve
    an explicit physical failure as a single terminal cost on the last timely write, even
    when earlier rewards are unknown. An empty stage cannot assign a cost to a previous one.
    """
    if reason not in PHYSICAL_FAILURES + INTERRUPTIONS:
        raise ValueError("Unknown interruption reason")
    anchors, writes, stop = _series(anchors), _series(writes), _ns(stop)
    ends = np.r_[anchors[1:], stop] if len(anchors) else anchors.copy()
    if (
        len(anchors) != len(writes)
        or np.any(anchors > writes)
        or np.any(writes >= ends)
        or np.any(anchors >= ends)
    ):
        raise ValueError("Not a ledger of successful writes before the interruption")
    failure = reason in PHYSICAL_FAILURES
    costs = np.zeros(len(anchors))
    usable = np.zeros(len(anchors), dtype=bool)
    if failure and len(anchors) and stop - anchors[-1] <= 40 * MS:
        costs[-1] = -1.0
        usable[-1] = True
    return StageClock(
        anchors,
        ends,
        np.full_like(anchors, -1),
        costs,
        usable,
        False,
        True,
        reason in ("timeout", "decision_expired"),
        failure,
    )


@dataclass(frozen=True)
class _Stage:
    t: np.ndarray
    arrival: np.ndarray
    force: np.ndarray
    goal: float
    start: int
    stop: int
    initial: float
    eta: float
    max_gap_ns: int

    def credit(self, anchors, after, until):
        # Recompute on the common physical interval. No pre-probe peaks, dwell or motion.
        keep = (self.t > after) & (self.arrival <= until)
        t, available, f = self.t[keep], self.arrival[keep], self.force[keep]
        if len(t) < 2 or np.diff(np.r_[after, t, until]).max() > self.max_gap_ns:
            raise ValueError("Insufficient physical coverage")
        available = np.maximum.accumulate(available)
        ledger = np.zeros((len(anchors), 4))

        def add(part, when, values):
            # A sample witnessed at the next decision settles the previous interval.
            index = np.searchsorted(anchors[1:], when, side="left")
            np.add.at(ledger[:, part], index, values)

        one, two = self.start + SEC, self.start + 2 * SEC
        z = np.abs(f - self.goal)
        direction = np.sign(self.goal - self.initial)
        excess = np.maximum(direction * (f - self.goal), 0) if direction else z
        h = np.maximum(0, np.minimum(t[1:], one) - t[:-1]) / SEC
        scale = max(abs(self.goal - self.initial), 0.25)
        add(0, available[1:], 0.5 * h * (1 - np.minimum(z[:-1] / scale, 1)))
        confirmed = confirm_time(t, f, self.goal, max_gap_ns=self.max_gap_ns)
        if confirmed is not None and confirmed < two:
            width = np.maximum(0, np.minimum(t[1:], two) - np.maximum(t[:-1], confirmed))
            add(0, available[1:], 0.5 * width / (2 * SEC))
        add(1, available[1:], 0.5 * h * (1 - np.minimum(excess[:-1] / 0.25, 1)))
        early = t < one
        peak = float(excess[early].max()) if early.any() else np.nan
        if early.any() and until >= one:
            add(1, max(one, int(available[early].max())), 0.5 * (1 - min(peak / 0.50, 1)))

        width = np.maximum(0, t[1:] - np.maximum(t[:-1], one)) / (self.stop - one)
        add(2, available[1:], width * (1 - steady_loss(z[:-1])))
        # Stay aligned to the original grid. Partial initial or final bins earn no credit.
        first = one + max(0, (int(t[0]) - one + BIN - 1) // BIN) * BIN
        edges = np.arange(first, int(t[-1]) + 1, BIN, dtype=np.int64)
        if len(edges) > 20:
            integral = np.r_[0.0, np.cumsum(np.diff(t) * f[:-1])]
            means = np.diff(np.interp(edges - t[0], t - t[0], integral)) / BIN
            windows = sliding_window_view(means, 20)
            tv = np.abs(np.diff(windows, axis=1)).sum(axis=1) - np.abs(windows[:, -1] - windows[:, 0])
            quiet = 1 - np.clip((tv - self.eta) / 0.25, 0, 1)
            count = (self.stop - one) // BIN - 19
            add(3, available[np.searchsorted(t, edges[20:])], quiet / count)
        return ledger, confirmed, peak


@dataclass(frozen=True)
class Score:
    """Physical diagnostics and additive decision rewards for one completed stage."""

    parts: dict[str, float]
    score: float
    increments: np.ndarray
    confirm_ms: float
    directional_peak_N: float  # noqa: N815 - matches the published v3a physical units
    coverage: float
    _stage: _Stage
    _anchors: np.ndarray

    def window(self, after, until):
        """Recompute credit on a common subinterval, keeping the original stage normalization."""
        after, until = _ns(after), _ns(until)
        if not self._stage.start <= after < until <= self._stage.stop:
            raise ValueError("Attribution interval outside stage")
        ledger, _, _ = self._stage.credit(self._anchors, after, until)
        return float(ledger.sum(axis=0) @ WEIGHTS)

    def clock(self, *, episode_end):
        """Mark this stage's final transition separately from physical episode completion."""
        return StageClock(
            self._anchors,
            np.r_[self._anchors[1:], self._stage.stop],
            np.r_[self._anchors[1:], -1],
            self.increments,
            np.ones(len(self._anchors), dtype=bool),
            True,
            episode_end,
            False,
            False,
        )


def score(t, arrival, force, goal, start, stop, anchors, initial_force, *, eta=0.006):
    """Keep the original complete-stage minimum for callers without a planned contact schedule."""
    return _score(t, arrival, force, goal, start, stop, anchors, initial_force, eta=eta, minimum=3 * SEC)


def _score(
    t,
    arrival,
    force,
    goal,
    start,
    stop,
    anchors,
    initial_force,
    *,
    eta,
    minimum,
    max_gap_ns=LEGACY_FORCE_GAP_NS,
):
    """Score one stage, from first feedback write or effective retarget to the next boundary.

    Supply the complete mean-force stream and only this stage's decision anchors. Use
    the observation visible to the first decision as initial_force, never a future reading.
    """
    t, arrival, anchors = map(_series, (t, arrival, anchors))
    f = np.asarray(force, dtype=np.float64)
    start, stop = _ns(start), _ns(stop)
    if (
        not (t.shape == arrival.shape == f.shape)
        or not len(anchors)
        or not np.isfinite([goal, initial_force, eta]).all()
        or goal <= 0
        or eta < 0
        or stop - start < minimum
        or not anchors[0] <= start < (anchors[1] if len(anchors) > 1 else stop)
        or anchors[-1] >= stop
        or np.any(np.diff(anchors) <= 0)
        or np.max(np.diff(np.r_[anchors, stop])) > 40 * MS
        or np.any(t > arrival)
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Invalid stage or clock")
    selected = (t > start) & (arrival <= stop)
    if not np.isfinite(f[selected]).all():
        raise ValueError("Nonfinite force sample")
    stage = _Stage(
        t[selected], arrival[selected], f[selected], goal, start, stop, initial_force, eta, max_gap_ns
    )
    ledger, confirmed, peak = stage.credit(anchors, start, stop)
    totals = ledger.sum(axis=0)
    increments = ledger @ WEIGHTS
    value = float(totals @ WEIGHTS)
    if (
        not np.isfinite(increments).all()
        or np.any(increments < 0)
        or np.any(totals > 1 + 1e-9)
        or abs(increments.sum() - value) > 1e-10
    ):
        raise ArithmeticError("Invalid or non-additive stage return")
    return Score(
        dict(zip(KEYS, map(float, totals), strict=True)),
        value,
        increments,
        np.nan if confirmed is None else (confirmed - start) / MS,
        peak,
        float((stage.t[-1] - stage.t[0]) / (stop - start)),
        stage,
        anchors.copy(),
    )


def reward(t, arrival, force, goal, start, stop, anchors, initial_force, *, eta=0.006):
    """Return one nonnegative increment per decision on a completed stage."""
    return score(t, arrival, force, goal, start, stop, anchors, initial_force, eta=eta).increments


def score_grasp(
    t, arrival, force, edges, anchors, writes, x, *, program=None, max_gap_ns=LEGACY_FORCE_GAP_NS
) -> list[Score]:
    """Reconstruct the exact registered grasp from actual timed receipts and native inputs.

    Edges start at contact, include each first retarget decision and end at the declared time.
    The first reward begins at the first write. The remaining stages begin at the
    first decision at/after their scheduled edge. Histories are not reset here.
    """
    edges, anchors, writes = map(_series, (edges, anchors, writes))
    x = np.asarray(x)
    if program is not None and not isinstance(program, RandomCycle):
        raise ValueError("Missing registered randomized program")
    eligible = (len(program.goals) + 1,) if program else (2, 4, 5)
    total = program.duration_ns if program else HOLD_NS
    if (
        len(edges) not in eligible
        or not len(anchors)
        or len(writes) != len(anchors)
        or x.shape != (len(anchors), 79)
        or not np.isfinite(x).all()
        or np.any(np.diff(edges) <= 0)
        or int(edges[-1]) - int(edges[0]) != total
        or not 0 <= anchors[0] - edges[0] <= 40 * MS
        or np.any(np.diff(anchors) <= 0)
        or np.any(writes < anchors)
        or np.any(writes >= np.r_[anchors[1:], edges[-1]])
    ):
        raise ValueError("Invalid grasp clock, write or native input")
    ix = np.searchsorted(anchors, edges)
    if np.any(np.diff(ix) <= 0) or not np.array_equal(anchors[ix[1:-1]], edges[1:-1]):
        raise ValueError("Unobserved retarget decision")
    goals = program.goals if program else tuple(float(g) for g in x[ix[:-1], 8])
    cycle = program or Cycle(goals, tuple(round(ns / SEC) for ns in np.diff(edges)))
    deadlines = edges[0] + np.asarray(cycle.deadlines_ns)
    if not np.array_equal(np.searchsorted(anchors, deadlines), ix[1:]) or not np.array_equal(
        np.repeat(goals, np.diff(ix)).astype(np.float32), x[:, 8]
    ):
        raise ValueError("Late, early or unregistered target switch")
    results = []
    for i, goal in enumerate(goals):
        lo, hi = ix[i : i + 2]
        start = writes[0] if i == 0 else edges[i]
        results.append(
            _score(
                t,
                arrival,
                force,
                goal,
                start,
                edges[i + 1],
                anchors[lo:hi],
                x[lo, :2].mean(dtype=np.float64),
                eta=0.006,
                max_gap_ns=max_gap_ns,
                # A planned 3 s interval loses the first decision/write latency.
                # The full declared timeline, all retargets and write deadlines are verified above.
                minimum=3 * SEC - (80 if i == 0 else 40) * MS if program else 3 * SEC,
            )
        )
    return results
