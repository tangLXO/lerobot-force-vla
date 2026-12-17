"""FV05 decision_v3 adapter. Actions are degrees per decision. No speed replay or device access."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from lerobot.force_student.fv04 import WIDTH
from lerobot.force_student.fv05_cycle import HOLD_NS

from .fv05_bursts import Burst, Cursor
from .fv05_continuous import LEGACY_FORCE_GAP_NS, RandomCycle
from .fv05_reward import RandomUtility, Utility, same_schedule

MS = 1_000_000
WINDOW = 3000 * MS
# The FV04 submission audit allows 1e-4 deg for float encoding, distinct from measured encoder steps.
WIRE = 1e-4


@dataclass(frozen=True)
class Exposure:
    """A finite envelope starting at the first eligible observation, never a future crossing."""

    half_width: float
    ticks: int
    until_ms: float
    error_min: float
    error_max: float

    def __post_init__(self):
        """Reject invalid amplitudes, trigger regions and time limits."""
        if not (
            type(self.ticks) is int
            and 1 <= self.ticks <= 150
            and self.half_width > 0
            and 0 < self.until_ms <= 3000
            and self.error_min < self.error_max
            and all(map(math.isfinite, (self.half_width, self.error_min, self.error_max)))
        ):
            raise ValueError("Invalid matched exploration envelope")

    def offset(self, step, sign):
        """Apply the signed sine-squared envelope only over the declared ticks."""
        phase = np.clip((np.asarray(step) + 1) / (self.ticks + 1), 0, 1)
        return np.where(
            (step >= 0) & (step < self.ticks), self.half_width * np.sin(np.pi * phase) ** 2 * sign, 0.0
        )

    def trigger(self, error, elapsed_ns):
        """Decide eligibility from the current force error and elapsed time."""
        return (
            (elapsed_ns >= 0)
            & (elapsed_ns < self.until_ms * MS)
            & (error >= self.error_min)
            & (error <= self.error_max)
        )


@dataclass(frozen=True)
class Band:
    """Bracketed time intervals. Clip to decisions after integration, never restart at each anchor."""

    left: np.ndarray
    right: np.ndarray
    gaps: np.ndarray

    def cumulative(self, stamps):
        """Exact integral in integer nanoseconds up to arbitrary clock cuts."""
        duration = np.r_[np.int64(0), np.cumsum(self.right - self.left, dtype=np.int64)]
        if not len(self.left):
            return np.zeros_like(stamps, dtype=np.int64)
        j = np.searchsorted(self.left, stamps, side="right") - 1
        return np.where(j >= 0, duration[j] + np.minimum(stamps, self.right[j]) - self.left[j], 0)

    def after_ms(self, stamp):
        """Count bracketed in-band milliseconds from an arbitrary common start."""
        return float((np.sum(self.right - self.left) - self.cumulative(stamp)) / MS)


def band_intervals(
    times, arrivals, force, target, start, stop, *, cycle_segment=False, max_gap_ns=LEGACY_FORCE_GAP_NS
):
    """Match FV04 left-hold integration, including its strict first-sample and arrival rules."""
    duration = (
        cycle_segment.duration_ns
        if isinstance(cycle_segment, RandomCycle)
        else HOLD_NS
        if cycle_segment
        else WINDOW
    )
    if not (
        len(times) == len(arrivals) == len(force)
        and np.ndim(force) == 2
        and force.shape[1] == 2
        and start <= stop <= start + duration
        and math.isfinite(target)
        and target > 0
    ):
        raise ValueError("Bad raw clock or target")
    keep = (times > start) & (times <= arrivals) & (arrivals <= stop) & np.isfinite(force).all(axis=1)
    order = np.argsort(times[keep], kind="stable")
    ts = times[keep][order]
    f = force[keep][order].astype(np.float64).mean(axis=1)
    ok = (np.diff(ts) <= max_gap_ns) & (abs(f[:-1] - target) <= 0.25)
    endpoints = np.r_[start, ts, stop]
    holes = np.flatnonzero(np.diff(endpoints) > max_gap_ns)
    return Band(ts[:-1][ok], ts[1:][ok], np.column_stack((endpoints[holes], endpoints[holes + 1])))


@dataclass(frozen=True)
class Clock:
    """Terminal rows have no successor. Unknown/missing endpoints also have no TD target."""

    anchor_ns: np.ndarray
    reward_end_ns: np.ndarray
    successor_ns: np.ndarray
    next_anchor_ns: np.ndarray
    terminal: np.ndarray
    usable: np.ndarray
    reward: np.ndarray

    def __post_init__(self):
        """Ensure every nonterminal usable interval ends at the next decision."""
        n = len(self.anchor_ns)
        use = self.usable & ~self.terminal
        if (
            not n
            or any(len(v) != n for v in vars(self).values())
            or np.any(np.diff(self.anchor_ns) <= 0)
            or np.any(self.anchor_ns >= self.reward_end_ns)
            or np.any(self.reward_end_ns[use] != self.successor_ns[use])
            or np.any(self.successor_ns[use] != self.next_anchor_ns[use])
            or np.any(self.next_anchor_ns[use] != np.r_[self.anchor_ns[1:], -1][use])
            or np.any(self.successor_ns[~use] != -1)
            or np.any(self.next_anchor_ns[~use] != -1)
            or np.any((self.reward < 0) | ~np.isfinite(self.reward))
            or self.reward.sum() > 1 + 1e-12
        ):
            raise ValueError("Invalid decision_v3 reward or bootstrap clock")


def partition(anchors, stop, band: Band, *, known_end: bool, utility=None):
    """Break bootstrap at holes and unknown interruptions. Do not zero-fill a missing tail."""
    ends = np.r_[anchors[1:], stop]
    usable = ends - anchors <= 40 * MS
    for lo, hi in band.gaps:
        usable &= ~((anchors < hi) & (ends > lo))
    terminal = np.zeros(len(anchors), dtype=bool)
    if utility is not None:
        if not known_end or stop != utility.edges[-1] or not np.all(np.isin(utility.edges[1:-1], anchors)):
            raise ValueError("Unobserved scheduled episode boundary")
        terminal[np.isin(ends, utility.edges[1:-1])] = True
    terminal[-1] = known_end
    usable[-1] &= known_end
    successor = np.where(usable & ~terminal, ends, -1)
    following = np.where(usable & ~terminal, np.r_[anchors[1:], -1], -1)
    reward = (
        utility.rewards(anchors)
        if utility is not None
        else np.diff(band.cumulative(np.r_[anchors, stop])) / WINDOW
    )
    return Clock(anchors, ends, successor, following, terminal, usable, reward)


@dataclass(frozen=True)
class Episode:
    """One grasp with traceable source and deliberate route visibility."""

    uid: str
    evidence: str
    visible: str
    condition: str
    pair: str
    sign: int
    parent: str
    version: int
    start: int
    stop: int
    end_reason: str
    x: np.ndarray
    anchor: np.ndarray
    write: np.ndarray
    before: np.ndarray
    mean: np.ndarray
    perturb: np.ndarray
    proposal: np.ndarray
    sent: np.ndarray
    band: Band
    clock: Clock
    utility: Utility | None = None
    bursts: tuple[Burst, ...] = ()
    burst_budget_deg: float | None = None

    def __post_init__(self):
        """Check one causal series of successful position increments and its integrated reward."""
        n = len(self.anchor)
        horizon = (
            self.utility.cycle.duration_ns
            if isinstance(self.utility, RandomUtility)
            else (HOLD_NS if self.utility is not None else WINDOW)
        )
        values = (self.before, self.mean, self.perturb, self.proposal, self.sent, self.write)
        if (
            not self.uid
            or not self.parent
            or self.sign not in (-1, 0, 1)
            or self.visible not in ("", "A", "R", "AR")
            or self.evidence not in ("simulation", "historical", "physical", "mock")
            or (self.visible and (self.evidence == "historical" or not self.pair or not self.sign))
            or self.x.shape != (n, WIDTH)
            or not np.isfinite(self.x).all()
            or any(v.shape != (n,) or not np.isfinite(v).all() for v in values)
            or not np.array_equal(self.anchor, self.clock.anchor_ns)
            or not self.start <= self.anchor[0] < self.stop <= self.start + horizon
            or self.clock.reward_end_ns[-1] != self.stop
            or np.any(self.write < self.anchor)
            or np.any(self.write >= self.clock.reward_end_ns)
            or not np.allclose(self.before[:-1] + self.sent[:-1], self.before[1:], rtol=0, atol=1e-7)
            or not np.allclose(self.mean + self.perturb, self.proposal, rtol=0, atol=1e-7)
            or (not self.bursts and np.any(self.sign * self.perturb < 0))
            or (not self.sign and np.any(self.perturb))
        ):
            raise ValueError("Invalid one-grasp action ledger")
        if (
            (not self.bursts and self.burst_budget_deg is not None)
            or not isinstance(self.bursts, tuple)
            or (
                self.bursts
                and (
                    not self.visible
                    or self.utility is None
                    or self.utility.probe != 0
                    or self.bursts[0].sign != self.sign
                )
            )
        ):
            raise ValueError("Unregistered multi-probe data")
        if self.utility is not None:
            u = self.utility
            v = np.searchsorted(u.edges[1:-1], self.anchor, side="right")
            if isinstance(u, RandomUtility):
                expected = u.goals[v].astype(np.float32)
                nominal = self.start + np.asarray(u.cycle.deadlines_ns[:-1])
                indices = np.searchsorted(self.anchor, nominal)
                if np.any(indices >= n) or not np.array_equal(self.anchor[indices], u.edges[1:-1]):
                    raise ValueError("Retarget was not the first eligible decision")
            else:
                expected = np.where(v == 1, 5 - u.target, u.target)
            if (
                self.start != u.edges[0]
                or self.stop != u.edges[-1]
                or self.write[0] != u.first_write
                or not np.array_equal(expected, self.x[:, 8])
                or (not self.bursts and np.any((self.perturb != 0) & (v != u.probe)))
                or not np.array_equal(self.clock.reward_end_ns[self.clock.terminal], u.edges[1:])
                or not np.allclose(self.clock.reward, u.rewards(self.anchor), atol=1e-12, rtol=0)
            ):
                raise ValueError("Incorrect event partition or reward")
            if self.bursts:
                deadlines = (
                    u.cycle.deadlines_ns if isinstance(u, RandomUtility) else (5000 * MS, 10000 * MS, HOLD_NS)
                )
                cursor = Cursor(self.bursts, deadlines, budget_deg=self.burst_budget_deg)
                ids = np.full(n, -1, dtype=np.int64)
                for j in range(n):
                    event, _, offset = cursor.step(int(self.anchor[j] - self.start), int(v[j]))
                    if offset != self.perturb[j]:
                        raise ValueError("Probe waveform or scheduled time does not match the action ledger")
                    ids[j] = event
                ids.flags.writeable = False
                object.__setattr__(self, "_burst_ids", ids)
        elif not np.isclose(
            self.clock.reward.sum() * 3000, self.band.after_ms(self.anchor[0]), atol=1e-8, rtol=0
        ):
            raise ValueError("Decision partition lost/duplicated band time")

    @property
    def remaining(self):
        """Use the current finite goal horizon; never expose the next target to the actor."""
        if self.utility is None:
            return (self.start + WINDOW - self.anchor) / WINDOW
        edges = self.utility.edges
        stage = np.searchsorted(edges[1:-1], self.anchor, side="right")
        # Use scheduled deadlines, not the as-yet unknown next actual decision time.
        deadlines = (
            self.start + np.asarray(self.utility.cycle.deadlines_ns)
            if isinstance(self.utility, RandomUtility)
            else np.array([self.start + 5000 * MS, self.start + 10000 * MS, self.stop])
        )
        return (deadlines[stage] - self.anchor) / (deadlines[stage] - edges[stage])

    @property
    def slices(self):
        """Split Monte Carlo returns at registered terminal decisions."""
        idx = np.flatnonzero(self.clock.terminal) + 1
        return (
            [slice(int(lo), int(hi)) for lo, hi in zip(np.r_[0, idx[:-1]], idx, strict=True)]
            if len(idx)
            else []
        )

    @property
    def attributed(self):
        """Only distinguishable, successful, unmodified exploration labels."""
        return (
            self.clock.usable
            & (np.abs(self.perturb) > WIRE)
            & (np.abs(self.sent - self.proposal) <= WIRE)
            & ((self.sent - self.mean) * (np.sign(self.perturb) if self.bursts else self.sign) > WIRE)
        )

    @property
    def event_ids(self):
        """Scheduled pulse index of each proposal, independent of whether Safety changed it."""
        return self._burst_ids if self.bursts else np.where(self.perturb != 0, 0, -1)

    @property
    def primary(self):
        """Only the first intervention has opposite signs by experimental design."""
        return self.attributed & (self.event_ids == 0) if self.bursts else self.attributed

    @property
    def score_ms(self):
        """Return the original physical-window score, including any pre-action prefix."""
        return self.band.after_ms(self.start)

    @property
    def valid_count(self):
        """Count valid transitions independently of accepted actions."""
        return int(self.clock.usable.sum())

    def state(self):
        """Portable optimizer checkpoint payload, with no pickle-dependent Python classes."""
        import torch

        def encode(v):
            if isinstance(v, np.ndarray):
                return torch.from_numpy(v.copy())
            if isinstance(v, np.generic):
                return v.item()
            if isinstance(v, (Band, Clock, Utility)):
                return {k: encode(a) for k, a in vars(v).items()}
            return v

        data = {
            k: encode(v)
            for k, v in vars(self).items()
            if k not in ("_burst_ids", "bursts", "burst_budget_deg")
        }
        if self.burst_budget_deg is not None:
            data["burst_budget_deg"] = self.burst_budget_deg
        if self.bursts:
            data["bursts"] = [asdict(b) for b in self.bursts]
        return data

    @classmethod
    def restore(cls, data):
        """Restore fresh arrays and rerun all clock and action checks."""

        def arrays(d):
            return {k: v.numpy() if hasattr(v, "numpy") else v for k, v in d.items()}

        return cls(
            **{
                **arrays(data),
                "band": Band(**arrays(data["band"])),
                "clock": Clock(**arrays(data["clock"])),
                "bursts": tuple(Burst(**b) for b in data.get("bursts", ())),
                "utility": (RandomUtility if "goals" in data["utility"] else Utility)(
                    **arrays(data["utility"])
                )
                if data.get("utility")
                else None,
            }
        )


def matched(a: Episode, b: Episode):
    """Return matched milliseconds from the later first successful exploration write."""
    if a.bursts or b.bursts:
        raise ValueError("Multi-probe attribution requires the v3 primary-event window")
    if (
        a.uid == b.uid
        or not a.pair
        or not a.visible
        or a.sign * b.sign != -1
        or any(
            getattr(a, k) != getattr(b, k)
            for k in ("pair", "condition", "parent", "version", "visible", "evidence")
        )
        or a.x[0, 8] != b.x[0, 8]
    ):
        raise ValueError("Not opposite templates from the same parent and condition")
    if not all(e.attributed.any() and e.clock.terminal[-1] and e.clock.usable.all() for e in (a, b)):
        raise ValueError("Unmatched, unobservable or rewritten exploration")
    if a.utility is not None or b.utility is not None:
        if (
            a.utility is None
            or b.utility is None
            or a.utility.probe != b.utility.probe
            or not same_schedule(a.utility, b.utility)
        ):
            raise ValueError("Different reward or event")
        stage = a.utility.probe
        relative = max(int(e.write[e.attributed][0] - e.utility.edges[stage]) for e in (a, b))
        # End both comparisons at the last common witnessed time of this same event.
        until = min(int(e.utility.samples(stage)[0][-1] - e.utility.edges[stage]) for e in (a, b))
        return relative, np.array([e.utility.score_after(relative, until) for e in (a, b)])
    origin = max(int(e.write[e.attributed][0] - e.start) for e in (a, b))
    return origin, np.array([e.band.after_ms(e.start + origin) for e in (a, b)])
