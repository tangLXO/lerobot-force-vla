"""Paired probe schedules in nominal stage time. Device-free and independent of training RNG."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from random import Random

PROTOCOL = "fv05.bursts.v1"
DENSE = "fv05.bursts.paired.v2"
MS = 1_000_000
PERIOD_MS = 20
LATEST_MS = 40
MAX_DEG = 1.2  # Legacy v1 records have no explicit per-grasp budget.
MAX_PEAK = 0.4
# Leave the first contact / retarget decisions undisturbed. Allow 400 ms of
# response measurements before the next onset or the end of this stage.
LEAD_MS = 100
RESPONSE_MS = 400
MAX_TICKS = 150
# The UI materializes both members of the displayed pair in a Qt table.
MAX_PREVIEW_ROWS = 100_000


def nominal_ticks(dwell_s):
    """Nominal feedback periods from contact to the last stage end, rounded once."""
    return (sum(round(s * 1_000_000_000) for s in dwell_s) + PERIOD_MS * MS // 2) // (PERIOD_MS * MS)


def _budget(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("每抓累计上限须为有限正数，单位为度。")
    return value


def _gap(ticks):
    # One undisturbed period after a nominal pulse. Late ticks cannot displace the next one.
    return (ticks + 1) * PERIOD_MS


def _room(seconds, ticks):
    return (round(seconds * 1_000_000_000) // MS - LEAD_MS) // _gap(ticks)


def coverage_counts(dwell_s, ticks, coverage_pct):
    """Round to whole events, carrying the tick error across stages of different lengths."""
    if (
        type(coverage_pct) not in (int, float)
        or not 0 < coverage_pct < 100
        or not dwell_s
        or len(dwell_s) != len(ticks)
    ):
        raise ValueError("探针拍数占比须大于 0 且小于 100%，持续拍数须与段数一致。")
    total = nominal_ticks(dwell_s)
    fraction = coverage_pct / 100
    counts, capacities = [], []
    used = 0
    elapsed = 0.0
    for i, (seconds, t) in enumerate(zip(dwell_s, ticks, strict=True), 1):
        shape(t)
        capacity = _room(seconds, t)
        if capacity < 1:
            raise ValueError(f"第 {i} 段无法容纳一个完整探针，请缩短拍数或延长本段。")
        elapsed += seconds
        target = (total if i == len(ticks) else elapsed * 1000 / PERIOD_MS) * fraction
        count = min(capacity, max(1, math.floor((target - used) / t + 0.5)))
        counts.append(count)
        capacities.append(capacity)
        used += count * t
    # A short last stage or a long template can leave a remainder that earlier stages can fit.
    for i in sorted(range(len(ticks)), key=ticks.__getitem__, reverse=True):
        t = ticks[i]
        change = min(capacities[i] - counts[i], max(1 - counts[i], round((total * fraction - used) / t)))
        counts[i] += change
        used += change * t
    if abs(used - total * fraction) > max(max(ticks) / 2, total * 0.025) + 1e-9:
        raise ValueError(
            f"受段长和完整拍数限制，该设置可排约 {100 * used / total:.2f}%，请调整占比或持续拍数。"
        )
    return counts


@lru_cache(maxsize=MAX_TICKS)
def shape(ticks):
    """A unit peak for both even and odd pulse lengths, including a single tick."""
    if type(ticks) is not int or not 1 <= ticks <= MAX_TICKS:
        raise ValueError(f"持续拍数须为 1 到 {MAX_TICKS} 的整数。")
    samples = [math.sin(math.pi * (j + 1) / (ticks + 1)) ** 2 for j in range(ticks)]
    peak = max(samples)
    return tuple(value / peak for value in samples)


def spacing_ms(ticks):
    """Reserve a full event at the longest accepted decision interval and a response window."""
    return max(RESPONSE_MS + 2 * LATEST_MS, (ticks + 1) * LATEST_MS)


def _check_wave(amplitude, ticks):
    if type(amplitude) not in (float, int) or not math.isfinite(amplitude) or not 0 < amplitude <= MAX_PEAK:
        raise ValueError("每拍峰值须大于 0 且不超过 0.4°。")
    if amplitude * min(shape(ticks)) <= 1e-4:
        raise ValueError("首尾拍幅度低于动作归因精度，请减小拍数或增加幅度。")


@dataclass(frozen=True)
class Burst:
    """Signed intervention at a fixed offset in an individual stage."""

    stage: int
    offset_ms: int
    amplitude: float
    ticks: int
    sign: int

    def __post_init__(self):
        """Require an explicit time, discrete direction and bounded pulse."""
        if (
            type(self.stage) is not int
            or self.stage < 0
            or type(self.offset_ms) is not int
            or self.offset_ms < LEAD_MS
            or self.offset_ms % PERIOD_MS
            or type(self.sign) is not int
            or self.sign not in (-1, 1)
        ):
            raise ValueError("Invalid scheduled probe")
        _check_wave(self.amplitude, self.ticks)

    def waveform(self):
        """The entire signed sequence is prepared before contact."""
        return tuple(self.sign * self.amplitude * x for x in shape(self.ticks))


def cost(spec):
    """Sum absolute added angular increments, never netting opposite signs."""
    return math.fsum(
        n * a * math.fsum(shape(t))
        for n, a, t in zip(spec["counts"], spec["amplitudes"], spec["ticks"], strict=True)
    )


def validate(spec, dwell_s):
    """Validate without materializing a potentially mistyped number of events."""
    fields = ("counts", "amplitudes", "ticks")
    if (
        not isinstance(spec, dict)
        or set(spec)
        not in (
            {*fields, "seed"},
            {*fields, "seed", "budget_deg"},
            {*fields, "seed", "budget_deg", "coverage_pct"},
        )
        or type(spec["seed"]) is not int
        or not 0 <= spec["seed"] < 2**32
        or any(not isinstance(spec[k], list) or len(spec[k]) != len(dwell_s) for k in fields)
    ):
        raise ValueError("每段都需要探针次数、峰值和拍数。探针种子须为 0 至 4294967295 的整数。")
    dense = "budget_deg" in spec
    limit = _budget(spec["budget_deg"]) if dense else MAX_DEG
    if "coverage_pct" in spec and spec["counts"] != coverage_counts(
        dwell_s, spec["ticks"], spec["coverage_pct"]
    ):
        raise ValueError("探针次数与占比排程不一致。")
    for i, (seconds, n, a, t) in enumerate(zip(dwell_s, *(spec[k] for k in fields), strict=True), 1):
        if type(n) is not int or n < 1:
            raise ValueError("每段探针次数须为正整数。")
        _check_wave(a, t)
        room = _room(seconds, t) if dense else (round(seconds * MS * 1000) // MS - LEAD_MS) // spacing_ms(t)
        if n > room:
            raise ValueError(f"第 {i} 段按当前拍数最多可排 {room} 次，请减少次数、缩短探针或延长本段。")
    if sum(spec["counts"]) > MAX_PREVIEW_ROWS:
        raise ValueError("单抓探针表超出预览容量，请核对时长和次数。")
    total = cost(spec)
    if total > limit + 1e-12:
        raise ValueError(f"每抓探针累计需要 {total:.9g}°，超过当前上限 {limit:g}°。请调整上限或探针参数。")
    return {**spec, **{key: list(spec[key]) for key in fields}}


def draw(spec, dwell_s, number, primary_sign):
    """Sample ordered non-overlapping offsets on the feedback grid, once per pair."""
    dense = "budget_deg" in spec
    rng = Random(f"{DENSE if dense else PROTOCOL}/{spec['seed']}/{(number - 1) // 2}")
    events = []
    for stage, (seconds, n, a, t) in enumerate(
        zip(dwell_s, spec["counts"], spec["amplitudes"], spec["ticks"], strict=True)
    ):
        gap = _gap(t) if dense else spacing_ms(t)
        slack = (round(seconds * MS * 1000) // MS - LEAD_MS - n * gap) // PERIOD_MS
        # Preserve the primary comparison window when the schedule has room.
        primary = (
            min(slack, max(0, (RESPONSE_MS + 2 * LATEST_MS - gap) // PERIOD_MS))
            if dense and stage == 0
            else 0
        )
        slack -= primary
        if dense:
            # Counterbalance secondary directions within each stage. Only the primary flips.
            size = n - int(stage == 0)
            signs = [-1, 1] * (size // 2)
            if size % 2:
                signs.append(rng.choice((-1, 1)))
            rng.shuffle(signs)
        # Uncompress a uniform sorted subset into an ordered sample with minimum spacing.
        slots = sorted(rng.sample(range(slack + n), n))
        for j, slot in enumerate(slots):
            offset = LEAD_MS + j * gap + (slot - j + (primary if j else 0)) * PERIOD_MS
            sign = (signs.pop() if dense else rng.choice((-1, 1))) if events else primary_sign
            events.append(Burst(stage, offset, a, t, sign))
    return tuple(events)


class Cursor:
    """Causal execution/replay of the same nominal offsets on independent real clocks."""

    def __init__(self, events, deadlines_ns, *, budget_deg=None):
        """Compile all offsets and check per-stage and whole-grasp bounds before starting."""
        self.events = events
        self.deadlines = tuple(int(d) for d in deadlines_ns)
        starts = (0, *self.deadlines[:-1])
        self.onsets = []
        self.waves = []
        self.dense = budget_deg is not None
        limit = _budget(budget_deg) if self.dense else MAX_DEG
        next_free = 0
        if not events or {e.stage for e in events} != set(range(len(self.deadlines))):
            raise ValueError("Missing or extra scheduled stages")
        for event in events:
            onset = starts[event.stage] + event.offset_ms * MS
            end = onset + (_gap(event.ticks) if self.dense else spacing_ms(event.ticks)) * MS
            if onset < next_free or end > self.deadlines[event.stage]:
                raise ValueError("Overlapping or cross-stage probe")
            self.onsets.append(onset)
            self.waves.append(event.waveform())
            next_free = end
        if math.fsum(abs(x) for wave in self.waves for x in wave) > limit + 1e-12:
            raise ValueError("Probe budget exceeded")
        self.ends = [
            min(self.deadlines[e.stage], self.onsets[i + 1] if i + 1 < len(events) else self.deadlines[-1])
            - PERIOD_MS * MS
            for i, e in enumerate(events)
        ]
        self.index = self.tick = 0
        self.previous = -1

    def step(self, elapsed_ns, stage):
        """Emit at most one tick. A late event or interrupted pulse cannot be made up."""
        if (
            elapsed_ns <= self.previous
            or not 0 <= stage < len(self.deadlines)
            or not (self.deadlines[stage - 1] if stage else 0) <= elapsed_ns < self.deadlines[stage]
        ):
            raise ValueError("Invalid feedback time or target stage")
        previous, self.previous = self.previous, elapsed_ns
        while self.index < len(self.events):
            i, tick = self.index, self.tick
            onset = self.onsets[i]
            if elapsed_ns < onset:
                break
            if (
                self.events[i].stage != stage
                or elapsed_ns - (previous if tick else onset) > LATEST_MS * MS
                or (self.dense and elapsed_ns >= self.ends[i])
            ):
                self.index += 1
                self.tick = 0
                continue
            self.tick += 1
            if self.tick == len(self.waves[i]):
                self.index += 1
                self.tick = 0
            return i, tick, self.waves[i][tick]
        return -1, -1, 0.0
