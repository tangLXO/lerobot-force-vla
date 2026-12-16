"""Matched development interactions with the FV04 v2 simulator. No real station code."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from fv04_fast import RAW_NS, WARM, Start, cached_start, controls, run

from lerobot.force_rl.fv05_data import WINDOW, Episode, Exposure, band_intervals, partition
from lerobot.force_student.contact_simulation import ContactProfile, Trial
from lerobot.force_student.fv04 import features
from lerobot.force_student.fv04_ds42 import SOURCE_IP

# Hypotheses for the simulated development stream only. No implicit physical amplitude.
SIM_TEMPLATE = Exposure(0.10, 5, 650.0, 0.04, 0.85)


@dataclass(frozen=True)
class Sample:
    uid: str
    condition: str
    pair: str
    sign: int
    visible: str
    case: Start


def scenario(condition, seed, *, split="train", target=2.0, pulse=0):
    """A distribution around two nominal slopes. No adjustment from evaluation scores."""
    rng = np.random.default_rng(seed)
    k = 0.90 if condition == "X" else 0.275
    stiffness = k * rng.uniform(0.84, 1.16)
    delay = int(rng.integers(3, 8))
    p = ContactProfile(
        f"{condition}-{seed}",
        "firm" if k > 0.5 else "soft",
        split,
        stiffness,
        rng.uniform(0.03, 0.18),
        rng.uniform(0.04, 0.15),
        rng.uniform(0.35, 0.8),
        rng.uniform(0.055, 0.11),
        delay,
        48.0,
        rng.uniform(0.004, 0.012),
    )
    return Start(
        Trial(p, target, pulse, seed),
        rng.uniform(-245, -226),
        rng.uniform(7, 17),
        int(rng.integers(50_000, 7_000_000)),
        int(rng.integers(300_000, 2_300_000)),
        int(rng.integers(1_000_000, 4_000_000)),
    )


def opportunities(slots, seed, *, independent=False):
    """Common random numbers for algorithm comparison. Only the first six live records are shared."""
    result = []
    for s in slots:
        # Both routes in a block use the same disturbance distribution, never the other's actions.
        block = int(s.block[1:].split("-")[0])
        index = (
            block * 100
            + (1 if s.condition == "X" else 2) * 10
            + int(s.block.split(s.condition)[-1] if "-" in s.block else 0)
        )
        k = seed * 10000 + index * 2 + int(independent and s.sign == "-")
        case = scenario(s.condition, k)
        result.append(
            Sample(f"{seed}-{s.number:03}", s.condition, s.block, 1 if s.sign == "+" else -1, s.learn, case)
        )
    return result


def holdout(seed, n, *, split="development", targets=(2.0,), pulses=(0,)):
    return [
        Sample(
            f"{split}-{seed}-{i}-{c}-{t}-{u}",
            c,
            "",
            0,
            "",
            scenario(c, seed + 2 * i + (c == "Y"), split=split, target=t, pulse=u),
        )
        for i in range(n)
        for c in "XY"
        for t in targets
        for u in pulses
    ]


class Proposals:
    def __init__(self, actor, env, signs, template, capture):
        self.actor = actor
        self.env = env
        self.law = None if actor is not None else controls("fixed", env.size, SOURCE_IP, None, env)
        self.signs = signs
        self.template = template
        self.step = np.full(len(signs), -1)
        self.start = env.clock_offset_ns + (WARM + env.onset) * RAW_NS + 200_000
        self.capture = capture
        self.rows = []

    def __call__(self, b):
        x = features(b) if self.actor is not None or self.capture else None
        value = self.actor.predict(x).astype(float) if self.actor is not None else self.law(b)
        if not self.capture:
            return value
        eligible = self.template.trigger(x[:, 9], b.anchor_ns - self.start)
        self.step = np.where((self.step >= 0) | eligible, self.step + 1, -1)
        noise = self.template.offset(self.step, self.signs)
        self.rows.append((x, b.anchor_ns.copy(), b.prev_command_close_deg.copy(), value, noise))
        return value + noise


def simulate(actor, samples, *, parent="", version=0, template=SIM_TEMPLATE, capture=False):
    """Full three-second loops with new observations. Never use a replayed outcome as a changed action's score."""
    cases = tuple(s.case for s in samples)
    env = cached_start(cases)
    signs = np.array([s.sign for s in samples])
    if signs.any() and (actor is None or not capture or not parent):
        raise ValueError("Exploration needs an identified frozen student and full evidence")
    predictor = Proposals(actor, env, signs, template, capture)
    table, trace = run(cases, predictor, trace=capture)
    table["uid"] = [s.uid for s in samples]
    table["condition"] = [s.condition for s in samples]
    table["pair"] = [s.pair for s in samples]
    table["sign"] = signs
    table["score_ms"] = table.band * 3000
    for j, side in enumerate(("left", "right")):
        table[f"peak_{side}_N"] = np.where(trace["valid"], trace["raw"][:, :, j], -np.inf).max(1)
    if not capture:
        return table, [], {}
    x, t, before, means, noise = (np.stack(v) for v in zip(*predictor.rows, strict=True))
    episodes = []
    starts = predictor.start
    arrivals = starts[:, None] + np.arange(1, 1201) * RAW_NS
    for i, sample in enumerate(samples):
        start = int(starts[i])
        ok = trace["valid"][i]
        stop = int(arrivals[i, ok][-1]) if ok.any() else start
        reason = "lost_contact" if table.low_pair[i] else "limit" if table.stops[i] else "timed"
        if reason == "timed":
            stop = start + WINDOW
        active = trace["active"][:, i] & (t[:, i] + env.write[i] < stop)
        if not active.any():
            table.loc[i, "score_ms"] = 0.0
            continue
        a = t[active, i]
        band = band_intervals(arrivals[i] - 200_000, arrivals[i], trace["raw"][i], env.target[i], start, stop)
        e = Episode(
            sample.uid,
            "simulation",
            sample.visible,
            sample.condition,
            sample.pair,
            int(signs[i]),
            parent,
            version,
            start,
            stop,
            reason,
            x[active, i],
            a,
            a + env.write[i],
            before[active, i],
            means[active, i],
            noise[active, i],
            trace["proposed"][active, i],
            trace["delta"][active, i],
            band,
            partition(a, stop, band, known_end=True),
        )
        if abs(e.score_ms - table.score_ms[i]) > 1e-7:
            raise ValueError("Independent FV04 score disagrees with the decision reward")
        episodes.append(e)
    trace.update(
        anchor_ns=t,
        write_ns=t + env.write[None, :],
        mean=means,
        perturb=noise,
        before=before,
        raw_arrival_ns=arrivals,
        raw_source_ns=arrivals - 200_000,
        start_ns=starts,
        x=x,
        valid_samples=trace["valid"],
    )
    return table, episodes, trace


def specifications(samples):
    return [asdict(s) for s in samples]
