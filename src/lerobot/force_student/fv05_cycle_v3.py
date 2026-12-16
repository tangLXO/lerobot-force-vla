"""FV05 v3a offline design. No device authorization, execution or change to v2."""

from __future__ import annotations

import csv
import random
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise, product
from pathlib import Path

from .fv05_cycle import HOLD_NS, NS

VERSION = "fv05.paired.v3a"
SEED = 20261216
LEVELS = (2.0, 2.5, 3.0)
FROZEN_FOUR = ((2.0, 2.5, 3.0, 2.0), (3.0, 2.5, 2.0, 3.0))


@dataclass(frozen=True)
class Event:
    """One five-decision template. Scale multiplies the historical 1.2° total."""

    stage: int
    kind: str
    sign: int
    scale: float = 1.0

    def __post_init__(self):
        """Validate immutable event assignment before processing any observations."""
        if (
            type(self.stage) is not int
            or self.stage < 0
            or self.kind not in ("build", "up", "down", "steady")
            or type(self.sign) is not int
            or self.sign not in (-1, 1)
            or isinstance(self.scale, bool)
            or self.scale not in (0.25, 0.5, 1.0)
        ):
            raise ValueError("Unknown v3a event")


@dataclass(frozen=True)
class Cycle:
    """A predeclared single-grasp program indexed from physical contact."""

    goals: tuple[float, ...]
    dwell_s: tuple[int, ...]
    events: tuple[Event, ...] = ()
    protocol: str = VERSION

    def __post_init__(self):
        """Whitelist training programs and the separate fixed four-stage evaluation."""
        g, d = self.goals, self.dwell_s
        if (
            self.protocol != VERSION
            or not all(isinstance(v, tuple) for v in (g, d, self.events))
            or len(g) != len(d)
            or any(v not in LEVELS for v in g)
            or any(type(t) is not int for t in d)
            or any(a == b for a, b in pairwise(g))
            or not (
                (d == (18,) and g[0] in (2, 3))
                or (d == (5, 5, 8) and set(g) == {2, 3})
                or (sorted(d) == [4, 4, 5, 5] and set(g) == set(LEVELS))
                or (d == (4, 4, 4, 6) and g in FROZEN_FOUR and not self.events)
            )
        ):
            raise ValueError("Unregistered v3a target program")
        if (
            not all(isinstance(e, Event) for e in self.events)
            or len(self.events) > 2
            or sum(e.scale for e in self.events) > 1
            or any(a.stage >= b.stage for a, b in pairwise(self.events))
            or any(e.stage >= len(g) or e.kind not in ("steady", self.phase(e.stage)) for e in self.events)
        ):
            raise ValueError("Incompatible v3a event order, direction or budget")

    @property
    def deadlines_ns(self) -> tuple[int, ...]:
        """Planned switch and end times relative to contact, independent of tracking."""
        return tuple(t * NS for t in accumulate(self.dwell_s))

    def phase(self, stage: int) -> str:
        """Classify a target change without using force readings after it."""
        if not 0 <= stage < len(self.goals):
            raise ValueError("Unknown v3a stage")
        if stage == 0:
            return "build"
        return "up" if self.goals[stage] > self.goals[stage - 1] else "down"

    def stage(self, elapsed_ns: int) -> int:
        """Retarget at the first eligible decision on or after a scheduled edge."""
        if not 0 <= elapsed_ns < HOLD_NS:
            raise ValueError("Outside v3a target program")
        return bisect_right(self.deadlines_ns, elapsed_ns)

    def opposite(self) -> Cycle:
        """Reverse only the main event. Preserve any later diagnostic intervention."""
        if not self.events:
            raise ValueError("No event in frozen evaluation")
        first, *tail = self.events
        return replace(self, events=(replace(first, sign=-first.sign), *tail))


@dataclass(frozen=True)
class Slot:
    """One design position. Identifiers include the route, block and pair or test."""

    seed: int
    block: int
    policy: str
    order: int
    pair_or_test: str
    cycle: Cycle

    def row(self) -> dict:
        """Project to the attachment's design-only CSV columns."""
        c = self.cycle
        assignment = "off" if not c.events else ("positive" if c.events[0].sign == 1 else "negative")
        return {
            "design_only": 1,
            "seed": self.seed,
            "section": "train" if c.events else "frozen_dev",
            "block": self.block,
            "policy": self.policy,
            "order": self.order,
            "pair_or_test": self.pair_or_test,
            "goals_N": "|".join(map(str, c.goals)),
            "dwell_s": "|".join(map(str, c.dwell_s)),
            "assignment": assignment,
            "program": {1: "single", 3: "legacy", 4: "random4"}[len(c.goals)] if c.events else "frozen",
        }


def _balanced(rng):
    candidates = [
        g for g in product(LEVELS, repeat=4) if len(set(g)) == 3 and all(a != b for a, b in pairwise(g))
    ]
    for _ in range(10_000):
        starts = rng.sample([g for g in candidates if g[0] == 2], 2)
        starts.append(rng.choice([g for g in candidates if g[0] == 2.5]))
        groups = [v for g in starts for v in (g, tuple(5 - f for f in g))]
        steps = Counter(step for g in groups for step in pairwise(g))
        if len(steps) == 6 and min(steps.values()) >= 2 and max(steps.values()) <= 4:
            return groups
    raise ValueError("No balanced design found for the requested seed")


def _main(cycle, block, index):
    # Added offline assignment beyond the sign-only CSV. Ten pairs per event type
    # across all four blocks, with both 2 N and 3 N first contacts in the pilot.
    if len(cycle.goals) == 1:
        kind = ("build", "steady")[index % 2]
    elif len(cycle.goals) == 3:
        kind = ("build", cycle.phase(1), "steady", cycle.phase(1))[block - 1]
    else:
        kind = ("build", "up", "down", "steady", "up", "down")[(index + block - 1) % 6]
    stage = (
        len(cycle.goals) - 1
        if kind == "steady"
        else next(i for i in range(len(cycle.goals)) if cycle.phase(i) == kind)
    )
    return replace(cycle, events=(Event(stage, kind, 1),))


def schedule(seed: int = SEED) -> tuple[Slot, ...]:
    """Reproduce the v3a design, preserving the original random draw order."""
    rng = random.Random(seed)
    base = [Cycle((x,), (18,)) for x in (2.0, 3.0)]
    base += [Cycle((x, 5 - x, x), (5, 5, 8)) for x in (2.0, 3.0)]
    frozen = base + [Cycle(g, (4, 4, 4, 6)) for g in FROZEN_FOUR]
    slots = []
    for block in range(1, 5):
        groups = base + [Cycle(g, tuple(rng.sample([4, 4, 5, 5], 4))) for g in _balanced(rng)]
        rng.shuffle(groups)
        if block == 1:
            groups.sort(key=lambda c: (3, 1, 4).index(len(c.goals)))
        order = 0
        index = Counter()
        for pair, group in enumerate(groups, 1):
            n = len(group.goals)
            cycle = _main(group, block, index[n])
            index[n] += 1
            for policy in rng.sample(["SAC", "RWR"], 2):
                for candidate in rng.sample([cycle, cycle.opposite()], 2):
                    order += 1
                    slots.append(Slot(seed, block, policy, order, f"B{block}P{pair:02d}", candidate))
        if block in (1, 2, 4):
            policies = rng.sample(["S0", "Teacher", "SAC", "RWR"], 4)
            order = 0
            for k in rng.sample(range(6), 6):
                for policy in policies[k % 4 :] + policies[: k % 4]:
                    order += 1
                    slots.append(Slot(seed, block, policy, order, f"B{block}D{k + 1}", frozen[k]))
    return tuple(slots)


def export_schedule(directory: Path, seed: int = SEED) -> tuple[Path, Path]:
    """Create two new design CSVs, with the first eight training slots also separate."""
    directory = Path(directory)
    rows = [slot.row() for slot in schedule(seed)]
    paths = directory / "schedule_design.csv", directory / "first_batch.csv"
    directory.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if path.exists():
            raise FileExistsError(path)
    for path, subset in zip(paths, (rows, rows[:8]), strict=True):
        with path.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(subset)
    return paths
