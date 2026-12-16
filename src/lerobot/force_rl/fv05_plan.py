"""The 336 opportunities in the 2026-12-16 brief. Planning only, never an equipment grant."""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from dataclasses import astuple, dataclass
from pathlib import Path

HEADER = [
    "计划位",
    "批次",
    "批内位",
    "用途",
    "区组",
    "条件",
    "方法",
    "计划父本或评测版",
    "模板符号",
    "训练可见性",
    "样件占位",
]
RELEASES = (*range(6, 95, 4), 100)
EVALUATIONS = (6, 10, 30, 50, 100)


@dataclass(frozen=True)
class Slot:
    """Keep scheduled version distinct from actual parent after a missed release."""

    number: int
    batch: int
    position: int
    purpose: str
    block: str
    condition: str
    method: str
    version: str
    sign: str = ""
    learn: str = ""
    placeholder: str = ""


def plan() -> tuple[Slot, ...]:
    """Return the appendix order and the original per-condition sign rotation."""
    rng = random.Random(20261216)
    rows = []
    pairs, first, rot = Counter(), Counter(), Counter()
    orders = ("ARST", "TSRA", "SATR", "RTAS")

    def row(use, block, cond, who, ver, sign="", learn="", note=""):
        i = len(rows)
        rows.append(Slot(i + 1, i // 48 + 1, i % 48 + 1, use, block, cond, who, ver, sign, learn, note))

    def pair(c):
        j = pairs[c]
        pairs[c] += 1
        s = ("-++-" if c == "X" else "+--+")[j % 4]
        return s, "-" if s == "+" else "+"

    def evaluate(n, conditions, use="冻结"):
        for c in conditions:
            j = rot[c]
            rot[c] += 1
            for a in orders[(j ^ int(c in ("Y", "K2"))) % 4]:
                row(use, f"E{n}-{c}{j + 1}", c, a, a + str(n) if a in "AR" else {"T": "T", "S": "S0"}[a])

    for c in "XY":
        row("接管", "I" + c, c, "S", "S0")
    for j, c in enumerate("XYX", 1):
        for s in pair(c):
            row("共享探索", f"C{j}", c, "S", "S0", s, "AR")
    evaluate(6, "XY")
    n = 6
    for end, conditions in ((10, "XY"), (30, "XYXY"), (50, "XYXY"), (100, "XYXYXY")):
        while n < end:
            seq = "YXY" if n == 94 else "YX"
            for c in seq:
                k = first[c] % 4
                first[c] += 1
                signs = pair(c)
                for a in "AR" if (k % 2 == 0) == (c == "Y") else "RA":
                    for s in signs:
                        row("分路探索", f"P{n}-{c}{first[c]}", c, a, a + str(n), s, a)
            n += 2 * len(seq)
        evaluate(end, conditions)
    late = (("X", "R100 R10 A100 A10"), ("Y", "A10 R100 A100 R10"), ("X", "A10 A100 R10 R100"))
    for j, (c, versions) in enumerate(late, 1):
        for v in versions.split():
            row("早晚版本", f"L{j}", c, v[0], v)
    evaluate(100, ("K1", "K2"), "旧能力")
    for j in range(12):
        c = "U1" if j % 2 == 0 else "U2"
        order = orders[(j // 2 + 2 * (j % 2)) % 4]
        ids = list(range(1, 5))
        rng.shuffle(ids)
        for a, idx in zip(order, ids, strict=True):
            row(
                "独立确认",
                f"H{j + 1:02}",
                c,
                a,
                {"A": "A100", "R": "R100", "S": "S0", "T": "T"}[a],
                note=f"H{j + 1:02}-{idx}",
            )
    return tuple(rows)


def training_batches(route: str):
    """Map each release to its own opportunities, including missed or invalid ones."""
    if route not in ("A", "R"):
        raise ValueError("Unknown route")
    slots = tuple(s for s in plan() if route in s.learn)
    return {n: slots[prev:n] for prev, n in zip((0, *RELEASES[:-1]), RELEASES, strict=True)}


def write_plan(directory: Path):
    """Create once. This file contains no settings, approvals or observations."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "fv05_plan.csv").open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(map(astuple, plan()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    write_plan(parser.parse_args().directory)
