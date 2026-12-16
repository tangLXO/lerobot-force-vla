"""Registered FV05 schedules and frozen parents. No learning, exploration or authorization."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from lerobot.force_student.fv04_ds42 import DS_ID

from .fv05_continuous import CONTINUOUS, Program, resolve_actor
from .fv05_pilot import PILOT, pilot_plan
from .fv05_plan import Slot, plan
from .fv05_release import bound, read_json, resolve

RETEST = "fv05.b23.frozen24.v1"
ROLE = "纠偏复测"
PRIOR_REVIEW = "a9180d8509d48e58d3f772cb86a7ce0708937fa7a4c5f83f91c3265e032f6c8a"
PRIOR_LOCK = "997e907cf0feb98a9f0a4731a5a3d7a589db52d788420b85c99e5dfeec3705f8"
PRIOR_OPEN = "caf7471efe8b93d3736d8f1ee4d58b230ef4071ada3652a7ff1819a538c0d404"
DESIGN = "8f90aa0afc212b7ca11a5efd61accf6bd1f19c0ee3ae09d82b7756673e43a38e"
A = "A_real_20_all"
R = "R_real_200_all"
SOURCE = {
    A: "8fb325acb4b7e59a641a45b867bf803864f03affec115123b2cdfe34e48ba39a",
    R: "56f842f409b61ff79a7b2adb631061218abbfe152252460199d5b8af2b17a07c",
}
STANDARD = {
    "S0": DS_ID["sha256"],
    "A6": "732414678f2485f507fd7d6235eebc7bbfe57e35f778adf2e56cfd65ca8e85e6",
    "R6": "58f1489071149d7c5208f5b11b317f7b274c128ebcdec3be329cc6b7f1fba6f0",
}
ACTORS = {
    **STANDARD,
    A: "ea57168c25e6c7338834b27aeedb115cf946db27c68139238f3e91d448ffa14a",
    R: "bda7a8aed465224e3cac8006c871349e375f830a5c2ac6c9433c9afa51c85b2e",
}
STRENGTH = {A: 0.1, R: 10.0}
F24_REVIEW = "12ceabe7bc2a86ea7ffb87366c47dbdb34714299abd91fdb41c5a76d93a097b9"
F24_LOCK = "2a49e7ab69046c5a8638d6ee12e9f9890536f2ad6bdd81b1ac69c869d098826b"


def retest_plan():
    """Six frozen controllers per order. Reverse the second pair of blocks."""
    x = ("S0", "A6", "T", A, "R6", R)
    y = ("R6", "S0", "A6", "T", A, R)
    slots = []
    for index, block in enumerate((x, y, x[::-1], y[::-1])):
        condition = "XY"[index % 2]
        for v in block:
            n = len(slots) + 1
            slots.append(Slot(n, 1, n, ROLE, f"F24-{condition}{index // 2 + 1}", condition, v[0], v))
    return tuple(slots)


def schedule(lock):
    """Resolve only the schedule registered for this study."""
    if lock.get("study") == CONTINUOUS:
        return Program(**lock["program"]).slots()
    if lock.get("study") == PILOT:
        return pilot_plan()
    return retest_plan() if lock.get("study") == RETEST else plan()


def epoch(version):
    """Corrected copies use six training opportunities, with a distinct named lineage."""
    return 6 if version in SOURCE else int(version[1:])


def select_actor(base, lock, slot):
    """Only exact pinned parents and immutable corrected actors, with no fallback in this study."""
    if lock.get("study") == CONTINUOUS:
        return resolve_actor(base, lock, slot)
    if lock.get("study") == PILOT:
        if slot not in pilot_plan() or slot.version != "S0":
            raise ValueError("Pilot requires the registered S0 slot")
        return resolve(base, "S0", "physical")
    if lock.get("study") != RETEST:
        return resolve(base, slot.version, "physical")
    if slot != retest_plan()[slot.number - 1]:
        raise ValueError("Changed retest order")
    v = slot.version
    if v == "T":
        return None, "T"
    pins = lock["actors"]
    return bound(base / "inputs" / (v + ".pt"), pins[v]), v


def prior_opening(base):
    """Verify the previous field endpoint. Each new grasp still requires fresh local readback."""
    from lerobot.force_student.fv04_station import opening_manifest

    previous = base.parent / "B23-04"
    review = read_json(bound(previous / "review-32.json", PRIOR_REVIEW))
    d = previous / "F032"
    record = read_json(bound(d / "record.json", review["records"][-1]))
    if (
        (previous / "STOP").exists()
        or review["through"] != 32
        or review["totals"]["unloaded"] != 32
        or record["reason"] != "timed"
        or record["evidence"] != "physical"
        or not PRIOR_OPEN == record["opening"] == opening_manifest(d)
    ):
        raise ValueError("Missing F032 unload receipt")
    return PRIOR_OPEN


def pilot_opening(history: Path) -> str:
    """Check the last F24 receipt, never a substitute for this batch's fresh passive readings."""
    from lerobot.force_student.fv04_station import opening_manifest

    previous = history / "F24-01"
    review = read_json(bound(previous / "review-24.json", F24_REVIEW))
    d = previous / "F024"
    record = read_json(bound(d / "record.json", review["records"][-1]))
    if (
        any((folder / marker).exists() for folder in (previous, d) for marker in ("STOP", "fault.json"))
        or review["through"] != 24
        or len(review["records"]) != 24
        or review["totals"]["unloaded"] != 24
        or record["slot"] != asdict(retest_plan()[-1])
        or record["reason"] != "timed"
        or record["evidence"] != "physical"
        or record["opening"] != opening_manifest(d)
    ):
        raise ValueError("Missing F24 final unload receipt")
    return record["opening"]
