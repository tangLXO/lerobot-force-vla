"""Frozen physical comparison from six shared grasps. No learning, exploration or authorization."""

from __future__ import annotations

from lerobot.force_student.fv04_ds42 import DS_ID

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
    """Separate the registered retest from the unchanged ongoing-training schedule."""
    return retest_plan() if lock.get("study") == RETEST else plan()


def epoch(version):
    """Corrected copies use six training opportunities, with a distinct named lineage."""
    return 6 if version in SOURCE else int(version[1:])


def select_actor(base, lock, slot):
    """Only exact pinned parents and immutable corrected actors, with no fallback in this study."""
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
