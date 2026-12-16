"""Check the fixed physical retest contract without any device or simulated trajectories."""

from dataclasses import asdict, replace

import pytest

from lerobot.force_rl.fv05_plan import plan
from lerobot.force_rl.fv05_retest import (
    ACTORS,
    DESIGN,
    PRIOR_LOCK,
    PRIOR_OPEN,
    RETEST,
    A,
    R,
    retest_plan,
    schedule,
    select_actor,
)
from lerobot.force_student.fv04_ds42 import DS_ID, SOURCE_IP
from lerobot.force_student.fv04_station import RETURN_LIMITS, digest
from lerobot.force_student.fv05_cycle import VERSION
from lerobot.force_student.fv05_station import FIXED, PURPOSE, planned, validate_lock


def _comparison():
    slots = retest_plan()
    conditions = {k: {"bottle": "B", "target_N": v, "program": VERSION} for k, v in (("X", 2.0), ("Y", 3.0))}
    return {
        "study": RETEST,
        "purpose": PURPOSE,
        "s0": DS_ID["sha256"],
        "teacher": list(SOURCE_IP),
        "schedule": digest([asdict(s) for s in slots]),
        "mode": FIXED,
        "return_limits": RETURN_LIMITS,
        "physical": False,
        "conditions": conditions,
        "order": [planned(s, conditions) for s in slots],
        "code": "bc1bb825460e3d1352a625a9a2d057e37b49583d",
        "actors": dict(ACTORS),
        "design": DESIGN,
        "opening": PRIOR_OPEN,
        "prior_lock": PRIOR_LOCK,
        "template": None,
        "configs": {},
    }


def test_fixed_order_only_and_ordinary_schedule_preserved():
    """Reversing order preserves six distinct roles in each group."""
    lock = _comparison()
    validate_lock(lock)
    slots = schedule(lock)
    assert len(slots) == 24 and schedule({}) == plan() and len(plan()) == 336
    assert all(not s.learn and not s.sign and s.number == i for i, s in enumerate(slots, 1))
    assert all(item["cycle"]["probe"] == "none" and item["slot"] == "B" for item in lock["order"])
    for start in (0, 6):
        first = [s.version for s in slots[start : start + 6]]
        last = [s.version for s in slots[start + 12 : start + 18]]
        assert first == last[::-1]
        assert set(first) == {A, R, "A6", "R6", "T", "S0"}


@pytest.mark.parametrize(
    "field", ["actors", "order", "cycle", "template", "configs", "opening", "study", "design", "condition"]
)
def test_reject_retest_changes(field):
    """A different seed, intervention, order, version or goal cannot inherit the retest lock."""
    lock = _comparison()
    if field == "actors":
        lock[field][A] = lock[field]["A6"]
    elif field == "order":
        lock[field] = lock[field][:-1]
    elif field == "cycle":
        lock["order"][0]["cycle"]["probe"] = "hold"
    elif field == "template":
        lock[field] = {"ticks": 5}
    elif field == "configs":
        lock[field] = {"A": {"route": "A"}}
    elif field == "condition":
        lock["conditions"]["X"]["target_N"] = 3.0
    else:
        lock[field] = "other"
    with pytest.raises(ValueError):
        validate_lock(lock)


def test_no_candidate_fallback_or_cross_order(tmp_path):
    """A missing correction never selects the original parent, S0 or fixed I-P."""
    lock = _comparison()
    for slot in retest_plan():
        if slot.version == "T":
            assert select_actor(tmp_path, lock, slot) == (None, "T")
        else:
            with pytest.raises(ValueError):
                select_actor(tmp_path, lock, slot)
            with pytest.raises(ValueError):
                select_actor(tmp_path, lock, replace(slot, version="T"))
