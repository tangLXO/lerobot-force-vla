from dataclasses import replace

import pytest

from lerobot.force_control.async_plan import (
    PERIOD_NS,
    ArmReply,
    AsyncExecution,
    Attempt,
    Decision,
    Observation,
)
from lerobot.force_control.demonstration import JOINT_NAMES
from lerobot.force_control.owner import OwnerService
from tests.force_control import test_hybrid as hybrid_tests

ATTEMPT = Attempt("place", 4, "grasp-2", 5, "bottle")
TTL = 200_000_000


def execution():
    return AsyncExecution(ATTEMPT, grant_age_ns=TTL, release_age_ns=TTL)


def observe(q, seq, stamp, angle=10):
    source = Observation(ATTEMPT, seq, stamp, (angle,) * 6)
    q.observe(source, stamp)
    return source


def plan(source):
    return ArmReply(
        source.attempt,
        source.sequence,
        source.captured_ns,
        "source_delta",
        tuple((float(k),) * 6 for k in range(50)),
    )


def decision(source, channel, allowed=True):
    return Decision(source.attempt, source.sequence, channel, allowed)


def test_late_arm_uses_original_anchor_at_real_slot_and_preserves_owner_age():
    q = execution()
    old = observe(q, 1, 100, angle=5)
    observe(q, 2, 200, angle=80)
    now = 100 + TTL
    assert q.offer_arm(plan(old), now) == "accepted"
    slot = q.arm_at(now)
    assert slot.arm_deg == (15,) * 6
    assert (slot.source, slot.slot, slot.planned_ns) == (old, 10, now)
    assert q.arm_admissible(slot, now, TTL)
    assert q.arm_at(now) is None
    assert q.arm_at(now + 1) == slot  # Intent can persist across ticks, with its original age.
    assert not q.arm_admissible(slot, now + 1, TTL)
    stale = q.arm_at(now + 3 * PERIOD_NS)
    assert stale.slot == 13 and not q.arm_admissible(stale, now + 3 * PERIOD_NS, TTL)
    assert q.arm_at(100 + 50 * PERIOD_NS) is None


@pytest.mark.parametrize(
    "field,value",
    [("task", "other"), ("revision", 3), ("grasp", "old"), ("owner_epoch", 1), ("object_id", "plush")],
)
def test_wrong_identity_cannot_replace_plan_or_authorize(field, value):
    q = execution()
    src = observe(q, 1, 0)
    stale_scope = replace(ATTEMPT, **{field: value})
    assert q.offer_arm(replace(plan(src), attempt=stale_scope), 1) == "unknown_source"
    assert q.offer_decision(replace(decision(src, "grasp"), attempt=stale_scope), 1) == "unknown_source"
    assert q.arm_at(2) is None


def test_reordered_duplicate_malformed_or_expired_packet_does_not_clear_current_plan():
    q = execution()
    first = observe(q, 1, 0)
    second = observe(q, 2, PERIOD_NS, angle=3)
    third = observe(q, 3, PERIOD_NS + 1)
    assert q.offer_arm(plan(second), 2 * PERIOD_NS) == "accepted"
    for bad in (plan(first), plan(second)):
        assert q.offer_arm(bad, 2 * PERIOD_NS) == "superseded"
    assert q.offer_arm(replace(plan(third), plan_start_ns=0), 2 * PERIOD_NS) == "wrong_plan_clock"
    for bad in ((), ((1,) * 7,), ((float("nan"),) * 6,)):
        assert q.offer_arm(replace(plan(third), arm_deg=bad), 2 * PERIOD_NS) == "invalid_plan"
    assert q.offer_arm(replace(plan(third), arm_deg=((0,) * 6,)), 3 * PERIOD_NS) == "expired"
    assert q.arm_at(3 * PERIOD_NS).arm_deg == (5,) * 6
    q.invalidate()
    assert q.arm_at(4 * PERIOD_NS) is None
    assert q.offer_arm(plan(third), 4 * PERIOD_NS) == "unknown_source"


def test_separate_one_shot_grant_and_current_release_and_withdrawal():
    q = execution()
    grant = observe(q, 0, 0)
    assert q.offer_decision(decision(grant, "release"), 10) == "wrong_phase"
    assert q.offer_decision(decision(grant, "grasp"), 20) == "accepted"
    assert q.offer_arm(plan(grant), 20) == "accepted"
    assert q.contact(30) and q.phase == "reset_pending"
    q.reset_result(submitted=True)
    assert q.phase == "hold"
    assert q.offer_decision(decision(grant, "release"), 30) == "wrong_phase"
    release = observe(q, 2, 40)
    deny = observe(q, 3, 50)
    assert q.offer_decision(decision(release, "release"), 60) == "accepted"
    assert q.offer_decision(decision(deny, "release", False), 61) == "accepted"
    assert q.offer_decision(decision(release, "release"), 62) == "superseded"
    assert not q.take_release(63)
    old = observe(q, 4, 100)
    assert q.offer_decision(decision(old, "release"), 101 + TTL) == "expired"
    assert not q.take_release(101 + TTL)
    fresh = observe(q, 5, 102 + TTL)
    assert q.offer_decision(decision(fresh, "release"), 103 + TTL) == "accepted"
    assert q.take_release(104 + TTL)
    assert not q.take_release(105 + TTL)
    assert q.arm_at(106 + TTL) is not None


@pytest.mark.parametrize(
    "intervention", ["withdraw", "expiry", "wrong_object", "late", "cancel", "reset_fault"]
)
def test_grant_rejected_or_revoked_at_contact(intervention):
    q = execution()
    src = observe(q, 1, 10)
    assert q.offer_decision(decision(src, "grasp"), 20) == "accepted"
    now = 50
    if intervention == "withdraw":
        newer = observe(q, 2, 30)
        assert q.offer_decision(decision(newer, "grasp", False), 40) == "accepted"
        assert q.offer_decision(decision(src, "grasp"), 41) == "superseded"
    elif intervention == "expiry":
        now = TTL + 11
    elif intervention == "late":
        now = 20
    elif intervention == "cancel":
        q.invalidate()
    accepted = q.contact(now, observed_object="plush" if intervention == "wrong_object" else None)
    if intervention == "reset_fault":
        assert accepted
        q.reset_result(submitted=False)
    else:
        assert not accepted
    assert q.phase == "closed"
    assert not q.contact(now + 1)


def test_release_must_still_be_current_at_consumption_and_cannot_survive_owner_switch():
    q = execution()
    first = observe(q, 1, 0)
    q.offer_decision(decision(first, "grasp"), 1)
    assert q.contact(2)
    q.reset_result(submitted=True)
    second = observe(q, 2, 3)
    assert q.offer_decision(decision(second, "release"), 4) == "accepted"
    assert not q.take_release(4 + TTL)
    third = observe(q, 3, 5 + TTL)
    q.offer_decision(decision(third, "release"), 6 + TTL)
    q.invalidate()
    assert not q.take_release(7 + TTL)


def test_rejects_future_source_and_backwards_owner_clock():
    q = execution()
    src = Observation(ATTEMPT, 0, 10, (0,) * 6)
    with pytest.raises(ValueError, match="Invalid source"):
        q.observe(src, 9)
    q.observe(src, 10)
    with pytest.raises(ValueError, match="increase"):
        q.observe(src, 11)
    with pytest.raises(ValueError, match="backwards"):
        q.arm_at(10)


def test_in_flight_allow_cannot_reverse_local_withdrawal_and_retained_arm_dies_on_cancel():
    q = execution()
    s = observe(q, 1, 0)
    q.offer_arm(plan(s), 1)
    old_slot = q.arm_at(2)
    assert q.arm_admissible(old_slot, 3, TTL)
    q.revoke("grasp", 4)
    assert q.offer_decision(decision(s, "grasp"), 5) == "revoked"
    fresh = observe(q, 2, 6)
    assert q.offer_decision(decision(fresh, "grasp"), 7) == "accepted"
    assert q.contact(8)
    q.reset_result(submitted=True)
    before_withdrawal = observe(q, 3, 9)
    q.revoke("release", 10)
    assert q.offer_decision(decision(before_withdrawal, "release"), 11) == "revoked"
    assert not q.take_release(12)
    q.invalidate()
    assert not q.arm_admissible(old_slot, 13, TTL)


@pytest.mark.parametrize("gap,expected", [(TTL, True), (TTL + 1, False)])
def test_grant_renewal_on_contact_tick_preserves_only_unbroken_prior_permission(gap, expected):
    q = execution()
    old = observe(q, 1, 0)
    q.offer_decision(decision(old, "grasp"), 1)
    repeated = observe(q, 2, gap)
    q.offer_decision(decision(repeated, "grasp"), gap)
    assert q.contact(gap) is expected


def test_same_tick_denial_supersedes_active_grant_before_contact():
    q = execution()
    old = observe(q, 1, 0)
    q.offer_decision(decision(old, "grasp"), 1)
    new = observe(q, 2, 5)
    q.offer_decision(decision(new, "grasp", False), 5)
    assert not q.contact(5)


@pytest.fixture
def rig(request):
    yield from hybrid_tests.rig.__wrapped__(request)


@pytest.mark.parametrize("rig", [JOINT_NAMES], indirect=True)
def test_fake_owner_combines_only_arm_axes_and_its_local_gripper_with_original_age(rig):
    runtime, _, _, clock = rig
    owner = OwnerService(runtime)
    runtime.post("arm", version=0, epoch=runtime.epoch)
    hybrid_tests.tick(rig)
    scope = replace(ATTEMPT, owner_epoch=runtime.epoch)
    q = AsyncExecution(scope, grant_age_ns=TTL, release_age_ns=TTL)
    source = Observation(scope, 1, clock(), (0.0,) * 6)
    q.observe(source, clock())
    arm = replace(plan(source), arm_deg=((0.05,) * 6,) * 50)
    assert q.offer_arm(arm, clock()) == "accepted"
    slot = q.arm_at(clock())
    assert q.arm_admissible(slot, clock(), round(runtime.config.command_ttl_ms * 1e6))
    goals = dict(zip([f"{k}.pos" for k in JOINT_NAMES[:-1]], slot.arm_deg, strict=True))
    owner.submit_arm_intent(
        goals,
        epoch=scope.owner_epoch,
        captured_ns=source.captured_ns,
        metadata={"source": "policy", "plan_slot": slot.slot},
    )
    runtime.post("start", version=1, epoch=runtime.epoch, value={"mode": "position", "position_deg": 0.2})
    row = hybrid_tests.tick(rig)
    assert row["arm_command_timestamp_ns"] == source.captured_ns
    assert row["phase"] == "POSITION_HOLD" and row["send_status"] == "submitted"
    assert row["arm_intent"] == goals and row["gripper_action_source"] != "policy"
    assert set(row["submitted_action"]) == {*goals, "gripper.pos"}
    for _ in range(10):
        row = hybrid_tests.tick(rig)
    assert row["phase"] == "FAULT" and "arm_intent_ttl_expired" in row["failure_reason"]
