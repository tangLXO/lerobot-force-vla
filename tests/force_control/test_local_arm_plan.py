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
from lerobot.force_control.local_arm_plan import ArmFeedback, LocalArmTracker

T = PERIOD_NS
SCOPE = Attempt("bottle", 1, "g1", 0, "bottle")


def rig():
    q = AsyncExecution(SCOPE, grant_age_ns=10 * T, release_age_ns=10 * T)
    tr = LocalArmTracker(
        q,
        [{"minimum_deg": -90, "maximum_deg": 90}] * 6,
        feedback_age_ns=50_000_000,
        decision_age_ns=T,
        ttl_ns=10 * T,
    )
    return q, tr


def measurement(t, q=0.0, sequence=1):
    return ArmFeedback((q,) * 6, (t - 1_000_000,) * 6, (sequence,) * 6)


def plan(q, i, start, values):
    q.observe(Observation(SCOPE, i, start, (2.0,) * 6), start)
    return ArmReply(SCOPE, i, start, "source_delta", tuple((v,) * 6 for v in values))


def test_old_plan_new_local_measurement_and_no_late_reanchoring():
    queue, tr = rig()
    msg = plan(queue, 1, T, [0.5 * i for i in range(50)])
    now = 15 * T
    assert queue.offer_arm(msg, now) == "accepted"
    f = measurement(now, 7)
    cmd, status = tr.propose(now, f)
    assert status == "local_tracking" and cmd.slot.arm_deg == (9.0,) * 6
    assert cmd.slot.source.captured_ns == T and not cmd.slot.within_age_and_slot(now, 10 * T)
    assert cmd.positions == pytest.approx((7.32,) * 6)
    assert tr.valid_for_submit(cmd, now, f)
    assert not tr.valid_for_submit(cmd, now, measurement(now, 8))
    assert tr.finish(cmd, cmd.positions, now)
    # A duplicate sensor sequence with altered receive time cannot refresh feedback.
    assert tr.propose(now + T, measurement(now + T, 7, 1))[1] == "inconsistent_feedback"


def test_jump_on_replacement_is_bounded_and_an_old_packet_cannot_revert_it():
    q, tr = rig()
    first = plan(q, 0, T, [8.0] * 50)
    q.offer_arm(first, T)
    cmd, _ = tr.propose(T, measurement(T))
    assert tr.finish(cmd, cmd.positions, T)
    second = plan(q, 1, 2 * T, [-10.0] * 50)
    assert q.offer_arm(second, 2 * T) == "accepted"
    assert q.offer_arm(first, 2 * T) == "superseded"
    new, _ = tr.propose(2 * T, measurement(2 * T, 0, 2))
    assert new.max_raw_jump_deg > 9
    assert max(abs(a - b) for a, b in zip(cmd.positions, new.positions, strict=True)) <= 1.2 + 1e-8
    q.invalidate()
    assert not tr.valid_for_submit(new, 2 * T, new.feedback)
    assert not tr.finish(new, new.positions, 2 * T)


@pytest.mark.parametrize(
    "why",
    [
        "joint_range",
        "source_pose_mismatch",
        "plan_pose_mismatch",
        "invalid_or_old_feedback",
        "no_current_plan",
    ],
)
def test_no_command_on_pose_clock_or_supply_failure(why):
    q, tr = rig()
    m = plan(q, 0, T, [100 if why == "joint_range" else 25 if why == "plan_pose_mismatch" else 1] * 20)
    q.offer_arm(m, T)
    now = 22 * T if why == "no_current_plan" else 5 * T
    f = measurement(now, 42 if why == "source_pose_mismatch" else 0)
    if why == "invalid_or_old_feedback":
        f = replace(f, received_ns=(T,) * 6)
    assert tr.propose(now, f) == (None, why)


def test_revoke_or_change_revision_while_server_is_working():
    q, tr = rig()
    m = plan(q, 0, T, [1] * 50)
    q.revoke("grasp", 2 * T)
    assert q.offer_decision(Decision(SCOPE, 0, "grasp", True), 3 * T) == "revoked"
    changed = replace(SCOPE, revision=2)
    assert q.offer_arm(replace(m, attempt=changed), 3 * T) == "unknown_source"
    assert q.offer_arm(m, 3 * T) == "accepted"
    cmd, _ = tr.propose(3 * T, measurement(3 * T))
    q.invalidate()
    assert not tr.valid_for_submit(cmd, 3 * T, cmd.feedback)
    assert not q.contact(3 * T)


def test_positive_grant_received_after_physical_contact_cannot_backdate_entry():
    q, _ = rig()
    plan(q, 0, T, [1] * 50)
    assert q.offer_decision(Decision(SCOPE, 0, "grasp", True), 3 * T) == "accepted"
    assert not q.contact(4 * T, edge_ns=2 * T)


def test_unusable_replacement_keeps_only_original_valid_tail_and_rejects_late_intermediate():
    q, tr = rig()
    old = plan(q, 0, T, [0.0] * 8)
    assert q.offer_arm(old, T) == "accepted"
    intermediate = plan(q, 1, 2 * T, [0.0] * 50)
    bad = plan(q, 2, 3 * T, [45.0] * 50)
    assert (
        q.offer_arm(bad, 4 * T, check_replacement=tr.replacement_check(4 * T, measurement(4 * T)))
        == "plan_pose_mismatch"
    )
    assert q.offer_arm(intermediate, 4 * T) == "superseded"
    cmd, _ = tr.propose(4 * T, measurement(4 * T))
    assert cmd.slot.source.sequence == 0
    assert tr.propose(9 * T, measurement(9 * T))[1] == "no_current_plan"


def test_first_remote_slot_cannot_explain_away_arbitrary_source_posture_error():
    q, tr = rig()
    tr.source_reference = True
    m = plan(q, 0, T, [78.0] * 50)
    q.offer_arm(m, T)
    assert tr.propose(4 * T, measurement(4 * T))[1] == "source_reference_offset_outside_envelope"


def test_near_boundary_selection_preserves_feedback_and_respects_the_final_slot():
    queue, tracker = rig()
    reply = plan(queue, 1, T, [0, 1, 2])
    queue.offer_arm(reply, T)
    early = 2 * T - 50_000
    feedback = measurement(early)
    assert queue.next_boundary(early) == 2 * T
    old, _ = tracker.propose(early, feedback)
    assert old.slot.slot == 0 and not tracker.valid_for_submit(old, 2 * T, feedback)
    new, _ = tracker.propose(2 * T, feedback)
    assert new.slot.slot == 1 and new.slot.source == old.slot.source
    assert new.feedback.received_ns == old.feedback.received_ns
    assert tracker.valid_for_submit(new, 2 * T, feedback)
    assert queue.next_boundary(4 * T - 1) is None
    queue.invalidate()
    assert queue.next_boundary(4 * T) is None
