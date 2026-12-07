"""Only the new supported-release and physical-grasp revision boundaries."""

from dataclasses import replace

import pytest

from examples.force_teacher.stage7.coordination import BrainChunk, CoordinationLimits, PositionReference
from examples.force_teacher.stage7.local_runtime import MeasuredState, MemoryActuator
from examples.force_teacher.stage8.handover import HandoverCoordinator, HandoverRuntime
from examples.force_teacher.stage8.handover_replay import (
    ARM,
    ROOT,
    LoggedFeedback,
    grasp_plant,
    message,
    published,
    register,
    stamp,
)
from lerobot.force_control.async_plan import PERIOD_NS, ArmReply, Attempt, Decision
from lerobot.force_student.portable_feedback import (
    FORCE_DEFINITION,
    OpeningReference,
    PortableCondition,
    PortableTask,
    SupportEvidence,
)
from lerobot.force_student.task_condition import FeedbackAction, TaskCondition
from lerobot.sensors.sensor import SensorSample

T = 1_000_000_000
P = PERIOD_NS
SCOPE = Attempt("transfer", 0, "g1", 1, "bottle")
C0 = TaskCondition("C0", 3.0)
C1 = PortableCondition("C1", "numeric_predictor", 3.0, FORCE_DEFINITION)


def raw(t, n=0.3, sequence=None):
    return SensorSample(
        t, t if sequence is None else sequence, {"left.normal_force": n, "right.normal_force": n}, t
    )


class Rig:
    def __init__(self, q=-120.0, feedback=None, clock=None):
        self.measured = q
        self.model = feedback or LoggedFeedback()
        self.actuator = MemoryActuator()
        self.owner = HandoverCoordinator(self.model, clock_ns=clock, on_fault=self.actuator.on_fault)
        self.owner.activate(SCOPE, C0, now_ns=T)

    def tick(self, t, n=0.3):
        return self.owner.tick(
            t,
            scheduled_ns=t,
            arm_deg=ARM,
            gripper_deg=self.measured,
            feedback_ns=t,
            tactile=(raw(t, n),),
            submit=self.actuator.submit,
        )

    def hold(self):
        obs = register(self.owner, 0, T)
        self.owner.offer_portable(message(obs, intent="grasp", mode="position_follow", grasp=1.0), T)
        assert self.tick(T, 0.0).source == "position_wait"
        assert self.tick(T + P).source == "contact_reset"
        assert self.tick(T + 2 * P).source == "force_feedback"
        return T + 3 * P

    def prepare(
        self, t, *, seq=3, allow=1.0, intent="release", supported="supported", delta=-4.0, ttl=200_000_000
    ):
        obs = register(self.owner, seq, t)
        anchor = self.owner.source_anchor(obs)
        support = None if supported is None else SupportEvidence(stamp(obs, "table_sensor", ttl), supported)
        msg = message(obs, intent=intent, mode="position_follow", release=allow, support=support, ttl=ttl)
        receipt = self.owner.offer_portable(msg, t)
        if delta is not None:
            receipt["action"] = self.owner.offer_relative_open(
                stamp(obs, "open_provider", ttl),
                delta_close_deg=delta,
                anchor_submit_ns=anchor.now_ns,
                anchor_gripper_deg=anchor.gripper_deg,
                now_ns=t,
            )
        return obs, receipt


@pytest.mark.parametrize("omitted", ["intent", "permit", "support", "unsupported", "unknown", "action"])
def test_four_separate_release_requirements(omitted):
    rig = Rig()
    t = rig.hold()
    rig.prepare(
        t,
        intent=None if omitted == "intent" else "release",
        allow=None if omitted == "permit" else 1.0,
        supported=None
        if omitted == "support"
        else omitted
        if omitted in ("unsupported", "unknown")
        else "supported",
        delta=None if omitted == "action" else -4.0,
    )
    res = rig.tick(t)
    assert res.source == "force_feedback" and res.gripper_deg == -120.0
    assert len(rig.actuator.submissions) == 4
    assert not any(a[-1] == "release" for a in rig.actuator.submissions)


def test_gripper_closed_absolute_reference_waits_for_new_anchored_action_and_never_repeats_delta():
    rig = Rig()
    t = rig.hold()
    obs, _ = rig.prepare(t, delta=None)
    anchored = rig.owner.source_anchor(obs)
    bad = OpeningReference(stamp(obs, "VLA_absolute"), anchored.gripper_deg, -118.0, 1)
    assert rig.owner.offer_opening(bad, t) == "accepted"
    assert rig.tick(t).source == "force_feedback"
    assert rig.owner.last_release_gate["reason"] == "release_target_not_opening"
    t += P
    next_obs = register(rig.owner, 4, t)
    anchor = rig.owner.source_anchor(next_obs)
    assert (
        rig.owner.offer_relative_open(
            stamp(next_obs, "relative_open_model"),
            delta_close_deg=-4.0,
            anchor_submit_ns=anchor.now_ns,
            anchor_gripper_deg=anchor.gripper_deg,
            now_ns=t,
        )
        == "accepted"
    )
    sequence = [rig.tick(t + i * P).gripper_deg for i in range(4)]
    assert sequence == [-122.0, -124.0, -124.0, -124.0]
    assert [a[-1] for a in rig.actuator.submissions[-4:]] == [
        "release",
        "release",
        "release_wait",
        "release_wait",
    ]
    assert rig.model.reset_count == 2
    assert not any(r.source == "force_feedback" for r in rig.owner.action_history)
    assert rig.owner.condition is None and rig.model.contexts[-1].raw_tactile[0].timestamp_ns >= t


def test_absolute_target_can_change_direction_after_the_anchored_source_while_relative_uses_current_receipt_once():
    class OpeningFeedback(LoggedFeedback):
        def predict(self, ctx):
            return FeedbackAction(-1.5)

    r = Rig(feedback=OpeningFeedback())
    t = r.hold()
    old = register(r.owner, 3, t)
    anchor = r.owner.source_anchor(old)
    absref = OpeningReference(stamp(old, "original"), anchor.gripper_deg, anchor.gripper_deg - 1.0, 1)
    assert absref.opens_from(anchor.gripper_deg)
    assert r.owner.offer_opening(absref, t) == "accepted"
    assert r.tick(t).source == "force_feedback"
    assert not absref.opens_from(r.owner.action_history[-1].gripper_deg)
    t += P
    obs = register(r.owner, 4, t)
    current = r.owner.source_anchor(obs)
    evidence = SupportEvidence(stamp(obs, "observed_support"), "supported")
    r.owner.offer_portable(
        message(obs, intent="release", mode="position_follow", release=1.0, support=evidence), t
    )
    assert (
        r.owner.offer_opening(
            replace(absref, stamp=stamp(obs, "regenerated"), anchor_submitted_deg=current.gripper_deg), t
        )
        == "accepted"
    )
    assert r.tick(t).source == "force_feedback"
    before = r.owner.action_history[-1].gripper_deg
    t += P
    obs = register(r.owner, 5, t)
    anchor = r.owner.source_anchor(obs)
    assert (
        r.owner.offer_relative_open(
            stamp(obs, "relative"),
            delta_close_deg=-1.0,
            anchor_submit_ns=anchor.now_ns,
            anchor_gripper_deg=anchor.gripper_deg,
            now_ns=t,
        )
        == "accepted"
    )
    assert r.tick(t).gripper_deg == before - 1.0

    class ClosingFeedback(LoggedFeedback):
        def predict(self, ctx):
            return FeedbackAction(1.5)

    closing = Rig(feedback=ClosingFeedback())
    t = closing.hold()
    old, _ = closing.prepare(t, supported=None, delta=None)
    origin = closing.owner.source_anchor(old).gripper_deg
    crossed = OpeningReference(stamp(old, "original"), origin, origin + 0.5, 1)
    assert not crossed.opens_from(origin)
    assert closing.owner.offer_opening(crossed, t) == "accepted"
    assert closing.tick(t).gripper_deg > crossed.target_deg
    t += P
    new = register(closing.owner, 4, t)
    closing.owner.offer_support(SupportEvidence(stamp(new, "table"), "supported"), t)
    assert closing.tick(t).source == "force_feedback"
    gate = closing.owner.last_release_gate
    assert not gate["opening_at_source"] and gate["opening_at_consumption"]


def test_bottle_recorded_soft_open_limit_has_no_further_legal_opening_and_no_fallback():
    r = Rig(q=-270.0)
    t = r.hold()
    r.prepare(t)
    assert r.tick(t).source == "force_feedback"
    assert r.owner.last_release_gate["reason"] == "release_target_outside_working_range"
    assert all(x[2] == -270.0 for x in r.actuator.submissions)


def test_relative_action_resolves_only_once_after_support_arrives_and_feedback_has_moved():
    class OpeningFeedback(LoggedFeedback):
        def predict(self, context):
            return FeedbackAction(-1.0)

    rig = Rig(feedback=OpeningFeedback())
    t = rig.hold()
    obs, receipt = rig.prepare(t, supported=None, delta=-3.0)
    original = rig.owner.source_anchor(obs).gripper_deg
    assert receipt["action"] == "accepted"
    held = rig.tick(t)
    assert held.source == "force_feedback" and held.gripper_deg == original - 1.0
    t += P
    current = register(rig.owner, 4, t)
    assert (
        rig.owner.offer_support(SupportEvidence(stamp(current, "table_sensor"), "supported"), t) == "accepted"
    )
    assert rig.tick(t).gripper_deg == held.gripper_deg - 2.0
    assert rig.owner.last_release_gate["source_anchor_deg"] == original
    assert rig.owner.last_release_gate["goal_deg"] == held.gripper_deg - 3.0
    assert rig.tick(t + P).gripper_deg == held.gripper_deg - 3.0


def test_same_revision_cannot_change_the_condition_producer_without_changing_its_origin_label():
    owner = HandoverCoordinator(LoggedFeedback())
    owner.activate(SCOPE, None, now_ns=T)
    obs = register(owner, 0, T)
    assert owner.offer_portable(message(obs, condition=C1), T)["intent"] == "accepted"
    t = T + P
    obs = register(owner, 1, t)
    msg = message(obs, condition=C1, grasp=1.0)
    switched = replace(msg, stamp=replace(msg.stamp, producer="different_model"))
    assert owner.offer_portable(switched, t)["intent"] == "condition_revision_required"
    assert not owner.queue.grasp_allowed(t)


def test_pending_pre_release_source_cannot_rearm_a_grasp_or_restart_opening():
    r = Rig()
    t = r.hold()
    obs, _ = r.prepare(t)
    pending = register(r.owner, obs.sequence + 1, t + 1)
    anchor = r.owner.source_anchor(pending)
    first = r.tick(t + 2)
    assert first.source == "release" and first.submitted
    assert r.owner.condition is None and r.owner.queue.phase == "released"
    late = message(pending, intent="release", mode="position_follow", release=1.0, condition=C1)
    assert r.owner.offer_portable(late, t + 3)["intent"] == "pre_release_source"
    assert (
        r.owner.offer_permission(
            Decision(SCOPE, pending.sequence, "release", True), t + 3, producer="late_grant"
        )
        == "pre_release_source"
    )
    assert (
        r.owner.offer_relative_open(
            stamp(pending, "late_planner"),
            delta_close_deg=-9,
            anchor_submit_ns=anchor.now_ns,
            anchor_gripper_deg=anchor.gripper_deg,
            now_ns=t + 3,
        )
        == "pre_release_source"
    )
    assert r.owner.condition is None
    final = [r.tick(t + 2 + i * P) for i in (1, 2, 3)]
    assert [row.source for row in final] == ["release", "release_wait", "release_wait"]
    assert final[-1].gripper_deg == -124.0
    new = register(r.owner, pending.sequence + 1, t + 4 * P)
    fresh = message(new, intent="release", mode="position_follow", release=1.0, condition=C1)
    assert r.owner.offer_portable(fresh, t + 4 * P)["intent"] == "accepted"
    assert r.owner.condition is None
    newest = register(r.owner, new.sequence + 1, t + 5 * P)
    newer_hold = message(newest, intent="hold", mode="force_feedback", condition=C1)
    r.owner.offer_portable(newer_hold, t + 5 * P)
    assert r.owner.fault_reason == "force_mode_requested_after_release"
    assert not r.tick(t + 6 * P).submitted and r.owner.condition is None


def test_support_loss_after_the_first_opening_stops_the_remaining_stroke():
    r = Rig()
    t = r.hold()
    r.prepare(t)
    assert r.tick(t).source == "release"
    before = len(r.actuator.submissions)
    t += P
    obs = register(r.owner, 4, t)
    neg = SupportEvidence(stamp(obs, "table_sensor"), "unsupported")
    assert r.owner.offer_support(neg, t) == "support_lost_during_release"
    assert not r.tick(t).submitted and len(r.actuator.submissions) == before


def test_late_preopening_grip_does_not_revoke_a_newer_stroke():
    rig = Rig()
    t = rig.hold()
    obs, _ = rig.prepare(t)
    pending = register(rig.owner, obs.sequence + 1, t + 1)
    packet = PortableTask.from_gate(
        stamp(pending, "old_prediction"),
        subtask_ref="carry",
        gripper_intent="GRIP",
        target_force_N=3.0,
        target_valid=True,
        grasp_probability=None,
        release_probability=0.0,
        origin="semantic_head",
    )
    assert rig.tick(t + 2).source == "release"
    assert rig.owner.offer_portable(packet, t + 3) == {"intent": "pre_release_source"}
    assert rig.tick(t + 2 + P).source == "release"


def test_stale_reference_wrong_anchor_and_unscoped_old_position_cannot_open():
    r = Rig()
    t = r.hold()
    obs, _ = r.prepare(t, delta=None)
    anchor = r.owner.source_anchor(obs)
    assert (
        r.owner.offer_relative_open(
            stamp(obs, "model"),
            delta_close_deg=-4.0,
            anchor_submit_ns=anchor.now_ns,
            anchor_gripper_deg=anchor.gripper_deg + 1,
            now_ns=t,
        )
        == "unknown_release_anchor"
    )
    assert (
        r.owner.offer_reference(PositionReference(SCOPE, obs.sequence, t, (-250.0,) * 8, "release"), t)
        == "release_source_and_anchor_required"
    )
    expired = stamp(obs, "model", 1)
    assert (
        r.owner.offer_relative_open(
            expired,
            delta_close_deg=-2.0,
            anchor_submit_ns=anchor.now_ns,
            anchor_gripper_deg=anchor.gripper_deg,
            now_ns=t + 2,
        )
        == "unknown_or_stale_opening_source"
    )
    assert r.tick(t + P).source == "force_feedback"


def test_local_deadline_inside_support_metadata_is_still_checked_before_callback():
    clock = [T]
    r = Rig(clock=lambda: clock[0])
    obs = register(r.owner, 0, T)
    r.owner.offer_portable(message(obs, intent="grasp", mode="position_follow", grasp=1.0), T)
    r.tick(T, 0.0)
    clock[0] = T + P
    r.tick(T + P)
    t = T + 2 * P
    clock[0] = t
    obs, _ = r.prepare(t, ttl=1_000_000)
    clock[0] = t + 2_000_000
    result = r.tick(t)
    assert not result.submitted and result.reason == "position_reference_expired_before_submit"
    assert len(r.actuator.submissions) == 2


def test_target_update_preserves_contact_measurement_and_submissions_and_invalidates_old_plan_and_permissions():
    r = Rig()
    t = r.hold()
    old, _ = r.prepare(t)
    old_actions = tuple(r.owner.action_history)
    old_positions = tuple(r.owner.gripper_history)
    new = replace(SCOPE, revision=1)
    update = message(old, intent="update_target", condition=C1)
    update = replace(update, stamp=replace(update.stamp, attempt=new))
    assert r.owner.update_target(update, now_ns=t) == "target_updated"
    assert r.owner.queue.phase == "hold" and r.owner.queue.arm_at(t) is None
    assert tuple(r.owner.action_history) == old_actions and tuple(r.owner.gripper_history) == old_positions
    assert r.owner.condition == C1 and r.owner._support is None and r.owner._action is None
    assert r.owner.update_target(update, now_ns=t) == "duplicate_target_update"
    assert (
        r.owner.offer(BrainChunk(ArmReply(old.attempt, old.sequence, t, "absolute", (ARM,) * 10)), t)["arm"]
        == "wrong_attempt"
    )
    assert (
        r.owner.offer_permission(Decision(SCOPE, old.sequence, "release", True), t, producer="old")
        == "wrong_attempt"
    )
    assert r.tick(t).reason == "waiting_for_arm"
    t += P
    register(r.owner, 0, t)
    assert r.tick(t).source == "force_feedback"
    ctx = r.model.contexts[-1]
    assert ctx.condition.target_force_N == 3.0 and ctx.action_history == old_actions
    assert [s.source for s in ctx.action_history].count("contact_reset") == 1
    assert (
        r.owner.activate(replace(new, revision=2, object_id="foam"), C0, now_ns=t) == "new_grasp_id_required"
    )
    assert (
        r.owner.activate(replace(new, revision=2, grasp="g2", object_id="foam"), C0, now_ns=t) == "activated"
    )
    assert not r.owner.action_history and not r.owner.gripper_history and r.owner.queue.phase == "approach"


def test_retarget_timeout_does_not_continue_old_arm_or_restore_its_grant():
    r = Rig()
    t = r.hold()
    old = register(r.owner, 1, t)
    update = message(old, intent="update_target", condition=C1)
    update = replace(update, stamp=replace(update.stamp, attempt=replace(SCOPE, revision=1)))
    assert r.owner.update_target(update, now_ns=t) == "target_updated"
    assert r.tick(t + 11 * P).reason == "revised_arm_plan_timeout"
    assert r.owner.condition is r.owner.condition_producer is None
    assert len(r.actuator.submissions) == 3


@pytest.mark.parametrize("reason", ["cancel", "link_disconnected"])
def test_cancellation_and_disconnect_cannot_be_reversed_by_old_queued_release(reason):
    r = Rig()
    t = r.hold()
    old, _ = r.prepare(t)
    if reason == "cancel":
        newer = register(r.owner, 4, t + 1)
        assert r.owner.offer_portable(message(newer, intent="cancel"), t + 1)["intent"] == "task_cancelled"
    else:
        r.owner.fault(reason, t)
    assert r.owner.condition is r.owner.condition_producer is None
    assert (
        r.owner.offer_portable(message(old, intent="release", mode="position_follow", release=1.0), t + 2)[
            "intent"
        ]
        == "wrong_attempt"
    )
    assert not r.tick(t + P).submitted and len(r.actuator.faults) == 1
    assert r.owner.activate(SCOPE, C0, now_ns=t + P) == "closed_attempt"
    fresh = replace(SCOPE, owner_epoch=2, grasp="new")
    assert r.owner.activate(fresh, C0, now_ns=t + 2 * P) == "activated"
    assert r.owner.queue.phase == "approach" and not r.owner.action_history


def test_expired_condition_is_cleared_on_fault_and_old_receipt_remains_readable():
    r = Rig()
    fresh = replace(SCOPE, owner_epoch=2, grasp="regrasp")
    assert r.owner.activate(fresh, None, now_ns=T) == "activated"
    obs = register(r.owner, 0, T)
    old = message(obs, intent="grasp", mode="position_follow", grasp=1.0, condition=C1, ttl=P + 1)
    assert r.owner.offer_portable(old, T)["intent"] == "accepted"
    assert r.tick(T, 0.0).submitted
    assert r.tick(T + P).source == "contact_reset"
    assert r.tick(T + 2 * P).reason == "task_condition_expired"
    assert r.owner.queue.phase == "closed" and r.owner.condition is r.owner.condition_producer is None
    assert not r.tick(T + 3 * P).submitted and old.condition == C1
    assert r.owner.offer_portable(old, T + 3 * P)["intent"] == "wrong_attempt"


def test_feedback_that_overruns_deadline_does_not_submit_or_switch_to_open():
    clock = [T]

    class Slow(LoggedFeedback):
        def predict(self, c):
            clock[0] += P + 1
            return FeedbackAction(0.2)

    r = Rig(feedback=Slow(), clock=lambda: clock[0])
    obs = register(r.owner, 0, T)
    r.owner.offer_portable(message(obs, intent="grasp", mode="position_follow", grasp=1.0), T)
    assert r.tick(T, 0.0).submitted
    clock[0] = T + P
    assert r.tick(T + P).source == "contact_reset"
    clock[0] = T + 2 * P
    result = r.tick(T + 2 * P)
    assert not result.submitted and result.reason == "decision_expired" and len(r.actuator.submissions) == 2


def test_tactile_runtime_retargets_physical_ring_but_rejects_old_task_messages_and_resets_faulted_history():
    class Link:
        def drain(self):
            return []

    now = [T]
    runtime = HandoverRuntime(
        Link(),
        LoggedFeedback(),
        MemoryActuator(),
        limits=CoordinationLimits.recorded_b601(),
        clock=lambda: now[0],
    )
    runtime.activate(SCOPE, C0, now_ns=T)
    obs = register(runtime.owner, 0, T)
    runtime.owner.offer_portable(message(obs, intent="grasp", mode="position_follow", grasp=1.0), T)
    for k in range(3):
        now[0] = T + k * P
        runtime.ring.publish(SCOPE, raw(now[0], 0.3 if k else 0.0))
        assert runtime.tick(MeasuredState(ARM, -120.0, now[0]), scheduled_ns=now[0]).submitted
    now[0] += P
    t = now[0]
    old = register(runtime.owner, 1, t)
    new = replace(SCOPE, revision=1)
    update = message(old, intent="update_target", condition=C1)
    update = replace(update, stamp=replace(update.stamp, attempt=new))
    assert runtime.update_target(update, now_ns=t) == "target_updated"
    assert runtime.ring.publish(SCOPE, raw(t - 1)) and len(runtime.ring.window(new, t)) == 4
    assert runtime.owner.observe(replace(old, sequence=2), t) == "wrong_attempt"
    runtime.owner.fault("link_disconnected", t)
    assert not runtime.tick(MeasuredState(ARM, -120.0, t), scheduled_ns=t).submitted
    assert not runtime.ring.window(new, t)


def test_shared_published_examples_and_two_action_dependent_release_representations():
    results = published(ROOT / "outputs/b601_stage8_algorithm/portable")
    assert [r["source"] for r in results] == ["position_wait", "position_wait", "release"]
    assert results[-1]["target_deg"] == -25.0 and results[-1]["gate"]["support_producer"] == "fixture_support"
    for kind in ("relative", "absolute"):
        sim = grasp_plant(kind)
        assert sim["fault"] is None
        assert sim["source_counts"]["contact_reset"] == 1 and sim["source_counts"]["release"] == 2
        opened = [r for r in sim["ticks"] if r["source"] == "release"]
        assert opened[1]["receipt"]["simulated_q_deg"] != opened[0]["receipt"]["simulated_q_deg"]
        assert any(r["gate"] and r["gate"]["reason"] == "release_target_not_opening" for r in sim["ticks"])
        assert any(r["status"].get("revision") == "target_updated" for r in sim["ticks"])
