"""Stage-seven B601 single-owner integration, with a deterministic local clock and memory receipts."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from examples.force_teacher.stage7.coordination import (
    BrainChunk,
    Coordinator,
    PerTickDeltaAdapter,
    PositionReference,
)
from examples.force_teacher.stage7.coordination_semantics import exported_intent
from lerobot.force_control.async_plan import PERIOD_NS, ArmReply, Attempt, Decision, Observation
from lerobot.force_student.task_condition import FeedbackAction, TaskCondition, TaskIntent
from lerobot.sensors.sensor import SensorSample

ARM = (0.0, -60.0, -75.0, 0.0, 0.0, 0.0)
START = 100_000_000
ATTEMPT = Attempt("move", 1, "g1", 1, "bottle")
TRUTH = TaskCondition("C0", 5.0)


def prediction(arm, condition=None, *, mode=None, grasp=None, release=None, producer="head-v1"):
    payload = TaskIntent(
        arm.attempt, arm.sequence, arm.plan_start_ns, producer, condition, mode, grasp, release
    ).to_payload()
    return TaskIntent.from_payload(payload)


def force(stamp, left=0.0, right=None, *, arrival=None, sequence=None):
    values = {"left.normal_force": left, "right.normal_force": left if right is None else right}
    return SensorSample(stamp, stamp if sequence is None else sequence, values, arrival)


class Feedback:
    def __init__(self):
        self.resets = 0
        self.observations = []
        self.predictions = []

    def reset(self):
        self.resets += 1

    def observe(self, context):
        self.observations.append(context)

    def predict(self, context):
        self.predictions.append(context)
        return 8.0


class Bench:
    def __init__(self, condition=TRUTH, **kwargs):
        self.model = Feedback()
        self.faults = []
        self.sends = []
        self.owner = Coordinator(self.model, on_fault=lambda *args: self.faults.append(args), **kwargs)
        assert self.owner.activate(ATTEMPT, condition, now_ns=START) == "activated"

    def send(self, arm, gripper, source):
        self.sends.append((arm, gripper, source))
        return True

    def register(self, seq, stamp, *, attempt=ATTEMPT):
        obs = Observation(attempt, seq, stamp, ARM)
        assert self.owner.observe(obs, stamp) == "registered"
        return ArmReply(attempt, seq, stamp, "source_delta", ((0.0,) * 6,) * 20)

    def tick(self, t, *, samples=None, q=-120.0, submit=None, **kwargs):
        return self.owner.tick(
            t,
            arm_deg=ARM,
            gripper_deg=q,
            tactile=(force(t),) if samples is None else samples,
            feedback_ns=kwargs.pop("feedback_ns", t),
            submit=submit or self.send,
            **kwargs,
        )

    def hold(self):
        reply = self.register(1, START)
        self.owner.offer(BrainChunk(reply, grasp=True), START)
        assert self.tick(START).source == "position_wait"
        t = START + PERIOD_NS
        assert self.tick(t, samples=(force(t - 1, 0.3),)).source == "contact_reset"
        return t


def test_position_reset_feedback_and_authorized_release_have_one_writer_per_tick():
    bench = Bench()
    first = bench.register(1, START)
    result = bench.owner.offer(BrainChunk(first, grasp=True, gripper_deg=(-118.0,) * 20), START)
    assert result == {"arm": "accepted", "grasp": "accepted", "position": "accepted"}
    assert bench.tick(START).gripper_deg == -118.0

    t = START + PERIOD_NS
    reset = bench.tick(t, q=-121.0, samples=(force(t - 1, 0.2),))
    assert (reset.source, reset.gripper_deg) == ("contact_reset", -121.0)
    assert not bench.model.predictions
    assert bench.tick(t + 1, samples=(force(t, 0.2),)).reason == "duplicate_tick"

    t += PERIOD_NS
    next_arm = bench.register(2, t)
    masked = bench.owner.offer(BrainChunk(next_arm, gripper_deg=(-160.0,) * 20), t)
    assert masked["position"] == "position_masked"
    held = bench.tick(t, q=-121.0, samples=(force(t, 0.25),))
    assert held.source == "force_feedback"
    assert held.gripper_deg == pytest.approx(-120.84)
    (context,) = bench.model.predictions
    assert [r.source for r in context.action_history] == ["position", "contact_reset"]
    assert context.gripper_deg == context.q_prev_sent_deg == -121.0
    assert context.dt_s == 0.02 and context.condition == TRUTH
    assert context.feedback_ns == t and context.close_sign == 1

    t += PERIOD_NS
    release = bench.register(3, t)
    outcome = bench.owner.offer(BrainChunk(release, release=True, gripper_deg=(-135.0,) * 20), t)
    assert outcome["release"] == outcome["position"] == "accepted"
    opened = bench.tick(t, q=held.gripper_deg, samples=(force(t, 0.3),))
    assert opened.source == "release" and opened.gripper_deg == pytest.approx(held.gripper_deg - 2.0)
    actual = bench.owner.action_history[-1]
    assert actual.delta_close_deg == pytest.approx(-2.0) and actual.decision_ns == t
    assert len(bench.sends) == 4 and len(bench.model.predictions) == 1
    assert [c.phase for c in bench.model.observations] == [
        "position",
        "contact_reset",
        "force_feedback",
        "release",
    ]


def test_a6_can_move_arm_and_needs_separate_scoped_position_reference():
    bench = Bench()
    first = bench.register(1, START)
    first = replace(first, arm_deg=((2.0, 0.0, 0.0, 0.0, 0.0, 0.0),) * 20)
    assert bench.owner.offer(BrainChunk(first, grasp=True), START)["arm"] == "accepted"
    initial = bench.tick(START)
    assert initial.source == "position_wait" and initial.gripper_deg == -120.0
    assert 0 < initial.arm_deg[0] < 2.0
    t = START + PERIOD_NS
    second = bench.register(2, t)
    assert bench.owner.offer(BrainChunk(second), t)["arm"] == "accepted"
    ref = PositionReference(ATTEMPT, 2, t, (-117.0,) * 20)
    assert bench.owner.offer_reference(ref, t) == "accepted"
    assert bench.tick(t).gripper_deg == -118.0
    t += PERIOD_NS
    malformed = replace(bench.register(3, t), arm_deg=((0.0,) * 7,))
    assert bench.owner.offer(BrainChunk(malformed), t)["arm"] == "invalid_plan"


def test_old_follow_references_do_not_open_an_airborne_grip():
    bench = Bench()
    t = bench.hold() + PERIOD_NS
    post = bench.register(2, t)
    assert bench.owner.offer(BrainChunk(post, release=True), t)["release"] == "accepted"
    old_ref = PositionReference(ATTEMPT, 1, START, (-190.0,) * 20)
    assert bench.owner.offer_reference(old_ref, t) == "position_masked"
    old_release = replace(old_ref, purpose="release")
    assert bench.owner.offer_reference(old_release, t) == "precontact_release_reference"
    assert bench.tick(t, samples=(force(t, 1.0),)).source == "force_feedback"
    t += PERIOD_NS
    closing_ref = PositionReference(ATTEMPT, 2, post.plan_start_ns, (-80.0,) * 20, purpose="release")
    assert bench.owner.offer_reference(closing_ref, t) == "accepted"
    assert bench.tick(t, samples=(force(t, 1.0),)).source == "force_feedback"
    assert [r[2] for r in bench.sends].count("release") == 0


def test_two_live_position_providers_fault_without_submitting_either():
    bench = Bench()
    first = bench.register(1, START)
    bench.owner.offer(BrainChunk(first, grasp=True, gripper_deg=(-118.0,) * 20), START)
    ref = PositionReference(ATTEMPT, 1, START, (-160.0,) * 20)
    assert bench.owner.offer_reference(ref, START) == "position_reference_conflict"
    assert not bench.tick(START).submitted
    assert not bench.sends and len(bench.faults) == 1


def test_late_grant_cannot_authorize_a_contact_that_happened_between_ticks():
    bench = Bench()
    first = bench.register(1, START)
    bench.owner.offer(BrainChunk(first), START)
    assert bench.tick(START).submitted
    t = START + PERIOD_NS
    second = bench.register(2, t - 5_000_000)
    assert bench.owner.offer(BrainChunk(second, grasp=True), t - 2_000_000)["grasp"] == "accepted"
    contact_before_grant = force(t - 4_000_000, 0.3, arrival=t - 1_000_000)
    contact_after_grant = force(t - 500_000, 0.5)
    result = bench.tick(t, samples=(contact_before_grant, contact_after_grant))
    assert result.reason == "contact_without_live_authorization_or_condition"
    assert len(bench.sends) == 1 and not bench.model.predictions


def test_revoke_blocks_grants_from_before_withdrawal_and_fault_never_opens():
    bench = Bench()
    old = bench.register(1, START)
    assert bench.owner.revoke("grasp", START + 1) == "revoked"
    assert bench.owner.offer(BrainChunk(old, grasp=True), START + 2)["grasp"] == "revoked"
    assert not bench.tick(START + PERIOD_NS, samples=(force(START + PERIOD_NS, 0.3),)).submitted
    assert not bench.sends
    reason, action, joints = bench.faults[0]
    assert reason == "contact_without_live_authorization_or_condition"
    assert action == "disable_selected" and "gripper" in joints and len(joints) == 7


@pytest.mark.parametrize(
    "event", ["link_disconnected", "unexpected_contact", "task_cancelled", "grasp_revoke"]
)
def test_abnormal_events_latch_the_cycle_and_delayed_release_cannot_open(event):
    bench = Bench()
    t = bench.hold() + PERIOD_NS
    pending = bench.register(2, t)
    if event == "grasp_revoke":
        bench.owner.revoke("grasp", t)
    else:
        bench.owner.fault(event, t)
    assert (
        bench.owner.offer(BrainChunk(pending, release=True, gripper_deg=(-250.0,) * 20), t)["arm"]
        == "wrong_attempt"
    )
    assert not bench.tick(t).submitted
    assert bench.owner.activate(ATTEMPT, TRUTH, now_ns=t) == "closed_attempt"
    assert not bench.tick(t + PERIOD_NS).submitted
    assert len(bench.sends) == 2 and len(bench.faults) == 1
    assert not bench.owner.action_history


def test_release_withdrawal_in_hold_keeps_feedback_and_rejects_the_old_grant():
    bench = Bench()
    t = bench.hold() + PERIOD_NS
    old = bench.register(2, t)
    assert bench.owner.revoke("release", t) == "revoked"
    assert (
        bench.owner.offer(BrainChunk(old, release=True, gripper_deg=(-145.0,) * 20), t)["release"]
        == "revoked"
    )
    assert bench.tick(t, samples=(force(t, 0.4),)).source == "force_feedback"


def test_wrong_scope_retimed_out_of_order_and_expired_chunks_do_not_replace_current_plan():
    bench = Bench()
    early = bench.register(1, START)
    t = START + PERIOD_NS
    good = bench.register(2, t)
    assert bench.owner.offer(BrainChunk(replace(good, plan_start_ns=t + 1)), t)["arm"] == "wrong_plan_clock"
    assert bench.owner.offer(BrainChunk(good), t)["arm"] == "accepted"
    assert bench.owner.offer(BrainChunk(early, grasp=True), t)["arm"] == "superseded"
    alien = replace(good, attempt=replace(ATTEMPT, object_id="toy"))
    assert bench.owner.offer(BrainChunk(alien, release=True), t)["arm"] == "wrong_attempt"
    assert bench.tick(t).submitted
    t += PERIOD_NS
    short = replace(bench.register(3, t), arm_deg=((0.0,) * 6,))
    assert bench.owner.offer(BrainChunk(short), t + PERIOD_NS)["arm"] == "expired"
    assert bench.tick(t + PERIOD_NS).submitted
    assert bench.owner.tracker.last_command == ARM


def test_plan_exhaustion_stops_and_newer_reply_does_not_restart_faulted_cycle():
    bench = Bench()
    reply = replace(bench.register(1, START), arm_deg=((0.0,) * 6,))
    bench.owner.offer(BrainChunk(reply), START)
    assert bench.tick(START).submitted
    assert bench.tick(START + PERIOD_NS).reason == "no_current_plan"
    assert not bench.tick(START + 2 * PERIOD_NS).submitted
    assert len(bench.sends) == 1


def test_task_retries_reorder_expiry_and_new_grasp_clear_hidden_tactile_action_histories():
    bench = Bench()
    t = bench.hold() + PERIOD_NS
    assert bench.owner.activate(ATTEMPT, TRUTH, now_ns=t) == "duplicate_task"
    assert len(bench.owner.action_history) == 2 and bench.model.resets == 1
    assert bench.owner.activate(ATTEMPT, TaskCondition("C0", 3.0), now_ns=t) == "task_version_conflict"
    new = replace(ATTEMPT, grasp="g2")
    assert bench.owner.activate(new, TRUTH, now_ns=t, cycle=1) == "activated"
    assert not bench.owner.action_history and bench.model.resets == 2
    assert bench.owner.activate(ATTEMPT, TRUTH, now_ns=t) == "superseded_task"
    assert (
        bench.owner.activate(replace(new, object_id="foam"), TRUTH, now_ns=t, cycle=2)
        == "task_revision_required"
    )
    reply = bench.register(1, t, attempt=new)
    assert bench.owner.offer(BrainChunk(replace(reply, attempt=ATTEMPT)), t)["arm"] == "wrong_attempt"
    bench.owner.offer(BrainChunk(reply), t)
    old_sample = force(t - 1, 8.0, arrival=t)
    assert bench.tick(t, samples=(old_sample, force(t))).submitted
    context = bench.model.observations[-1]
    assert context.action_history == () and context.tactile == (force(t),)
    final_task = replace(new, revision=2, object_id="foam", grasp="g3")
    far = t + 300_000_000
    assert bench.owner.activate(final_task, TRUTH, now_ns=far, issued_ns=t) == "expired_task"
    assert bench.owner.attempt == new
    assert bench.owner.activate(final_task, TRUTH, now_ns=far) == "activated"
    assert not bench.owner.action_history and bench.model.resets == 3


@pytest.mark.parametrize(
    ("samples", "delta", "reason"),
    [
        ((), 0, "missing_tactile"),
        ((force(START + 1),), 0, "missing_tactile"),
        ((force(START, arrival=START + 1),), 0, "missing_tactile"),
        ((force(START),), 60_000_000, "stale_tactile"),
        ((force(START, float("nan")),), 0, "invalid_tactile"),
        ((force(START + 1, 0.0, 16.0), force(START + 2)), 2, "right_force_hard_limit"),
        ((force(START + 1, 16.0, 0.0), force(START + 2)), 2, "left_force_hard_limit"),
        ((force(START + 1, 0.2), force(START + 2)), 2, "contact_cleared_before_handoff"),
    ],
)
def test_missing_late_invalid_transient_and_individual_hard_force_limits(samples, delta, reason):
    bench = Bench()
    bench.owner.offer(BrainChunk(bench.register(1, START), grasp=True), START)
    assert bench.tick(START + delta, samples=samples).reason == reason
    assert not bench.sends and len(bench.faults) == 1


def test_current_selection_and_raw_mask_preserve_grasp_scoped_native_samples():
    bench = Bench()
    bench.owner.offer(BrainChunk(bench.register(1, START)), START)
    t = START + PERIOD_NS
    invalid = SensorSample(t - 1, 2, {}, t - 1, is_valid=False, status="timeout", error="timeout")
    good = force(t - 2, sequence=1)
    late = force(t - 4, arrival=t, sequence=3)
    future = force(t + 1, sequence=4)
    bench.tick(t, samples=(good, invalid, late, future))
    context = bench.model.observations[-1]
    assert context.current_force.sequence == good.sequence
    assert context.tactile == (good, late)
    assert context.raw_tactile == (good, invalid, late)


@pytest.mark.parametrize(
    "condition",
    [TaskCondition("C1", 4.0), TaskCondition("C2", latent=(0.2, -0.7) * 4)],
)
def test_versioned_prediction_reaches_model_without_replacing_c0_or_injecting_a_scalar(condition):
    bench = Bench(condition=None)
    initial = bench.register(1, START)
    assert (
        bench.owner.offer(BrainChunk(initial, intent=prediction(initial, condition, grasp=1.0)), START)[
            "intent"
        ]
        == "accepted"
    )
    assert bench.tick(START).submitted
    t = START + PERIOD_NS
    assert bench.tick(t, samples=(force(t, 0.3),)).source == "contact_reset"
    t += PERIOD_NS
    repeated = bench.register(2, t)
    assert (
        bench.owner.offer(BrainChunk(repeated, intent=prediction(repeated, condition)), t)["intent"]
        == "accepted"
    )
    assert (
        bench.owner.offer(BrainChunk(initial, intent=prediction(initial, TaskCondition("C1", 3.0))), t)["arm"]
        == "superseded"
    )
    assert bench.tick(t, samples=(force(t, 0.3),)).source == "force_feedback"
    context = bench.model.predictions[-1]
    assert context.condition == condition
    assert bench.owner.activate(ATTEMPT, None, now_ns=t) == "duplicate_task"
    t += PERIOD_NS
    changed = bench.register(3, t)
    assert (
        bench.owner.offer(BrainChunk(changed, intent=prediction(changed, TaskCondition("C1", 6.0))), t)[
            "intent"
        ]
        == "condition_revision_required"
    )
    assert bench.tick(t, samples=(force(t, 0.3),)).source == "force_feedback"
    assert bench.owner.condition == condition


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "C2", "target_force_N": 5.0, "latent": [0.1] * 8},
        {"kind": "C2", "latent": [1.0] * 8, "contact_condition": "truth"},
        {"kind": "C1", "target_force_N": -1.0},
        {"kind": "C2", "latent": [float("inf")] * 8},
        {"kind": "C1"},
    ],
)
def test_condition_contract_rejects_truth_leaks_invalid_values_and_unknown_force(bad):
    bench = Bench()
    first = bench.register(1, START)
    payload = prediction(first, TRUTH).to_payload()
    payload["condition"] = bad
    with pytest.raises((ValueError, TypeError)):
        TaskIntent.from_payload(payload)
    large = prediction(first, TaskCondition("C1", 100.0), grasp=1.0)
    assert bench.owner.offer(BrainChunk(first, intent=large), START)["intent"] == "invalid_condition"
    assert (
        bench.owner.offer(BrainChunk(first, intent=prediction(first, TRUTH)), START)["intent"]
        == "truth_condition_on_prediction_channel"
    )
    assert bench.owner.condition == TRUTH and not bench.owner.action_history


def test_failed_reset_never_enables_gru_and_a_known_late_receipt_is_counted_as_sent():
    bench = Bench()
    first = bench.register(1, START)
    bench.owner.offer(BrainChunk(first, grasp=True), START)
    bench.tick(START)
    t = START + PERIOD_NS
    failed = bench.tick(t, samples=(force(t, 1.0),), submit=lambda *_: False)
    assert failed.reason == "send_failed_or_unknown" and not failed.submitted
    assert bench.owner.queue.phase == "closed" and not bench.model.predictions
    times = iter([START, START + PERIOD_NS])
    late = Bench(clock_ns=lambda: next(times))
    late.owner.offer(BrainChunk(late.register(1, START)), START)
    recorded = late.tick(START)
    assert recorded.submitted and recorded.reason == "expired_during_submit"
    assert len(late.sends) == len(late.faults) == 1 and not late.owner.action_history


def test_inference_cannot_submit_a_decision_after_its_original_local_deadline():
    bench = Bench(clock_ns=lambda: START + PERIOD_NS + 1)
    bench.owner.offer(BrainChunk(bench.register(1, START)), START)
    assert bench.tick(START).reason == "decision_expired"
    assert not bench.sends and len(bench.faults) == 1


def test_rearming_between_grid_points_accepts_each_real_slot_despite_wakeup_jitter():
    bench = Bench()
    bench.owner.fault("link_disconnected", START)
    attempt = replace(ATTEMPT, owner_epoch=2, grasp="g2")
    began = START + 5_500_000
    assert bench.owner.activate(attempt, TRUTH, now_ns=began) == "activated"
    bench.owner.offer(BrainChunk(bench.register(0, began, attempt=attempt)), began)
    first_due, next_due = START + PERIOD_NS, START + 2 * PERIOD_NS
    # Relative to activation both wakeups used to land in the same computed bin.
    assert bench.tick(first_due + 6_000_000, scheduled_ns=first_due).submitted
    assert bench.tick(first_due + 7_000_000, scheduled_ns=first_due).reason == "duplicate_tick"
    assert bench.tick(next_due - 1, scheduled_ns=next_due).reason == "future_scheduled_tick"
    assert bench.tick(next_due + 100_000, scheduled_ns=next_due).submitted
    assert (
        bench.tick(next_due + 2 * PERIOD_NS, scheduled_ns=next_due + PERIOD_NS).reason
        == "expired_scheduled_tick"
    )
    assert len(bench.sends) == 2 and not bench.owner.fault_reason


def test_no_new_grasp_can_take_over_pressure_already_present_after_a_cycle_change():
    bench = Bench()
    t = bench.hold() + PERIOD_NS
    attempt = replace(ATTEMPT, grasp="g2")
    assert bench.owner.activate(attempt, TRUTH, now_ns=t, cycle=1) == "activated"
    bench.owner.offer(BrainChunk(bench.register(0, t, attempt=attempt), grasp=True), t)
    assert (
        bench.tick(t + PERIOD_NS, samples=(force(t + 1, 2.0), force(t + PERIOD_NS, 2.0))).reason
        == "contact_without_observed_clear"
    )
    assert len(bench.sends) == 2


def test_local_measurement_cannot_bind_an_independently_identified_wrong_contact():
    bench = Bench()
    bench.owner.offer(BrainChunk(bench.register(0, START), grasp=True), START)
    assert bench.tick(START).submitted
    t = START + PERIOD_NS
    assert (
        bench.tick(t, samples=(force(t, 1.0),), observed_object="foam").reason == "unexpected_contact_object"
    )
    assert len(bench.sends) == 1


def test_degrees_per_action_adapter_integrates_once_for_10_20_and_30_ms():
    class DeltaModel(Feedback):
        def predict_delta_deg(self, context):
            self.predictions.append(context)
            return 0.4

    bench = Bench(condition=TaskCondition("C2", latent=(0.0,) * 8))
    model = DeltaModel()
    bench.owner.feedback = PerTickDeltaAdapter(model)
    t = bench.hold()
    previous = bench.sends[-1][1]
    times = (
        (t + 30_000_000, t + PERIOD_NS),
        (t + 40_000_000, t + 2 * PERIOD_NS),
        (t + 60_000_000, t + 3 * PERIOD_NS),
    )
    for wakeup, due in times:
        result = bench.tick(wakeup, q=previous, samples=(force(wakeup, 0.5),), scheduled_ns=due)
        assert result.source == "force_feedback" and result.gripper_deg == pytest.approx(previous + 0.4)
        previous = result.gripper_deg
    assert [c.dt_s for c in model.predictions] == pytest.approx([0.030, 0.010, 0.020])


def test_published_model_interface_rejects_a_wrong_latent_width():
    with pytest.raises(ValueError, match="eight"):
        TaskCondition("C2", latent=(0.0,) * 7)


def test_verified_standalone_grant_and_revocation_survive_a_bad_arm_update():
    bench = Bench()
    pure_arm = bench.register(1, START)
    assert bench.owner.offer(BrainChunk(pure_arm), START) == {"arm": "accepted"}
    assert bench.owner.offer_permission(Decision(ATTEMPT, 1, "grasp", True), START) == "accepted"
    assert bench.tick(START).submitted
    t = START + PERIOD_NS
    bad = replace(bench.register(2, t), arm_deg=((0.0,) * 7,))
    receipt = bench.owner.offer(BrainChunk(bad, grasp=False), t)
    assert receipt == {"arm": "invalid_plan", "grasp": "accepted"}
    assert bench.tick(t, samples=(force(t, 0.4),)).reason == "contact_without_live_authorization_or_condition"


def test_a_fresh_release_withdrawal_stops_remaining_open_slots_even_if_trajectory_is_malformed():
    bench = Bench()
    t = bench.hold() + PERIOD_NS
    release = bench.register(2, t)
    bench.owner.offer(BrainChunk(release, release=True, gripper_deg=(-160.0,) * 20), t)
    assert bench.tick(t, samples=(force(t, 0.2),)).source == "release"
    t += PERIOD_NS
    bad = replace(bench.register(3, t), arm_deg=((0.0,) * 7,))
    assert bench.owner.offer(BrainChunk(bad, release=False), t)["release"] == "release_revoked_after_handoff"
    assert not bench.tick(t).submitted and len(bench.sends) == 3


def test_20ms_scheduler_boundary_is_checked_at_submit_with_an_independent_arm_clock():
    bench = Bench(clock_ns=lambda: START + PERIOD_NS + 1)
    arm = bench.register(1, START + PERIOD_NS // 2)
    bench.owner.offer(BrainChunk(arm), arm.plan_start_ns)
    assert (
        bench.tick(START + PERIOD_NS - 1, scheduled_ns=START).reason == "scheduled_tick_expired_before_submit"
    )
    assert not bench.sends


def test_broken_feedback_reset_cannot_suppress_the_fault_dispatch_or_rearm():
    bench = Bench()

    def broken_reset():
        raise RuntimeError

    bench.model.reset = broken_reset
    assert bench.owner.fault("link_disconnected", START).reason == "link_disconnected"
    assert len(bench.faults) == 1 and bench.owner.feedback_reset_error == "RuntimeError"
    attempt = replace(ATTEMPT, owner_epoch=2)
    assert bench.owner.activate(attempt, TRUTH, now_ns=START + 1) == "feedback_reset_failed:RuntimeError"
    assert len(bench.faults) == 2 and not bench.tick(START + PERIOD_NS).submitted


def test_frozen_oracle_sample_reconstructs_the_actual_gripper_command_through_the_owner():
    sample_path = Path(__file__).resolve().parents[2] / "outputs/b601_algorithm_stage7/data/interface_c0.json"
    sample = json.loads(sample_path.read_bytes())
    intent = TaskIntent.from_payload(sample["intent"])
    observed = []

    class RecordedDelta(Feedback):
        def predict(self, context):
            observed.append(context)
            return FeedbackAction(sample["delta_close_deg"])

    owner = Coordinator(RecordedDelta())
    t = intent.source_ns
    prev, q = sample["previous_submitted_deg"], sample["current_measured_deg"]
    assert owner.activate(intent.attempt, intent.condition, now_ns=t - 2 * PERIOD_NS) == "activated"

    def step(now, seq, measured, pressure, *, pregrant=False, use_sample=False):
        obs = Observation(intent.attempt, seq, now, ARM)
        assert owner.observe(obs, now) == "registered"
        arm = ArmReply(intent.attempt, seq, now, "absolute", (ARM,) * 4)
        assert owner.offer(BrainChunk(arm), now)["arm"] == "accepted"
        if pregrant:
            assert owner.offer_permission(Decision(intent.attempt, seq, "grasp", True), now) == "accepted"
        if use_sample:
            assert owner.offer_intent(intent, now) == {"intent": "truth_condition_on_prediction_channel"}
            assert owner.offer_intent(intent, now, oracle=True) == {"intent": "accepted"}
        return owner.tick(
            now,
            arm_deg=ARM,
            gripper_deg=measured,
            feedback_ns=now,
            tactile=(force(now, *pressure),),
            submit=lambda *_: True,
        )

    # The example begins after handoff. Two synthetic setup ticks explicitly grant and reset this cycle.
    assert (
        step(t - 2 * PERIOD_NS, intent.sequence - 2, prev, (0.0, 0.0), pregrant=True).source
        == "position_wait"
    )
    assert step(t - PERIOD_NS, intent.sequence - 1, prev, (0.3, 0.3)).source == "contact_reset"
    feedback = step(t, intent.sequence, q, sample["current_tactile_N"], use_sample=True)
    assert feedback.source == "force_feedback" and feedback.submitted
    assert feedback.gripper_deg == pytest.approx(sample["submitted_deg"], abs=1e-10)
    (context,) = observed
    assert context.q_prev_sent_deg == prev and context.gripper_deg == q
    assert [r.gripper_deg for r in context.gripper_history] == [prev, prev, q]
    assert intent.grasp_probability is None and intent.release_probability is None


def test_mode_only_and_weak_grasp_do_not_authorize_takeover_or_release():
    bench = Bench(condition=None)
    first = bench.register(1, START)
    condition = TaskCondition("C1", 4.0)
    msg = prediction(first, condition, mode="force_feedback", grasp=0.49)
    assert bench.owner.offer(BrainChunk(first, intent=msg), START)["intent"] == "accepted"
    assert bench.tick(START).source == "position_wait"
    t = START + PERIOD_NS
    assert bench.tick(t, samples=(force(t, 1.0),)).reason == "contact_without_live_authorization_or_condition"
    holding = Bench()
    t = holding.hold() + PERIOD_NS
    second = holding.register(2, t)
    pos = prediction(second, mode="position_follow", grasp=0.01)
    holding.owner.offer(BrainChunk(second, gripper_deg=(-180.0,) * 20, intent=pos), t)
    assert holding.tick(t, samples=(force(t, 1.0),)).source == "force_feedback"


def test_invalid_scope_conflict_or_encoder_cannot_partially_update_condition_or_authority():
    bench = Bench(condition=None)
    a = bench.register(1, START)
    c2 = TaskCondition("C2", latent=(0.3,) * 8)
    msg = prediction(a, c2, mode="force_feedback", grasp=1.0, release=1.0)
    assert bench.owner.offer(BrainChunk(a, intent=msg), START)["intent"] == "conflicting_mode_or_permissions"
    assert bench.owner.condition is None and not bench.owner.queue.grasp_allowed(START)
    valid = prediction(a, c2, grasp=1.0)
    assert (
        bench.owner.offer(BrainChunk(a, intent=replace(valid, source_ns=START + 1)), START)["arm"]
        == "intent_source_mismatch"
    )
    assert bench.owner.offer(BrainChunk(a, grasp=True, intent=valid), START)["arm"] == "mixed_intent_fields"
    assert not bench.owner.queue.grasp_allowed(START) and bench.owner.latest_intent is None
    assert bench.owner.offer(BrainChunk(a, intent=valid), START)["intent"] == "accepted"
    assert bench.owner.offer_intent(valid, START)["intent"] == "duplicate_intent"
    assert (
        bench.owner.offer_intent(replace(valid, grasp_probability=0.0), START)["intent"]
        == "intent_sequence_conflict"
    )
    assert bench.owner.queue.grasp_allowed(START)
    t = START + PERIOD_NS
    b = bench.register(2, t)
    changed = TaskCondition("C2", latent=(0.6,) * 8)
    foreign = prediction(b, changed, grasp=0.0, producer="another-encoder")
    assert bench.owner.offer(BrainChunk(b, intent=foreign), t)["intent"] == "condition_producer_changed"
    assert bench.owner.condition == c2 and bench.owner.queue.grasp_allowed(t)
    update = prediction(b, changed, grasp=0.0)
    assert bench.owner.offer(BrainChunk(b, intent=update), t)["intent"] == "accepted"
    assert bench.owner.condition == changed and not bench.owner.queue.grasp_allowed(t)
    assert bench.owner.offer_intent(valid, t)["intent"] == "superseded"


def test_new_force_mode_cancels_pending_release_and_late_open_reference():
    bench = Bench()
    t = bench.hold() + PERIOD_NS
    a = bench.register(2, t)
    assert (
        bench.owner.offer(BrainChunk(a, intent=prediction(a, mode="position_follow", release=1.0)), t)[
            "release"
        ]
        == "accepted"
    )
    assert bench.tick(t, samples=(force(t, 1.0),)).source == "force_feedback"
    t += PERIOD_NS
    b = bench.register(3, t)
    assert (
        bench.owner.offer(BrainChunk(b, intent=prediction(b, mode="force_feedback")), t)["prior_release"]
        == "withdrawn_by_newer_mode"
    )
    ref = PositionReference(ATTEMPT, a.sequence, a.plan_start_ns, (-180.0,) * 20, purpose="release")
    assert bench.owner.offer_reference(ref, t) == "accepted"
    assert bench.tick(t, samples=(force(t, 1.0),)).source == "force_feedback"


def test_gripper_history_keeps_measurement_clocks_and_masks_without_inventing_new_readbacks():
    bench = Bench()
    bench.owner.offer(BrainChunk(bench.register(1, START), grasp=True), START)
    assert bench.tick(START).submitted
    t = START + PERIOD_NS
    assert bench.tick(t, gripper_feedback_ns=START, samples=(force(t, 0.2),)).source == "contact_reset"
    ctx = bench.model.observations[-1]
    assert not ctx.gripper_sample_is_new and ctx.feedback_ns == START
    assert [(r.timestamp_ns, r.is_valid) for r in ctx.gripper_history] == [(START, True)]
    t += PERIOD_NS
    assert (
        bench.tick(t, q=-121.0, gripper_feedback_ns=t - 2, samples=(force(t, 0.2),)).source
        == "force_feedback"
    )
    ctx = bench.model.observations[-1]
    assert ctx.gripper_sample_is_new and [r.gripper_deg for r in ctx.gripper_history] == [-120.0, -121.0]
    assert (
        bench.tick(
            t + PERIOD_NS, q=-119.0, gripper_feedback_ns=t - 2, samples=(force(t + PERIOD_NS, 0.2),)
        ).reason
        == "inconsistent_gripper_feedback"
    )
    assert not bench.owner.gripper_history
    next_scope = replace(ATTEMPT, grasp="new")
    assert bench.owner.activate(next_scope, TRUTH, now_ns=t + 2 * PERIOD_NS, cycle=1) == "activated"
    assert not bench.owner.gripper_history


def test_exported_c2_never_reads_an_explicit_or_true_force_and_preserves_absent_mode():
    row = dict(
        frame_index=12,
        source_ns=START,
        producer="prediction-v1",
        condition_valid=True,
        mode_valid=False,
        p_grasp=0.9,
        p_release=0.8,
        requested_mode="position_follow",
        **{f"z{i}": i * 0.2 for i in range(8)},
    )
    only_latent = exported_intent(row, ATTEMPT, "C2")
    row.update(target_force_N=7.0, c1_force_N=3.0, object_id="wrong")
    assert exported_intent(row, ATTEMPT, "C2") == only_latent
    assert only_latent.condition.target_force_N is None
    assert only_latent.mode is only_latent.grasp_probability is only_latent.release_probability is None


def test_bad_combined_arm_and_stale_separate_permissions_cannot_partially_bind_a_condition():
    bench = Bench(condition=None)
    first = bench.register(1, START)
    invalid_arm = replace(first, arm_deg=((0.0,) * 7,))
    message = prediction(first, TaskCondition("C1", 4.0), grasp=1.0)
    status = bench.owner.offer(BrainChunk(invalid_arm, intent=message), START)
    assert status == {"arm": "invalid_plan", "intent": "withheld_with_arm"}
    assert bench.owner.condition is None and not bench.owner.queue.grasp_allowed(START)
    t = START + PERIOD_NS
    bench.register(2, t)
    assert bench.owner.offer_permission(Decision(ATTEMPT, 2, "grasp", False), t) == "accepted"
    assert bench.owner.offer_intent(message, t)["intent"] == "permission_sequence_conflict"
    assert bench.owner.condition is None and bench.owner.latest_intent is None
