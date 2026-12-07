"""Scope, overlap and timing regressions for continuous VLA chunk consumption."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from examples.force_teacher.stage7.coordination import BrainChunk, CoordinationLimits, Coordinator
from examples.force_teacher.stage7.local_runtime import ScriptedFeedback
from examples.force_teacher.stage7.transport import Delivery
from examples.force_teacher.stage8 import continuous_school
from examples.force_teacher.stage8.adapters import AdapterObservation, MockDeltaAdapter
from examples.force_teacher.stage8.continuous import ContinuousChunks, commit_local_arm
from examples.force_teacher.stage8.continuous_faults import ARM, packet_faults
from examples.force_teacher.stage8.continuous_replay import Archived, run_trace
from examples.force_teacher.stage8.handover import HandoverCoordinator
from lerobot.force_control.async_plan import PERIOD_NS, ArmReply, AsyncExecution, Attempt, Observation
from lerobot.force_control.local_arm_plan import ArmFeedback, LocalArmTracker
from lerobot.force_student.task_condition import TaskCondition, TaskIntent

SCOPE = Attempt("hold", 1, "grasp", 0, "bottle")


def arm(seq, start, offset=0, slots=50):
    row = (ARM[0] + offset, *ARM[1:])
    return ArmReply(SCOPE, seq, start, "absolute", (row,) * slots)


def host():
    limits = CoordinationLimits.recorded_b601()
    queue = AsyncExecution(SCOPE, grant_age_ns=limits.command_ttl_ns, release_age_ns=limits.command_ttl_ns)
    tracker = LocalArmTracker(
        queue, limits.arm_profiles, feedback_age_ns=50_000_000, decision_age_ns=20_000_000, ttl_ns=200_000_000
    )
    return queue, tracker


def test_d2_keeps_prior_valid_slot_until_continuous_replacement_or_old_last_slot():
    queue, tracker = host()
    p = ContinuousChunks("D2", SCOPE)

    def register(seq, t, delta):
        obs = Observation(SCOPE, seq, t, ARM)
        p.sent(obs, t)
        queue.observe(obs, t)
        assert p.delivery(arm(seq, t, delta), t) == "staged"

    def advance(t):
        return p.advance(t, ArmFeedback(ARM, (t,) * 6, (t,) * 6), tracker, queue.offer_arm)[0]

    register(0, 1, 0)
    assert not p.wants_observation(1)
    assert advance(1) == "installed"
    register(1, 700_000_001, 6)
    assert advance(700_000_001) == "waiting_for_continuity"
    assert queue.arm_at(710_000_001).source.sequence == 0
    assert advance(980_000_001) == "installed"
    slot = queue.arm_at(980_000_001)
    assert slot.slot == 14 and slot.source.captured_ns == 700_000_001
    assert slot.within_age_and_slot(980_000_001, 200_000_000) is False


def test_d2_rejects_pose_conflict_without_discarding_safe_old_slots():
    q, tracker = host()
    p = ContinuousChunks("D2", SCOPE)
    for seq, t, delta in ((0, 0, 0), (1, 20_000_000, 50)):
        source = Observation(SCOPE, seq, t, ARM)
        q.observe(source, t)
        p.sent(source, t)
        p.delivery(arm(seq, t, delta), t)
        status, _ = p.advance(t, ArmFeedback(ARM, (t,) * 6, (t,) * 6), tracker, q.offer_arm)
    assert status == "guard_plan_pose_mismatch" and p.active.source.sequence == 0
    status, _ = p.advance(
        1_020_000_000, ArmFeedback(ARM, (1_020_000_000,) * 6, (3,) * 6), tracker, q.offer_arm
    )
    assert status == "expired_while_waiting" and p.active.slot(1_020_000_000) is None


@pytest.mark.parametrize(("mode", "want"), [("D0", False), ("D1", True), ("D2", True)])
def test_request_watermark_and_closed_epoch(mode, want):
    q, tracker = host()
    p = ContinuousChunks(mode, SCOPE)
    obs = Observation(SCOPE, 1, 0, ARM)
    q.observe(obs, 0)
    p.sent(obs, 0)
    p.delivery(arm(1, 0), 20_000_000)
    p.advance(20_000_000, ArmFeedback(ARM, (20_000_000,) * 6, (1,) * 6), tracker, q.offer_arm)
    assert p.wants_observation(700_000_000) == want
    p.reset(replace(SCOPE, revision=2))
    assert p.link_error(obs) == "previous_or_superseded_request" and p.active is None
    assert p.delivery(arm(1, 0), 800_000_000) == "wrong_attempt"
    p.cancel()
    assert not p.wants_observation(1_000_000_000)


def test_injected_packet_rejection_counts():
    assert packet_faults() == {
        "new": "staged",
        "duplicate": "duplicate",
        "out_of_order": "out_of_order",
        "expired": "expired",
        "prior_revision": "wrong_attempt",
    }


def test_adapter_source_clock_cannot_extend_permission_to_the_end_of_a_long_chunk():
    src = Observation(SCOPE, 1, 1_000_000, ARM)
    pixels = np.zeros((480, 640, 3), np.uint8)
    obs = AdapterObservation(
        source=src, gripper_deg=-150.0, images={"front": pixels, "wrist": pixels}, instruction="hold"
    )
    p = ContinuousChunks("D2", SCOPE)
    owner = HandoverCoordinator(ScriptedFeedback())
    assert owner.activate(SCOPE, None, now_ns=0) == "activated"
    owner.observe(src, src.captured_ns)
    p.sent(src, src.captured_ns)
    bundle = MockDeltaAdapter(slots=12, predicted_target_N=3.0).predict(obs)
    now = src.captured_ns + 220_000_000
    result = p.receive_adapter(bundle, now, owner)
    assert result["intent"] == "unknown_or_stale_source" and result["plan"] == "staged"
    assert not owner.queue.grasp_allowed(now)


def test_remote_slot_does_not_extend_an_overdue_local_tick():
    queue, tracker = host()
    planner = ContinuousChunks("D2", SCOPE)
    deadline, src, wakeup, commit = 100_000_000, 95_000_000, 116_000_000, 121_000_000
    o = Observation(SCOPE, 0, src, ARM)
    planner.sent(o, src)
    queue.observe(o, src)
    assert planner.delivery(arm(0, src), wakeup) == "staged"
    fb = ArmFeedback(ARM, (wakeup,) * 6, (0,) * 6)
    assert planner.advance(wakeup, fb, tracker, queue.offer_arm)[0] == "installed"
    command, _ = tracker.propose(wakeup, fb)
    assert command.slot.planned_ns == 115_000_000 and tracker.valid_for_submit(command, commit, fb)
    assert (
        commit_local_arm(tracker, command, fb, scheduled_ns=deadline, submit_ns=commit)
        == "outside_local_tick"
    )
    assert tracker.last_submit_ns is None


@pytest.mark.parametrize(("scheduled", "submit"), [(False, 10), (0, True), (1.0, 2), (1, None), (-3, 0)])
def test_local_commit_refuses_invalid_clock_before_touching_tracker(scheduled, submit):
    assert (
        commit_local_arm(None, None, None, scheduled_ns=scheduled, submit_ns=submit) == "outside_local_tick"
    )


def test_scoped_rpc_error_is_terminal_only_for_latest_request_still_in_flight():
    p = ContinuousChunks("D1", SCOPE)
    a, b = (Observation(SCOPE, i, i + 10, ARM) for i in (0, 1))
    p.sent(a, 10)
    p.sent(b, 11)
    assert p.link_error(a) == "previous_or_superseded_request" and p.inflight == {1}
    assert p.delivery(arm(1, 11), 12, request_source=b) == "staged"
    assert p.link_error(b) == "previous_or_superseded_request" and not p.closed
    c = Observation(SCOPE, 2, 13, ARM)
    p.sent(c, 13)
    assert p.link_error(replace(c, attempt=replace(SCOPE, owner_epoch=4))) == "previous_or_superseded_request"
    assert p.inflight == {2} and p.link_error(c) == "link_failed" and p.closed
    assert p.link_error(c) == "previous_or_superseded_request"


def test_bad_return_clock_recovers_without_releasing_a_different_pending_request():
    p = ContinuousChunks("D2", SCOPE)
    first = Observation(SCOPE, 0, 100, ARM)
    p.sent(first, 100)
    assert p.delivery(arm(0, 101), 105) == "unknown_or_retimed_source"
    assert p.wants_observation(105)
    second, third = (Observation(SCOPE, i, 100 + i * 10, ARM) for i in (1, 2))
    p.sent(second, 110)
    p.sent(third, 120)
    # Worker for request 1 echoed the metadata of request 2. Request 2 remains pending.
    assert p.delivery(arm(2, 120), 125, request_source=second) == "unknown_or_retimed_source"
    assert p.inflight == {2}
    assert p.delivery(arm(999, 300), 130) == "unknown_or_retimed_source" and p.inflight == {2}
    assert not p.wants_observation(120 + 50 * PERIOD_NS - 1)
    assert p.wants_observation(120 + 50 * PERIOD_NS)
    assert p.inflight == {2} and p.link_error(third) == "link_failed" and p.closed


def test_expired_pending_rpc_error_is_superseded_only_after_replacement_is_actually_sent():
    p = ContinuousChunks("D1", SCOPE)
    old = Observation(SCOPE, 0, 10, ARM)
    p.sent(old, 10)
    replacement_ns = old.captured_ns + 50 * PERIOD_NS
    assert p.wants_observation(replacement_ns) and p.inflight == {0}
    fresh = Observation(SCOPE, 1, replacement_ns, ARM)
    p.sent(fresh, replacement_ns)
    assert p.inflight == {1}
    assert p.link_error(old) == "previous_or_superseded_request" and not p.closed
    assert p.delivery(arm(1, replacement_ns), replacement_ns + 1, request_source=fresh) == "staged"
    assert p.link_error(fresh) == "previous_or_superseded_request" and not p.closed


def test_horizon_makes_retry_eligible_but_busy_worker_keeps_original_rpc_attributable():
    p = ContinuousChunks("D1", SCOPE)
    src = Observation(SCOPE, 0, 10, ARM)
    p.sent(src, 10)
    for elapsed in range(1_000_000_000, 2_000_000_001, PERIOD_NS):
        # The sole worker is busy, so an accepted send is never recorded.
        assert p.wants_observation(10 + elapsed) and p.inflight == {0}
    assert p.link_error(src) == "link_failed" and p.closed
    assert not p.wants_observation(10 + 2_020_000_000)


@pytest.mark.parametrize(("echo_ns", "status"), [(10, "expired"), (11, "unknown_or_retimed_source")])
def test_identified_terminal_reply_after_horizon_resolves_pending_even_when_rejected(echo_ns, status):
    p = ContinuousChunks("D1", SCOPE)
    src = Observation(SCOPE, 0, 10, ARM)
    p.sent(src, 10)
    now = src.captured_ns + 50 * PERIOD_NS
    assert p.wants_observation(now) and p.inflight == {0}
    assert p.delivery(arm(0, echo_ns), now, request_source=src) == status
    assert not p.inflight and p.link_error(src) == "previous_or_superseded_request" and not p.closed


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        ((True, 0.0, 0.0, 0.0, 0.0, 0.0),),
        ((np.bool_(True), 0.0, 0.0, 0.0, 0.0, 0.0),),
        (("0", 0.0, 0.0, 0.0, 0.0, 0.0),),
        ((float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0),),
        ((float("inf"), 0.0, 0.0, 0.0, 0.0, 0.0),),
        (13,),
        (),
        "123456",
        ({"x": 0, "y": 1, "z": 2, "a": 3, "b": 4, "c": 5},),
        ({0, 1, 2, 3, 4, 5},),
    ],
)
def test_invalid_arm_arrays_neither_replace_a_plan_nor_grant_a_fused_permission(invalid):
    p = ContinuousChunks("D2", SCOPE)
    owner = Coordinator(ScriptedFeedback())
    owner.activate(SCOPE, TaskCondition("C0", 3.0), now_ns=0)
    for i in (0, 1):
        src = Observation(SCOPE, i, i + 5, ARM)
        p.sent(src, i + 5)
        owner.observe(src, i + 5)
    assert p.delivery(arm(0, 5), 7) == "staged"
    bad = replace(arm(1, 6), arm_deg=invalid)
    intent = TaskIntent(SCOPE, 1, 6, "mock", None, "force_feedback", 1.0, None)
    assert p.receive_chunk(BrainChunk(bad, intent=intent), 7, owner) == {"plan": "invalid_plan"}
    assert p.staged.source.sequence == 0 and not owner.queue.grasp_allowed(7) and not p.inflight


@pytest.mark.parametrize("values", [(True,), ("1.0",), (1.0, 1.0)])
def test_malformed_gripper_reference_cannot_install_or_authorize_a_fused_action(values):
    p = ContinuousChunks("D1", SCOPE)
    owner = Coordinator(ScriptedFeedback())
    owner.activate(SCOPE, TaskCondition("C0", 3.0), now_ns=0)
    src = Observation(SCOPE, 2, 10, ARM)
    p.sent(src, 10)
    owner.observe(src, 10)
    intent = TaskIntent(SCOPE, 2, 10, "semantic", None, "force_feedback", 1.0, None)
    assert p.receive_chunk(BrainChunk(arm(2, 10, slots=1), gripper_deg=values, intent=intent), 11, owner) == {
        "plan": "invalid_position_reference"
    }
    assert p.staged is None and p.wants_observation(11) and not owner.queue.grasp_allowed(11)


def test_arm_and_semantic_order_are_independent_but_newer_denial_cannot_be_undone():
    p = ContinuousChunks("D2", SCOPE)
    owner = Coordinator(ScriptedFeedback())
    owner.activate(SCOPE, TaskCondition("C0", 3.0), now_ns=0)
    for i in (1, 2, 3):
        o = Observation(SCOPE, i, i * 10, ARM)
        p.sent(o, i * 10)
        owner.observe(o, i * 10)
    assert p.receive_chunk(BrainChunk(arm(2, 20)), 31, owner) == {"plan": "staged"}
    early = BrainChunk(
        arm(1, 10), intent=TaskIntent(SCOPE, 1, 10, "semantic", None, "force_feedback", 1.0, None)
    )
    assert p.receive_chunk(early, 32, owner) == {
        "plan": "out_of_order",
        "intent": "accepted",
        "grasp": "accepted",
    }
    assert owner.queue.grasp_allowed(32)
    deny = BrainChunk(
        arm(3, 30), intent=TaskIntent(SCOPE, 3, 30, "semantic", None, "position_follow", 0.0, None)
    )
    assert p.receive_chunk(deny, 33, owner)["grasp"] == "accepted"
    assert p.receive_chunk(early, 34, owner)["intent"] == "superseded"
    assert not owner.queue.grasp_allowed(34)


def test_replay_delay_starts_at_original_sensor_time_and_software_commit_records_both_clocks():
    limits = CoordinationLimits.recorded_b601()
    origin = 1_000_000_000
    frames = []
    for i in range(7):
        t = origin + i * PERIOD_NS
        joints = [
            {
                "name": j["name"],
                "position_deg": q,
                "receive_timestamp_ns": t,
                "receive_sequence": i,
                "is_valid": True,
            }
            for j, q in zip(limits.arm_profiles, ARM, strict=True)
        ]
        frames.append({"decision_anchor_ns": t, "frame_index": i, "joint_feedback": joints})
    entry = {"task": "audit", "episode_uid": "g", "object_id": "obj", "run_uid": "r"}
    packets = [Archived(0, origin, ARM, (ARM,) * 10, 21_000_000, True)]
    result = run_trace(entry, frames, limits, packets, "D1", "archived_joint_rpc")
    (req,) = result["requests"]
    (reply,) = result["receipts"]
    assert req["issued_ns"] == origin + 5_000_000 and req["modeled_arrival_ns"] == origin + 21_000_000
    assert reply["consumed_ns"] == origin + 25_000_000
    commits = [r for r in result["ticks"] if r["submitted"]]
    assert commits and all(
        r["scheduled_ns"] <= r["submit_ns"] < r["scheduled_ns"] + PERIOD_NS
        and r["candidate_slot_start_ns"] <= r["submit_ns"] < r["candidate_slot_start_ns"] + PERIOD_NS
        and r["candidate_source_ns"] == origin
        for r in commits
    )
    damaged = replace(packets[0], absolute=((True, *ARM[1:]),))
    malformed = run_trace(entry, frames, limits, [damaged], "D1", "archived_joint_rpc")
    assert malformed["receipts"][0]["packet"] == "invalid_plan"
    assert malformed["receipts"][0]["permission"] is None
    with pytest.raises(ValueError, match="causal source-to-receipt"):
        run_trace(entry, frames, limits, [replace(packets[0], latency=-1)], "D1", "archived_joint_rpc")


@pytest.mark.parametrize("cross_deadline", [False, True])
def test_live_completion_path_keeps_scoped_errors_and_local_submit_deadline(monkeypatch, cross_deadline):
    limits = CoordinationLimits.recorded_b601()
    count = 5
    start = 1_000_000_000
    wall = [5_000_000_000]
    network = []
    during_tick = [-1, 0]

    def clock():
        if cross_deadline and during_tick[0] == 1:
            # Start, receipt and proposal at +16 ms; commit check and completion at +21 ms.
            during_tick[1] += 1
            return wall[0] + (16 if during_tick[1] <= 3 else 21) * 1_000_000
        return wall[0]

    def ticks(origin, n):
        for i in range(n):
            deadline = origin + i * PERIOD_NS
            wall[0] = deadline + (2_000_000 if cross_deadline and i == 2 else 0)
            during_tick[:] = (i, 0)
            yield i, deadline, 0

    class Link:
        def __init__(self, *args, **kwargs):
            self.requests = []
            self.poll = 0

        def offer(self, request):
            self.requests.append(request.source)
            return True

        def drain(self):
            self.poll += 1
            if self.poll == 2:
                s = self.requests[0]
                now = wall[0]
                d = Delivery(
                    s,
                    {"arm_deg": [ARM] * 6, "representation": "absolute"},
                    {"received_ns": now - 1, "rpc_ms": 0.001, "infer_ms": 0.0},
                )
            elif self.poll == 3:
                d = Delivery(self.requests[0], None, {}, "UNAVAILABLE")
            elif self.poll == 4:
                d = Delivery(self.requests[1], None, {}, "DEADLINE_EXCEEDED")
            else:
                return []
            network.append(d)
            return [d]

        def close(self):
            pass

    monkeypatch.setattr(continuous_school, "CLOCK", clock)
    monkeypatch.setattr(continuous_school, "ticks", ticks)
    monkeypatch.setattr(continuous_school, "AsyncBrainLink", Link)
    monkeypatch.setattr(continuous_school, "FrozenB2", lambda _: SimpleNamespace(observe=lambda _: None))
    entry = {"task": "scope", "object_id": "obj"}
    frames = []
    contexts = {}
    for i in range(count):
        ns = start + i * PERIOD_NS
        frames.append(
            {
                "decision_anchor_ns": ns,
                "frame_index": i,
                "state_deg": (*ARM, -120.0),
                "joint_feedback": [
                    {
                        "name": j["name"],
                        "position_deg": q,
                        "receive_timestamp_ns": ns,
                        "receive_sequence": i,
                        "is_valid": True,
                    }
                    for j, q in zip(limits.arm_profiles, ARM, strict=True)
                ],
            }
        )
        contexts[i + continuous_school.START] = (SimpleNamespace(phase="position"), False)
    result, _ = continuous_school.continuous_pass(
        None, [("b601-auth", "t")], "scripted", (entry, frames, limits, [{}] * count, contexts), "D1", 1
    )
    assert len(network) == 3
    assert [e["disposition"] for e in result["events"] if "link_error" in e] == [
        "previous_or_superseded_request",
        "link_failed",
    ]
    submitted = [t for t in result["ticks"] if t["submitted"]]
    if cross_deadline:
        assert result["summary"]["first_safety_stop"]["reason"] == "outside_local_tick"
        late = result["ticks"][1]
        assert late["submit_check_ns"] == late["scheduled_ns"] + 21_000_000
        assert (
            late["candidate_slot_start_ns"]
            <= late["submit_check_ns"]
            < late["candidate_slot_start_ns"] + PERIOD_NS
        )
        assert not submitted
        return
    assert result["summary"]["first_safety_stop"]["reason"] == "link_DEADLINE_EXCEEDED"
    assert len(submitted) == 2 and all(
        t["scheduled_ns"] <= t["submit_ns"] < t["scheduled_ns"] + PERIOD_NS for t in submitted
    )
    assert [t["submit_ns"] for t in result["ticks"][-2:]] == [None, None]


@pytest.mark.parametrize("existing", ["summary.json", "D0_1.json", "D1_2.npz"])
def test_live_output_refuses_existing_evidence_before_loading_or_connecting(monkeypatch, tmp_path, existing):
    receipt = tmp_path / existing
    receipt.write_bytes(b"preserve-this-receipt")
    monkeypatch.setattr(
        continuous_school, "clip", lambda: pytest.fail("existing output reached replay input")
    )
    with pytest.raises(FileExistsError, match="already exists"):
        continuous_school.run(job="unopened", output=tmp_path, wait=True)
    assert sorted(tmp_path.iterdir()) == [receipt] and receipt.read_bytes() == b"preserve-this-receipt"


def test_local_and_school_outputs_are_separate_and_preflight_does_not_reserve(monkeypatch, tmp_path):
    monkeypatch.setattr(continuous_school, "OUT", tmp_path)
    destinations = []

    def run_service(job, output, wait):
        with pytest.raises(FileExistsError), continuous_school._reserve_output(output):
            pytest.fail("simultaneous writers reached the same output")
        destinations.append((job, output.name))

    monkeypatch.setattr(continuous_school, "_run_service", run_service)
    continuous_school.run()
    continuous_school.run(job="simulation")
    assert destinations == [(None, "local_transport"), ("simulation", "live")]
    old = tmp_path / "live" / "summary.json"
    old.write_text("previous")
    loaded = []

    def clip():
        loaded.append(True)
        return None, [], None, [], []

    monkeypatch.setattr(continuous_school, "clip", clip)
    continuous_school.run(job="unopened", dry_preflight=True)
    assert loaded == [True] and list(old.parent.iterdir()) == [old]
