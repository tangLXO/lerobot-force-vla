"""Recorded-only stage-seven transport, native sampling and local timing checks."""

import threading
import time
from dataclasses import replace

import grpc
import numpy as np
import pytest

from examples.force_teacher.stage7.brain_service import (
    CAMERAS,
    CLOCK,
    METHOD,
    OPTIONS,
    BrainService,
    ScriptedBrain,
)
from examples.force_teacher.stage7.coordination import CoordinationLimits, TaskCondition
from examples.force_teacher.stage7.local_runtime import (
    LocalRuntime,
    MeasuredState,
    MemoryActuator,
    NativeTactileRing,
    ScriptedFeedback,
    ticks,
)
from examples.force_teacher.stage7.transport import AsyncBrainLink, Delivery, FaultInjection, Request, query
from lerobot.force_control.async_plan import PERIOD_NS, Attempt, Observation
from lerobot.force_student.task_condition import TaskCondition as SharedCondition, TaskIntent
from lerobot.sensors.sensor import SensorSample

SCOPE = Attempt("task", 1, "grasp1", 1, "bottle")
ARM = (0.0, -60.0, -75.0, 0.0, 0.0, 0.0)
GRIPPER = -120.0
PIXELS = {key: np.zeros((480, 640, 3), dtype=np.uint8) for key in CAMERAS}


def native(stamp, arrival, seq, value=0.0):
    return SensorSample(
        stamp, seq, {"left.normal_force": value, "right.normal_force": value}, arrival_timestamp_ns=arrival
    )


def test_native_ring_filters_both_clocks_and_isolates_grasps():
    ring = NativeTactileRing(0.1, max_samples=10)
    ring.activate(SCOPE, 100)
    assert ring.publish(SCOPE, native(120, 150, 1))
    assert ring.publish(SCOPE, native(115, 151, 3))
    assert ring.sequence_gaps == 1
    assert not ring.window(SCOPE, 149)
    assert [s.sequence for s in ring.window(SCOPE, 151)] == [1, 3]
    assert not ring.publish(SCOPE, native(115, 151, 3))
    assert ring.publish(SCOPE, native(170, 152, 4))
    assert len(ring.window(SCOPE, 152)) == 2
    for seq in range(5, 50):
        ring.publish(SCOPE, native(160, 160, seq))
    assert len(ring.window(SCOPE, 200)) <= 10 and ring.capacity_drops > 0
    next_scope = replace(SCOPE, grasp="grasp2")
    ring.activate(next_scope, 200)
    assert not ring.publish(SCOPE, native(220, 220, 50))
    assert not ring.publish(next_scope, native(180, 220, 51))
    assert not ring.window(next_scope, 250)


def test_ring_keeps_failed_acquisitions_with_their_mask_and_never_looks_back_before_window():
    ring = NativeTactileRing(0.01)
    ring.activate(SCOPE, 1)
    ring.publish(SCOPE, native(100, 110, 1))
    failed = SensorSample(
        120, 2, {}, arrival_timestamp_ns=122, is_valid=False, status="invalid", error="read"
    )
    assert ring.publish(SCOPE, failed)
    assert ring.window(SCOPE, 122)[-1] == failed
    assert not ring.window(SCOPE, 11_000_500)


def test_scheduler_drops_missed_periods_instead_of_submitting_a_burst():
    now = [10]

    def sleep(seconds):
        now[0] += round(seconds * 1e9)

    gen = ticks(10, 6, clock=lambda: now[0], sleep=sleep)
    assert next(gen) == (0, 10, 0)
    now[0] += 3 * PERIOD_NS + 2
    assert next(gen) == (3, 10 + 3 * PERIOD_NS, 2)
    assert next(gen) == (4, 10 + 4 * PERIOD_NS, 0)


def test_real_grpc_rejects_wrong_auth_and_returns_only_a6_shaped_arm_in_arm_only_mode():
    source = Observation(SCOPE, 1, CLOCK(), ARM)
    req = Request(source, GRIPPER, PIXELS, "Hold at 5 N")
    with (
        BrainService(ScriptedBrain(), "correct") as server,
        grpc.insecure_channel(f"127.0.0.1:{server.port}") as channel,
    ):
        rpc = channel.unary_unary(METHOD)
        with pytest.raises(grpc.RpcError) as exc:
            query(rpc, (("b601-auth", "incorrect"),), req, 2, "scripted")
        assert exc.value.code() == grpc.StatusCode.PERMISSION_DENIED
        accepted = query(rpc, (("b601-auth", "correct"),), req, 2, "scripted")
        result = accepted.chunk()
        assert result.arm.attempt == SCOPE and len(result.arm.arm_deg) == 50
        assert result.gripper_deg is None and result.grasp is None and result.release is None
        assert result.arm.arm_deg[0] == ARM
        with pytest.raises(ValueError, match="locally retained observation"):
            query(rpc, (("b601-auth", "correct"),), req, 2, "native_a6")


def test_nonblocking_network_deadline_leaves_control_thread_responsive():
    entered, unblock = threading.Event(), threading.Event()

    class Blocked(ScriptedBrain):
        def predict(self, meta, state, images):
            entered.set()
            unblock.wait(2)
            return super().predict(meta, state, images)

    with (
        BrainService(Blocked(), "t") as server,
        grpc.insecure_channel(f"127.0.0.1:{server.port}", options=OPTIONS) as ch,
    ):
        link = AsyncBrainLink(ch, "t", "scripted", workers=1, timeout_s=0.25)
        request = Request(Observation(SCOPE, 0, CLOCK(), ARM), GRIPPER, PIXELS, "hold")
        try:
            assert link.offer(request)
            assert entered.wait(1)
            assert not link.offer(request)
            deadline = time.monotonic() + 2
            seen = []
            while not seen and time.monotonic() < deadline:
                seen.extend(link.drain())
                time.sleep(0.005)
            assert [r.error for r in seen] == ["DEADLINE_EXCEEDED"]
        finally:
            unblock.set()
            link.close()


def test_closed_socket_and_reconnect_need_fresh_owner_epoch():
    token = "local-test"
    service = BrainService(ScriptedBrain(), token)
    service.server.start()
    port = service.port
    ch = grpc.insecure_channel(f"127.0.0.1:{port}", options=OPTIONS)
    link = AsyncBrainLink(ch, token, "scripted", timeout_s=0.4)
    actuator = MemoryActuator()
    runtime = LocalRuntime(link, ScriptedFeedback(), actuator, limits=CoordinationLimits.recorded_b601())
    scope = SCOPE

    def state():
        now = CLOCK()
        runtime.ring.publish(scope, native(now, now, now))
        return MeasuredState(ARM, GRIPPER, now)

    def wait_tick(predicate):
        stop = time.monotonic() + 2
        while time.monotonic() < stop:
            result = runtime.tick(state())
            if predicate(result):
                return result
            time.sleep(0.01)
        pytest.fail("Expected transition did not arrive")

    def ask():
        measured = state()
        assert runtime.request(
            measured, PIXELS, "hold", source_ns=measured.feedback_ns, mock_phase="position"
        )

    cond = TaskCondition("C0", 5.0)
    try:
        assert runtime.activate(scope, cond, now_ns=CLOCK()) == "activated"
        ask()
        wait_tick(lambda r: r.submitted)
        service.server.stop(0).wait(2)
        ask()
        wait_tick(lambda r: r.source == "fault")
        cmd_count = len(actuator.submissions)
        assert len(actuator.faults) == 1 and actuator.faults[0][2] == "disable_selected"
        with BrainService(ScriptedBrain(), token, port=port):
            grpc.channel_ready_future(ch).result(timeout=5)
            assert runtime.activate(scope, cond, now_ns=CLOCK()) == "closed_attempt"
            assert not runtime.tick(state()).submitted and len(actuator.submissions) == cmd_count
            scope = replace(scope, owner_epoch=2, grasp="after-link-recovery")
            assert runtime.activate(scope, cond, now_ns=CLOCK()) == "activated"
            ask()
            wait_tick(lambda r: r.submitted)
            assert all(cmd[-1] != "release" for cmd in actuator.submissions)
    finally:
        link.close()
        ch.close()
        service.server.stop(0).wait(2)


@pytest.mark.parametrize("kind", ["C1", "C2"])
def test_wire_condition_preserves_prediction_provenance(kind):
    source = Observation(SCOPE, 1, 100, ARM)
    condition = SharedCondition(kind, 3.0) if kind == "C1" else SharedCondition(kind, latent=(0.1,) * 8)
    intent = TaskIntent(SCOPE, 1, 100, "model/test", condition, "force_feedback", 1.0, None)
    packet = Delivery(
        source, {"arm_deg": [ARM], "representation": "absolute", "intent": intent.to_payload()}, {}
    )
    assert packet.chunk().intent == intent
    packet.response["intent"] = replace(intent, condition=SharedCondition("C0", 3.0)).to_payload()
    with pytest.raises(ValueError):
        packet.chunk()
    packet.response["intent"] = replace(intent, source_ns=99).to_payload()
    with pytest.raises(ValueError):
        packet.chunk()


def test_simulated_faults_are_bounded():
    with pytest.raises(ValueError):
        FaultInjection(copies=1000)


class HeldLink:
    def __init__(self, accept):
        self.accept = accept
        self.completed = []

    def offer(self, request, **kwargs):
        self.source = request.source
        return self.accept

    def drain(self):
        items, self.completed = self.completed, []
        return items


@pytest.mark.parametrize("case", ["pool_full", "late_first", "malformed"])
def test_first_request_starts_watchdog_and_invalid_or_late_reply_never_revives_grasp(case):
    link, actuator = HeldLink(case != "pool_full"), MemoryActuator()
    clock = [1_000_000_000]
    runtime = LocalRuntime(
        link,
        ScriptedFeedback(),
        actuator,
        limits=CoordinationLimits.recorded_b601(),
        clock=lambda: clock[0],
        link_timeout_s=0.05,
    )
    assert runtime.activate(SCOPE, TaskCondition("C0", 5.0), now_ns=clock[0]) == "activated"
    measured = MeasuredState(ARM, GRIPPER, clock[0])
    accepted = runtime.request(measured, PIXELS, "x", source_ns=clock[0])
    assert accepted == link.accept
    clock[0] += (5 if case == "malformed" else 60) * 1_000_000
    if case != "pool_full":
        response = {"arm_deg": [ARM] * 50, "representation": "absolute"}
        if case == "malformed":
            response["intent"] = []
        link.completed.append(Delivery(link.source, response, {"delivered_ns": clock[0]}))
    runtime.ring.publish(SCOPE, native(clock[0], clock[0], 1))
    result = runtime.tick(replace(measured, feedback_ns=clock[0]))
    assert result.reason == ("invalid_brain_reply" if case == "malformed" else "link_watchdog_timeout")
    assert not actuator.submissions and len(actuator.faults) == 1
