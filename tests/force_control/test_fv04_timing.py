"""The real Owner wait loop services the guarded last interval on a controllable clock."""

from types import SimpleNamespace

import pytest

from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.fake_hardware import FakeGripper, FakePlant
from lerobot.force_control.runtime import ForceRuntime
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_student.fv04_online import SingleTarget, SupportedWindow
from tests.force_control.hardware_helpers import ManualSensor, MemoryTrace
from tests.force_control.test_runtime import Clock, track


def target(end, reserve=10_000_000):
    ctl = SingleTarget()
    ctl.context = SimpleNamespace(
        supported=SupportedWindow(
            3_000_000_000, 0.1, 8.0, "0" * 64, approach_ns=6_000_000_000, last_slot_min_ns=reserve
        )
    )
    ctl.context.stamp = SimpleNamespace(valid_until_ns=end + 100_000_000)
    ctl.permission = ctl.consumed = SimpleNamespace(allowed=True)
    ctl.first_touch = (end - 3_000_000_000, end - 3_000_000_001, 1)
    ctl.end_ns = ctl.deadline_ns = end
    ctl.accepted_feedback = 148
    ctl.aligned = end - 2_990_000_000
    return ctl


def test_no_delay_in_ordinary_or_ungranted_conditions():
    t = target(100_000_000)
    assert t.terminal_boundary(90_000_000, 70_000_000) is None
    assert t.terminal_boundary(98_504_000, 80_000_000) == 100_000_000
    assert t.terminal_watch["available_ns"] == 1_496_000
    assert target(100_000_000, 0).terminal_boundary(98_504_000, 80_000_000) is None
    for key, value in (
        ("first_touch", None),
        ("ended", True),
        ("accepted_feedback", 0),
        ("opening", True),
        ("deadline_ns", 90_000_000),
    ):
        ctl = target(100_000_000)
        setattr(ctl, key, value)
        assert ctl.terminal_boundary(98_504_000, 80_000_000) is None
    for invalid in (-1, True, 10_000_001):
        with pytest.raises(ValueError):
            target(100_000_000, invalid)


def test_q07_short_slot_is_watched_without_an_extra_submission():
    end = 334867456557400
    entry = 334867451278100
    assert target(end, 5_000_000).terminal_boundary(entry, entry) is None
    controller = target(end)
    assert controller.terminal_boundary(entry, entry) == end
    assert controller.terminal_watch["available_ns"] == 5_279_300
    assert controller.terminal_watch["accepted_before"] == 148
    assert target(end).terminal_boundary(end - 10_000_000, end - 11_000_000) is None


@pytest.mark.parametrize(
    "case",
    [
        "normal",
        "late_wake",
        "late_wake_peak",
        "manual",
        "peak",
        "loss",
        "invalid",
        "recorder",
        "revoked",
        "stale",
        "final_peak",
        "final_revoke",
    ],
)
def test_last_interval_is_observed_and_stoppable(monkeypatch, case):
    clock = Clock()
    plant = FakePlant(response_time_s=0)
    sensor = ManualSensor(plant)
    device = FakeGripper(plant, clock=clock)
    tr = MemoryTrace()
    rt = ForceRuntime(
        device,
        sensor,
        ForceTeacher(TeacherConfig.fake(), close_sign=1),
        SafetySupervisor(SafetyConfig.fake(), close_sign=1),
        tr,
        clock=clock,
    )
    rt.open()
    try:
        track((rt, device, sensor, tr, clock))
        end = clock() + 21_496_000
        origin = rt.last_sent
        ctl = target(end, 5_000_000 if case.startswith("late_wake") else 10_000_000)
        rt._fv04 = ctl

        def live(t):
            if case == "revoked" and t >= end - 1_496_000:
                raise ValueError("test_withdrawal")

        ctl.guard_live = live

        def wait(seconds):
            clock.advance(seconds)
            late = clock() >= end - 1_496_000
            if case == "stale" and late:
                rt.latest_row = {
                    **rt.latest_row,
                    "feedback_received_ns": clock()
                    - round(rt.safety.config.joint_feedback_max_age_ms * 1e6)
                    - 1,
                }
            if case == "final_revoke" and clock() >= end:
                ctl.permission = SimpleNamespace(allowed=False)
            if case == "manual" and late:
                rt.request_stop("operator")
            if case == "recorder" and late:
                tr.failed = True
            value = 1.0
            if (case in ("peak", "late_wake_peak") and late) or (case == "final_peak" and clock() >= end):
                value = 1.0e3
            if case == "loss" and late:
                value = 0.05
            good = not (case == "invalid" and late)
            sensor._publish_sample(
                {"left.normal_force": value, "right.normal_force": 1.0 if value >= 1.0 else value}
                if good
                else {},
                clock(),
                arrival_timestamp_ns=clock(),
                is_valid=good,
                status="ok" if good else "invalid",
                error=None if good else "fixture failure",
            )

        monkeypatch.setattr("lerobot.force_control.runtime.time.sleep", wait)
        if case.startswith("late_wake"):
            # V14. Planned entry left >=5 ms. Wake-up and service ate the final margin.
            assert rt.wait_for_next_tick(end - 5_200_000) is None
            clock.advance(0.0003214)
            assert end - clock() == 4_878_600
            step = rt.tick()
            assert step["fv04_terminal_watch"]["available_ns"] == 4_878_600
        else:
            step = rt.wait_for_next_tick(end - 1_496_000)
        assert step["phase"] == "FAULT" and step["communication_only"] and step["send_status"] == "none"
        assert step["q_sent_deg"] is None and rt.last_sent == origin
        assert step["fv04_terminal_watch"]["accepted_before"] == 148
        if case in ("normal", "late_wake"):
            assert clock() == end and "fv04_supported_window_end" in step["failure_reason"]
            seen = len(tr.rows)
            count = rt.tick_id
            for k in range(1, 4):
                # A posted stop is still set. Waiting must not create a stream of duplicate FAULTs.
                due = end + k * 20_000_000
                assert rt.wait_for_next_tick(due) is None
                assert clock() == due and rt.tick_id == count and len(tr.rows) == seen
        else:
            assert "fv04_supported_window_end" not in step["failure_reason"]
            if case.startswith("final_"):
                assert clock() == end and step["fv04_terminal_watch"]["terminal_error"]
            else:
                assert clock() < end
            if case in ("peak", "late_wake_peak", "loss", "invalid", "final_peak"):
                assert step["fv04_first_native_failure"]["stage"] == "feedback"
            if case == "manual":
                assert "operator" in step["failure_reason"]
    finally:
        rt.close()


def test_unnamed_manual_stop_precedes_later_horizon():
    import threading

    owner = SimpleNamespace(_stop=threading.Event(), _priority_stop_reason=None, _fv04=None)
    ForceRuntime.request_stop(owner)
    ForceRuntime.request_stop(owner, "fv04_supported_window_end")
    assert owner._stop.is_set() and owner._priority_stop_reason is None


@pytest.mark.parametrize("kind", ["peak", "below", "bad", "touch_edge", "manual", "watch", "recorded_fault"])
def test_predeadline_event_cannot_use_a_later_fault_as_cutoff(kind):
    from lerobot.force_student.fv04_scoring import first_interruption

    guard = {"invalid_arrivals": [], "minimum": 0.1, "approach": True, "left_limit": 6.0, "right_limit": 6.0}
    row = {"phase": "FAULT", "decision_anchor_ns": 1004}
    values = {"peak": (6.1, 4.9), "below": (0.01, 0.01), "touch_edge": (6.0, 5.0)}.get(kind, (5.0, 5.0))
    arrival = 1000 if kind == "touch_edge" else 998
    raw = [(10, 995, arrival, *values)]
    if kind == "bad":
        guard["invalid_arrivals"] = [998]
    if kind == "manual":
        row["fv04_stop_request_ns"] = 998
    if kind == "watch":
        row["fv04_terminal_watch"] = {"terminal_error": "withdrawal", "terminal_error_ns": 1001}
    if kind == "recorded_fault":
        row["fv04_first_native_failure"] = {"arrival_ns": 998, "decision_ns": 1004}
        guard = None
    cutoff, edge = first_interruption([row], raw, guard, 500, 1000, 520)
    assert cutoff < 1000 or edge
    assert first_interruption(
        [{"phase": "FAULT", "decision_anchor_ns": 1004}], [(10, 995, 998, 5.0, 5.0)], None, 500, 1000, 520
    ) == (1004, False)


def test_only_opted_in_terminal_timing_can_change(monkeypatch):
    import importlib
    from dataclasses import asdict
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    approach = importlib.import_module("fv04_approach")
    original = target(100_000_000, 0).context.supported
    contract = {"supported": asdict(original), "score": {"hold": 3}, "safety": {"finger": "fixed"}}
    changed, doc = approach.monitored_profile(original, contract)
    assert changed.last_slot_min_ns == 5_000_000
    assert doc == {**contract, "supported": {**contract["supported"], "last_slot_min_ns": 5_000_000}}
    assert original.last_slot_min_ns == 0 and contract["supported"]["last_slot_min_ns"] == 0
    with pytest.raises(ValueError):
        approach.monitored_profile(changed, doc)
