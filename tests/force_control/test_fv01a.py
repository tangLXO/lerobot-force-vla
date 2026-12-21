"""01-A offline regression. Only FakePlant and in-memory receipts may run here."""

from __future__ import annotations

import importlib
import json
import math
import struct
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from lerobot.force_control.fake_hardware import FakeForceSensor, FakeGripper, FakePlant
from lerobot.force_control.trace import validate_trace
from lerobot.force_student.fv01a import scheduled_goals
from lerobot.robots.rebot_b601_follower import readonly_transport
from lerobot.scripts import lerobot_force_teacher as runner
from tests.force_control.hardware_helpers import Clock, PreparationSerial, bridge_packet, commands


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv01a_capture"), importlib.import_module("fv01a_check")


def planned(c, tmp_path, **changes):
    settings = tmp_path / "config.json"
    if not settings.exists():
        doc = json.loads((c.ROOT / "b601_capture_parameters.json").read_bytes())
        calibration = tmp_path / "id7.json"
        calibration.write_text(
            json.dumps(
                {"gripper": {"id": 7, "drive_mode": 0, "homing_offset": 0, "range_min": -275, "range_max": 5}}
            )
        )
        doc["calibration_file"] = str(calibration)
        doc["values"]["port"] = "FAKE_CAPTURE"
        settings.write_text(json.dumps(doc))
    params = {
        "dataset": "test",
        "object_name": "模拟物体",
        "placement": "P09",
        "count": 2,
        "kp": 0.25,
        "ki": 15,
        "seed": 732,
        "output": tmp_path,
        "settings": settings,
    }
    return c.plan_batch(**{**params, **changes})


def simulated(
    modules,
    tmp_path,
    monkeypatch,
    *,
    start=-9,
    device=FakeGripper,
    sensor=FakeForceSensor,
    contact=-5,
    **changes,
):
    """Replace the physical plant only. Use the production runner, trace, Owner, Safety and Teacher."""
    c, _ = modules
    defaults = {
        "open_deg": -12,
        "return_speed": 40,
        "hold_s": 0.34,
        "interval_s": 0.08,
        "low": 1,
        "high": 3,
        "tuning": {"gripper_follow_speed_deg_s": 20},
    }
    pending = planned(c, tmp_path, **{**defaults, **changes})
    plan = deepcopy(pending.batch)
    plan["backend"] = "fake"
    base = tmp_path / "fake"
    cfg = replace(
        pending.cfg,
        backend="fake",
        b601=None,
        sensors={},
        dry_run=True,
        fake_sample_rate_hz=400,
        trace_root=base / "trace",
    )
    plant = FakePlant(position_deg=start, contact_position_deg=contact)
    gripper = device(plant)
    monkeypatch.setattr(runner, "FakePlant", lambda **kw: plant)
    monkeypatch.setattr(runner, "FakeGripper", lambda x: gripper)
    monkeypatch.setattr(runner, "FakeForceSensor", sensor)
    return c.Capture(base, plan, cfg, pending.calibration), gripper


def rows(cap):
    return [json.loads(line) for line in (cap.base / "trace/control.jsonl").read_bytes().splitlines()]


def test_balance_and_independent_time_matches(modules):
    c, v = modules
    values = c.targets(1, 8, 705, 38)
    assert values == c.targets(1, 8, 705, 38) and set(values) == {t / 10 for t in range(10, 81)}
    n = Counter(min(7, int(t)) for t in values)
    assert max(n.values()) - min(n.values()) == 1
    assert c.targets(3.2, 3.2, 4, 0) == [3.2] * 4
    for bounds in ((1.01, 2), (1, 0), (0, 1), (8, 1)):
        with pytest.raises(ValueError):
            c.targets(*bounds, 4, 1)
    times = [0, 500_000, 50_000_000, 100_000_000, 200_000_000]
    raw = [(i, t, t + 700_000, i, -i) for i, t in enumerate(times)]
    # Pair 1 measured but not yet published at the write. 200 ms crosses the stop.
    assert v.future(raw, times, 1_000_000, 190_000_000) == {50: (2, -2), 100: (3, -3), 200: None}
    assert v.future(raw[:3] + raw[4:], times[:3] + times[4:], 1_000_000, 210_000_000)[100] is None


def test_non_actuating_plan_and_limits(modules, tmp_path):
    c, _ = modules
    for invalid in ({"high": 12}, {"kp": -1}, {"ki": float("nan")}, {"placement": ""}, {"dataset": ".."}):
        with pytest.raises(ValueError):
            planned(c, tmp_path, **invalid)
    for invalid in (
        {"open_deg": 0},
        {"open_deg": 270},
        {"open_deg": float("nan")},
        {"return_speed": 0},
        {"return_speed": float("nan")},
        {"hold_s": 0},
        {"interval_s": -1},
        {"tuning": {"hard_force_left_kg": 2}},
        {"tuning": {"control_hz": 40}},
        {"tuning": {"port": "COM1"}},
        {"tuning": {"soft_q_min_deg": "-240"}},
        {"tuning": {"target_N": "3"}},
    ):
        with pytest.raises(ValueError):
            planned(c, tmp_path, **invalid)
    batch = planned(c, tmp_path)
    assert batch.batch["backend"] == "b601" and not hasattr(batch, "fake_cycle")
    with pytest.raises(ValueError):
        batch.collect()
    assert not list(batch.base.glob("G*"))
    batch.batch["order"][0]["target_N"] = 6.1
    with pytest.raises(ValueError):
        batch.verify()


def test_capture_entry_opens_disconnected_and_rejects_legacy_worker(modules, monkeypatch):
    import sys
    from types import SimpleNamespace

    import fv01a_ui as ui

    calls = []
    monkeypatch.setitem(
        sys.modules, "b601_desktop", SimpleNamespace(main=lambda args, **kw: calls.append((args, kw)))
    )
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["fv01a_ui"])
    with pytest.raises(SystemExit):
        ui.main()
    assert calls == [
        (
            ["--no-deployment-defaults", "--gripper-only", "--settings-file", str(modules[0].SETTINGS)],
            {"open_capture": True},
        )
    ]
    monkeypatch.setattr(sys, "argv", ["fv01a_ui", "--workbench", "{}"])
    monkeypatch.setattr(ui, "from_form", lambda *_: pytest.fail("Worker must have explicit B601 selection"))
    with pytest.raises(SystemExit) as exc:
        ui.main()
    assert exc.value.code == 2


def test_workbench_uses_current_ip_and_rejects_station_changes(modules, tmp_path, monkeypatch):
    capture, _ = modules
    ui = importlib.import_module("fv01a_ui")
    planned(capture, tmp_path)
    monkeypatch.setattr(capture, "SETTINGS", tmp_path / "config.json")
    plan_batch = capture.plan_batch
    monkeypatch.setattr(capture, "plan_batch", lambda **kw: plan_batch(output=tmp_path, **kw))
    values, toggles, calibration = capture.read_settings(capture.SETTINGS)
    values.update(kp_deg_per_N="1.2", ki_deg_per_N_s="20", gripper_follow_speed_deg_s="16")
    form = {
        "values": values,
        "toggles": toggles,
        "calibration": str(calibration),
        "batch": {
            "dataset": "test",
            "object_name": "offline",
            "placement": "P1",
            "count": "2",
            "seed": "732",
            "low": "1",
            "high": "8",
            "open_deg": "250",
            "return_speed": "137.5",
            "hold_s": "3",
            "interval_s": "1",
        },
    }
    pending = ui.from_form(form)
    plan = pending.batch
    assert (plan["kp"], plan["ki"], plan["return_limits"]["goal_deg"]) == (1.2, 20.0, -250)
    assert pending.cfg.initial_position_speed_deg_s == plan["return_limits"]["speed_deg_s"] == 137.5
    assert plan["tuning"]["gripper_follow_speed_deg_s"] == "16"
    assert [step["target_N"] for step in plan["order"]] == [3.6, 5.8]
    with pytest.raises(ValueError, match="旧版窗口"):
        ui.from_form({**form, "continuous": False})
    assert not list(pending.base.glob("G*"))
    form["batch"]["targets_per_grasp"] = "3"
    multi = ui.from_form(form)
    assert all(len(row["targets_N"]) == 3 for row in multi.batch["order"])
    assert not list(multi.base.glob("G*"))
    values["left_channel"] = values["right_channel"]
    with pytest.raises(ValueError, match="left_channel"):
        ui.from_form(form)


def test_multi_target_sampling_and_limits(modules, tmp_path):
    c, _ = modules
    sample = c.targets(1, 8, 70, 144, 3)
    assert sample == c.targets(1, 8, 70, 144, 3)
    assert Counter(min(7, int(x)) for x in sample) == dict.fromkeys(range(1, 8), 30)
    assert all(len(set(sample[k : k + 3])) == 3 for k in range(0, len(sample), 3))
    narrow = c.targets(1, 1.1, 1, 9, 6)
    assert all(a != b for a, b in zip(narrow, narrow[1:], strict=False))
    for n in (0, -1, 1.2, True):
        with pytest.raises(ValueError):
            c.targets(1, 8, 1, 2, n)
    batch = planned(c, tmp_path, targets_per_grasp=3)
    row = batch.batch["order"][0]
    for bad in ([row["target_N"], 1.2], [row["target_N"], 1.2, 9.1], [row["target_N"], 1.22, 3.1]):
        with pytest.raises(ValueError):
            scheduled_goals(batch.batch, {**row, "targets_N": bad})


def test_display_backpressure_never_replays_old_rows_or_cancels_capture(modules):
    from types import SimpleNamespace

    from fv01a_ui import display_row

    from lerobot.force_control.owner import OwnerSubscription

    stream = OwnerSubscription(1)
    live = SimpleNamespace(display_ticks=stream, latest={"decision_anchor_ns": 99})
    stream.queue.put_nowait(SimpleNamespace(row={"decision_anchor_ns": 1}))
    assert display_row(live, None)["decision_anchor_ns"] == 1
    stream.error = "display queue overflow"
    assert display_row(live, None) == live.latest
    stream.closed = True
    assert display_row(live, live.latest) is None


def test_batch_owner_and_training_samples(modules, tmp_path, monkeypatch):
    _, reader = modules
    cap, grip = simulated(modules, tmp_path, monkeypatch, targets_per_grasp=3)
    cap.collect(confirmed=True)
    ticks = rows(cap)
    assert cap.saved == 2 and cap.resources_released
    assert [name for name, _ in grip.calls].count("connect") == 1
    assert [name for name, _ in grip.calls].count("disconnect") == 1
    assert not any(name == "send_partial" for name, _ in grip.calls)
    assert not any("fv04" in r or r.get("student_prediction") or r.get("rl") for r in ticks)
    assert validate_trace(cap.cfg.trace_root)["valid"]
    assert ticks[-1]["phase"] == "DISABLED" and not any(t["phase"] == "FAULT" for t in ticks)
    assert [r["event"] for r in ticks if r.get("event")] == [
        "arm",
        "start",
        "approach",
        "target",
        "target",
        "position",
        "target",
        "approach",
        "target",
        "target",
        "position",
        "disable",
    ]
    assert len([r for r in ticks if r.get("feedback_stage") == "reset"]) == 2
    assert len({r["run_uid"] for r in ticks}) == 1
    for i in (1, 2):
        folder = cap.base / f"G{i:04}"
        result, samples = reader.check(folder)
        assert result["arm_commands"] == 0 and abs(result["returned_deg"] + 12) < 0.25
        assert result["force_hz"] > 300 and 42 < result["control_hz"] < 55
        assert {s["target_segment"] for s in samples} == {0, 1, 2}
        assert min(result["future_valid"].values()) > 0
        changes = [s for s in samples if ticks[s["tick"]]["event"] == "target"]
        assert len(changes) == 2
        for s in samples:
            tick = ticks[s["tick"]]
            prev = ticks[s["tick"] - 1]
            state = s["state"]
            t = tick["decision_anchor_ns"]
            assert (state.force_arrival_ns <= t).all() and (state.force_time_ns > t - 200_000_000).all()
            assert state.command[0, -1] == prev["q_sent_deg"] and state.command_time_ns[0, -1] < t
            assert s["action_deg"] == tick["q_sent_deg"] - prev["q_sent_deg"]
            assert tick["grasp_number"] == i
        for change in changes:
            assert change["state"].command.shape[1] >= 8
            prior = samples[samples.index(change) - 1]
            assert not any(prior["future_N"].values())
    first_result = json.loads((cap.base / "G0001/result.json").read_bytes())
    next_close = [r for r in ticks if r["event"] == "approach"][1]
    assert next_close["decision_anchor_ns"] - first_result["ended_ns"] >= 80_000_000
    with (cap.base / "trace/control.jsonl").open("r+b") as f:
        f.write(b"X")
    with pytest.raises(ValueError, match="数据已变化"):
        reader.check(cap.base / "G0001")
    assert reader.check(cap.base / "G0002")[0]["labels"] > 0


def test_feedback_limited_motion_and_threshold_dip(modules, tmp_path, monkeypatch):
    class Ripple(FakeForceSensor):
        dipped = False

        def publish_once(self):
            if not self.dipped and self.plant.forces()[0] > 0.7:
                self.dipped = True
                return self._publish_sample(
                    {"left.normal_force": 0.09, "right.normal_force": 0.09},
                    timestamp_ns=runner.time.perf_counter_ns(),
                    is_valid=True,
                    status="ok",
                )
            return super().publish_once()

    enabled = {"acceleration": True, "soft_limits": True, "travel": False, "duration": False}
    cap, _ = simulated(
        modules,
        tmp_path,
        monkeypatch,
        start=-16,
        count=1,
        low=2,
        high=2,
        enabled=enabled,
        sensor=Ripple,
        tuning={
            "acceleration_limit_deg_s2": 250,
            "gripper_follow_speed_deg_s": 20,
            "max_close_speed_deg_s": 20,
        },
    )
    cap.collect(confirmed=True)
    ticks = rows(cap)
    for stage in ("initial", "return"):
        assert any(
            "acceleration" in r["clip_flags"] and abs(r["q_sent_deg"] - r["q_candidate_deg"]) > 0.01
            for r in ticks
            if r.get("grasp_stage") == stage
        )
    assert any("speed" in r["clip_flags"] for r in ticks if r.get("grasp_stage") == "initial")
    assert any(
        json.loads(line)["values"]["left.normal_force"] == 0.09
        for line in (cap.cfg.trace_root / "raw_force.jsonl").read_bytes().splitlines()
    )
    assert modules[1].check(cap.base / "G0001")[0]["labels"] > 0


@pytest.mark.parametrize(
    "cause", ["stop", "unknown", "peak", "loss", "unilateral", "loaded", "invalid", "interval_stop"]
)
def test_stop_or_fault_no_recovery(modules, tmp_path, monkeypatch, cause):
    class Inject(FakeGripper):
        def send_gripper_position(self, *args, **kwargs):
            if not self.send_failure and cap.sequence.stage == "hold":
                if cause == "stop":
                    cap.cancel()
                elif cause == "unknown":
                    self.send_failure = True
                elif cause == "peak":
                    self.plant.disturbance_N = 20
                elif cause == "loss":
                    self.plant.contact_position_deg = 5
                elif cause == "unilateral":
                    self.plant.forces = lambda: (0.0, 2.0)
                elif cause == "invalid":
                    stream.invalid = True
            if cause == "interval_stop" and cap.saved == 1:
                cap.cancel()
            return super().send_gripper_position(*args, **kwargs)

    def make_sensor(plant, rate):
        nonlocal stream
        stream = FakeForceSensor(plant, rate)
        return stream

    stream = None
    cap, grip = simulated(modules, tmp_path, monkeypatch, device=Inject, sensor=make_sensor, interval_s=0.3)
    if cause == "loaded":
        grip.plant.disturbance_N = 0.12
    with pytest.raises(RuntimeError):
        cap.collect(confirmed=True)
    assert not grip.connected and cap.resources_released and (cap.base / "failure.json").is_file()
    assert cap.abort.is_set() == (cause in ("stop", "interval_stop"))
    assert sum(name == "emergency_stop" for name, _ in grip.calls) == 1
    assert grip.plant.position_deg == grip.plant.target_deg
    ticks = rows(cap)
    if cause == "interval_stop":
        assert cap.saved == 1 and modules[1].check(cap.base / "G0001")[0]["labels"] > 0
        assert sum(r.get("event") == "approach" for r in ticks) == 1
    else:
        assert cap.saved == 0 and not any(r.get("event") == "position" for r in ticks)
        if cause == "loaded":
            assert not any(name == "send_gripper" for name, _ in grip.calls)
        if cause in ("loss", "unilateral"):
            assert "持续失去接触" in str(cap.shutdown)
        if cause == "unknown":
            assert any(r["send_status"] == "unknown" for r in ticks)


def test_b601_serial_loopback(modules, tmp_path, monkeypatch):
    """Run real B601 startup, wire encoding, RX feedback and disabled readback in memory."""
    c, reader = modules
    cap = planned(
        c,
        tmp_path,
        count=1,
        low=2,
        high=2,
        open_deg=-12,
        return_speed=30,
        tuning={"gripper_follow_speed_deg_s": 20},
        hold_s=0.45,
    )
    plant = FakePlant(position_deg=-9, contact_position_deg=-5)
    sensor = FakeForceSensor(plant, 400)

    class Bus(PreparationSerial):
        def write(self, packet):
            if int.from_bytes(packet[13:17], "little") == 0x307:
                plant.target_deg = math.degrees(struct.unpack("<f", packet[21:25])[0])
            return super().write(packet)

    bus = Bus(Clock())

    def feedback(packet, motor_id):
        plant.advance()
        pmax = bus.mapping[21]
        value = round((math.radians(plant.position_deg) + pmax) * 65535 / (2 * pmax))
        return bridge_packet(motor_id, status=bus.status, position_uint=value)

    bus.feedback_transform = feedback
    serial = Mock(return_value=bus)
    monkeypatch.setattr(readonly_transport.serial, "Serial", serial)
    monkeypatch.setattr(runner, "make_sensors_from_configs", lambda _: {"gripper_force": sensor})
    cap.collect(confirmed=True)
    assert serial.call_count == 1 and not bus.opened and not sensor.has_resources
    assert {int.from_bytes(p[13:17], "little") for p in commands(bus)} == {7, 0x307}
    assert cap.shutdown["fault_disposition"]["disabled_feedback_observed"]
    assert reader.check(cap.base / "G0001")[0]["labels"] > 0
    report = validate_trace(cap.cfg.trace_root)
    assert report["valid"], report["errors"][:3]
    assert report["terminal_state"] == "DISABLED"


@pytest.mark.parametrize(
    "cause", ["stalled", "loaded_return", "stop_return", "stop_initial", "missing_disable"]
)
def test_position_failures(modules, tmp_path, monkeypatch, cause):
    class Inject(FakeGripper):
        def send_gripper_position(self, *args, **kwargs):
            stage = cap.sequence.stage
            if cause == "loaded_return" and stage == "return":
                self.plant.disturbance_N = 0.2
            if (cause == "stop_initial" and stage == "initial") or (
                cause == "stop_return" and stage == "return"
            ):
                cap.cancel()
            return super().send_gripper_position(*args, **kwargs)

    cap, grip = simulated(
        modules,
        tmp_path,
        monkeypatch,
        count=1,
        device=Inject,
        tuning={"stall_timeout_s": 0.3, "gripper_follow_speed_deg_s": 20},
    )
    if cause == "stalled":
        grip.plant.response_time_s = 1e12
    if cause == "missing_disable":
        grip.stop_failure = True
    with pytest.raises(RuntimeError):
        cap.collect(confirmed=True)
    assert (cap.base / "failure.json").exists() and not grip.connected
    if cause == "stalled":
        assert "停滞" in str(cap.shutdown)
    if cause == "loaded_return":
        assert "未卸载" in str(cap.shutdown)
    if cause == "missing_disable":
        assert cap.shutdown["fault_disposition"]["status"] == "unknown"
        with pytest.raises(ValueError, match="停机状态未确认"):
            modules[1].check(cap.base / "G0001")
    else:
        assert cap.saved == 0


def test_long_motion_and_poor_tracking_are_not_score_gates(modules, tmp_path, monkeypatch):
    cap, _ = simulated(
        modules,
        tmp_path,
        monkeypatch,
        start=-165.03081682060278,
        open_deg=-255,
        contact=-160,
        return_speed=150,
        hold_s=0.25,
        interval_s=0,
        low=6,
        high=6,
        tuning={"gripper_follow_speed_deg_s": 100},
        ki=0.1,
    )
    cap.collect(confirmed=True)
    ticks = rows(cap)
    assert cap.saved == 2
    for stage in ("initial", "return"):
        assert max(abs(r["command_lead_deg"]) for r in ticks if r.get("grasp_stage") == stage) > 4.5
    report, _ = modules[1].check(cap.base / "G0001")
    assert report["quality"][0]["mae_N"] > 1
    assert abs(report["returned_deg"] + 255) < 0.25
