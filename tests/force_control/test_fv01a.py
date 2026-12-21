"""01-A offline regression. Only FakePlant and in-memory receipts may run here."""

from __future__ import annotations

import importlib
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from lerobot.force_control.fake_hardware import FakeGripper
from lerobot.force_student import fv04_station
from lerobot.scripts import lerobot_force_teacher as runner
from tests.force_control.test_fv04_unload import extended_read, reading


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv01a_capture"), importlib.import_module("fv01a_check")


@pytest.fixture
def offline_modules(modules, monkeypatch):
    """Inject the test plant only in pytest, writing to the test's temporary directory."""
    from fv04_supported import session
    from fv04_unload import config, read_rows, run_motion

    c, _ = modules

    def cycle(self, d, click):
        dest = d / "mock-01"
        dest.mkdir()
        cfg, agent, score, guard, info = c.setup(self.batch, self.row, dest)
        info.update(fixture_start=guard.start_deg, fixture_contact=guard.start_deg + 10.5, fixture_slope=0.65)
        live = self.channel()
        result = session(cfg, agent, score, guard, info, physical=False, live=live)
        self.guard()
        if not result["window_pass"]:
            raise RuntimeError(result.get("failure") or result["outcome"])
        assert result["last_fault"] in (
            ["fv04_supported_window_end"],
            ["RuntimeError('fv04_supported_window_end')"],
        )
        assert not result.get("trace_error") and live.resources_released and live.shutdown["transport_closed"]
        rows = read_rows(cfg.trace_root, "control.jsonl")
        end = next(r for r in reversed(rows) if r.get("feedback_valid") and r.get("force_valid"))
        start = end["q_measured_deg"]
        opening = d / "opening-01"
        opening.mkdir()
        ret, move, _ = config(self.desktop, c.ROOT, opening, start, physical=False, station=(cfg, info))
        motion = run_motion(
            ret,
            move,
            self.channel(),
            opening,
            mock=(start, end["force_mean_N"], info["fixture_slope"], 0.042),
        )
        self.guard()
        assert motion["valid"], motion
        return c.sha256_file(opening / "return.json")

    monkeypatch.setattr(c.Capture, "attended", cycle)
    monkeypatch.setattr(c, "BACKEND", "fake")
    return modules


def planned(c, tmp_path, **changes):
    if not c.SETTINGS.is_file():
        pytest.skip("Installed B601 settings and offline calibration files not present")
    params = {
        "dataset": "test",
        "object_name": "模拟物体",
        "placement": "P09",
        "count": 2,
        "kp": 1.2,
        "ki": 20,
        "seed": 732,
        "output": tmp_path,
    }
    return c.plan_batch(**{**params, **changes})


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
        {"hold_s": 0.2},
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


def test_custom_pose_and_tuning_roundtrip(offline_modules, tmp_path, monkeypatch):
    c, v = offline_modules
    streams = []
    subscribe = runner.OwnerService.subscribe

    def watch(service):
        stream = subscribe(service)
        streams.append(stream)
        return stream

    monkeypatch.setattr(runner.OwnerService, "subscribe", watch)
    batch = planned(
        c,
        tmp_path,
        open_deg=-249.5,
        return_speed=10,
        hold_s=1.5,
        interval_s=0.2,
        count=1,
        tuning={
            "gripper_follow_speed_deg_s": 65,
            "contact_force_threshold_N": 0.15,
            "p_force_filter_tau_s": 0.01,
            "integral_deadband_N": 0.05,
        },
    )
    batch.stream_ticks = True
    batch.collect(confirmed=True)
    d = batch.base / "G0001"
    assert len(streams) == 2
    for stream, name in zip(streams, ("mock-01", "opening-01"), strict=True):
        assert stream.closed and not stream.error
        recorded = v.read_rows(d / name / "trace", "control.jsonl")
        expected = [r["decision_anchor_ns"] for r in recorded if r["send_status"] == "submitted"]
        observed = [stream.get(timeout=0).row for _ in range(stream.queue.qsize())]
        assert [r["decision_anchor_ns"] for r in observed if r["send_status"] == "submitted"] == expected
    assert not (batch.base / "G0002").exists()
    stats, samples = v.check(d)
    assert abs(stats["returned_deg"] + 249.5) <= 1 and stats["arm_commands"] == 0 and samples
    meta = c.read(d / "mock-01/trace/manifest.json")["metadata"]
    witness = meta["fv04_supported"]
    assert witness["hold_deadline_ns"] - witness["contact_available_ns"] == 1_500_000_000
    assert witness["contract"]["start_deg"] == -249.5
    assert witness["contract"]["minimum_contact_n"] == 0.15
    assert meta["config"]["teacher"]["integral_deadband_N"] == 0.05
    assert meta["config"]["teacher"]["gripper_follow_speed_deg_s"] == 65
    assert meta["config"]["teacher"]["p_force_filter_tau_s"] == 0.01
    assert c.read(d / "opening-01/return.json")["limits"]["speed_deg_s"] == 10


def test_two_fake_cycles_and_labels(offline_modules, tmp_path, monkeypatch):
    c, v = offline_modules
    batch = planned(c, tmp_path)

    def no_arm(*args, **kwargs):
        pytest.fail("No multi-axis API")

    monkeypatch.setattr(FakeGripper, "send_joint_positions_partial", no_arm)
    batch.collect(confirmed=True)
    ids = set()
    for item in batch.batch["order"]:
        d = batch.base / item["station"]
        path = d / "mock-01/trace"
        stats, samples = v.check(d)
        ids.add(stats["run_uid"])
        assert stats["target_N"] == item["target_N"] and stats["arm_commands"] == 0
        assert stats["labels"] > 130 and all(stats["future_valid"][k] > 110 for k in v.HORIZONS)
        assert all(x is None for x in samples[-1]["future_N"].values())
        rows = v.read_rows(path, "control.jsonl")
        r = {r["tick_id"]: r for r in rows}
        reset = next(x for x in rows if x.get("feedback_stage") == "reset")
        assert rows[2]["phase"] == "APPROACH" and reset["tick_id"] + 1 == samples[0]["tick"]
        for x in samples:
            a = r[x["tick"]]
            t = a["decision_anchor_ns"]
            assert (
                a["gripper_action_source"] == "fixed_ip" and not a["label_valid"] and not a["teacher_active"]
            )
            assert a["force_target_effective_N"] == a["force_target_requested_N"] == item["target_N"]
            assert x["action_deg"] == a["close_sign"] * (a["q_sent_deg"] - a["q_prev_sent_deg"])
            assert x["write_ns"] == a["per_joint_results"][0]["write_completed_ns"]
            for stream in ("force_time_ns", "force_arrival_ns", "position_time_ns", "command_time_ns"):
                clock = getattr(x["state"], stream)
                assert t - 200_000_000 < clock.min() <= clock.max() <= t
            assert x["state"].command[0, -1] == a["q_prev_sent_deg"]
        assert len(samples[20]["state"].force[0]) > 65
        # Preserve the successful reference of clipped commands, but never their labels.
        r[samples[1]["tick"]]["clip_flags"] = ["driver_clip"]
        r[samples[3]["tick"]]["safety_override"] = True
        pairs = v.read_rows(path, "raw_force.jsonl")
        raw = [
            (
                p["sequence"],
                p["timestamp_ns"],
                p["arrival_timestamp_ns"],
                p["values"]["left.normal_force"],
                p["values"]["right.normal_force"],
            )
            for p in pairs
        ]
        info = c.read(d / "mock-01/execution.json")["controller"]
        stop = samples[3]["write_ns"]
        rebuilt = list(
            v.examples(rows, raw, stats["run_uid"], v.Window(**info["score"]), info["policy"]["sha256"], stop)
        )
        assert [x["tick"] for x in rebuilt] == [samples[0]["tick"], samples[2]["tick"]]
        assert rebuilt[0]["future_N"][100] is None and rebuilt[0]["future_N"][200] is None
        assert all(x is None for x in rebuilt[1]["future_N"].values())
    assert len(ids) == 2
    assert planned(c, tmp_path).base != batch.base


@pytest.mark.parametrize("cause", ["loss", "operator"])
def test_stop_cancels_pending_fake_goal(offline_modules, tmp_path, monkeypatch, cause):
    c, v = offline_modules
    batch = planned(c, tmp_path, targets_per_grasp=3)
    devices = []

    class Device(FakeGripper):
        def send_gripper_position(self, *args, **kwargs):
            result = super().send_gripper_position(*args, **kwargs)
            if self.plant.forces()[0] > 1 and not devices:
                devices.append(self)
                if cause == "loss":
                    self.plant.disturbance_N = -100
                else:
                    batch.stop()
            return result

    monkeypatch.setattr(runner, "FakeGripper", Device)
    with pytest.raises(RuntimeError):
        batch.collect(confirmed=True)
    d = batch.base / "G0001"
    assert not (batch.base / "G0002").exists() and not (d / "opening-01").exists()
    assert c.read(d / "result.json")["status"] == "failed"
    (dev,) = devices
    assert not dev.connected and dev.plant.position_deg == dev.plant.target_deg
    meta = c.read(d / "mock-01/trace/manifest.json")["metadata"]
    assert meta["shutdown_evidence"]["fault_disposition"]["status"] == "submitted"
    when = (
        meta["fv04_first_native_failure"]["decision_ns"]
        if cause == "loss"
        else meta["fv04_operator_stop"]["observed_ns"]
    )
    assert all(
        r["send_start_ns"] < when
        for r in v.read_rows(d / "mock-01/trace", "control.jsonl")
        if r["send_status"] == "submitted"
    )


@pytest.mark.parametrize(
    "start,fault",
    [
        (-248.4, None),
        (-253.0, None),
        (-241.0, None),
        (-253.0, "residual"),
        (-241.0, "off_target"),
        (-253.0, "stop"),
        (-253.0, "loaded"),
        (-166.10, None),
        (-270.0, "soft_limit"),
        (-241.0, "disable"),
        (-248.0, "opening_fault"),
    ],
)
def test_disconnected_b601_claims(modules, tmp_path, monkeypatch, start, fault):
    """Exercise both real permission checks against synthetic files, with all I/O replaced."""
    c, _ = modules
    import fv04_regrasp as grasp
    import fv04_supported as supported
    import fv04_unload as unload

    from lerobot.force_student import fv01a
    from lerobot.force_student.fv05_station import claim_first_position

    events = []
    first_q = start
    repeat = start == -166.10 and fault is None
    initial_builds = fv01a._batch_profile.cache_info().misses
    batch = planned(
        c,
        tmp_path,
        targets_per_grasp=3 if repeat else 1,
        low=2.0 if repeat else 6.7,
        high=6.7,
        count=2 if repeat else 1,
        open_deg=248,
        return_speed=18,
        hold_s=4.5,
        interval_s=0,
        tuning={
            "contact_force_threshold_N": 0.15,
            "integral_deadband_N": 0.05,
            "gripper_follow_speed_deg_s": 65,
            "drive_percent": 85,
        },
    )
    batch.stream_ticks = True
    item = batch.row = batch.batch["order"][0]
    d = batch.base / item["station"]
    cfg, agent, _, _, info = c.setup(batch.batch, item, d / "physical-01")
    assert cfg.runtime.joint_names == ("gripper",) and cfg.teacher.force_target_N == item["target_N"]
    assert cfg.teacher.contact_force_threshold_N == 0.15 and cfg.teacher.gripper_follow_speed_deg_s == 65
    assert cfg.teacher.integral_deadband_N == 0.05 and cfg.b601.control.profiles[0].torque_ratio == 0.85
    assert (
        info["supported"]["start_deg"] == -248
        and info["score"]["duration_ns"] == 4_500_000_000 * batch.batch["targets_per_grasp"]
    )

    def passive(probe, desktop, path, *, live):
        assert live.batch_force is batch.batch_force is not None
        assert probe == c.PROBE
        events.append(path.name)
        q = -248.0 if path.name in ("open-passive.json", "unload-after.json") else -166.10
        if path.name == "before.json":
            q = first_q
        if path.name == "open-passive.json" and fault == "off_target":
            q = -250.0
        start = time.perf_counter_ns()
        raw = extended_read()
        raw["settings_sha256"] = info["settings_sha256"]
        for group in raw["angle_batches"]:
            group["started_ns"] += start
            group["completed_ns"] += start
            for j in group["feedback"]:
                j["receive_timestamp_ns"] += start
                if j["name"] == "gripper":
                    j["position_deg"] = q
        for r in raw["raw_force"]:
            r["timestamp_ns"] += start
            r["arrival_timestamp_ns"] += start
        if fault == "opening_fault" and path.name == "unload-after.json":
            raw["raw_force"][0]["values"]["left.normal_force"] = 5.1
        if (fault == "loaded" and path.name == "before.json") or (
            fault == "residual" and path.name == "open-passive.json"
        ):
            raw["raw_force"][77]["values"]["right.normal_force"] = 0.10
        time.sleep(1.51)
        c.exclusive(path, raw)
        return raw, {
            "gripper_last_deg": q,
            "mean_N": 0.0,
            "transport_released": True,
            "observed_seven_disabled": True,
        }

    def shutdown(live):
        live.resources_released = True
        live.shutdown = {
            "transport_closed": True,
            "completed_ns": time.perf_counter_ns(),
            "fault_disposition": {"disabled_feedback_observed": True},
        }
        return live.shutdown

    def hold(config, *, live, fv04_context, fv04_permission, fv04_comparison):
        assert live.batch_force is batch.batch_force is not None
        events.append("hold")
        assert (d / "initial-01/closed.json").is_file()
        bad = replace(fv04_context, supported=replace(fv04_context.supported, stop_on_loss=False))
        with pytest.raises(ValueError):
            runner._validate_fv04_comparison(config, fv04_comparison, bad, fv04_permission, live)
        if repeat:
            cycle = fv04_context.supported.cycle
            expected = batch.row["targets_N"]
            assert list(cycle.goals) == expected and config.teacher.force_target_N == expected[0]
            changed = replace(cycle, goals=(*cycle.goals[:-1], cycle.at(0)))
            wrong = replace(fv04_context, supported=replace(fv04_context.supported, cycle=changed))
            with pytest.raises(ValueError):
                runner._validate_fv04_comparison(config, fv04_comparison, wrong, fv04_permission, live)
        runner._validate_fv04_comparison(config, fv04_comparison, fv04_context, fv04_permission, live)
        with pytest.raises(FileExistsError):
            fv04_station.claim_comparison(config, fv04_comparison, fv04_context, live)
        config.trace_root.mkdir()
        c.exclusive(config.trace_root / "manifest.json", {"synthetic": True})
        return {"shutdown_evidence": shutdown(live)}

    def outward(config, move, live, dest):
        assert live.batch_force is batch.batch_force is not None
        events.append(dest.name)
        initial = dest.name == "initial-01"
        assert config.duration_s is move.max_seconds is move.max_travel_deg is None
        assert move.goal_deg == -248 and move.speed_deg_s == config.initial_position_speed_deg_s == 18
        claim = claim_first_position if initial else fv04_station.claim_opening
        with pytest.raises(ValueError):
            claim(config, replace(move, goal_deg=-252), live)
        if initial:
            assert not (d / "physical-01").exists()
            assert move.direction == (1 if first_q < -248 else -1)
            if fault == "stop":
                batch.stop()
        claim(config, move, live)
        if initial:
            with pytest.raises(FileExistsError):
                claim(config, move, live)
        receipt = {
            "physical": True,
            "valid": True,
            "reached": True,
            "released": True,
            "limits": asdict(move),
            "interruption": None,
            "shutdown": shutdown(live),
            "code": batch.batch["code"],
            "synthetic": True,
        }
        if fault == "opening_fault":
            receipt.update(valid=False, reached=False, error="return_direction_or_scope")
        if fault == "disable":
            receipt["shutdown"]["fault_disposition"]["disabled_feedback_observed"] = False
        c.exclusive(dest / "return.json", receipt)
        return receipt

    def synthetic(*args):
        return {
            "validation": {"valid": True},
            "last_fault": ["fv04_supported_window_end"],
            "identity": agent.identity,
            "score": {
                "complete": True,
                "within_window_fault": False,
                "evidence_errors": [],
                "intervention": False,
                "accepted": 149,
                "primary": {"coverage": 1, "settled_ns": 1, "in_band": 1},
            },
        }

    monkeypatch.setattr(grasp, "local_read", passive)
    monkeypatch.setattr(unload, "local_read", passive)
    monkeypatch.setattr(unload, "run_motion", outward)
    monkeypatch.setattr(supported, "trace_evidence", synthetic)
    monkeypatch.setattr(runner, "run", hold)
    if fault == "opening_fault":
        with pytest.raises(RuntimeError, match="return_direction_or_scope.*Unconfirmed bilateral unload"):
            batch.collect(confirmed=True)
        assert events.count("opening-01") == 1 and events[-1] == "unload-after.json"
        assert c.read(d / "result.json")["status"] == "failed"
        assert not (d / "opening-01/closed.json").exists()
        return
    if fault:
        with pytest.raises((ValueError, RuntimeError)):
            batch.collect(confirmed=True)
        assert "hold" not in events and "opening-01" not in events
        assert not (d / "physical-01").exists() and not (d / "physical-consumed.json").exists()
        if fault in ("loaded", "soft_limit"):
            assert events == ["before.json"]
        return
    batch.collect(confirmed=True)
    assert c.read(d / "result.json")["opening"] == fv04_station.opening_manifest(d)
    assert not (d / "isolated-mock").exists() and not (tmp_path / "rehearsal").exists()
    assert "mock" not in c.read(d / "physical-consumed.json")
    assert not (d / "opening-01/unload-before.json").exists()
    assert c.read(d / "opening-01/closed.json")["before"] == c.read(d / "closed.json")["post"]
    moved = abs(first_q + 248) > 1
    assert c.read(d / "initial-01/closed.json")["moved"] == moved
    assert events == [
        "before.json",
        *(["initial-01", "open-passive.json"] if moved else []),
        "hold",
        "post-stop.json",
        "opening-01",
        "unload-after.json",
    ] + (["open-passive.json", "hold", "post-stop.json", "opening-01", "unload-after.json"] if repeat else [])
    assert fv01a._batch_profile.cache_info().misses == initial_builds + 1
    assert all(not any(k in msg for k in ("假设备", "核验", "复核")) for _, msg in batch.events.queue)
    assert batch.batch_force.closing and not batch.batch_force.sensor.has_resources
    if repeat:
        second = batch.base / "G0002"
        assert c.read(second / "result.json")["opening"] == fv04_station.opening_manifest(second)
        assert not (second / "initial-01").exists()
        with (second / "post-stop.json").open("ab") as f:
            f.write(b" ")
        with pytest.raises(ValueError, match="evidence changed"):
            fv04_station.opening_manifest(second)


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
        (["--no-deployment-defaults", "--settings-file", str(ui.SETTINGS)], {"open_capture": True})
    ]
    monkeypatch.setattr(sys, "argv", ["fv01a_ui", "--workbench", "{}"])
    monkeypatch.setattr(ui, "from_form", lambda *_: pytest.fail("Worker must have explicit B601 selection"))
    with pytest.raises(SystemExit) as exc:
        ui.main()
    assert exc.value.code == 2


def test_workbench_uses_current_ip_and_rejects_station_changes(modules, tmp_path, monkeypatch):
    capture, _ = modules
    if not capture.SETTINGS.is_file():
        pytest.skip("Installed B601 settings and calibration required for offline planning")
    ui = importlib.import_module("fv01a_ui")
    monkeypatch.setattr(ui, "plan_batch", lambda **kw: capture.plan_batch(output=tmp_path, **kw))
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
    assert plan["first_position"] == plan["return_limits"]
    assert plan["first_position"]["speed_deg_s"] == 137.5
    assert plan["tuning"]["gripper_follow_speed_deg_s"] == "16"
    assert plan["continuous"] is True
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


@pytest.mark.parametrize(
    "first,speed,start,goal",
    [
        (True, 20, -252, -166.10),
        (False, 20, -166.10, -252),
        (False, 150, -165.03081682060278, -255),
        (True, 150, -165.03081682060278, -255),
        (True, 150, -255, -165.03081682060278),
    ],
)
def test_long_01a_position_through_owner(modules, tmp_path, first, speed, start, goal):
    """Cover long returns and both unloaded first-position directions at the batch speed."""
    c, _ = modules
    import fv04_unload as unload

    from lerobot.force_student.fv05_station import first_position_plan

    batch = planned(c, tmp_path, open_deg=goal, return_speed=speed)
    item = batch.batch["order"][0]
    dest = batch.base / ("initial-01" if first else "opening-01")
    dest.mkdir()
    cfg, _, _, _, info = c.setup(batch.batch, item, dest)
    config, move, _ = unload.config(
        batch.desktop, c.ROOT, dest, start, physical=False, goal_deg=goal, first=first, station=(cfg, info)
    )
    assert config.duration_s is move.max_seconds is move.max_travel_deg is None
    assert config.initial_position_speed_deg_s == move.speed_deg_s == speed
    if first:
        assert move == first_position_plan(
            reading(start), "fixture", info["safety"], batch.batch["first_position"], collection=True
        )
    else:
        assert (
            fv04_station.check_opening_start(reading(start), "fixture", info["return_limits"])["deg"] == start
        )
        with pytest.raises(ValueError):
            fv04_station.check_opening_start(reading(-255), "fixture", info["return_limits"])
    # Locate the fake contact beyond the entire unloaded first stroke.
    result = unload.run_motion(
        config,
        move,
        unload.StopChannel(dest / "STOP"),
        dest,
        mock=(start, -65 if first else 4.65, 0.65, 0.042),
    )
    assert result["valid"] and result["control_ms"] > 0
    assert result["stroke_deg"] == pytest.approx(abs(start - goal), abs=0.001)
    if speed == 150:
        sent = [
            r for r in unload.read_rows(config.trace_root, "control.jsonl") if r["send_status"] == "submitted"
        ]
        assert max(move.direction * (r["q_sent_deg"] - r["q_measured_deg"]) for r in sent) > 4.5
    else:
        assert result["control_ms"] > 2000
    assert abs(result["last_deg"] - goal) < 1
    assert c.read(dest / "trace/manifest.json")["metadata"]["opening_deadline_ns"] is None


@pytest.mark.parametrize("cause", ["loaded", "stalled", "stop", "contact"])
def test_position_without_total_deadline_still_stops(modules, tmp_path, monkeypatch, cause):
    c, _ = modules
    import fv04_unload as unload

    first = cause == "contact"
    batch = planned(c, tmp_path, tuning={"stall_timeout_s": "0.3"})
    live = unload.StopChannel(tmp_path / "STOP")
    dest = batch.base / ("initial-01" if first else "opening-01")
    dest.mkdir()
    cfg, _, _, _, info = c.setup(batch.batch, batch.batch["order"][0], dest)
    start = -249 if cause == "stalled" else -166.10 if cause == "stop" else -240
    config, move, _ = unload.config(
        batch.desktop, c.ROOT, dest, start, physical=False, first=first, station=(cfg, info)
    )
    if cause == "stop":

        class Device(FakeGripper):
            def send_gripper_position(self, *args, **kwargs):
                result = super().send_gripper_position(*args, **kwargs)
                if self.plant.position_deg < start - 45:
                    live.request_local_stop()
                return result

        monkeypatch.setattr(runner, "FakeGripper", Device)
    result = unload.run_motion(
        config, move, live, dest, mock=(start, 2.0, 0.05, 1e8 if cause == "stalled" else 0.042)
    )
    assert not result["valid"] and not result["reached"] and result["released"]
    if cause == "stop":
        assert result["interruption"] == "operator_local_stop"
        rows = unload.read_rows(config.trace_root, "control.jsonl")
        sent = [r for r in rows if r["send_status"] == "submitted"]
        assert start - sent[-1]["q_measured_deg"] > 45
        assert all(row["send_start_ns"] < live.observed_stop_ns for row in sent)
        assert rows[-1]["failure_reason"] == "operator_local_stop"
    else:
        reason = {"contact": "检测到接触", "loaded": "未卸载", "stalled": "停滞"}[cause]
        assert reason in str(result)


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
            c.setup(batch.batch, {**row, "targets_N": bad}, tmp_path)


def test_one_grasp_three_targets_keeps_history_and_returns_once(offline_modules, tmp_path, monkeypatch):
    c, reader = offline_modules
    batch = planned(c, tmp_path, count=1, targets_per_grasp=3, hold_s=0.8)
    goals = batch.batch["order"][0]["targets_N"]
    assert c.format_goals(batch.batch["order"][0]) == "5.2 → 3.9 → 7.1"

    with monkeypatch.context() as mp:
        mp.setattr(
            "lerobot.force_student.fv04_online.FeedbackBatch",
            lambda *a, **kw: pytest.fail("No model input arrays on a fixed I-P tick"),
        )
        batch.collect(confirmed=True)
    d = batch.base / "G0001"
    stats, labels = reader.check(d)
    assert stats["targets_N"] == goals and stats["arm_commands"] == 0
    assert len(list(d.glob("opening-*"))) == 1 and abs(stats["returned_deg"] + 252) <= 1
    rows = reader.read_rows(d / "mock-01/trace", "control.jsonl")
    (reset,) = (r for r in rows if r.get("feedback_stage") == "reset")
    start = reset["fv04"]["joint_start_ns"]
    assert reset["fv04"]["supported_end_ns"] == start + 2_400_000_000
    tracked = [r for r in rows if r.get("feedback_stage") == "force_feedback"]
    assert {r["target_version"] for r in tracked} == {0, 1, 2}
    for r in tracked:
        version = (r["decision_anchor_ns"] - start) // 800_000_000
        assert r["target_version"] == version
        assert r["force_target_requested_N"] == r["force_target_effective_N"] == goals[version]
        assert r["gripper_action_source"] == "fixed_ip" and r["send_status"] == "submitted"
    for i in (1, 2):
        first = next(r for r in tracked if r["target_version"] == i)
        edge = first["decision_anchor_ns"]
        assert 0 <= edge - start - i * 800_000_000 <= 40_000_000
        label = next(x for x in labels if x["target_version"] == i)
        assert label["target_N"] == goals[i] and label["state"].target_n[0] == goals[i]
        assert label["state"].command_time_ns.min() < edge
        assert label["state"].force_time_ns.min() < edge
        assert label["error_N"] == pytest.approx(goals[i] - first["force_mean_N"])
        prior = [x for x in labels if x["target_version"] == i - 1]
        assert prior[-1]["future_N"][50] is None
        assert prior[0]["future_N"][200] is not None


def test_batch_force_monitor_spans_trace_boundaries(modules, tmp_path):
    from types import SimpleNamespace

    from fv01a_ui import display_row, monitor_row

    from lerobot.force_control.trace import BenchTrace
    from lerobot.force_student.fv01a import BatchForce
    from lerobot.sensors.x518 import X518ChannelConfig, X518SensorConfig
    from tests.sensors.x518_fake_server import ModbusServer

    with ModbusServer() as server:
        config = X518SensorConfig(
            host="127.0.0.1",
            port=server.port,
            required=True,
            sample_rate_hz=400,
            expected_unit=None,
            max_age_ms=50,
            channels={
                "left.normal_force": X518ChannelConfig(channel=2),
                "right.normal_force": X518ChannelConfig(channel=1),
            },
        )
        force = BatchForce(config, 50)
        assert monitor_row(force) is None and not force.sensor.has_resources
        seen = []
        try:
            for i in (1, 2):
                force.connect()
                trace = BenchTrace(tmp_path / str(i), force.sensor, {})
                trace.start()
                try:
                    for _ in range(5):
                        row = display_row(None, None, force)
                        assert row["force_valid"]
                        seen.append(row["force_right_N"])
                finally:
                    receipt = trace.close(terminal_state="DISABLED", complete=True)
                    force.disconnect()
                assert not force.has_resources and force.sensor.is_connected
                rows = modules[1].read_rows(trace.root, "raw_force.jsonl")
                assert [r["sequence"] for r in rows] == list(
                    range(receipt["start_sequence"], receipt["end_sequence"])
                )
                if i == 1:
                    first_end = receipt["end_sequence"]
                else:
                    assert receipt["start_sequence"] > first_end
                force.gripper = SimpleNamespace(
                    receive_timestamp_ns=time.perf_counter_ns(), position_deg=-180
                )
                assert monitor_row(force)["q_measured_deg"] == -180
                for _ in range(5):
                    row = display_row(None, None, force)
                    assert row["force_valid"] and "q_sent_deg" not in row
                    seen.append(row["force_right_N"])
                assert "q_measured_deg" not in row
            assert all(b > a for a, b in zip(seen, seen[1:], strict=False))
            assert server.connections == 1
            server.fail.set()
            deadline = time.monotonic() + 2
            while force.sensor.is_connected and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not monitor_row(force)["force_valid"]
            with pytest.raises(RuntimeError):
                force.connect()
            assert server.connections == 1
        finally:
            force.close()
        assert not force.sensor.has_resources and monitor_row(force) is None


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
