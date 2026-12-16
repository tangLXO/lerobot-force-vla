"""No-device tests for the continuous gripper schedule, immutable grant and outward receipts."""

import csv
import json
from copy import deepcopy
from dataclasses import asdict, replace

import pytest

from lerobot.force_rl.fv05_continuous import Program
from lerobot.force_student import fv05_station as station
from lerobot.force_student.fv04_station import RETURN_LIMITS, check_return_read, digest, opening_manifest
from lerobot.force_student.fv05_online import ContinuousWindow
from tests.force_control.test_fv04_unload import mock_run, reading
from tests.force_control.test_fv05_continuous_station import RANDOM_SPEC, continuous
from tests.force_control.test_fv05_continuous_ui import default_panel as panel_fixture
from tests.force_control.test_fv05_pilot_station import batch as pilot_batch, write
from tests.force_control.test_fv05_pilot_ui import pilot as pilot_module

batch = pilot_batch
pilot = pilot_module
default_panel = panel_fixture


def scheduled_batch(batch):
    p = Program(5, starts_deg=[-252, -250, -251, -251, -249.5], random=RANDOM_SPEC)
    site, lock, grant = continuous(batch, p)
    lock["return_limits"] = station.batch_return_limits(p)
    grant["lock"] = write(site / "lock.json", lock)
    return site, lock, grant, p


def test_initial_position_enters_preview_and_prepared_plan(default_panel):
    panel, _ = default_panel
    panel.total.setText("5")
    assert panel.program().start_at(1) == -252
    panel.starts.setText("250.5")
    assert all(panel.program().start_at(i) == -250.5 for i in range(1, 6))
    panel.starts.setText("252，−250, -251,251,249.5")
    plan = panel.program()
    assert plan.starts_deg == [-252, -250, -251, -251, -249.5]
    assert plan.cycle(1) == plan.cycle(2)
    assert [e.offset_ms for e in plan.events(1)] == [e.offset_ms for e in plan.events(2)]
    assert panel.table.item(0, 6).text() == "-252 → -250"
    assert "同对起始开位不同" in panel.confirmation.text()
    panel.group.setValue(2)
    assert panel.table.item(0, 6).text() == "-249.5 → -249.5"
    panel.prepare_button.click()
    assert panel.worker.settings["program"] == asdict(plan)
    assert not panel.starts.isEnabled() and not panel.worker.writes
    panel.site.mkdir(parents=True)
    panel.stop_button.click()
    assert json.loads((panel.site / "stop-ui.json").read_bytes())["reason"] == "停止按钮"
    assert panel.worker.writes == [b"STOP\n"]


@pytest.mark.parametrize("text", ["", "0", "270", "-271", "nan", "inf", "250,251", "252,,251"])
def test_invalid_positions_block_preparation(default_panel, text):
    panel, _ = default_panel
    panel.starts.setText(text)
    panel.prepare_button.click()
    assert not panel.worker.active and "起始开位" in panel.status.text()


def test_restore_parameters_without_approval_or_execution(default_panel, pilot):
    panel, _ = default_panel
    panel.total.setText("5")
    panel.starts.setText("252,252,250.5,250.5,251")
    panel.burst_fields["budget_deg"].setText("50")
    panel.edits["q_lr"].setText("0.00003")
    plan = panel.program()
    params = panel.settings(plan)
    folder = panel.desktop / "outputs/fv05_v3/field/1234"
    folder.mkdir(parents=True)
    lock = {"study": pilot.CONTINUOUS, "program": asdict(plan), "configs": pilot.configs(params)}
    write(folder / "grant.json", {"lock": write(folder / "lock.json", lock)})
    panel.total.setText("9")
    panel.edits["q_lr"].setText("0.1")
    panel.starts.setText("250")
    panel.restore_button.click()
    assert panel.program() == plan and panel.settings(plan) == params
    assert panel.token is None and not panel.worker.active and not panel.worker.writes
    assert not panel.launch.isEnabled() and not any(w.isChecked() for w in panel.boxes.values())
    assert panel.person.text() == "" and panel.history.text() == ""
    write(folder / "lock.json", {**lock, "program": asdict(Program(99))})
    panel.restore_button.click()
    assert "载入失败" in panel.status.text() and panel.program() == plan


@pytest.mark.parametrize(
    "travel,timeout", [(50, 2.5), (50.01, 4), (1, 2), (30, 0), ("nan", 3.5), (50, "inf")]
)
def test_custom_return_rejects_invalid_values(default_panel, travel, timeout):
    panel, _ = default_panel
    panel.return_travel.setText(str(travel))
    panel.return_timeout.setText(str(timeout))
    panel.prepare_button.click()
    assert not panel.worker.active and "回开" in panel.status.text()


@pytest.mark.parametrize("goal,travel,timeout", [(-255, 50, 3.5), (-252, 35, 3), (-253, 15, 2)])
def test_configured_return_bound_to_new_approval(batch, pilot, goal, travel, timeout):
    from fv04_unload import fixture_cases

    from lerobot.force_control.opening import OpeningPosition

    p = Program(5, starts_deg=None if goal == -252 else [goal])
    site, lock, grant = continuous(batch, p)
    motion = station.return_motion(travel, timeout)
    lock.update(return_limits=station.batch_return_limits(p, motion), return_motion=motion)
    grant.update(lock=write(site / "lock.json", lock), return_stroke_deg=travel, return_motion=motion)
    item = station.check_scope(site, grant, lock, 1)
    limits = station.approved_return(grant, item)
    assert limits == {**RETURN_LIMITS, "goal_deg": goal, **motion}
    for case, profile in fixture_cases(lock):
        assert profile == limits
        OpeningPosition(measured_deg=case[0], **profile)
    assert fixture_cases(lock)[-1][0][0] == goal + travel
    if travel == 50:
        assert check_return_read(
            reading(-224.85325846526072), "fixture", goal_deg=goal, travel=travel, timeout=timeout
        )["deg"] == pytest.approx(-224.853258)
    for changed in ({"max_seconds": timeout + 1}, {"max_travel_deg": travel - 1}):
        with pytest.raises(ValueError):
            station.check_scope(site, {**grant, "return_motion": {**motion, **changed}}, lock, 1)
    with pytest.raises(ValueError):
        check_return_read(
            reading(goal + travel + 0.01), "fixture", goal_deg=goal, travel=travel, timeout=timeout
        )


def test_fifth_grasp_long_return_requires_fresh_bound_limits(batch, pilot):
    from fv04_unload import fixture_cases

    p = Program(5, starts_deg=[-255.0])
    site, lock, grant = continuous(batch, p)
    lock["return_limits"] = station.batch_return_limits(p)
    grant["lock"] = write(site / "lock.json", lock)
    with pytest.raises(ValueError, match="travel permission"):
        station.check_scope(site, grant, lock, 1)
    grant["return_stroke_deg"] = 29.0
    station.check_scope(site, grant, lock, 1)
    limits = station.approved_return(grant, lock["order"][4])
    assert limits == {**RETURN_LIMITS, "goal_deg": -255.0, "max_travel_deg": 29.0}
    assert fixture_cases(lock)[-1][0][0] == -226.0
    raw = reading(-226.75481214559875)
    with pytest.raises(ValueError):
        check_return_read(raw, "fixture", goal_deg=-255)
    assert check_return_read(raw, "fixture", goal_deg=-255, travel=29)["deg"] == -226.75481214559875
    for q, cap in ((-225.99, 29), (-226, 30), (-256, 29)):
        with pytest.raises(ValueError):
            check_return_read(reading(q), "fixture", goal_deg=-255, travel=cap)
    assert Program(2, starts_deg=[-255, -252]).max_return_stroke() == 26.0


def test_legacy_program_and_default_limits():
    legacy = asdict(Program(3))
    del legacy["starts_deg"]
    assert ContinuousWindow.read_program(legacy).return_at(3) == RETURN_LIMITS["goal_deg"]
    assert station.batch_return_limits(Program(3)) == RETURN_LIMITS
    for invalid in ([True], [250], [-270], [float("nan")], [], "250"):
        with pytest.raises(ValueError):
            Program(3, starts_deg=invalid)
    with pytest.raises(ValueError):
        Program(3).return_at(4)


@pytest.mark.parametrize("goal, contact", [(-255, -246), (-250, -246), (-250, -251.5)])
def test_first_position_fake_owner(pilot, tmp_path, goal, contact):
    import fv04_unload as motion

    start = -251.89
    dest = tmp_path / "initial-01"
    dest.mkdir()
    cfg = mock_run(dest)
    cfg.runtime = replace(cfg.runtime, object_id="fv05_initial_position")
    cfg.initial_position_deg = goal
    move = station.first_position_plan(
        reading(start),
        "fixture",
        {"soft_q_min_deg": -270, "soft_q_max_deg": 0},
        {**RETURN_LIMITS, "goal_deg": goal},
    )
    result = motion.run_motion(
        cfg,
        move,
        motion.StopChannel(tmp_path / "STOP"),
        dest,
        mock=(start, (start - contact) * 0.275, 0.275, 0.04),
    )
    assert result["valid"] is (contact > goal)
    if contact > goal:
        assert result["last_wire_deg"] == goal and abs(result["last_deg"] - goal) <= 1
    else:
        assert not result["reached"] and "接触" in result["error"]


def test_skip_if_ready_refuse_loaded_or_excessive_travel():
    safety = {"soft_q_min_deg": -270, "soft_q_max_deg": 0}
    assert station.first_position_plan(reading(-251.89), "fixture", safety, RETURN_LIMITS) is None
    loaded = reading(-255)
    loaded["raw_force"][-1]["values"]["right.normal_force"] = 0.2
    for raw in (loaded, reading(-220), reading(-270)):
        with pytest.raises(ValueError):
            station.first_position_plan(raw, "fixture", safety, RETURN_LIMITS)


def test_positions_bind_grant_export_rehearsal_and_pair_identity(batch, pilot):
    from fv04_unload import fixture_cases
    from fv05_field import _fixed_condition

    site, lock, grant, p = scheduled_batch(batch)
    first = station.check_scope(site, grant, lock, 1)
    assert first["start_deg"] == -252 and first["return_deg"] == -250
    assert _fixed_condition(first, p.cycle(1)) != _fixed_condition(lock["order"][1], p.cycle(2))
    assert station.approved_return(grant, first) == {**RETURN_LIMITS, "goal_deg": -250}
    assert lock["return_limits"]["goals_deg"] == [-251, -250, -249.5]
    cases = fixture_cases(lock)
    assert len(cases) == 6
    assert {limits["goal_deg"] for _, limits in cases} == {-251, -250, -249.5}
    pilot.write_schedule(site, lock["order"], program=p)
    with (site / "schedule.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    for n, row in enumerate(rows, 1):
        assert float(row["起始开位 (°)"]) == p.start_at(n)
        assert float(row["本抓回开目标 (°)"]) == p.return_at(n)
    for key in ("start_deg", "return_deg"):
        modified = deepcopy(lock)
        modified["order"][0][key] -= 1
        with pytest.raises(ValueError):
            station.validate_lock(modified)
        with pytest.raises(ValueError):
            station.approved_return(grant, modified["order"][0])
    with pytest.raises(ValueError):
        station.validate_lock({**lock, "return_limits": RETURN_LIMITS})


def test_opening_goal_changes_neither_direction_nor_unload_bound():
    assert check_return_read(reading(-250.1), "fixture", ending=True, goal_deg=-250)["deg"] == -250.1
    with pytest.raises(ValueError, match="开位不符.*-250.*-252"):
        check_return_read(reading(-250), "fixture", ending=True, goal_deg=-252)
    for q in (-251, -249, -223):
        with pytest.raises(ValueError, match="回开"):
            check_return_read(reading(q), "fixture", goal_deg=-250)
    assert check_return_read(reading(-224), "fixture", goal_deg=-250)["deg"] == -224
    loaded = reading(-250)
    loaded["raw_force"][-1]["values"]["left.normal_force"] = 0.11
    with pytest.raises(ValueError, match="bilateral"):
        check_return_read(loaded, "fixture", ending=True, goal_deg=-250)


def test_receipt_replay_uses_granted_goal_even_when_last_open_position_was_different(batch, pilot):
    from fv04_unload import local_return_request

    site, lock, grant, _ = scheduled_batch(batch)
    item = lock["order"][0]
    parent = site / item["station"]
    dest = parent / "opening-01"
    dest.mkdir(parents=True)
    (parent / "physical-01").mkdir()
    write(parent / "physical-01/preflight.json", {"settings_sha256": "fixture"})
    write(parent / "approval.json", {"batch_sha256": write(parent / "batch.json", grant)})
    write(
        parent / "closed.json",
        {
            "item": item,
            "reviewed": True,
            "version": lock["code"],
            "operator_stop": False,
            "batch_sha256": digest(grant),
        },
    )
    request = local_return_request(site, item, grant)
    request.update(trigger="fv05_batch_return", when=0)
    assert request["limits"]["goal_deg"] == -250
    pre, post = reading(-232), reading(-250.2)
    for group in ("angle_batches", "raw_force"):
        for sample in post[group]:
            for key in ("started_ns", "completed_ns", "timestamp_ns", "arrival_timestamp_ns"):
                if key in sample:
                    sample[key] += 4_000_000_000
            for joint in sample.get("feedback", []):
                joint["receive_timestamp_ns"] += 4_000_000_000
    motion = {
        "limits": {**request["limits"], "measured_deg": -232},
        "code": lock["code"],
        "valid": True,
        "physical": True,
        "released": True,
        "reached": True,
        "interruption": None,
        "shutdown": {
            "fault_disposition": {"disabled_feedback_observed": True},
            "transport_closed": True,
            "completed_ns": 3_000_000_000,
        },
    }
    closed = {
        "request": write(dest / "request.json", request),
        "before": write(dest / "unload-before.json", pre),
        "after": write(dest / "unload-after.json", post),
        "motion": write(dest / "return.json", motion),
        "state": check_return_read(post, "fixture", ending=True, goal_deg=-250),
        "item": item,
    }
    write(
        dest / "owner-claimed.json",
        {"request": closed["request"], "id": request["id"], "when": 2_000_000_000},
    )
    assert write(dest / "closed.json", closed) == opening_manifest(parent)
    motion["limits"]["goal_deg"] = -252
    closed["motion"] = write(dest / "return.json", motion)
    write(dest / "closed.json", closed)
    with pytest.raises(ValueError):
        opening_manifest(parent)
