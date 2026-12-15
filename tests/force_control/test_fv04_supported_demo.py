"""Verify split, motion and approval isolation for stationary demonstration sessions, without devices."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from lerobot.force_student import fv04_station as s
from tests.force_control.test_fv04_unload import extended_read


@pytest.fixture
def prog(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv04_teacher_station")


def fixture(prog, base, name):
    lock = prog.frozen_table()
    prog.exclusive(base / "lock.json", lock)
    split, slot = name.split("-")
    rows = [x for x in s.demo_order() if x["split"] == split and x["slot"] == slot]
    batch = {
        "demo_group": name,
        "purpose": s.DEMO_PURPOSE,
        "through": 24,
        "code": lock["code"],
        "authority_id": "unit",
        "path": base.resolve().as_posix(),
        "authorization_source": "unit mock only",
        "opening_authorization": "unit mock only",
        "lock": prog.sha256_file(base / "lock.json"),
        "mode": s.FIXED_PLACEMENT,
        "placement_id": "unit only",
        "previous_sha256": "fixture",
        "initial_range": list(s.DEMO_START[slot]),
        "fixed_slot": slot,
        "new_physical_setup": True,
        "order": rows,
        "max_cycles": len(rows),
        "safety_scope": dict.fromkeys(
            (
                "fixed_supported",
                "hands_clear",
                "emergency_stop_staffed",
                "operator_present",
                "stationary",
                "automatic_return_on_normal",
            ),
            True,
        ),
    }
    prog.exclusive(base / "start.json", {"slot": slot, "batch": "unit", "lock": batch["lock"]})
    batch["run_sha256"] = prog.sha256_file(base / "start.json")
    prog.exclusive(base / "onsite.json", batch)
    prog.exclusive(base / "running.json", {"scope": s.digest(batch), "launch": batch["run_sha256"]})
    return lock, batch


@pytest.mark.parametrize("name", s.DEMO_BLOCKS)
def test_teacher_only_one_placement(prog, tmp_path, name):
    from fv04_cycles import Supervisor
    from fv04_regrasp import approval_for

    lock, batch = fixture(prog, tmp_path, name)
    rows = s.demo_group(batch, lock)
    assert rows == batch["order"] and len(rows) == (8 if name.startswith("train") else 4)
    assert sum(r["target_N"] == 2 for r in rows) * 2 == len(rows)
    r = rows[0]
    d = tmp_path / r["station"]
    d.mkdir()
    dec = Supervisor(None, None, None, tmp_path, batch).decision(r, 0)
    prog.exclusive(d / "local-ready.json", dec)
    cfg = SimpleNamespace(
        runtime=SimpleNamespace(object_id="development_bottle_" + r["slot"]),
        student=None,
        teacher=SimpleNamespace(kp_deg_per_N=2.0, ki_deg_per_N_s=25.0),
    )
    policy = SimpleNamespace(adaptive=None, learned=False, source="fixed_ip")
    info = {**r, "profile": s.DEMO_PROFILE, "tune_sha256": lock["tune"], "revision": lock["code"]}
    user = approval_for(batch, info, r, dec, d, "pytest")
    s.check_development(d, user, info, cfg, policy, dec["when"] + 1)
    with pytest.raises(ValueError):
        s.check_development(
            d, {**user, "purpose": "two_bottle_development"}, info, cfg, policy, dec["when"] + 1
        )
    cfg.teacher.ki_deg_per_N_s = 18.0
    with pytest.raises(ValueError):
        s.check_development(d, user, info, cfg, policy, dec["when"] + 1)
    cfg.teacher.ki_deg_per_N_s = 25.0
    policy.source = "adaptive_ip"
    with pytest.raises(ValueError):
        s.check_development(d, user, info, cfg, policy, dec["when"] + 1)
    for extra in [
        {"new_physical_setup": False},
        {"initial_range": [-270.0, 0.0]},
        {"through": 48},
        {"placement_id": ""},
        {"mode": "manual"},
    ]:
        with pytest.raises(ValueError):
            s.demo_group({**batch, **extra}, lock)
    for extra in [{"methods": {"fixed": [0.5, 18.0]}}, {"order": list(reversed(s.demo_order()))}]:
        with pytest.raises(ValueError):
            s.demo_group(batch, {**lock, **extra})
    with pytest.raises((ValueError, FileNotFoundError)):
        s.cycle_index(tmp_path, batch, lock, rows[1])
    (tmp_path / "STOP").touch()
    with pytest.raises(ValueError):
        s.cycle_index(tmp_path, batch, lock, r)


@pytest.mark.parametrize("name", s.DEMO_BLOCKS)
def test_first_pose_only_on_first_read(prog, tmp_path, name):
    lock, batch = fixture(prog, tmp_path, name)
    rows = s.demo_group(batch, lock)

    def read(q):
        raw = extended_read()
        for b in raw["angle_batches"]:
            for j in b["feedback"]:
                if j["name"] == "gripper":
                    j["position_deg"] = q
        return raw

    pose = batch["initial_range"][1] - 0.25
    x = read(pose)
    assert s.check_start_read(x, "fixture", batch, rows[0])["deg"] == pose
    assert s.check_start_read(read(-252.0), "fixture", batch, rows[1])["deg"] == -252.0
    with pytest.raises(ValueError):
        s.check_start_read(x, "fixture", batch, rows[1])
    with pytest.raises(ValueError):
        s.check_return_read(x, "fixture", ending=True)
    with pytest.raises(ValueError):
        s.check_start_read(read(pose + 0.26), "fixture", batch, rows[0])
    x["raw_force"][0]["values"]["left.normal_force"] = 0.11
    with pytest.raises(ValueError):
        s.check_start_read(x, "fixture", batch, rows[0])


def test_after_d14_only_unused_row_and_return_pose(prog, tmp_path):
    lock, batch = fixture(prog, tmp_path, "train-A")
    batch.update(
        continuation_after=s.D14_OBSERVATION,
        previous_sha256=s.D14_OBSERVATION,
        new_physical_setup=False,
        initial_range=[-253.0, -251.0],
    )
    batch["order"] = s.demo_group(batch, lock)
    assert [x["station"] for x in batch["order"]] == ["D16"]
    for change in (
        {"continuation_after": None},
        {"previous_sha256": "bad"},
        {"new_physical_setup": True},
        {"initial_range": list(s.DEMO_START["A"])},
        {"demo_group": "train-B"},
        {"demo_group": "dev-A"},
    ):
        with pytest.raises(ValueError):
            s.demo_group({**batch, **change}, lock)
    row = batch["order"][0]
    data = extended_read()
    s.check_start_read(data, "fixture", batch, row)
    with pytest.raises(ValueError):
        s.check_start_read(data, "fixture", batch, s.demo_order()[13])
    for a in data["angle_batches"]:
        for x in a["feedback"]:
            if x["name"] == "gripper":
                x["position_deg"] = -246.0
    with pytest.raises(ValueError):
        s.check_start_read(data, "fixture", batch, row)


def test_no_training_modules_in_teacher_spawn():
    import subprocess
    import sys

    program = Path(__file__).resolve().parents[2] / "examples/force_student/fv04_teacher_entry.py"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy,sys;runpy.run_path(sys.argv[1],run_name='__mp_main__');"
            "assert not set(sys.modules).intersection({'torch','fv04_teacher_station','fv04_regrasp','tkinter'})",
            str(program),
        ],
        check=True,
    )


def test_approved_d02_start_applies_only_to_first_read(prog, tmp_path):
    lock, batch = fixture(prog, tmp_path, "train-B")
    batch.update(first_read=s.D02_READ, start_once=dict(s.D02_START))
    rows = s.demo_group(batch, lock)
    data = extended_read()
    for a in data["angle_batches"]:
        for x in a["feedback"]:
            if x["name"] == "gripper":
                x["position_deg"] = -248.04347
    assert s.check_start_read(data, "fixture", batch, rows[0])["deg"] == -248.04347
    for change in [
        {"first_read": "unlinked"},
        {"start_once": {"goal_deg": -247.0, "tolerance_deg": 2.0}},
        {"demo_group": "dev-B"},
    ]:
        with pytest.raises(ValueError):
            s.demo_group({**batch, **change}, lock)
    for r in rows[1:]:
        with pytest.raises(ValueError):
            s.check_start_read(data, "fixture", batch, r)
    with pytest.raises(ValueError):
        s.check_return_read(data, "fixture", ending=True)
    data["raw_force"][0]["values"]["right.normal_force"] = 0.11
    with pytest.raises(ValueError):
        s.check_start_read(data, "fixture", batch, rows[0])


def test_dev_b_after_interruption_cannot_repeat_or_change_initial_state(prog, tmp_path):
    lock, batch = fixture(prog, tmp_path, "dev-B")
    batch.update(
        continuation_after=s.D20_OBSERVATION,
        previous_sha256=s.D20_OBSERVATION,
        new_physical_setup=False,
        initial_range=[-253.0, -251.0],
    )
    batch["order"] = s.demo_group(batch, lock)
    assert [r["station"] for r in batch["order"]] == ["D21", "D22"]
    for q in s.demo_order()[18:20]:
        with pytest.raises(ValueError):
            s.check_start_read(extended_read(), "fixture", batch, q)
    for row in batch["order"]:
        x = extended_read()
        s.check_start_read(x, "fixture", batch, row)
        x["angle_batches"][0]["feedback"][-1]["position_deg"] = -250.0
        with pytest.raises(ValueError):
            s.check_start_read(x, "fixture", batch, row)
    for extra in [
        {"new_physical_setup": True},
        {"continuation_after": s.D14_OBSERVATION},
        {"initial_range": list(s.DEMO_START["B"])},
        {"demo_group": "train-B"},
        {"previous_sha256": "bad"},
    ]:
        with pytest.raises(ValueError):
            s.demo_group({**batch, **extra}, lock)
