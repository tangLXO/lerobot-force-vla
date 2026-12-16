"""Q fixtures never connect to a controller, synthesize a field grant or start a physical session."""

from __future__ import annotations

import importlib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from lerobot.force_student import fv04_station as station
from lerobot.force_student.fv04_ds42 import (
    DS_ID,
    DS_SOURCE,
    Q_MODE,
    Q_PROFILE,
    Q_PURPOSE,
    check_q_policy,
    q_order,
)


@pytest.fixture
def program(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv04_regrasp")


def test_q_registration_is_distinct_and_balanced(program):
    rows = q_order()
    assert len(rows) == 48
    assert [r["station"] for r in rows] == [f"Q{i:02}" for i in range(1, 49)]
    assert [(r["slot"], r["target_N"], r["method"]) for r in rows[::4]] == [
        ("A", 2, "DS"),
        ("A", 3, "T"),
        ("B", 2, "DS"),
        ("B", 3, "T"),
        ("B", 2, "T"),
        ("B", 3, "DS"),
        ("A", 3, "DS"),
        ("A", 2, "T"),
        ("A", 3, "T"),
        ("A", 2, "DS"),
        ("B", 3, "T"),
        ("B", 2, "DS"),
    ]
    assert [r["method"] for r in rows[:4]] == ["DS", "T", "T", "DS"]
    assert set(Counter((r["slot"], r["target_N"], r["method"]) for r in rows).values()) == {6}
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["pair"] == b["pair"] and a["method"] != b["method"]
        assert a["slot"] == b["slot"] and a["target_N"] == b["target_N"]
    assert len(q_order("A")) == 32 and {r["slot"] for r in q_order("A")} == {"A"}
    assert program.plan()[0]["station"] == "V01" and station.demo_order()[0]["station"] == "D01"
    with pytest.raises(ValueError, match="Condition"):
        program.assemble(None, None, None, {**rows[0], "method": "MLP-Summary"})
    with pytest.raises(ValueError, match="Condition"):
        program.assemble(None, None, None, {**rows[0], "target_N": 3})


def test_same_name_wrong_checkpoint_is_rejected_before_loading(program, monkeypatch, tmp_path):
    module = importlib.import_module("fv04_station_model")
    old = program.WEIGHTS["MLP-Summary"][1]
    monkeypatch.setattr(module, "checkpoint", lambda *_: (tmp_path / "sim.pt", old))
    monkeypatch.setattr(module, "load_inference", lambda *_: pytest.fail("Loaded wrong weights"))
    with pytest.raises(ValueError, match="Different model"):
        module.station_model(tmp_path, DS_SOURCE)


def info_for(method):
    return {
        "method": method,
        "profile": Q_PROFILE,
        "slot": "A",
        "target_N": 2.0,
        "policy": dict(DS_ID) if method == "DS" else {"method": "fixed_ip", "sha256": "test"},
        "teacher": {"kp_deg_per_N": 2.0, "ki_deg_per_N_s": 25.0},
        "adaptive": None,
        "adaptive_sha256": None,
    }


@pytest.mark.parametrize(
    "key,bad",
    [
        ("sha256", "old"),
        ("epoch", 100),
        ("seed", 43),
        ("training_source", "open_b"),
        ("method", "MLP-History"),
    ],
)
def test_ambiguous_summary_receipt(key, bad):
    info = info_for("DS")
    check_q_policy("DS", info)
    info["policy"][key] = bad
    with pytest.raises(ValueError, match="identity"):
        check_q_policy("DS", info)


def test_teacher_source_fixed_and_independent():
    info = info_for("T")
    check_q_policy("T", info)
    info["teacher"].update(kp_deg_per_N=0.5, ki_deg_per_N_s=18.0)
    with pytest.raises(ValueError, match="identity"):
        check_q_policy("T", info)
    with pytest.raises(ValueError, match="identity"):
        check_q_policy("DS", info_for("T"))


def scope(tmp_path, program, limit=4):
    lock = program.q_lock("AB", "unit")
    program.exclusive(tmp_path / "lock.json", lock)
    batch = {
        "code": "unit",
        "mode": Q_MODE,
        "purpose": Q_PURPOSE,
        "through": limit,
        "path": tmp_path.resolve().as_posix(),
        "prior_unloaded": True,
        "site_ready": True,
        "placements": [
            {"station": r["station"], "session": "test", "unit_id": r["slot"], "load_history": "unit"}
            for r in lock["order"][:limit]
        ],
        "authority_id": "test",
        "authorization_source": "unit-test-only",
        "lock": program.sha256_file(tmp_path / "lock.json"),
    }
    # Deliberately missing any opening authority, rehearsal or physical evidence.
    program.exclusive(tmp_path / "onsite.json", batch)
    return batch, lock


@pytest.mark.parametrize(
    "change",
    [
        {"purpose": station.DEMO_PURPOSE},
        {"mode": station.FIXED_PLACEMENT},
        {"prior_unloaded": None},
        {"site_ready": False},
        {"through": 5},
        {"through": 0},
        {"placements": []},
    ],
)
def test_no_reuse_of_previous_scopes(program, tmp_path, change):
    batch, lock = scope(tmp_path, program)
    station.check_q_batch(batch, lock)
    with pytest.raises(ValueError):
        station.check_q_batch({**batch, **change}, lock)
    with pytest.raises(ValueError):
        station.check_q_batch(batch, {**lock, "weights": program.WEIGHTS})
    with pytest.raises(ValueError):
        station.check_q_batch(batch, {**lock, "order": list(reversed(lock["order"]))})


def row_end(program, base, batch, item, **changes):
    parent = base / item["station"]
    parent.mkdir()
    closed = {
        "item": item,
        "reviewed": True,
        "disabled": True,
        "closed": True,
        "window": True,
        "force": False,
        "batch_sha256": station.digest(batch),
        **changes,
    }
    program.exclusive(parent / "closed.json", closed)
    program.exclusive(
        parent / "observed.json",
        {
            "closed_sha256": program.sha256_file(parent / "closed.json"),
            "normal": True,
            "unloaded": True,
            "intervention": False,
            "opening_sha256": "test-only",
        },
    )


@pytest.mark.parametrize("index", [0, 1])
def test_q_owner_rechecks_identity(program, tmp_path, monkeypatch, index):
    batch, lock = scope(tmp_path, program)
    monkeypatch.setattr(station, "opening_manifest", lambda *_: "test-only")
    if index:
        row_end(program, tmp_path, batch, lock["order"][0])
    item = lock["order"][index]
    d = tmp_path / item["station"]
    d.mkdir()
    local = {
        "item": item,
        "id": "test",
        "site": batch["path"],
        "decision": Q_MODE,
        "safety_confirmed": True,
        "when": 10,
    }
    program.exclusive(d / "local-ready.json", local)
    info = {**info_for(item["method"]), "revision": "unit", "tune_sha256": lock["tune"]}
    approval = program.approval_for(batch, info, item, local, d, item["station"])
    cfg = SimpleNamespace(
        student=None if index else SimpleNamespace(checkpoint_sha256=DS_ID["sha256"]),
        runtime=SimpleNamespace(object_id="development_bottle_A"),
        teacher=SimpleNamespace(kp_deg_per_N=2, ki_deg_per_N_s=25),
    )
    policy = SimpleNamespace(
        identity=info["policy"], learned=not index, source="fixed_ip" if index else "student", adaptive=None
    )
    station.check_development(d, approval, info, cfg, policy, 11)
    if index:
        cfg.teacher.kp_deg_per_N = 0.5
    else:
        cfg.student.checkpoint_sha256 = program.WEIGHTS["MLP-Summary"][1]
    with pytest.raises(ValueError):
        station.check_development(d, approval, info, cfg, policy, 11)


def test_force_miss_may_progress_only_after_unload_and_review(program, tmp_path, monkeypatch):
    batch, lock = scope(tmp_path, program, 48)
    order = lock["order"]
    assert program.next_row(tmp_path, 48) == order[0]
    row_end(program, tmp_path, batch, order[0])
    with pytest.raises(FileNotFoundError):
        program.next_row(tmp_path, 48)
    monkeypatch.setattr(program, "opening_manifest", lambda *_: "test-only")
    assert program.next_row(tmp_path, 48) == order[1]
    for item in order[1:32]:
        row_end(program, tmp_path, batch, item)
    with pytest.raises(ValueError, match="32-row"):
        program.next_row(tmp_path, 48)


def test_interruption_blocks_next_row(program, tmp_path):
    batch, lock = scope(tmp_path, program)
    row_end(program, tmp_path, batch, lock["order"][0], reviewed=False, window=False)
    with pytest.raises(ValueError, match="Unresolved"):
        program.next_row(tmp_path, 4)
    with pytest.raises(ValueError, match="scope"):
        program.next_row(tmp_path, 48)


def test_bad_owner_clock_is_a_failure_and_requires_a_separate_proof(program, tmp_path, monkeypatch):
    item = q_order()[0]
    d = tmp_path / item["station"]
    d.mkdir()
    info = {**info_for("DS"), "revision": "unit"}
    score = {
        "status": "invalid_evidence",
        "complete": False,
        "accepted": 0,
        "first_submit_ns": None,
        "evidence_errors": ["non-contiguous Owner decisions"],
    }
    initial = {
        "controller": info,
        "physical": False,
        "window_pass": False,
        "force_pass": False,
        "score": score,
    }
    program.exclusive(d / "preflight.json", info)
    program.exclusive(d / "execution.json", initial)
    program.exclusive(tmp_path / "lock.json", program.q_lock("AB", "unit"))
    monkeypatch.setattr(program, "read_stream", lambda _: ([], [], {}, initial))
    monkeypatch.setattr(program, "rescore", lambda *_: score)
    ev = program.rejected_rehearsal(d, initial, item)
    assert ev["complete"] is False and ev["accepted"] == 0 and not ev["passed"] and "band" not in ev
    program.exclusive(
        tmp_path / "through_48.json",
        {
            "lock": program.sha256_file(tmp_path / "lock.json"),
            "receipts": [
                {**item, "contract": program.digest(info), "receipt": ev["receipt"], "window": False}
            ],
        },
    )
    with pytest.raises(ValueError, match="Missing same-condition"):
        program.mock_ready(tmp_path, item, info)
    for flag in ("physical", "window_pass", "force_pass"):
        with pytest.raises(ValueError, match="Invalid incomplete"):
            program.rejected_rehearsal(d, {**initial, flag: True}, item)
    monkeypatch.setattr(program, "rescore", lambda *_: {**score, "accepted": 1})
    with pytest.raises(ValueError, match="Unverified rejected"):
        program.rejected_rehearsal(d, initial, item)


def test_preview_uses_q_lock_without_a_site_or_action(program, tmp_path):
    tk = pytest.importorskip("tkinter")
    try:
        win = tk.Tk()
    except tk.TclError:
        pytest.skip("No Tk display")
    win.withdraw()
    try:
        ui = importlib.import_module("fv04_regrasp_ui")
        lock = program.q_lock("A", "test")
        program.exclusive(tmp_path / "lock.json", lock)
        site = tmp_path / "no-site"
        panel = ui.Station(tk, win, tmp_path, tmp_path, tmp_path, site, preview=True)
        assert panel.limit == 32 and panel.item == q_order("A")[0]
        assert DS_ID["sha256"][:8] in panel.goal["text"]
        panel.present(panel.order[1])
        assert "2/25" in panel.goal["text"] and panel.primary["state"] == "disabled"
        assert not site.exists()
    finally:
        win.destroy()


def test_no_start_and_partial_logs_keep_allocations(program, tmp_path):
    report = importlib.import_module("fv04_q_report")
    scope(tmp_path, program, 4)
    d = tmp_path / "Q01"
    d.mkdir()
    program.exclusive(d / "local-ready.json", {"when": 10})
    report.field_snapshot(tmp_path, tmp_path / "metrics")
    summary = program.read(tmp_path / "metrics/summary.json")
    assert summary["groups"]["DS"]["started"] == 1
    assert summary["groups"]["DS"]["takeover"] == 0
    assert summary["groups"]["DS"]["anomaly"] == 1
    assert summary["groups"]["T"]["not_started"] == 2
    assert summary["unscored_pairs"] == 2


def test_stage_binds_q_identity_and_keeps_force_misses(program, tmp_path, monkeypatch):
    batch, lock = scope(tmp_path, program, 48)
    monkeypatch.setattr(station, "opening_manifest", lambda *_: "test-only")
    monkeypatch.setattr(program, "opening_manifest", lambda *_: "test-only")
    for item in lock["order"][:32]:
        d = tmp_path / item["station"]
        (d / "physical-01/trace").mkdir(parents=True)
        (d / "isolated-mock").mkdir()
        (d / "opening-01").mkdir()
        program.exclusive(d / "opening-01/closed.json", {"unit_test_only": True})
        info = {**info_for(item["method"]), "slot": item["slot"], "target_N": item["target_N"]}
        for name in (
            "local-ready.json",
            "physical-consumed.json",
            "approval.json",
            "owner-claimed.json",
            "open-passive.json",
            "post-stop.json",
            "physical-01/preflight.json",
            "isolated-mock/execution.json",
            "physical-01/trace/manifest.json",
        ):
            program.exclusive(d / name, {"unit_test_only": item["station"]})
        result = d / "physical-01/execution.json"
        program.exclusive(
            result,
            {
                "unit_test_only": True,
                "code": "unit",
                "physical": True,
                "controller": info,
                "window_pass": True,
                "force_pass": False,
                "score": {
                    "accepted": 3,
                    "sha256": info["policy"]["sha256"],
                    "window": {"target_n": item["target_N"]},
                },
            },
        )
        program.exclusive(
            d / "closed.json",
            {
                "item": item,
                "version": "unit",
                "receipt": program.sha256_file(result),
                "reviewed": True,
                "disabled": True,
                "closed": True,
                "batch_sha256": station.digest(batch),
            },
        )
        assert program.report_unload(tmp_path, item, True, True, intervention=False)
    evidence = station.stage_binding(tmp_path, 32)
    assert evidence["verified_by_method"] == {"DS": 16, "T": 16}
    program.exclusive(tmp_path / "interim.json", evidence)
    assert program.next_row(tmp_path, 48)["station"] == "Q33"
    (tmp_path / "Q01/physical-01/execution.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="changed"):
        program.next_row(tmp_path, 48)


def test_incomplete_pair_keeps_failed_attempts(program, tmp_path):
    report = importlib.import_module("fv04_q_report")
    rows = [
        {
            **r,
            "physical": False,
            "started": i < 3,
            "complete": i < 2,
            "passed": i == 1,
            "band": [0.76, 0.9, 0, None][i],
            "accepted": 149 if i < 2 else 0,
            "first_submit_ms": 24 if i < 2 else None,
        }
        for i, r in enumerate(q_order()[:4])
    ]
    out = tmp_path / "report"
    report.write_results(out, rows, physical=False, code="test")
    summary = program.read(out / "summary.json")
    assert summary["complete_pairs"] == 1 and summary["unscored_pairs"] == 1
    assert summary["groups"]["DS"]["not_started"] == 1
    assert summary["groups"]["T"]["interrupted"] == 1
    pairs = report.paired_rows(rows)
    assert pairs[0]["DS_minus_T_band"] == pytest.approx(-0.14)
    assert pairs[0]["DS_minus_T_passed"] == -1 and pairs[1]["DS_minus_T_passed"] is None
