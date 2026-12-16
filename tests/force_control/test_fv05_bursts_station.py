"""Offline tests with temporary fixture receipts. No station entry point or device access."""

import csv
import time
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from lerobot.force_rl.fv05_continuous import Program
from lerobot.force_student import fv05_station as station
from lerobot.force_student.fv05_online import Sequence
from tests.force_control.test_fv05_bursts_owner import window
from tests.force_control.test_fv05_continuous_station import RANDOM_SPEC, continuous
from tests.force_control.test_fv05_pilot_station import batch as pilot_batch, write
from tests.force_control.test_fv05_pilot_ui import pilot as pilot_module

batch = pilot_batch
pilot = pilot_module


def setup_batch(batch, randomized=False):
    n = len(RANDOM_SPEC["dwell_s"]) if randomized else 3
    probes = {
        "counts": [2, 1, 3, 2][:n],
        "amplitudes": [0.05, 0.03, 0.04, 0.02][:n],
        "ticks": [2, 3, 5, 4][:n],
        "seed": 905,
    }
    p = Program(5, random=RANDOM_SPEC if randomized else None, bursts=probes)
    site, lock, grant = continuous(batch, p)
    lock["template"] = asdict(p.exposure())
    grant.update(
        approved_exposure=lock["template"], bursts_confirmed=True, lock=write(site / "lock.json", lock)
    )
    return site, lock, grant, p


@pytest.mark.parametrize("randomized", [False, True])
def test_plan_binds_paired_bursts_envelope_and_confirmation(batch, pilot, randomized):
    site, lock, grant, p = setup_batch(batch, randomized)
    row = station.check_scope(site, grant, lock, 1)
    first, partner = row["bursts"], lock["order"][1]["bursts"]
    assert len(first) == sum(p.bursts["counts"])
    assert first == [asdict(event) for event in p.events(1)]
    assert partner == [{**first[0], "sign": -first[0]["sign"]}, *first[1:]]
    assert pilot._exposure(p, 0.05) == p.exposure()
    with pytest.raises(ValueError, match="峰值"):
        pilot._exposure(p, 0.2)
    with pytest.raises(ValueError):
        station.validate_lock({**lock, "template": {**lock["template"], "half_width": 0.2}})
    for key in ("offset_ms", "amplitude", "sign", "stage", "ticks"):
        altered = deepcopy(lock)
        altered["order"][1]["bursts"][2][key] += 1
        with pytest.raises(ValueError, match="Modified protocol"):
            station.validate_lock(altered)
    for value in (None, False, 1):
        with pytest.raises(ValueError, match="scheduled probes"):
            station.check_scope(site, {**grant, "bursts_confirmed": value}, lock, 1)
    if randomized:
        with pytest.raises(ValueError, match="calibrated"):
            station.check_scope(site, {**grant, "range_confirmed": False}, lock, 1)
    altered = deepcopy(grant)
    altered["approved_order"][1]["bursts"][0]["sign"] *= -1
    with pytest.raises(ValueError):
        station.check_scope(site, altered, lock, 1)


def test_decision_must_cover_both_random_force_and_bursts(batch, pilot, monkeypatch):
    site, lock, grant, _ = setup_batch(batch, True)
    monkeypatch.setattr(pilot, "verify_fixtures", lambda _site: grant["opening_rehearsal"])
    decision = {
        "action": "start",
        "challenge": "mock",
        "lock": grant["lock"],
        "study": lock["study"],
        "operator": "fixture",
        "history": "mock",
        "when": time.perf_counter_ns(),
        "ready": True,
        "supervised": True,
        "return": True,
        "training": True,
        "version_switch": True,
        "range_confirmed": True,
        "bursts_confirmed": True,
    }
    for key in ("bursts_confirmed", "range_confirmed", "version_switch"):
        with pytest.raises(ValueError):
            pilot.authorization(site, lock, {k: v for k, v in decision.items() if k != key}, "mock")
    simulated, _ = pilot.authorization(site, lock, decision, "mock")
    assert simulated["bursts_confirmed"] is simulated["range_confirmed"] is True
    assert not (site / "grant.json").exists()


def test_export_and_audit_distinguish_missed_partial_and_complete(batch, pilot):
    site, lock, _, p = setup_batch(batch, True)
    pilot.write_schedule(site, lock["order"])
    with (site / "schedule.csv").open(encoding="utf-8-sig", newline="") as stream:
        header, *rows = csv.reader(stream)
    assert len(rows) == p.total and "探针时机" not in header
    assert rows[3][-1] == "A4"
    for row, planned in zip(rows, lock["order"], strict=True):
        assert int(row[5]) == len(planned["bursts"])
        assert "首触建力" not in row[6]
        for text, event in zip(row[6].split(" | "), planned["bursts"], strict=True):
            assert f"第{event['stage'] + 1}段 +{event['offset_ms']} ms" in text
            assert f"{event['amplitude']}° × {event['ticks']}拍" in text
            assert ("闭向 +" if event["sign"] == 1 else "开向 -") in text
    events = lock["order"][0]["bursts"]
    audit = {"bursts": [dict(e, triggered=i < 5, complete=i < 3) for i, e in enumerate(events)]}
    assert pilot._burst_progress(events, audit) == "探针计划 8 次，已触发 5 次，已完整提交 3 次。"
    audit["bursts"][0]["sign"] *= -1
    with pytest.raises(ValueError, match="回执"):
        pilot._burst_progress(events, audit)


def test_preflight_verifies_actual_controller_events(batch):
    w = window(1)
    _, lock, _ = continuous(batch, Program(**w.program))
    policy = SimpleNamespace(window=w, sequence=Sequence(w))
    station._verify_bursts(policy, lock["order"][0])
    policy.sequence = Sequence(window(2))
    with pytest.raises(ValueError, match="probes"):
        station._verify_bursts(policy, lock["order"][0])


def test_existing_single_probe_without_bursts_field_uses_original_template_and_columns(batch, pilot):
    p = Program(3, probe1="step")
    site, lock, grant = continuous(batch, p)
    del lock["program"]["bursts"], grant["program"]["bursts"]
    grant["lock"] = write(site / "lock.json", lock)
    assert "bursts" not in station.check_scope(site, grant, lock, 1)
    assert asdict(pilot._exposure(p, 0.2)) == lock["template"]
    pilot.write_schedule(site, lock["order"])
    with (site / "schedule.csv").open(encoding="utf-8-sig", newline="") as stream:
        header, first, *_ = csv.reader(stream)
    assert header[5:7] == ["探针时机", "方向"]
    assert first[5:7] == ["第 2 段换力", "闭向"]


def coverage_program(total, *, automatic=True):
    probes = {
        "counts": [20, 20, 25, 25],
        "ticks": [5] * 4,
        "amplitudes": [0.04] * 4,
        "seed": 2026,
        "budget_deg": 10.8,
    }
    if automatic:
        probes["coverage_pct"] = 50.0
    return Program(total, random={**RANDOM_SPEC, "dwell_s": [4.0, 4.0, 5.0, 5.0]}, bursts=probes)


@pytest.mark.parametrize("automatic", [False, True])
def test_locked_budget_and_exported_feedback_coverage(batch, pilot, automatic):
    p = coverage_program(4, automatic=automatic)
    site, lock, grant = continuous(batch, p)
    lock["template"] = asdict(p.exposure())
    grant.update(
        approved_exposure=lock["template"], bursts_confirmed=True, lock=write(site / "lock.json", lock)
    )
    row = station.check_scope(site, grant, lock, 1)
    assert len(row["bursts"]) == 90
    wrong = deepcopy(grant)
    wrong["program"]["bursts"]["budget_deg"] += 0.25
    with pytest.raises(ValueError, match="program"):
        station.check_scope(site, wrong, lock, 1)
    pilot.write_schedule(site, lock["order"], program=p)
    with (site / "schedule.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 and rows[-1]["抓后更新"] == "A4"
    for row in rows:
        assert float(row["每抓累计附加角度上限 (°)"]) == 10.8
        assert float(row["计划累计附加角度 (°)"]) == pytest.approx(10.8)
        assert int(row["计划探针拍数"]) == 450
        assert int(row["名义反馈拍数"]) == 900
        assert float(row["计划探针占比 (%)"]) == 50
        assert row["目标探针占比 (%)"] == ("50.0" if automatic else "")


def test_space_check_counts_each_copy_of_the_detailed_schedule(tmp_path, pilot, monkeypatch):
    p = coverage_program(80)
    order = [station.planned(slot, {}, program=p) for slot in p.slots()]
    storage = SimpleNamespace(free=8 * 2**20)
    monkeypatch.setattr(pilot.shutil, "disk_usage", lambda _path: storage)
    with pytest.raises(ValueError, match="排程回执"):
        pilot._check_schedule_space(tmp_path, order)
    storage.free = 128 * 2**20
    pilot._check_schedule_space(tmp_path, order)


def test_grasp_log_and_summary_use_observed_feedback_denominator(tmp_path, pilot, monkeypatch, capsys):
    p = coverage_program(1)
    slot = p.slot(1)
    item = station.planned(slot, {}, program=p)
    coverage = {
        "planned_feedback_ticks": 900,
        "planned_ticks": 450,
        "planned_pct": 50.0,
        "feedback_ticks": 890,
        "submitted_ticks": 440,
        "submitted_pct": 100 * 440 / 890,
        "attributed_ticks": 430,
        "attributed_pct": 100 * 430 / 890,
    }
    audit = {
        "bursts": [dict(e, triggered=i < 88, complete=i < 88) for i, e in enumerate(item["bursts"])],
        "probe_coverage": coverage,
    }
    session = SimpleNamespace(
        require_running=lambda: None,
        learner=SimpleNamespace(parent="fake"),
        accept=lambda *_args: audit,
        updates=[],
        summary=dict,
    )
    record = {"opening": "mock", "reason": "timed", "slot": asdict(slot), "evidence": "physical"}
    outputs = {}
    monkeypatch.setattr(pilot, "ContinuousTraining", lambda *_args, **_kwargs: session)
    monkeypatch.setattr(pilot, "single", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pilot, "exclusive", lambda path, data: outputs.update({path.name: data}))
    monkeypatch.setattr(pilot, "opening_manifest", lambda _d: "mock")
    monkeypatch.setattr(pilot, "read_json", lambda path: record if path.name == "record.json" else {})
    monkeypatch.setattr(pilot, "sha256_file", lambda _path: "mock")
    lock = {"program": asdict(p), "order": [item]}
    pilot.run_continuous(tmp_path, tmp_path, lock, {}, [item], None)
    log = capsys.readouterr().out
    assert "450/900 拍（50.00%）" in log
    assert "440/890 拍（49.44%）" in log
    assert "430/890 拍（48.31%）" in log
    assert outputs["summary.json"]["probe_coverage"] == [{"number": 1, **coverage}]
    assert not list(tmp_path.iterdir())
