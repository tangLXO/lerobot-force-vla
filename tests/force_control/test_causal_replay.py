"""End-to-end recorded causal replay using only simulated devices and CPU models."""

import csv
import hashlib
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from lerobot.force_control.b601_factory import B601HardwareConfig
from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.fake_hardware import FakeGripper, FakePlant
from lerobot.force_control.runtime import ForceRuntime
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_control.trace import BenchTrace, validate_trace
from lerobot.force_student import data, replay as entry
from lerobot.force_student.causal import (
    CONTRACT,
    FEATURES,
    HISTORY,
    CausalRegressionInference,
    OwnerObservationContext,
    observation_packet,
    window_digest,
)
from lerobot.force_student.causal_replay import replay_causal_trace
from lerobot.force_student.model import ForceStudent
from lerobot.scripts.lerobot_force_teacher import StudentDeploymentConfig
from lerobot.utils.import_utils import _serial_available
from tests.force_control.hardware_helpers import ManualSensor

if _serial_available:
    import serial


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("Replay tests must not access hardware or network")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setattr(B601HardwareConfig, "make_device", denied)
    if _serial_available:
        monkeypatch.setattr(serial, "Serial", denied)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


class Clock:
    def __init__(self):
        self.now = 10_000_000_000

    def __call__(self):
        return self.now


@pytest.fixture
def recording(tmp_path):
    def make(scenario="handoff"):
        path = tmp_path / "model.pt"
        with torch.random.fork_rng():
            torch.manual_seed(12)
            model = ForceStudent("gru", features=FEATURES)
        torch.save(
            {
                "contract": CONTRACT,
                "model": "regression",
                "state_dict": model.state_dict(),
                "features": list(FEATURES),
                "history": HISTORY,
                "action_unit": "deg/s",
                "positive_direction": "close",
                "normalization": {
                    "feature_mean": [0.25] * 9,
                    "feature_scale": [2.0] * 9,
                    "action_mean_deg_s": 0.0,
                    "action_scale_deg_s": 1.0,
                },
            },
            path,
        )
        clock = Clock()
        plant = FakePlant(response_time_s=0, position_deg=0.3)
        sensor, device = ManualSensor(plant), FakeGripper(plant, clock=clock)
        teacher = TeacherConfig.fake(contact_force_threshold_N=0.1, gripper_follow_speed_deg_s=2)
        safety = SafetyConfig.fake()
        trace = BenchTrace(
            tmp_path / scenario / "stream",
            sensor,
            {
                "backend": "fake",
                "force_max_age_ms": safety.force_max_age_ms,
                "joint_feedback_max_age_ms": safety.joint_feedback_max_age_ms,
            },
        )
        mode = "shadow" if scenario in ("handoff", "old_mode_reset", "old_contact") else "student"
        runtime = ForceRuntime(
            device,
            sensor,
            ForceTeacher(teacher, 1),
            SafetySupervisor(safety, 1),
            trace,
            clock=clock,
            student_mode=mode,
        )
        StudentDeploymentConfig(path, mode, CONTRACT, "explicit-fake-coordinates", 60).attach(runtime)
        captured = {}
        forward = runtime.student._forward

        def capture(window):
            captured[runtime.tick_id] = window.copy()
            return forward(window)

        runtime.student._forward = capture
        trace.start()
        runtime.open()

        def tick(command=None, value=None, force=1.0):
            clock.now += 20_000_000
            if command:
                runtime.post(command, version=runtime.tick_id, epoch=runtime.epoch, value=value)
            sensor._publish_sample(
                {"left.normal_force": force, "right.normal_force": force},
                clock(),
                arrival_timestamp_ns=clock(),
            )
            return runtime.tick()

        try:
            tick("arm")
            tick(
                "start",
                {"mode": "force" if scenario == "cold" else "approach", "position_deg": None},
                force=0.05 if scenario in ("alignment", "handoff") else 1.0,
            )
            for _ in range(22):
                tick()
            if scenario == "old_mode_reset":
                runtime.student.reset("student_mode")
            if scenario in ("handoff", "old_mode_reset"):
                tick("student_mode", "student")
            tick("target", 1.2)
            tick(force=0.05)
            tick("student_episode")
            tick()
            final = tick("disable")
        finally:
            runtime.close()
            trace.close(str(runtime.controller.phase), complete=True)
        assert final["phase"] == "FAULT"
        validation = validate_trace(trace.root)
        assert validation["valid"], validation["errors"]
        return trace.root, path, captured

    return make


def read_rows(root):
    return [json.loads(line) for line in (root / "control.jsonl").read_text().splitlines()]


def rewrite(root, rows, manifest=None):
    """Rebind file integrity to test semantic failures rather than only SHA failures."""
    control = root / "control.jsonl"
    control.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = manifest or json.loads((root / "manifest.json").read_text())
    manifest["files"]["control.jsonl"] = {
        "size_bytes": control.stat().st_size,
        "sha256": hashlib.sha256(control.read_bytes()).hexdigest(),
        "rows": len(rows),
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def tree(root):
    return {
        p.relative_to(root): (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()
    }


@pytest.mark.parametrize("scenario", ["alignment", "handoff", "cold"])
def test_replay_cli_reproduces_actual_owner_windows_and_predictions(
    recording, tmp_path, monkeypatch, scenario
):
    root, checkpoint, captured = recording(scenario)
    before = tree(root)
    checkpoint_before = (checkpoint.stat().st_mtime_ns, checkpoint.read_bytes())
    output = tmp_path / "replay"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "replay",
            "--control",
            str(root / "control.jsonl"),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
            "--history-contract",
            CONTRACT,
            "--export-windows",
        ],
    )
    entry.main()
    report = json.loads((output / "report.json").read_text())
    assert report["complete"] and report["matched"] and report["native_trace_valid"]
    assert report["max_abs_rate_difference_deg_s"] == report["max_abs_candidate_difference_deg"] == 0
    assert report["reproduced_predictions"] == len(captured)
    exported = {w["tick_id"]: w for w in map(json.loads, (output / "windows.jsonl").read_text().splitlines())}
    for tick, window in captured.items():
        np.testing.assert_array_equal(np.asarray(exported[tick]["window"], dtype=np.float32), window)
        assert exported[tick]["window_sha256"] == window_digest(window)
    audit = list(csv.DictReader((output / "predictions.csv").open(newline="", encoding="utf-8")))
    assert len(audit) == len(read_rows(root))
    if scenario == "cold":
        first = next(r for r in audit if r["reproduced_rate_deg_s"])
        assert first["history_count"] == "1"
        window = np.asarray(exported[int(first["tick_id"])]["window"])
        assert (window[:-1] == 0).all() and window[-1, -1] == 1
        assert report["alignment_windows"] == 0
    else:
        assert report["alignment_windows"] == 1
        contact = next(r for r in read_rows(root) if r.get("feedback_stage") == "reset")
        assert "student_prediction" not in contact
        first = next(r for r in audit if r["reproduced_rate_deg_s"])
        assert first["history_count"] == "3" and int(first["tick_id"]) == contact["tick_id"] + 1
    assert report["preserved_handoffs"] == (1 if scenario == "handoff" else 0)
    assert tree(root) == before
    assert (checkpoint.stat().st_mtime_ns, checkpoint.read_bytes()) == checkpoint_before


@pytest.mark.parametrize("same_tick", [False, True])
def test_historical_contact_observation_still_replays(recording, tmp_path, same_tick):
    """Recreate both historical contact formats with the same first observation."""
    root, checkpoint, _ = recording("old_contact")
    rows = read_rows(root)
    contact = next(r for r in rows if r.get("feedback_stage") == "reset")
    for row in rows:
        for fields in (row, row.get("student_observation", {}).get("predecision", {})):
            fields.pop("handoff_contract", None)
            fields.pop("feedback_stage", None)
            fields.pop("student_contact_reset", None)
    if same_tick:
        evidence = contact["student_observation"]
        pre = evidence["predecision"]
        contact["student_contact_reset"] = pre["student_contact_reset"] = True
        student = CausalRegressionInference(checkpoint)
        context = OwnerObservationContext(**evidence["context"])
        student.observer.reset(evidence["external_reset"])
        window, state = student.observer.observe(observation_packet(pre, context, evidence["policy_token"]))
        rate, _ = student._forward(window)
        contact["student_prediction"] = {
            "observation_contract": CONTRACT,
            "history_count": state["count"],
            "history_reset": state["reset"],
            "rate_deg_s": rate,
            "candidate_deg": data.position_candidate(pre, rate),
        }
    rewrite(root, rows)
    before = tree(root)
    report = replay_causal_trace(root / "control.jsonl", checkpoint, tmp_path / "old_replay")
    assert report["matched"] and report["alignment_windows"] == (0 if same_tick else 1)
    assert report["max_abs_candidate_difference_deg"] == 0
    assert tree(root) == before


@pytest.mark.parametrize(
    "damage,match",
    [
        ("missing_alignment", "Missing pre-decision"),
        ("missing_prediction", "Missing prediction"),
        ("missing_field", "pre-decision fields"),
        ("future_input", "snapshot"),
        ("wrong_context", "context differs"),
        ("wrong_checkpoint", "checkpoint/history"),
        ("wrong_window", "window/count/reset"),
        ("wrong_count", "window/count/reset"),
        ("wrong_reset", "window/count/reset"),
        ("wrong_rate", "Prediction mismatch"),
        ("wrong_candidate", "Prediction mismatch"),
        ("wrong_contact_stage", "feedback_stage differs"),
        ("wrong_mode", "mode evidence"),
        ("wrong_policy", "window/count/reset"),
        ("no_handoff_modes", "window/count/reset"),
    ],
)
def test_semantic_mismatch_fails_instead_of_repairing_history(recording, tmp_path, damage, match):
    root, checkpoint, _ = recording()
    rows = read_rows(root)
    current = next(
        r for r in rows if r.get("student_prediction") and r["student_prediction"]["history_count"] > 2
    )
    evidence = current["student_observation"]
    if damage == "missing_alignment":
        next(r for r in rows if r.get("feedback_stage") == "reset").pop("student_observation")
    elif damage == "missing_prediction":
        current.pop("student_prediction")
    elif damage == "wrong_contact_stage":
        contact = next(r for r in rows if r.get("feedback_stage") == "reset")
        contact["student_observation"]["predecision"]["feedback_stage"] = "force_feedback"
    elif damage == "missing_field":
        evidence["predecision"].pop("feedback_received_ns")
    elif damage == "future_input":
        evidence["predecision"]["force_arrival_timestamp_ns"] = current["decision_anchor_ns"] + 1
    elif damage == "wrong_context":
        evidence["context"]["coordinate_token"] = "changed"
    elif damage == "wrong_checkpoint":
        evidence["checkpoint_sha256"] = "0" * 64
    elif damage == "wrong_window":
        evidence["window_sha256"] = "0" * 64
    elif damage == "wrong_count":
        evidence["count"] = 1
    elif damage == "wrong_reset":
        evidence["reset"] = "guessed"
    elif damage == "wrong_rate":
        current["student_prediction"]["rate_deg_s"] += 1
    elif damage == "wrong_candidate":
        current["student_prediction"]["candidate_deg"] += 1
    elif damage == "wrong_mode":
        evidence["predecision"]["student_mode"] = "teacher"
    elif damage == "wrong_policy":
        evidence["policy_token"] = "changed"
    elif damage == "no_handoff_modes":
        current = next(r for r in rows if r.get("event") == "student_mode")
        current["student_observation"]["predecision"].pop("student_mode")
        current["student_observation"]["predecision"].pop("student_mode_before")
    rewrite(root, rows)
    output = tmp_path / "replay"
    with pytest.raises(ValueError, match=match):
        replay_causal_trace(root / "control.jsonl", checkpoint, output)
    report = json.loads((output / "report.json").read_text())
    assert not report["complete"] and not report["matched"] and report["error"]


@pytest.mark.parametrize("damage", ["truncated", "hash", "row_count", "incomplete", "raw_changed"])
def test_original_trace_validator_still_rejects_invalid_evidence(recording, tmp_path, damage):
    root, checkpoint, _ = recording()
    manifest = json.loads((root / "manifest.json").read_text())
    if damage == "truncated":
        control = root / "control.jsonl"
        control.write_bytes(control.read_bytes()[:-300])
    elif damage == "hash":
        manifest["files"]["control.jsonl"]["sha256"] = "0" * 64
    elif damage == "row_count":
        manifest["files"]["control.jsonl"]["rows"] += 1
    elif damage == "incomplete":
        manifest["complete"] = False
    elif damage == "raw_changed":
        raw = root / "raw_force.jsonl"
        raw.write_bytes(raw.read_bytes() + b"\n")
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Native trace validation failed"):
        replay_causal_trace(root / "control.jsonl", checkpoint, tmp_path / "replay")
    assert not (tmp_path / "replay").exists()


def test_old_logs_and_checkpoint_identity_cannot_be_guessed(recording, tmp_path):
    root, checkpoint, _ = recording()
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["metadata"]["student_checkpoint"]["sha256"] = "0" * 64
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Checkpoint SHA"):
        replay_causal_trace(root / "control.jsonl", checkpoint, tmp_path / "replay")
    manifest["metadata"].pop("student_observation_context")
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="legacy logs"):
        replay_causal_trace(root / "control.jsonl", checkpoint, tmp_path / "replay")


def test_output_cannot_overwrite_source_or_existing_results(recording, tmp_path):
    root, checkpoint, _ = recording()
    before = tree(root)
    with pytest.raises(ValueError, match="outside"):
        replay_causal_trace(root / "control.jsonl", checkpoint, root / "replay")
    output = tmp_path / "replay"
    replay_causal_trace(root / "control.jsonl", checkpoint, output)
    saved = tree(output)
    with pytest.raises(FileExistsError):
        replay_causal_trace(root / "control.jsonl", checkpoint, output)
    assert tree(output) == saved and tree(root) == before


@pytest.mark.parametrize("option", ["--prepared", "--split"])
def test_causal_cli_rejects_legacy_cache_or_split(tmp_path, monkeypatch, option):
    args = [
        "replay",
        "--checkpoint",
        "unused.pt",
        "--output",
        str(tmp_path / "out"),
        "--history-contract",
        CONTRACT,
    ]
    args += (
        ["--prepared", "unused"] if option == "--prepared" else ["--control", "unused", "--split", "train"]
    )
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        entry.main()
    assert error.value.code == 2 and not (tmp_path / "out").exists()


def test_real_module_entry_runs_without_matplotlib_or_hardware_factories(recording, tmp_path):
    root, checkpoint, _ = recording("cold")
    output = tmp_path / "subprocess-replay"
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2] / "src"))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "lerobot.force_student.replay",
            "--history-contract",
            CONTRACT,
            "--control",
            str(root / "control.jsonl"),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=40,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["matched"]
    assert not (output / "windows.jsonl").exists()


def test_older_causal_logs_reproduce_their_recorded_mode_reset(recording, tmp_path):
    root, checkpoint, _ = recording("old_mode_reset")
    rows = read_rows(root)
    for row in rows:
        row.pop("student_mode_before")
        if evidence := row.get("student_observation"):
            evidence["predecision"].pop("student_mode_before")
            evidence["predecision"].pop("student_mode")
    rewrite(root, rows)
    report = replay_causal_trace(root / "control.jsonl", checkpoint, tmp_path / "replay")
    assert report["matched"] and report["preserved_handoffs"] == 0
    assert report["max_abs_rate_difference_deg_s"] == 0


@pytest.mark.parametrize("field", ["rate_atol", "candidate_atol"])
@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_tolerances_must_be_explicit_finite_nonnegative_values(recording, tmp_path, field, value):
    root, checkpoint, _ = recording()
    with pytest.raises(ValueError, match=field):
        replay_causal_trace(root / "control.jsonl", checkpoint, tmp_path / "replay", **{field: value})
    assert not (tmp_path / "replay").exists()


def test_nonzero_tolerance_is_only_used_when_explicitly_requested(recording, tmp_path):
    root, checkpoint, _ = recording()
    rows = read_rows(root)
    current = next(row for row in rows if row.get("student_prediction"))
    current["student_prediction"]["rate_deg_s"] += 0.0001
    rewrite(root, rows)
    with pytest.raises(ValueError, match="Prediction mismatch"):
        replay_causal_trace(root / "control.jsonl", checkpoint, tmp_path / "strict")
    report = replay_causal_trace(root / "control.jsonl", checkpoint, tmp_path / "tolerant", rate_atol=0.001)
    assert report["matched"] and report["rate_atol_deg_s"] == 0.001
    assert report["max_abs_rate_difference_deg_s"] == pytest.approx(0.0001)


def test_wrong_history_contract_does_not_create_legacy_output(recording, tmp_path, monkeypatch):
    root, checkpoint, _ = recording()
    # The existing loader must reject a causal checkpoint under the default legacy contract.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "replay",
            "--control",
            str(root / "control.jsonl"),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(ValueError, match="explicit matching"):
        entry.main()
    assert not (tmp_path / "out").exists()


def test_new_trace_cannot_be_reinterpreted_with_an_old_checkpoint(recording, tmp_path, monkeypatch):
    from lerobot.force_student.data import ACTION

    root, checkpoint, _ = recording()
    document = torch.load(checkpoint, weights_only=True)
    document.pop("contract")
    document.update(
        version=1,
        model="gru",
        action=ACTION,
        epoch=1,
        features=[*FEATURES, "history_valid"],
        config={"history": HISTORY, "use_absolute_position": False, "use_feedback_age": False},
    )
    torch.save(document, checkpoint)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "replay",
            "--control",
            str(root / "control.jsonl"),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(ValueError, match="under legacy history"):
        entry.main()
    assert not (tmp_path / "out").exists()


def test_causal_cli_has_no_visualization_or_hardware_import_dependency(recording, tmp_path):
    root, checkpoint, _ = recording("cold")
    output = tmp_path / "isolated-replay"
    script = """
import importlib.abc
import runpy
import socket
import sys
class NoExternalDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('matplotlib', 'lerobot.robots', 'lerobot.sensors', 'serial')):
            raise AssertionError('Unexpected replay dependency: ' + fullname)
def denied(*args, **kwargs):
    raise AssertionError('Unexpected network connection')
sys.meta_path.insert(0, NoExternalDependencies())
socket.socket.connect = denied
socket.create_connection = denied
sys.argv = ['replay', *sys.argv[1:]]
runpy.run_module('lerobot.force_student.replay', run_name='__main__')
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2] / "src"))
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "--history-contract",
            CONTRACT,
            "--control",
            str(root / "control.jsonl"),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=40,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["matched"]
