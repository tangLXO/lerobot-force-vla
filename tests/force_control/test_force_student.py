"""Regression coverage for offline force-student data and deliverables."""

import csv
import json
import uuid

import numpy as np
import pytest
import torch

from lerobot.force_student.cache import check_split
from lerobot.force_student.data import (
    ACTION,
    FEATURES,
    encode_episode,
    fit_normalization,
    model_features,
    windows,
)
from lerobot.force_student.evaluate import main as evaluate_main, predict
from lerobot.force_student.inference import StudentInference
from lerobot.force_student.model import ForceStudent
from lerobot.force_student.train import TrainConfig, train


def _tick(i, **changes):
    anchor = 1_000_000_000 + i * 20_000_000
    row = {
        "tick_id": i,
        "tick_start_ns": anchor,
        "decision_anchor_ns": anchor,
        "run_uid": "run",
        "epoch": 1,
        "phase": "FORCE_TRACK",
        "force_valid": True,
        "feedback_valid": True,
        "force_timestamp_ns": anchor - 1_000_000,
        "force_arrival_timestamp_ns": anchor - 500_000,
        "feedback_received_ns": anchor - 1_000_000,
        "force_max_age_ms": 50,
        "joint_feedback_max_age_ms": 50,
        "contact_force_threshold_N": 0.1,
        "force_left_N": 1.0,
        "force_right_N": 1.4,
        "force_mean_N": 1.2,
        "force_target_effective_N": 2.0,
        "q_measured_deg": -20.0,
        "q_prev_sent_deg": -21.0,
        "close_sign": -1,
        "dt_control_s": 0.025,
        "q_sent_deg": -21.5,
        "u_label_deg_s": 20.0,
        "label_valid": True,
        "action_label_valid": True,
    }
    return row | changes


def _encode(rows):
    return encode_episode(rows, {row["tick_id"]: {"frame_index": i} for i, row in enumerate(rows)})


def test_label_direction_real_interval_and_no_action_leakage():
    """Use the recorded interval and previous reference for a negative close sign."""
    episode, _ = _encode([_tick(0), _tick(1, q_sent_deg=-22.0, u_label_deg_s=40.0, q_candidate_deg=999)])
    assert episode["supervised"].all()
    np.testing.assert_array_equal(episode["features"][0], episode["features"][1])
    assert episode["features"][0, FEATURES.index("reference_lead_deg")] == 1.0
    _, counts = _encode([_tick(0, dt_control_s=0.02)])
    assert counts == {"label_difference_invalid": 1}


def test_history_resets_only_at_observation_breaks_or_control_resets():
    """Keep usable label-invalid rows and event annotations inside causal windows."""
    episode, _ = _encode(
        [
            _tick(0),
            _tick(1, label_valid=False, event="low_force_recovery", segment_id=2),
            _tick(2),
            _tick(3, force_valid=False),
            _tick(4),
            _tick(5, epoch=2),
        ]
    )
    assert episode["history_start"].tolist() == [0, 0, 0, 3, 4, 5]
    assert episode["supervised"].tolist() == [True, False, True, False, True, True]
    normalized = windows(episode, np.array([2, 4, 5]), 3, fit_normalization([episode], 3))
    assert normalized[:, :, -1].tolist() == [[1, 1, 1], [0, 0, 1], [0, 0, 1]]
    assert (normalized[1:, :2] == 0).all()


def test_noncausal_arrival_cannot_enter_history():
    """Measurement before the anchor still requires arrival before the anchor."""
    row = _tick(0)
    row["force_arrival_timestamp_ns"] = row["decision_anchor_ns"] + 1
    episode, reasons = _encode([row])
    assert reasons == {"unusable_observation": 1}
    assert not episode["observable"].any()


def test_split_uses_acquisition_run():
    """Different episode identities cannot hide a shared Teacher run."""
    with pytest.raises(ValueError, match="share run_uid"):
        check_split(
            [
                {"episode_uid": "a", "split": "train", "run_uids": ["same"]},
                {"episode_uid": "b", "split": "val", "run_uids": ["same"]},
            ]
        )


@pytest.mark.parametrize(
    ("kind", "history", "absolute", "age"),
    [("mlp", 1, True, True), ("gru", 4, True, True), ("gru", 4, False, True), ("gru", 4, False, False)],
)
def test_deployed_predictions_match_batched_replay_across_boundaries(tmp_path, kind, history, absolute, age):
    """Match training windows, physical position conversion and contact loss behavior."""
    rows = [
        _tick(0, phase_before="FORCE_TRACK"),
        _tick(1, phase_before="FORCE_TRACK", force_left_N=0.0, force_right_N=0.0, event="target"),
        _tick(2, phase_before="FORCE_TRACK", event="student_episode", close_sign=1),
        _tick(3, phase_before="FORCE_TRACK", gripper_action_source="student"),
        _tick(5, phase_before="FORCE_TRACK", gripper_action_source="student"),
    ]
    episode, _ = _encode(rows)
    features = model_features(absolute, age)
    model = ForceStudent(kind, features=features).eval()
    normalization = fit_normalization([episode], history, features)
    path = tmp_path / "model.pt"
    config = {"history": history}
    if not absolute:
        config["use_absolute_position"] = False
    if not age:
        config["use_feedback_age"] = False
    torch.save(
        {
            "version": 1,
            "model": kind,
            "config": config,
            "state_dict": model.state_dict(),
            "features": [*features, "history_valid"],
            "action": ACTION,
            "action_unit": "deg/s",
            "positive_direction": "close",
            "epoch": 1,
            "normalization": normalization,
        },
        path,
    )
    inference = StudentInference(path)
    shifted = StudentInference(path) if not absolute else None
    expected = predict(model, episode, normalization, history, torch.device("cpu"), 8)
    for i, row in enumerate(rows):
        actual = inference.step(row)
        assert actual["rate_deg_s"] == pytest.approx(expected[i], abs=2e-5)
        assert actual["candidate_deg"] == pytest.approx(
            row["q_prev_sent_deg"] + row["close_sign"] * expected[i] * row["dt_control_s"]
        )
        assert actual["history_count"] == min(history, 2 if i == 1 else 1)
        if i == 1:
            assert actual["contact_event"] == "contact_lost" and actual["history_reset"] is None
        if shifted is not None:
            shifted_row = {
                **row,
                "q_measured_deg": row["q_measured_deg"] + 200,
                "q_prev_sent_deg": row["q_prev_sent_deg"] + 200,
            }
            if not age:
                shifted_row["feedback_received_ns"] -= 10_000_000
            other = shifted.step(shifted_row)
            assert other["rate_deg_s"] == actual["rate_deg_s"]
            assert other["candidate_deg"] == pytest.approx(actual["candidate_deg"] + 200)
    if not age:
        stale = _tick(6)
        stale["feedback_received_ns"] = stale["decision_anchor_ns"] - 51_000_000
        with pytest.raises(ValueError, match="Invalid student observation"):
            inference.step(stale)
    assert not episode["supervised"][3:].any()


@pytest.mark.parametrize(
    ("model_type", "history", "absolute", "age"),
    [("mlp", 1, True, True), ("gru", 3, True, True), ("gru", 3, False, True), ("gru", 3, False, False)],
)
def test_training_reloads_and_exports_full_held_out_timeline(
    tmp_path, monkeypatch, model_type, history, absolute, age
):
    """Run both trainers and reproduce their held-out export from a checkpoint."""
    pytest.importorskip("matplotlib")
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    entries = []
    for split, offset in (("train", 0), ("val", 10)):
        episode, _ = _encode(
            [
                _tick(0, phase="FOLLOW"),
                _tick(1, force_target_effective_N=2 + offset),
                _tick(2, force_target_effective_N=2 + offset, label_valid=False),
            ]
        )
        uid = str(uuid.uuid4())
        entries.append(
            {"root": str(tmp_path / split), "episode_uid": uid, "split": split, "run_uids": [split]}
        )
        np.savez(prepared / f"{uid}.npz", **episode)
    (prepared / "manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "features": FEATURES,
                "episodes": entries,
                "excluded_episodes": [],
                "validation_coverage": {"episode_count": 1},
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "model"
    config = TrainConfig(history=history, epochs=1, use_absolute_position=absolute, use_feedback_age=age)
    report = train(model_type, prepared, config, output, torch.device("cpu"))
    assert report["split"] == "val"
    assert report["overall"]["samples"] == 1
    assert report["overall"]["segments"]["low_force_recovery"]["coverage"] == "uncovered"
    normalization = json.loads((output / "normalization.json").read_text())
    assert normalization["feature_mean"][FEATURES.index("force_target_N")] == 2
    replay = tmp_path / "replay"
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate",
            "--checkpoint",
            str(output / "best.pt"),
            "--prepared",
            str(prepared),
            "--output",
            str(replay),
            "--device",
            "cpu",
        ],
    )
    evaluate_main()
    name = entries[-1]["episode_uid"]
    with (replay / "predictions" / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert rows[0]["prediction_deg_s"] == ""
    assert rows[1]["prediction_deg_s"] != ""
    assert rows[2]["prediction_deg_s"] != "" and rows[2]["error_deg_s"] == ""
    assert (replay / "predictions" / f"{name}.png").stat().st_size > 0
    assert (replay / "predictions" / f"{name}.csv").read_bytes() == (
        output / "predictions" / f"{name}.csv"
    ).read_bytes()
