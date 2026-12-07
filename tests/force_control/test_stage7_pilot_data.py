from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from lerobot.force_student.pilot_data import PilotEpisode, _annotate, _frozen_path, causal_inputs, sha256_file

MS = 1_000_000


@pytest.fixture
def episode():
    count = 6
    phase = ["pre_contact", "reset", "force_feedback", "force_feedback", "inactive", "pre_contact"]
    stages = ["no_contact", "initial_contact", "loading", "stable_hold", "unloading_release", "no_contact"]
    anchors = np.arange(100, 220, 20) * MS
    tick = pd.DataFrame(
        {
            "tick_id": np.arange(7, 7 + count),
            "frame_index": np.arange(count),
            "decision_anchor_ns": anchors,
            "epoch": 0,
            "segment_id": 0,
            "target_version": 0,
            "feedback_stage": phase,
            "stage": stages,
            "q_sent_deg": [10, 18, 19, 17, 22, 23],
            "q_prev_sent_deg": [9, 10, 18, 19, 17, 22],
            "q_measured_deg": [-50, -52, -52, -54, -55, -56],
            "close_sign": -1,
            "gripper_action_source": ["teleop", "transition", "teacher", "teacher", "teleop", "teleop"],
            "label_valid": [False, False, True, True, False, False],
            "teacher_active": [False, False, True, True, False, False],
            "send_status": "submitted",
            "submission_complete": True,
            "action_label_valid": True,
            "safety_override": False,
            "force_valid": True,
            "feedback_valid": True,
            "force_timestamp_ns": anchors - MS,
            "force_arrival_timestamp_ns": anchors,
            "force_left_N": 1.1,
            "force_right_N": 0.9,
            "force_max_age_ms": 50.0,
            "joint_feedback_max_age_ms": 50.0,
            "grip_rx_ns": np.array([91, 111, 111, 151, 171, 191]) * MS,
            "grip_rx_seq": [8, 9, 9, 11, 12, 13],
            "grip_write_end_ns": anchors + 3 * MS,
        }
    )
    segments = pd.DataFrame(
        {
            "first_frame": np.arange(count),
            "last_frame": np.arange(count),
            "first_tick": tick.tick_id,
            "stage": stages,
            "stage_evidence_supported": False,
            "qualified_closed_loop_return": False,
        }
    )
    tick = _annotate(tick, {"run_uid": "r", "gain_id": "A", "target_N": 5}, segments)
    # Sequence 3 is measured before 2, but publishes later. Sequence 4 is invalid.
    raw = pd.DataFrame(
        {
            "sequence": range(7),
            "timestamp_ns": np.array([95, 100, 119, 117, 129, 140, 159]) * MS,
            "arrival_timestamp_ns": np.array([96, 101, 119, 125, 130, 140, 161]) * MS,
            "is_valid": [True, True, True, True, False, True, True],
            "force_left_N": np.arange(7, dtype=float),
            "force_right_N": np.arange(7) + 0.25,
        }
    )
    return PilotEpisode("r", "e", "train", "Hold at 5 N", tick, raw)


def selected(history, key, mask, frame):
    return history[key][frame][history[mask][frame]]


def test_native_measurement_and_arrival_and_open_lower_bound(episode):
    result = causal_inputs(episode, 20)
    # At 120 ms: sample 1 is exactly the excluded lower boundary; 3 has not arrived.
    assert selected(result, "force_sequence", "force_mask", 1).tolist() == [2]
    # At 140 ms: 4 is invalid; 5 is eligible on the inclusive endpoint.
    assert selected(result, "force_sequence", "force_mask", 2).tolist() == [5]
    wider = causal_inputs(episode, 40)
    assert selected(wider, "force_sequence", "force_mask", 2).tolist() == [3, 2, 5]
    np.testing.assert_equal(selected(wider, "force", "force_mask", 2)[0], [3, 3.25])
    assert (wider["force"][~wider["force_mask"]] == 0).all()
    assert (wider["force_arrival_ns"][~wider["force_mask"]] == -1).all()


def test_feedback_increment_uses_previous_command_and_resets_persistence(episode):
    ticks = episode.ticks
    assert ticks.valid_feedback_label.tolist() == [False, False, True, True, False, False]
    assert ticks.prev_delta_close_deg.tolist() == [0, 0, 0, -1, 0, 0]
    assert ticks.prev_feedback_delta_valid.tolist() == [False, False, False, True, False, False]
    np.testing.assert_array_equal(
        ticks.q_prev_sent_deg + ticks.close_sign * ticks.delta_close_deg, ticks.q_sent_deg
    )
    assert (ticks.q_measured_deg != ticks.q_prev_sent_deg).all()
    history = causal_inputs(episode, 70)
    np.testing.assert_equal(selected(history, "command", "command_mask", 2), [10, 18])
    np.testing.assert_equal(selected(history, "command_delta", "command_mask", 2), [-1, -8])
    np.testing.assert_equal(selected(history, "command_is_reset", "command_mask", 2), [False, True])


def test_duplicate_position_receipt_is_one_physical_observation(episode):
    hist = causal_inputs(episode, 100)
    np.testing.assert_equal(selected(hist, "position_sequence", "position_mask", 2), [8, 9])
    np.testing.assert_equal(selected(hist, "position", "position_mask", 2), [-50, -52])
    # Even a future row that claims a past receipt cannot become history before it was observed.
    edited = episode.ticks.copy()
    edited.loc[3, "grip_rx_ns"] = 130 * MS
    h2 = causal_inputs(replace(episode, ticks=edited), 100)
    np.testing.assert_equal(selected(h2, "position", "position_mask", 2), [-50, -52])


def test_current_or_future_submission_never_enters_current_features(episode):
    before = causal_inputs(episode, 100)
    changed = episode.ticks.copy()
    changed.loc[2:, "q_sent_deg"] += 1000
    # Require both prior source frame and completion by the current decision.
    changed.loc[2:, "grip_write_end_ns"] = 139 * MS
    after = causal_inputs(replace(episode, ticks=changed), 100)
    for key in ("command", "command_delta", "command_source_frame", "command_time_ns"):
        np.testing.assert_equal(
            selected(before, key, "command_mask", 2), selected(after, key, "command_mask", 2)
        )
    changed.loc[1, "grip_write_end_ns"] = 155 * MS
    late = causal_inputs(replace(episode, ticks=changed), 100)
    assert selected(late, "command_source_frame", "command_mask", 2).tolist() == [0]


def test_mode_independent_observation_has_no_teacher_exit_boundary(episode):
    brain = causal_inputs(episode, 200, boundary="observation")
    local = causal_inputs(episode, 200)
    assert selected(local, "command", "command_mask", 5).size == 0
    assert selected(brain, "command", "command_mask", 5).tolist() == [10, 18, 19, 17, 22]
    assert "command_is_reset" not in brain
    # The recorded exit is an outcome of frame 4, not a pre-decision feature of frame 4.
    assert selected(local, "command", "command_mask", 4).tolist() == [10, 18, 19, 17]
    with pytest.raises(ValueError, match="boundary"):
        causal_inputs(episode, 20, boundary="teacher_future")


def test_ineligible_commands_and_empty_modalities(episode):
    ticks = episode.ticks.copy()
    ticks.loc[:, "submission_complete"] = False
    ticks.loc[:, "current_position_valid"] = False
    empty = causal_inputs(replace(episode, ticks=ticks, native=episode.native.iloc[0:0]), 50)
    for key in ("force_mask", "command_mask", "position_mask"):
        assert empty[key].shape == (len(ticks), 1) and not empty[key].any()
    with pytest.raises(ValueError, match="positive finite"):
        causal_inputs(episode, 0)


def test_current_observation_validity_uses_age_arrival_and_independent_sensor_flags(episode):
    ticks = episode.ticks.copy()
    ticks.loc[0, "force_arrival_timestamp_ns"] = ticks.decision_anchor_ns.iat[0] + 1
    ticks.loc[1, "force_timestamp_ns"] = ticks.decision_anchor_ns.iat[1] - 50 * MS - 1
    ticks.loc[2, "feedback_valid"] = False
    ticks.loc[3, "grip_rx_ns"] = ticks.decision_anchor_ns.iat[3] - 50 * MS - 1
    seg = ticks[["frame_index", "tick_id", "stage", "event_supported", "event_returned_to_band"]].rename(
        columns={
            "frame_index": "first_frame",
            "tick_id": "first_tick",
            "event_supported": "stage_evidence_supported",
            "event_returned_to_band": "qualified_closed_loop_return",
        }
    )
    seg["last_frame"] = seg.first_frame
    revised = _annotate(ticks, {"run_uid": "r", "gain_id": "A", "target_N": 5.0}, seg)
    assert revised.current_force_valid.tolist() == [False, False, True, True, True, True]
    assert revised.current_position_valid.tolist() == [True, True, False, False, True, True]
    # The source of an actually submitted action and the validity of each input are distinct.
    assert revised.valid_feedback_label.sum() == 2


def test_changed_frozen_input_cannot_silently_enter_training(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"pilot input")
    record = {"path": source.name, "sha256": sha256_file(source)}
    assert _frozen_path(tmp_path, record) == source
    source.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="Frozen pilot input differs"):
        _frozen_path(tmp_path, record)
