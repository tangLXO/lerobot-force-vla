import hashlib
import json

import pytest

from lerobot.force_control.trace import CONTROL_FILE, MANIFEST_FILE, RAW_FILE, SCHEMA
from lerobot.force_rl.pilot_report import (
    PilotProtocol,
    _attempt,
    _observed_evaluation,
    _score_disturbances,
    _score_span,
    export_pilot_scores,
)
from lerobot.force_rl.report import _Raw
from lerobot.force_rl.reward import RewardConfig


def test_frozen_exposure_requires_actual_stage_and_correct_successful_source():
    def tick(at, stage, source):
        return {
            "decision_anchor_ns": at,
            "phase": "FORCE_TRACK",
            "force_target_effective_N": 1,
            "gripper_action_source": source,
            "send_status": "submitted",
            "send_end_ns": at + 1,
            "rl": {
                "requested_stage": "evaluate_adaptive_ip",
                "stage": stage,
                "target_segment_ns": 10,
                "evaluation_index": 0,
            },
        }

    rows = [
        tick(5, "ip", "teacher"),
        tick(10, "evaluate_adaptive_ip", "teacher"),
        tick(12, "evaluate_adaptive_ip", "adaptive_ip"),
        tick(20, "finished", "teacher"),
    ]
    starts, _, ends, takeover, *_ = _observed_evaluation(rows, "adaptive-ip", [1])
    assert (starts, ends, takeover) == ({0: 10}, {0: 20}, 13)


def test_long_native_gap_does_not_confirm_a_dwell_and_recovery_deadline_does_not_move():
    second = 10**9
    params = PilotProtocol(
        error_band_n=0.1,
        dwell_s=0.2,
        max_gap_s=0.11,
        tail_s=0.5,
        minimum_coverage=0.9,
        required_in_band_fraction=0.8,
    )
    config = RewardConfig(error_band_n=0.1, hold_duration_s=0.2, sample_max_age_s=0.11)
    values = [
        (0, -2),
        (0.1, 0),
        (0.2, 0),
        (0.3, 0),
        (0.4, 0),
        (0.5, 0),
        (0.6, 1),
        (0.7, 1),
        (0.8, 1),
        (0.9, 0),
        (1, 0),
        (1.9, 1),
        (2, 0),
    ]
    raw = _Raw(
        [
            {
                "sequence": i,
                "timestamp_ns": round(at * second),
                "arrival_timestamp_ns": round(at * second),
                "is_valid": True,
                "values": {"left.normal_force": f, "right.normal_force": f},
            }
            for i, (at, f) in enumerate(values)
        ],
        {},
    )
    whole = _score_span(raw, config, params, 1, -1, 0, 2 * second, 2 * second)
    assert whole["downward_undershoot_n"] == 3
    assert whole["left_absolute_peak_n"] == whole["right_absolute_peak_n"] == 2
    assert whole["observed_exits_after_hold"] == 2
    assert whole["raw_support_s"] == pytest.approx(1.1)
    observed = ({0: 0}, {}, {0: 2 * second}, 0, None, "evaluate_ip", [])
    windows = [
        {
            "evaluation_indices": [0],
            "index": 0,
            "start_ns": 0,
            "end_ns": 2 * second,
            "observed_end_ns": 2 * second,
            "target_n": 1,
        }
    ]
    plan = [
        {
            "event_id": "a",
            "kind": "underforce",
            "evaluation_index": 0,
            "cue_start_s": 0,
            "cue_end_s": 0.1,
            "recovery_window_s": 0.4,
        },
        {
            "event_id": "b",
            "kind": "sham",
            "evaluation_index": 1,
            "cue_start_s": 0,
            "cue_end_s": 0.1,
            "recovery_window_s": 0.4,
        },
    ]
    evidence = {
        "disturbances": [
            {
                "kind": "underforce",
                "event_id": "a",
                "start_ns": 0,
                "end_ns": second // 10,
                "source": "observer",
            }
        ]
    }
    result = _score_disturbances(plan, evidence, windows, observed, raw, config, params)
    assert result[0]["recovery_pass"] is False
    assert result[0]["recovery_status"] == "not_recovered_in_window"
    assert result[1]["recovery_status"] == "planned_stage_not_reached"


def test_missing_trace_keeps_attempt_planned_windows_and_perturbations(tmp_path):
    plan = {"trial": {"targets_N": [3, 3, 5]}, "disturbance_plan": [{"event_id": "U1"}]}
    (tmp_path / "trial.json").write_text(json.dumps(plan))
    (tmp_path / "run_receipt.json").write_text(json.dumps({"outcome": "operator_abort"}))
    attempt = _attempt(tmp_path, PilotProtocol(0.1, 0.2, 0.025, 0.5, 0.9, 0.8))
    assert attempt["physical_control_pass"] is False
    assert [w["target_n"] for w in attempt["windows"]] == [3, 5]
    assert attempt["disturbance_recoveries"][0]["plan"] == {"event_id": "U1"}
    assert attempt["disturbance_recoveries"][0]["recovery_pass"] is None


def test_registered_scoring_protocol_cannot_be_swapped_after_the_grasp(tmp_path):
    run = tmp_path / "one_grasp"
    trace = run / "trace"
    trace.mkdir(parents=True)
    protocol = tmp_path / "score.json"
    settings = {
        "error_band_n": 0.1,
        "dwell_s": 0.01,
        "max_gap_s": 0.03,
        "tail_s": 0.02,
        "minimum_coverage": 0.7,
        "required_in_band_fraction": 0.7,
    }
    protocol.write_text(json.dumps(settings))
    locked = hashlib.sha256(protocol.read_bytes()).hexdigest()
    (run / "trial.json").write_text(
        json.dumps({"method": "ip", "pilot_input_sha256": {"scoring_protocol": locked}})
    )
    (run / "run_receipt.json").write_text(json.dumps({"outcome": "frozen_sequence_completed"}))
    manifest = {
        "schema": SCHEMA,
        "clock": "host.perf_counter_ns",
        "run_uid": "one-grasp",
        "complete": True,
        "metadata": {
            "backend": "fake",
            "rl_config": {
                "session": {"evaluation_targets_N": [1.0], "evaluation_rounds": 1, "evaluation_hold_s": 0.1}
            },
        },
        "files": {},
    }
    raw, rows = [], []
    for tick in range(7):
        at = 100_000_000 + tick * 20_000_000
        raw.append(
            {
                "sequence": tick,
                "timestamp_ns": at,
                "arrival_timestamp_ns": at,
                "is_valid": True,
                "values": {"left.normal_force": 1, "right.normal_force": 1},
            }
        )
        rows.append(
            {
                "decision_anchor_ns": at,
                "send_end_ns": at + 1,
                "send_status": "submitted",
                "force_target_effective_N": 1.0,
                "phase": "FORCE_TRACK",
                "gripper_action_source": "teacher",
                "rl": {"stage": "evaluate_ip", "evaluation_index": 0, "target_segment_ns": 100_000_000},
            }
        )
    for name, records in ((CONTROL_FILE, rows), (RAW_FILE, raw)):
        blob = "".join(json.dumps(record) + "\n" for record in records).encode()
        (trace / name).write_bytes(blob)
        manifest["files"][name] = {
            "sha256": hashlib.sha256(blob).hexdigest(),
            "size_bytes": len(blob),
            "rows": len(records),
        }
    (trace / MANIFEST_FILE).write_text(json.dumps(manifest))
    assert export_pilot_scores([run], tmp_path / "original", protocol)["control_passed"] == 1
    protocol.write_text(json.dumps({**settings, "error_band_n": 1.0}))
    changed = export_pilot_scores([run], tmp_path / "changed", protocol)
    assert changed["attempt_count"] == changed["control_unknown"] == 1
    assert changed["attempts"][0]["windows"][0]["tracking_pass"] is None
    assert locked in changed["attempts"][0]["errors"][0]
