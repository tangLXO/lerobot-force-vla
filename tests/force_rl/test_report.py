import csv
import hashlib
import json
from dataclasses import asdict, replace

import pytest
from PIL import Image

from lerobot.force_control.trace import CONTROL_FILE, MANIFEST_FILE, RAW_FILE, SCHEMA
from lerobot.force_control.types import ForceObservation
from lerobot.force_rl.report import export_report
from lerobot.force_rl.reward import RewardConfig, RewardTracker

_MS = 1_000_000


def _evidence(root, config=None):
    root.mkdir()
    config = config or RewardConfig()
    raw = []
    for stamp in range(100, 1801, 5):
        force = 0.4 if stamp < 180 else 5.0 if stamp <= 1510 else 3.0
        if stamp == 1555:
            force = 2.3
        raw.append(
            {
                "timestamp_ns": stamp * _MS,
                "arrival_timestamp_ns": stamp * _MS,
                "is_valid": True,
                "sequence": stamp,
                "values": {"left.normal_force": force, "right.normal_force": force},
            }
        )
    controls = []
    for stamp in range(100, 1801, 20):
        target = 5 if stamp < 1500 else 3
        source = "teacher" if stamp < 400 else "force_rl"
        stage = "ip" if stamp < 400 else "evaluate_bc"
        row = {
            "epoch": 1,
            "tick_id": stamp,
            "decision_anchor_ns": stamp * _MS,
            "phase": "APPROACH" if stamp < 140 else "FORCE_TRACK",
            "force_target_effective_N": target,
            "gripper_action_source": source,
            "send_status": "submitted",
            "send_start_ns": stamp * _MS,
            "q_sent_deg": 0.2 if stamp >= 400 else 0.0,
            "u_label_deg_s": 10.0 if stamp == 400 else 0.0,
            "loop_elapsed_s": 0.004,
            "rl_cycle_ns": 4_500_000,
            "rl_history_copy_ns": 30_000,
            "rl_window": {"pack_ns": 900_000},
            "rl_prediction": {"inference_ns": 100_000, "model": "test-bc"},
            "rl": {
                "stage": stage,
                "contact_detected_ns": 100 * _MS,
                "target_segment_ns": (100 if target == 5 else 1500) * _MS,
                "target_direction": 1 if target == 5 else -1,
            },
        }
        if stamp == 1560:
            row["event"] = "low_force_recovery"
            row["clip_flags"] = ["tracking"]
        if stamp == 1780:
            row.update(phase="FAULT", phase_at_tick_start="FORCE_TRACK", failure_reason="raw_hard_force")
        if stamp == 1800:
            row.update(phase="FAULT", phase_at_tick_start="FAULT", failure_reason="cleanup")
        controls.append(row)
    tracker = RewardTracker(config)
    tracker.start_segment(5, 100 * _MS, 1)
    for index, (start, end) in enumerate(((200, 220), (220, 240)), start=6):
        points = [
            ForceObservation(5, 5, stamp * _MS, stamp * _MS, stamp) for stamp in range(start, end + 1, 5)
        ]
        result = tracker.score(
            start * _MS, end * _MS, points, applied_action=0, previous_action=0, safety_intervened=False
        )
        controls[index]["rl_reward"] = [
            {
                **asdict(result),
                "evidence": {
                    "segment_start_ns": 100 * _MS,
                    "direction": 1,
                    "applied_action": 0,
                    "previous_action": 0,
                    "safety_intervened": False,
                    "observation_available": True,
                },
            }
        ]
    manifest = {
        "schema": SCHEMA,
        "clock": "host.perf_counter_ns",
        "run_uid": root.name,
        "complete": True,
        "terminal_state": "FAULT",
        "metadata": {"backend": "fake", "object_id": "test", "rl_config": {"reward": asdict(config)}},
        "files": {},
    }
    for filename, rows in ((RAW_FILE, raw), (CONTROL_FILE, controls)):
        blob = "".join(json.dumps(row) + "\n" for row in rows).encode()
        (root / filename).write_bytes(blob)
        manifest["files"][filename] = {
            "rows": len(rows),
            "size_bytes": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
        }
    (root / MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_report_reconstructs_contact_raw_peaks_hold_and_takeover_without_touching_trace(tmp_path):
    root = _evidence(tmp_path / "bc")
    stamps = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in root.iterdir()}
    output = tmp_path / "comparison"
    report = export_report([root, _evidence(tmp_path / "ip")], output)
    run = report["runs"][0]
    first, second = run["segments"]
    assert run["trace_complete"]
    assert first["start_source"] == "recorded_contact_detection"
    assert first["first_entry_s"] == pytest.approx(0.08)
    assert first["settle_with_hold_s"] == pytest.approx(0.08)
    assert first["meets_settle_hold"]
    assert first["longest_hold_s"] == pytest.approx(1.32)
    assert first["takeovers"][0]["position_step_deg"] == pytest.approx(0.2)
    assert first["takeovers"][0]["velocity_step_deg_s"] == pytest.approx(10)
    assert first["abs_error_at_least_2n_s"] == pytest.approx(0.08)
    assert second["directional_overshoot_n"] == pytest.approx(0.7)
    assert second["meets_overshoot"] is False
    assert second["recoveries"][0]["event"] == "low_force_recovery"
    assert run["faults"] == {"raw_hard_force": 1}
    assert run["faulted_target_segment_rate"] == 0.5
    assert run["timing"]["loop_elapsed_ms"]["p95"] == 4
    assert run["timing"]["window_pack_ms"]["max"] == 0.9
    assert (
        run["reward"]["raw_rescore"]["count"] == run["reward"]["raw_rescore"]["matching_recorded_count"] == 2
    )
    assert {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in root.iterdir()} == stamps
    with (output / "segments.csv").open(encoding="utf-8-sig", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 4
    with Image.open(output / "comparison.png") as image:
        assert image.width == 1250 and image.format == "PNG"
    assert json.loads((output / "report.json").read_text(encoding="utf-8"))["schema"] == "force_rl_report_v1"


def test_counterfactual_reward_rescore_and_incomplete_trace_are_explicit(tmp_path):
    root = _evidence(tmp_path / "trace")
    with pytest.raises(ValueError, match="outside"):
        export_report([root], root / "report")
    report = export_report([root], tmp_path / "changed", reward_config=replace(RewardConfig(), band_weight=2))
    rescored = report["runs"][0]["reward"]["raw_rescore"]
    assert rescored["counterfactual"] and rescored["matching_recorded_count"] == 0
    assert rescored["absolute_reward_delta"]["max"] == 1
    manifest_file = root / MANIFEST_FILE
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest["files"][RAW_FILE]["sha256"] = "incorrect"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    report = export_report([root], tmp_path / "incomplete")
    run = report["runs"][0]
    assert not run["trace_complete"]
    assert run["integrity_errors"] == [f"Manifest count, size or checksum mismatch for {RAW_FILE}"]
