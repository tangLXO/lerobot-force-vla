"""Rebuild the deployed GRU's input around two real communication-only Teacher ticks."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from lerobot.force_control.capture_annotations import annotate_capture
from lerobot.force_control.trace import validate_trace
from lerobot.force_student.causal import (
    FEATURES,
    ObservationHistory,
    OwnerObservationContext,
    observation_packet,
)

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "outputs/force_teacher_tuning/6b5dd73d6723463093ce133028bd6cdc/run/stream"
GAPS = (2775, 3062)


def inspect_gap(rows, gap, normalization):
    """Cross-check predecessor, clocks, masks and reconstructed normalized inputs."""
    before, service, after, following = (rows[tick] for tick in range(gap - 1, gap + 3))
    assert before["send_status"] == after["send_status"] == following["send_status"] == "submitted"
    assert (
        service["communication_only"] and service["send_status"] == "none" and service["q_sent_deg"] is None
    )
    assert after["prev_successful_tick_id"] == before["tick_id"]
    assert after["q_prev_sent_deg"] == before["q_sent_deg"]
    assert after["dt_control_s"] == (after["tick_start_ns"] - before["tick_start_ns"]) / 1e9
    assert after["dt_send_s"] == (after["send_start_ns"] - before["send_start_ns"]) / 1e9
    label_mask = [annotate_capture(row)["action_label_valid"] for row in (before, service, after, following)]
    assert label_mask == [row["action_label_valid"] for row in (before, service, after, following)]
    assert label_mask == [True, False, False, True]
    assert after["label_valid"] and math.isclose(
        after["u_label_deg_s"],
        after["close_sign"] * (after["q_sent_deg"] - before["q_sent_deg"]) / after["dt_control_s"],
    )

    # The Teacher did not run the GRU. Hold the replay identity constant and inspect
    # the deployment history builder with the frozen model's actual normalization.
    history = ObservationHistory(normalization)
    context = OwnerObservationContext(before["run_uid"], before["calibration_id"], 60_000_000)
    counts = []
    for tick in range(gap - 22, gap + 3):
        row = rows[tick]
        assert row.get("student_observation") is None and row.get("student_prediction") is None
        if row.get("gripper_action_source") is not None:
            packet = observation_packet(row, context, "fixed-teacher-reconstruction")
            window, _ = history.observe(packet)
        else:
            window = None
        if tick >= gap - 1:
            counts.append(int(window[:, -1].sum()) if window is not None else 0)
        if tick == gap + 1:
            assert np.all(window[:-1] == 0)
            for feature, expected in {
                "dt_control_s": after["dt_control_s"],
                "reference_lead_deg": after["close_sign"] * (before["q_sent_deg"] - after["q_measured_deg"]),
            }.items():
                index = FEATURES.index(feature)
                normalized = (expected - normalization["feature_mean"][index]) / normalization[
                    "feature_scale"
                ][index]
                assert window[-1, index] == np.float32(normalized)
        history.finish(row)
    assert counts == [20, 0, 1, 2]
    return {
        "ticks": [before["tick_id"], gap, after["tick_id"], following["tick_id"]],
        "send_status": [row["send_status"] for row in (before, service, after, following)],
        "reference_deg": before["q_sent_deg"],
        "next_measured_deg": after["q_measured_deg"],
        "next_q_prev_sent_deg": after["q_prev_sent_deg"],
        "next_q_sent_deg": after["q_sent_deg"],
        "next_dt_control_ms": after["dt_control_s"] * 1000,
        "next_dt_send_ms": after["dt_send_s"] * 1000,
        "logged_action_label_valid": label_mask,
        "logged_force_only_label_valid": [row["label_valid"] for row in (before, service, after, following)],
        "offline_window_valid_rows": counts,
    }


def main():
    """Verify the native inputs and write a receipt beside this script."""
    manifest = json.loads((SOURCE / "manifest.json").read_bytes())
    integrity = validate_trace(SOURCE)
    assert integrity["valid"], integrity["errors"]
    deployment = json.loads((ROOT / "b601_student_default.json").read_bytes())
    checkpoint = ROOT / deployment["checkpoint"]
    with checkpoint.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    assert digest == deployment["sha256"]
    normalization = torch.load(checkpoint, weights_only=True, map_location="cpu")["normalization"]
    rows = {}
    with (SOURCE / "control.jsonl").open("rb") as fp:
        for line in fp:
            row = json.loads(line)
            if any(gap - 22 <= row["tick_id"] <= gap + 2 for gap in GAPS):
                rows[row["tick_id"]] = row
    report = {
        "source": SOURCE.relative_to(ROOT).as_posix(),
        "run_uid": manifest["run_uid"],
        "control_sha256": manifest["files"]["control.jsonl"]["sha256"],
        "source_integrity_verified": True,
        "checkpoint_sha256": digest,
        "scope": "Real Teacher control rows. GRU windows reconstructed offline. No Student commands or timed-out writes in these examples.",
        "gaps": [inspect_gap(rows, gap, normalization) for gap in GAPS],
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
