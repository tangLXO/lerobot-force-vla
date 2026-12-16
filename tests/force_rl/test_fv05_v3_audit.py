"""Synthetic receipts, no backend, no archived data or files from the physical site required."""

import pytest

from examples.force_student.fv05_v3_audit import (
    MS,
    action,
    annotate_readback,
    checked,
    counts,
    export,
    recovered_ms,
    responses,
)


def tick(index=0, *, probe=0.0, stage=0, angle=4.0):
    t = (20 * index + 2) * MS
    return {
        "tick_id": index,
        "feedback_stage": "force_feedback",
        "target_version": stage,
        "force_target_effective_N": 2.0 + stage,
        "decision_anchor_ns": t,
        "joint_receive_timestamp_ns": t - MS,
        "force_timestamp_ns": t - MS,
        "force_arrival_timestamp_ns": t,
        "force_valid": True,
        "feedback_valid": True,
        "feedback_reused": {"gripper": False},
        "force_left_N": 2 + index / 100,
        "force_right_N": 2 + index / 50,
        "student_prediction": {"fv05": {"mean_deg": 0.3, "perturb_deg": probe}},
        "delta_raw_deg": 0.3 + probe,
        "clip_flags": ["driver_clip"],
        "close_sign": 1,
        "q_prev_sent_deg": 4.0,
        "q_measured_deg": angle,
        "q_after_safety_deg": 4.25,
        "q_sent_deg": 4.19999,
        "send_status": "submitted",
        "per_joint_results": [
            {
                "name": "gripper",
                "status": "success",
                "write_completed_ns": t + MS,
                "clipped_deg": 4.2,
                "submitted_deg": 4.19999,
            }
        ],
    }


def test_raw_delta_driver_receipt_and_sent_are_distinct():
    r = action(tick(probe=0.1))
    assert [
        r[k]
        for k in ("net_deg", "probe_deg", "proposal_deg", "after_safety_deg", "after_driver_deg", "sent_deg")
    ] == pytest.approx([0.3, 0.1, 0.4, 0.25, 0.2, 0.19999])
    result = counts([r])
    assert result["over_1e_4"] == result["driver_changed"] == result["safety_changed"] == 1
    assert result["missing_limits"] == 0
    with pytest.raises(ValueError, match="successful write"):
        action({**tick(), "q_sent_deg": 5})


def test_expired_decision_kept_without_fictitious_driver_output():
    r = action(
        {
            **tick(),
            "send_status": "none",
            "safety_override": True,
            "q_sent_deg": None,
            "clip_flags": [],
            "failure_reason": "decision_expired",
            "per_joint_results": [],
            "q_after_safety_deg": None,
        }
    )
    assert r["proposal_deg"] == 0.3 and r["reason"] == "decision_expired"
    assert r["after_safety_deg"] is r["after_driver_deg"] is r["sent_deg"] is r["write_ns"] is None
    c = counts([r])
    assert c["feedback_decisions"] == c["timeout"] == c["blocked"] == c["unsubmitted"] == 1
    assert c["writes"] == c["blocked_without_timeout"] == 0


def test_fresh_readback_does_not_bridge_goals_gaps_or_reused_packets():
    rows = [action(tick(i, stage=int(i > 1))) for i in (0, 1, 2, 3, 6, 7)]
    rows[3]["reused"] = True
    rows[-1]["joint_rx_ns"] = rows[-2]["write_ns"]
    annotate_readback(rows)
    assert rows[0]["next_read_lag_ms"] == 18
    assert counts(rows)["unchanged_next_read"] == counts(rows)["comparable_next_read"] == 1


def test_response_starts_at_write_ends_before_next_stage():
    rows = [action(tick(i, probe=0.1 if i == 0 else 0, stage=int(i > 6), angle=float(i))) for i in range(80)]
    segments = [{"target_N": 2.0, "end_ns": 142 * MS}, {"target_N": 3.0, "end_ns": 1700 * MS}]
    result = list(responses(rows, segments, []))
    assert [r["horizon_ms"] for r in result] == [100, 200, 400, 1000, "stage_end"]
    assert result[0]["d_angle_deg"] == result[-1]["d_angle_deg"] == 6
    assert result[0]["d_mean_N"] == pytest.approx(0.09)
    assert result[0]["observed_ms"] == 119
    assert result[1]["observed_ms"] is None
    rows[2]["probe_deg"] = -0.1
    with pytest.raises(ValueError, match="Ambiguous"):
        list(responses(rows, segments, []))


def test_recovery_requires_observed_unbroken_interval():
    samples = [
        {
            "timestamp_ns": t * MS,
            "arrival_timestamp_ns": t * MS + 1,
            "is_valid": True,
            "values": {"left.normal_force": 1.8, "right.normal_force": 2.2},
        }
        for t in range(0, 501, 10)
    ]
    assert recovered_ms(samples, 0, 501 * MS, 2.0) == 400
    samples[30]["is_valid"] = False
    assert recovered_ms(samples, 0, 501 * MS, 2.0) is None
    samples.pop(30)
    assert recovered_ms(samples, 0, 501 * MS, 2.0) is None


def test_reject_modified_evidence_and_writing_into_archive(tmp_path):
    p = tmp_path / "control.jsonl"
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        checked(p, "0" * 64)
    with pytest.raises(ValueError, match="outside"):
        export(tmp_path, tmp_path / "out")
    assert list(tmp_path.iterdir()) == [p]
