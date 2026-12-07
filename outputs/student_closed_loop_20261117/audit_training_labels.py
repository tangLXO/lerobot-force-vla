"""Verify the exact paired-adaptation labels exclude all reference reset actions."""
import hashlib
import json
from pathlib import Path

from lerobot.force_student import data

OUT = Path(__file__).resolve().parent


def main():
    protocol = json.loads((OUT / "paired_finetune/protocol.json").read_text())
    result = {"training": [], "validation": [], "all_reset_labels_excluded": True}
    for split, paths in (("training", protocol["training_runs"]), ("validation", [protocol["validation_run"]])):
        for path in paths:
            control = Path(path) / "control.jsonl"
            assert hashlib.sha256(control.read_bytes()).hexdigest() == protocol["input_hashes"][str(control)]
            rows = [json.loads(s) for s in control.read_text().splitlines()]
            selected = [r for r in rows if data.student_decision(r) and r.get("label_valid") and r.get("teacher_active")]
            reset = [r for r in rows if r.get("feedback_stage") == "reset"]
            assert len(reset) == 1 and reset[0] not in selected
            assert selected[0]["tick_id"] == reset[0]["tick_id"] + 1
            assert all(r["feedback_stage"] == "force_feedback" and r["delta_contact_deg"] == 0 for r in selected)
            assert all(r["delta_setpoint_deg"] == 0 and not r["clip_flags"] for r in selected)
            raw_differences = [abs(r["delta_raw_deg"] - r["delta_i_deg"] - r["delta_p_deg"]) for r in selected]
            sent_differences = [abs(r["u_label_deg_s"] * r["dt_control_s"] - r["delta_i_deg"] - r["delta_p_deg"]) for r in selected]
            assert max(raw_differences) < 1e-10
            # Sent-label differences are existing device position quantization.
            assert max(sent_differences) < 0.0001
            result[split].append({"source": path, "selected_labels": len(selected), "reset_rows": len(reset),
                "reset_labels": 0, "precontact_labels": 0, "contact_increment_nonzero_labels": 0,
                "max_candidate_minus_ip_deg": max(raw_differences), "max_sent_label_minus_ip_deg": max(sent_differences),
                "first_label_tick": selected[0]["tick_id"], "reset_tick": reset[0]["tick_id"]})
    result["training_labels"] = sum(r["selected_labels"] for r in result["training"])
    result["validation_labels"] = sum(r["selected_labels"] for r in result["validation"])
    assert result["training_labels"] == protocol["training_actions"]
    assert result["validation_labels"] == protocol["validation_actions"]
    result["meaning"] = "Labels are executed post-reset I-P increments divided by dt; no reference reset is supervised. Pre-contact/reset observations remain in causal history. No clips or setpoint increments in this particular fixed-target data."
    (OUT / "training_label_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
