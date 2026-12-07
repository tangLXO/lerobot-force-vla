"""Audit native hardware contact reset and subsequent I-P holding evidence."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    rows = [json.loads(s) for s in (OUT / "run/stream/control.jsonl").read_text().splitlines()]
    sent = [r for r in rows if r.get("send_status") == "submitted" and r.get("q_sent_deg") is not None]
    events = [r for r in sent if r.get("delta_contact_deg", 0) != 0]
    fields = ("tick_id", "decision_anchor_ns", "phase", "phase_before", "transition", "force_mean_N",
              "q_prev_sent_deg", "q_measured_deg", "q_candidate_deg", "q_after_safety_deg", "q_sent_deg",
              "delta_contact_deg", "delta_i_deg", "delta_p_deg", "delta_setpoint_deg", "delta_final_deg",
              "clip_flags", "contact_alignment_pending", "dt_control_s", "force_target_effective_N")
    config = read(OUT / "reviewed_20s.json")["config"]
    contact = events[0] if events else None
    out = {"native_valid": read(OUT / "run/result.json")["valid"], "sent_count": len(sent),
           "reset_count": len(events), "phase_counts": dict(Counter(r.get("phase") for r in rows)),
           "pending_count": sum(bool(r.get("contact_alignment_pending")) for r in rows),
           "input_integrity": read(OUT / "input_integrity.json"),
           "post_disabled": read(OUT / "post_disabled.json")["complete"],
           "faults": [{k:r.get(k) for k in ("tick_id", "failure_reason", "send_status")} for r in rows if r.get("phase") == "FAULT"],
           "statistics": read(OUT / "run/result.json")["statistics"]}
    if contact:
        ci = sent.index(contact)
        after = sent[ci+1:]
        out["contact_neighborhood"] = [{k:r.get(k) for k in fields} for r in sent[max(0, ci-3):ci+5]]
        out["contact_delay_s"] = (contact["decision_anchor_ns"] - sent[0]["decision_anchor_ns"]) / 1e9
        out["contact_checks"] = {
            "closing_lead_before_deg": config["close_sign"] * (contact["q_prev_sent_deg"] - contact["q_measured_deg"]),
            "candidate_residual_from_measured_deg": config["close_sign"] * (contact["q_candidate_deg"] - contact["q_measured_deg"]),
            "sent_residual_from_measured_deg": config["close_sign"] * (contact["q_sent_deg"] - contact["q_measured_deg"]),
            "p_expected": -config["teacher"]["kp_deg_per_N"] * (contact["force_mean_N"] - sent[ci-1]["force_mean_N"]),
            "p_actual": contact["delta_p_deg"],
            "subsequent_reset_count": sum(r.get("delta_contact_deg", 0) != 0 for r in after),
            "reference_chain_max_error_deg": max(abs(b["q_prev_sent_deg"]-a["q_sent_deg"]) for a,b in zip(sent, sent[1:])),
            "post_contact_ip_candidate_max_error_deg": max(abs(r["q_candidate_deg"] - (r["q_prev_sent_deg"] + config["close_sign"] * (r["delta_i_deg"]+r["delta_p_deg"]+r.get("delta_setpoint_deg",0)))) for r in after),
        }
        def stats(selected):
            force = np.array([r["force_mean_N"] for r in selected])
            err = force - config["teacher"]["force_target_N"]
            return {"n":len(selected), "mean_N":float(force.mean()), "std_N":float(force.std()),
                    "min_N":float(force.min()), "max_N":float(force.max()), "mae_N":float(abs(err).mean()),
                    "p95_abs_error_N":float(np.percentile(abs(err),95)), "p95_minus_p05_N":float(np.percentile(force,95)-np.percentile(force,5)),
                    "max_left_N":max(r["force_left_N"] for r in selected), "max_right_N":max(r["force_right_N"] for r in selected)}
        out["force"] = {"contact_to_end":stats(sent[ci:]),
                        "after_contact_2s":stats([r for r in after if r["decision_anchor_ns"] >= contact["decision_anchor_ns"] + 2_000_000_000]),
                        "last_5s":stats([r for r in after if r["decision_anchor_ns"] >= sent[-1]["decision_anchor_ns"] - 5_000_000_000])}
        out["post_contact_clip_flags"] = dict(Counter(f for r in after for f in r.get("clip_flags",[])))
    (OUT / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k:v for k,v in out.items() if k not in ("statistics", "input_integrity")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
