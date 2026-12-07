"""Read and compare finalized paired evaluations without connecting any device."""
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "hardware_full_steps_20261109_114700"))
from compare_trace import METHOD, read_stream, summarize


def measure(run):
    plan = json.loads((OUT / "validation_plan.json").read_bytes())
    expected = plan["schedule"]
    hold = plan["hold_s"]
    groups = {"I-P": {}, "actor_centered": {}}
    for row in read_stream(run):
        rl = row.get("rl", {})
        stage = {"evaluate_ip":"I-P", "evaluate_sac":"actor_centered"}.get(rl.get("stage"))
        if stage is None or row["send_status"] != "submitted" or row["phase"] != "FORCE_TRACK":
            continue
        if not row["force_valid"] or not row["feedback_valid"]:
            continue
        assert rl["model"] == (None if stage == "I-P" else plan["active_model"])
        assert not rl["learner"].get("actor_updates", 0)
        fields = ("force_target_effective_N", "decision_anchor_ns", "tick_id", "force_mean_N",
                  "q_measured_deg", "q_prev_sent_deg", "u_label_deg_s", "clip_flags", "deadline_miss")
        point = {k: row[k] for k in fields}
        point["rl"] = {k: rl[k] for k in ("evaluation_index","target_segment_ns","model")}
        point["rl"]["learner"] = {"actor_updates": rl["learner"].get("actor_updates")}
        groups[stage].setdefault(rl["evaluation_index"], []).append(point)
    result = json.loads((run/"result.json").read_bytes())
    manifest = json.loads((run/"stream/manifest.json").read_bytes())
    report = {"method": METHOD, "plan": plan, "stages": {},
              "trace_complete": manifest["complete"], "run_errors": result["errors"],
              "statistics": result["statistics"], "shutdown": result["shutdown_evidence"],
              "sidecar": manifest["metadata"].get("rl_sidecar")}
    for controller, per_index in groups.items():
        records = []
        previous = None
        for rows in per_index.values():
            row = summarize(rows)
            row["previous_target_N"] = previous
            row["first_force_N"] = rows[0]["force_mean_N"]
            j = min(range(len(rows)), key=lambda i: rows[i]["force_mean_N"])
            bottom = rows[j]
            row["minimum_evidence"] = {
                "time_s": (bottom["decision_anchor_ns"] - bottom["rl"]["target_segment_ns"]) / 1e9,
                "measured_deg": bottom["q_measured_deg"],
                "reference_lead_deg": bottom["q_prev_sent_deg"] - bottom["q_measured_deg"],
                "command_at_min_deg_s": bottom["u_label_deg_s"],
                "command_before_min_deg_s": rows[j-1]["u_label_deg_s"] if j else None,
                "movement_into_min_deg": bottom["q_measured_deg"] - rows[j-1]["q_measured_deg"] if j else None,
            }
            records.append(row)
            previous = row["target_N"]
        stage = {"segments": records, "complete": [v["target_N"] for v in records] == expected
                 and all(v["duration_s"] >= hold - .2 for v in records)}
        if 0 in per_index and 1 in per_index:
            initial = per_index[0] + per_index[1]
            merged = [{**r,"rl": {**r["rl"], "target_segment_ns": initial[0]["rl"]["target_segment_ns"]}}
                      for r in initial]
            stage["first_60s_at_5N"] = summarize(merged)
        report["stages"][controller] = stage
    expected_raw = manifest["files"]["raw_force.jsonl"]["sha256"]
    with (run/"stream/raw_force.jsonl").open("rb") as file:
        report["raw_sha256_verified"] = hashlib.file_digest(file, "sha256").hexdigest() == expected_raw
    file = run / "centered_validation.json"
    file.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(file)
    for name, stage in report["stages"].items():
        print(name, "complete", stage["complete"])
        first = stage.get("first_60s_at_5N")
        if first:
            print("  initial 5 N:", first["duration_s"], first["tail5"], first["drift_vs_5to10_s_N"])
        for r in stage["segments"]:
            if (r["previous_target_N"], r["target_N"]) in ((5.,3.),(10.,1.)):
                print("  step", r["previous_target_N"],r["target_N"],
                      {k:r[k] for k in ("first_entry_s","first_dwell_s","final_entry_s","low_N","tail5")})


if __name__ == "__main__":
    measure(Path(sys.argv[1]).resolve())
