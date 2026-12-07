"""Describe completed physical stages without treating ticks as independent trials."""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent


def analyze(stage):
    stream = stage / "run/stream"
    rows = [json.loads(line) for line in (stream / "control.jsonl").read_text().splitlines()]
    reset = next(row for row in rows if row.get("feedback_stage") == "reset")
    t0 = reset["send_end_ns"]
    predictions = [r for r in rows if r.get("student_prediction")]
    raw = [json.loads(line) for line in (stream / "raw_force.jsonl").read_text().splitlines()]
    force = [(r["timestamp_ns"], (r["values"]["left.normal_force"] + r["values"]["right.normal_force"]) / 2,
              max(r["values"]["left.normal_force"], r["values"]["right.normal_force"])) for r in raw if r["is_valid"]]
    result = {"stage": stage.name, "mode": predictions[0]["student_mode"], "predictions": len(predictions),
        "reset_tick": reset["tick_id"], "first_prediction_tick": predictions[0]["tick_id"],
        "first_prediction_delta_deg": predictions[0]["student_prediction"]["rate_deg_s"] * predictions[0]["dt_control_s"],
        "first_executed_delta_deg": predictions[0]["close_sign"] * (predictions[0]["q_sent_deg"] - predictions[0]["q_prev_sent_deg"]),
        "max_inference_ms": max(r["student_prediction"]["inference_ms"] for r in predictions),
        "faults": [r["failure_reason"] for r in rows if r["phase"] == "FAULT"],
        "student_errors": [r["student_error"] for r in rows if r.get("student_error")],
        "clipped_ticks": sum(bool(r.get("clip_flags")) for r in rows),
        "replay": json.loads((stage / "replay/report.json").read_text()),
        "post_disabled": json.loads((stage / "post/disabled.json").read_text())["complete"]}
    for name, start, end in (("contact_0to200ms", 0, .2), ("hold_2to5s", 2, 5), ("whole_0to5s", 0, 5)):
        subset = [(f, single) for t, f, single in force if t0 + start * 1e9 <= t <= t0 + end * 1e9]
        f = np.asarray([v[0] for v in subset])
        result[name] = {"n": len(f), "mean_N": float(f.mean()), "mae_N": float(abs(f - 5).mean()),
            "peak_mean_N": float(f.max()), "peak_single_N": max(v[1] for v in subset),
            "minimum_N": float(f.min()), "std_N": float(f.std())}
    (stage / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return {k: v for k, v in result.items() if k != "replay"}


if __name__ == "__main__":
    print(json.dumps([analyze(p) for p in sorted(OUT.iterdir()) if (p / "replay/report.json").exists()], indent=2))
