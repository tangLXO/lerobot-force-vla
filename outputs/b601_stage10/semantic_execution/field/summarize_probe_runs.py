"""Index original B601 hardware attempts from the one supported placement."""
import hashlib
import json
from pathlib import Path

FIELD = Path(__file__).resolve().parent
SETTINGS = ("active_draft", "probe_lower_preload", "probe_settled_contact", "probe_matched_contact")


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def summarize(folder, calibration):
    run = FIELD / "runs" / folder
    manifest = read(run / "stream/manifest.json")
    receipt = read(run / "run_receipt.json")
    report = read(run / "report/report.json")
    session = read(run / "session.json")
    assert session["backend"] == manifest["metadata"]["config"]["backend"] == "b601"
    rows = [json.loads(line) for line in (run / "stream/control.jsonl").read_bytes().splitlines()]
    force = [json.loads(line) for line in (run / "stream/raw_force.jsonl").read_bytes().splitlines()]
    good = [r for r in force if r["is_valid"]]
    received = [r["q_measured_deg"] for r in rows if r.get("feedback_valid") and r.get("q_measured_deg") is not None]
    shutdown = receipt["shutdown"]
    files = [
        FIELD / calibration / "owner_settings.json", FIELD / calibration / "probe.json",
        run / "session.json", run / "probe_requests.jsonl", run / "run_receipt.json",
        run / "stream/manifest.json", run / "stream/control.jsonl", run / "stream/raw_force.jsonl",
        run / "report/report.json",
    ]
    return {
        "directory": str(run.relative_to(FIELD)), "backend": "b601", "placement": "dev-bottle-01-mark01-placement01",
        "run_uid": manifest["run_uid"], "profile": calibration, "preload_N": session["profile"]["preload_N"],
        "trace_complete_flag": manifest["complete"], "control_rows": len(rows),
        "force_track_successful_writes": sum(r.get("send_status") == "submitted" and r.get("phase") == "FORCE_TRACK" for r in rows),
        "native_samples": len(force), "valid_native_samples": len(good),
        "peak_abs_native_N_entire_record": {side: max(abs(r["values"][side + ".normal_force"]) for r in good) for side in ("left", "right")},
        "actual_angle_range_deg_entire_record": [min(received), max(received)],
        "terminal_control_phase": rows[-1].get("phase"), "last_failure_reason": rows[-1].get("failure_reason"),
        "runner_error": receipt["run_error"], "operator_error": receipt["operator_error"],
        "disabled_feedback_observed": shutdown["fault_disposition"]["disabled_feedback_observed"],
        "transport_closed": shutdown["transport_closed"], "registered": report["registered_attempts"],
        "completed": report["attempt_counts"].get("completed",0), "matched": report["horizons_ms"],
        "sha256": {path.relative_to(FIELD).as_posix(): fingerprint(path) for path in files},
    }


if __name__ == "__main__":
    entries = [summarize(f"probe_{n:02}", directory) for n, directory in enumerate(SETTINGS, 1)]
    result = {"operator_defined_placement_count": 1, "powered_sessions": len(entries),
              "registered_directions": sum(e["registered"] for e in entries),
              "complete_registered_directions": sum(e["completed"] for e in entries),
              "entries": entries}
    (FIELD / "powered_sessions.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
