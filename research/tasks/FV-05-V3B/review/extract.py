"""Export selected numbers only. Requires the original local archive, never an active device."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

MS = 1_000_000
RUNS = (
    ("screen_20261217_1342", "initial"),
    ("screen_B_20261217_auto", "before_recenter"),
    ("screen_B_04_20261217_auto", "fixed_B"),
    ("screen_A_20261217_auto", "fixed_A"),
)
TRAINING = (
    "aligned/train_metrics.csv",
    "aligned/gradients.csv",
    "denominators.csv",
    "coverage.csv",
    "release/q_response.csv",
    "release/paired_summary.csv",
    "release/force_test.csv",
    "release/value_test.csv",
    "release/actions_test.csv",
)


def read(path):
    """Parse a local JSON receipt."""
    return json.loads(path.read_bytes())


def sha(path):
    """Fingerprint the exact bytes of one source."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stream(path):
    """Yield original event rows one by one."""
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def pick(record, fields):
    """Select only the named output columns."""
    return {k: record[k] for k in fields.split()}


def table(dest, rows):
    """Serialize stable UTF-8, LF and gzip headers without a source filename or timestamp."""
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = f.getvalue().encode()
    if dest.suffix == ".gz":
        with dest.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as z:
            z.write(data)
    else:
        with dest.open("xb") as out:
            out.write(data)


def detached(root, out):
    """Do not copy per-site instructions, packet contents, host paths or video."""
    scored = root / "results_20261217"
    trials = read(scored / "recomputed.json")["trials"]
    records, actions, force, unloads = [], [], [], []
    identities = set()
    for t in trials:
        n = t["number"]
        site = root / t["run"] / f"V3B-{n:02d}"
        directory = site / "physical-01"
        trace = directory / "trace"
        e = read(directory / "execution.json")
        closed = read(site / "closed.json")
        identity = e["identity"]["evidence"]["run_uid"]
        if not (
            identity == t["uid"]
            and identity not in identities
            and e["physical"]
            and e["controller"]["plan"]["number"] == n
            and closed["receipt"] == sha(directory / "execution.json")
            and closed["post"] == sha(site / "post-stop.json")
            and t["execution_sha256"] == closed["receipt"]
            and all(sha(trace / f) == h for f, h in e["stream_sha256"].items())
        ):
            raise ValueError(f"Wrong or changed episode {n}")
        identities.add(identity)
        plan = e["controller"]["plan"]
        if plan["role"] != "screen" or any(plan[k] for k in ("allow_replay", "exploration", "update")):
            raise ValueError("Not an isolated frozen evaluation")
        if not (t["sha256"] == plan["sha256"] == e["identity"]["sha256"]):
            raise ValueError("Changed identity")
        t0 = e["score"]["contact_available_ns"]
        for p in stream(trace / "raw_force.jsonl"):
            if p["run_uid"] != identity or not p["is_valid"]:
                raise ValueError("Unexpected missing or mixed force record")
            force.append(
                {
                    "n": n,
                    "seq": p["sequence"],
                    "sample_ns": p["timestamp_ns"] - t0,
                    "arrival_ns": p["arrival_timestamp_ns"] - t0,
                    "left_N": p["values"]["left.normal_force"],
                    "right_N": p["values"]["right.normal_force"],
                }
            )
        for x in stream(trace / "control.jsonl"):
            if x.get("feedback_stage") != "force_feedback" or x["send_status"] != "submitted":
                continue
            p = x["student_prediction"]
            (joint,) = x["per_joint_results"]
            if (
                p["sha256"] != t["sha256"]
                or x["run_uid"] != identity
                or joint["name"] != "gripper"
                or joint["status"] != "success"
                or joint["submitted_deg"] != x["q_sent_deg"]
                or x["gripper_action_source"] != "student"
                or p["decision_ns"] != x["decision_anchor_ns"]
                or x["teacher_active"]
                or x["safety_override"]
                or x["close_sign"] != 1
            ):
                raise ValueError(f"Unattributed feedback {n}")
            actions.append(
                {
                    "n": n,
                    "tick": x["tick_id"],
                    "seq": x["force_sequence"],
                    "sample_ns": x["force_timestamp_ns"] - t0,
                    "arrival_ns": x["force_arrival_timestamp_ns"] - t0,
                    "decision_ns": x["decision_anchor_ns"] - t0,
                    "write_ns": joint["write_completed_ns"] - t0,
                    "end_ns": x["send_end_ns"] - t0,
                    "goal_N": x["force_target_effective_N"],
                    "left_N": x["force_left_N"],
                    "right_N": x["force_right_N"],
                    "predicted_deg": p["delta_close_deg"],
                    "sent_deg": x["q_sent_deg"] - x["q_prev_sent_deg"],
                    "measured_relative_deg": x["q_measured_deg"] - t["reset_angle"],
                }
            )
        rec = pick(
            t,
            "number actual_order pair slot goal model sha256 window force_pass auto_opened feedback replay_equal max_commit_ms over20ms override clips intervention band10 t10_ms overshoot_N late_mae_N late_std_N band03 left_peak_N right_peak_N contact_loss execution_sha256 trace_sha256",
        )
        rec.update(
            group=dict(RUNS)[t["run"]],
            uid_sha256=hashlib.sha256(identity.encode()).hexdigest(),
            role=plan["role"],
            control_sha256=e["stream_sha256"]["control.jsonl"],
            force_sha256=e["stream_sha256"]["raw_force.jsonl"],
            disabled=closed["disabled"],
            closed=closed["closed"],
            post_mean_N=closed["after_N"],
            terminal="timed" if t["normal_end"] else "contact_guard",
        )
        records.append(rec)
        if t["auto_opened"]:
            op = site / "opening-01"
            state = read(op / "closed.json")
            if (
                sha(op / "unload-after.json") != state["after"]
                or not state["state"]["observed_seven_disabled"]
                or sha(op / "closed.json") != read(site / "reviewed.json")["opening_sha256"]
            ):
                raise ValueError("Changed unload")
            points = read(op / "unload-after.json")["raw_force"]
            for p in points:
                unloads.append(
                    {
                        "n": n,
                        "dt_ns": p["timestamp_ns"] - points[0]["timestamp_ns"],
                        "left_N": p["values"]["left.normal_force"],
                        "right_N": p["values"]["right.normal_force"],
                    }
                )
    if len(identities) != 24:
        raise ValueError("Unexpected screen size")
    table(out / "trials.csv", records)
    for name, rows in (("forces", force), ("actions", actions), ("unloads", unloads)):
        table(out / (name + ".csv.gz"), rows)
    for name, fields in (
        (
            "predictions",
            "number tick h actual_ms true_left true_right full_left full_right zero_input_left zero_input_right",
        ),
        ("returns", "number tick observed_G V Q center"),
    ):
        with (scored / "frozen_predictions" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            rows = [pick(r, fields) for r in csv.DictReader(f)]
        table(out / (name + ".csv.gz"), rows)


def export(top, out):
    """Use an unused output directory to preserve earlier extractions."""
    out.mkdir(parents=True, exist_ok=False)
    detached(top / "field", out)
    offline = top / "joint_104_reviewed_20261217"
    (out / "offline").mkdir()
    for filename in TRAINING:
        source = offline / filename
        with source.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        table(out / "offline" / source.name, rows)
    selection = read(offline / "release/selection.json")
    timing = read(offline / "release/all_ticks.json")
    receipt = {
        "selection": pick(selection, "epoch steps level selection_used_tail"),
        "timing": pick(
            timing,
            "sha256 n warmed wire_mismatch max_abs_deg safety_overrides device_io warmup_per_grasp over20ms wall_ms",
        ),
        "best_sha256": sha(offline / "release/best.pt"),
        "last_sha256": sha(offline / "aligned/last.pt"),
    }
    (out / "offline/export.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    hashes = {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    (out / "checksums.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v3b_root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.v3b_root, args.destination)
