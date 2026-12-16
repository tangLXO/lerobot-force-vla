"""Create bounded public projections from the archived physical receipts. No device access."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent


def checked(path, expected):
    """Check the source bytes before extracting numerical fields."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Receipt mismatch for {path.name}")
    return data


def force(row):
    """Keep the two measured normal forces without rounding."""
    return tuple(row["values"][k + ".normal_force"] for k in ("left", "right"))


def export(root, batch):
    """Export only selected observation, submission and independent unload fields."""
    folder = HERE.parent / batch
    receipts = json.loads((folder / "evidence.json").read_bytes())
    target = HERE / batch
    target.mkdir(exist_ok=True)
    with ExitStack() as ctx:

        def writer(name, header):
            fh = ctx.enter_context((target / (name + ".csv.gz")).open("wb"))
            gz = ctx.enter_context(
                gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0, compresslevel=6)
            )
            out = ctx.enter_context(io.TextIOWrapper(gz, encoding="utf-8", newline=""))
            w = csv.writer(out, lineterminator="\n")
            w.writerow(header.split())
            return w

        raw = writer("force", "n t_ns arrival_ns left_N right_N")
        actions = writer(
            "actions",
            "n tick stage target_N t_ns force_t_ns arrival_ns write_ns source left_N right_N net_deg probe_deg proposal_deg sent_deg measured_relative_deg",
        )
        released = writer("open", "n t_ns left_N right_N")
        trial_info = []
        for record in receipts["records"]:
            n = record["n"]
            phys = (root / record["directory"]).resolve()
            attempt = (root / receipts["site"] / f"F{n:03}").resolve()
            if not all(p.is_relative_to(root) for p in (phys, attempt)):
                raise ValueError("Unexpected evidence path")
            execution = json.loads(checked(phys / "execution.json", record["receipt"]))
            result = json.loads(checked(attempt / "record.json", record["record"]))
            audit = json.loads(checked(attempt / "audit.json", result["audit"]))
            opening = json.loads(checked(attempt / "opening-01/closed.json", record["opening"]))
            unload = json.loads(checked(attempt / "opening-01/unload-after.json", opening["after"]))
            assert result["evidence"] == "physical" and execution["physical"] and audit["backend"] == "b601"
            assert audit["uid"] == record["run"] == execution["identity"]["evidence"]["run_uid"]
            assert audit["parent"] == record["policy"] == execution["identity"]["sha256"]
            assert (
                opening["state"]["observed_seven_disabled"]
                and unload["final_disabled_observed"]
                and unload["motor_commands"] == 0
            )
            assert unload["force_resources_released"] and unload["angle_resources_released"]
            t0 = execution["score"]["primary"]["start_ns"]
            for line in checked(
                phys / "trace/raw_force.jsonl", record["evidence"]["raw_force.jsonl"]
            ).splitlines():
                r = json.loads(line)
                assert r["is_valid"] and r["run_uid"] == record["run"]
                raw.writerow([n, r["timestamp_ns"] - t0, r["arrival_timestamp_ns"] - t0, *force(r)])
            origin = None
            for line in checked(
                phys / "trace/control.jsonl", record["evidence"]["control.jsonl"]
            ).splitlines():
                r = json.loads(line)
                if r.get("feedback_stage") != "force_feedback" or r.get("send_status") != "submitted":
                    continue
                assert r["run_uid"] == record["run"] and not r["safety_override"]
                origin = r["q_measured_deg"] if origin is None else origin
                write = r["per_joint_results"][-1]
                assert write["status"] == "success"
                source = r["gripper_action_source"]
                pred = r.get("student_prediction") or {}
                details = pred.get("fv05", {})
                if source == "student":
                    assert (
                        not r["teacher_active"]
                        and pred["sha256"] == record["policy"]
                        and details["version"] == audit["version"]
                    )
                else:
                    assert source == "fixed_ip" and audit["version"] == "T" and not pred
                actions.writerow(
                    [
                        n,
                        r["tick_id"],
                        r["target_version"],
                        r["force_target_effective_N"],
                        r["decision_anchor_ns"] - t0,
                        r["force_timestamp_ns"] - t0,
                        r["force_arrival_timestamp_ns"] - t0,
                        write["write_completed_ns"] - t0,
                        source,
                        r["force_left_N"],
                        r["force_right_N"],
                        details.get("mean_deg"),
                        details.get("perturb_deg"),
                        r["delta_raw_deg"],
                        r["q_sent_deg"] - r["q_prev_sent_deg"],
                        r["q_measured_deg"] - origin,
                    ]
                )
            samples = unload["raw_force"]
            assert len(samples) == opening["state"]["pairs"]
            for z in samples:
                released.writerow([n, z["timestamp_ns"] - samples[0]["timestamp_ns"], *force(z)])
            trial_info.append(
                [
                    n,
                    record["receipt"],
                    record["opening"],
                    opening["after"],
                    len(samples),
                    opening["state"]["max_abs_mean_N"],
                ]
            )
        with (target / "sources.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(
                [
                    "n",
                    "execution_sha256",
                    "opening_sha256",
                    "after_sha256",
                    "unloaded_samples",
                    "peak_unloaded_N",
                ]
            )
            w.writerows(trial_info)
    print(batch, len(trial_info), "actual grasps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "local_archive",
        type=Path,
        help="Parent of the archived outputs folder, not required to verify the projections",
    )
    root = parser.parse_args().local_archive.resolve()
    for label in ("field", "frozen24"):
        export(root, label)
