"""Describe arm tracking on the accepted run using host timestamps only."""

import hashlib
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "1a24b381947649adba77335459de2567"
AXES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll")


def summary(numbers):
    values = np.asarray(numbers, dtype=float)
    assert values.size and np.isfinite(values).all()
    return dict(count=len(values), mean=float(np.mean(values)), p95=float(np.quantile(values, 0.95)),
                maximum=float(np.max(values)))


def analyze_axis(name, rows):
    samples, commands, changes, intent, positions, leader_age = {}, [], [], [], [], []
    clipped_frames = 0
    for row in rows:
        feedback = next(item for item in row["joint_snapshot"]["joints"] if item["name"] == name)
        assert feedback["is_valid"] and feedback["time_source"] in {
            "host_receive_no_device_request_token", "host_serial_read_return_perf_counter_ns"
        }
        sequence = feedback["receive_sequence"]
        sample = (feedback["receive_timestamp_ns"], feedback["position_deg"])
        assert sequence not in samples or samples[sequence] == sample
        samples[sequence] = sample
        receipt = next(item for item in row["per_joint_results"] if item["name"] == name)
        wire = row["device_io_evidence"]["command_feedback_group"]["commands"][name]
        assert receipt["status"] == "success" and wire["submission"] == "complete"
        target = receipt["submitted_deg"]
        request = row["arm_intent"][f"{name}.pos"]
        assert target == row["submitted_action"][f"{name}.pos"] and request == receipt["candidate_deg"]
        meta = row["arm_intent_metadata"]
        leader = next(item for item in meta["leader_joint_diagnostics"] if item["name"] == name)
        leader_age.append((wire["write_completed_ns"] - leader["receive_timestamp_ns"]) / 1e6)
        clipped_frames += receipt["clipped_deg"] != request
        commands.append((wire["write_entered_ns"], wire["write_completed_ns"], target,
                         row["gripper_action_source"] == "student"))
        changes.append(abs(target - request))
        intent.append(request)
        positions.append(target)

    ends = [command[1] for command in commands]
    assert all(start <= end for start, end, *_ in commands)
    assert all(end < next_cmd[0] for end, next_cmd in zip(ends, commands[1:]))
    errors, student_errors, rx_after_write_ms, prior_cmd_errors = [], [], [], []
    before_first, ambiguous = 0, 0
    for timestamp, measured in sorted(samples.values()):
        idx = bisect_right(ends, timestamp) - 1
        if idx < 0:
            before_first += 1
            continue
        if idx + 1 < len(commands) and commands[idx + 1][0] <= timestamp:
            ambiguous += 1
            continue
        error = abs(measured - commands[idx][2])
        errors.append(error)
        rx_after_write_ms.append((timestamp - ends[idx]) / 1e6)
        if idx > 0:
            prior_cmd_errors.append(abs(measured - commands[idx - 1][2]))
        if commands[idx][3]:
            student_errors.append(error)
    assert len(errors) + ambiguous + before_first == len(samples)
    measured_positions = [value for _, value in samples.values()]
    return dict(intent_range_deg=[min(intent), max(intent)], submitted_range_deg=[min(positions), max(positions)],
                feedback_range_deg=[min(measured_positions), max(measured_positions)], clipped_frames=clipped_frames,
                intent_to_submitted_abs_deg=summary(changes), submitted_to_feedback_abs_deg=summary(errors),
                during_student_abs_deg=summary(student_errors), leader_rx_to_command_written_ms=summary(leader_age),
                feedback_rx_after_write_ms=summary(rx_after_write_ms), one_command_older_abs_deg=summary(prior_cmd_errors),
                distinct_feedback=len(samples), cached_duplicates=len(rows)-len(samples),
                before_first_submit=before_first, during_write=ambiguous)


def main():
    trace = ROOT / "outputs/force_teacher_tuning" / RUN_ID / "run/stream/control.jsonl"
    raw = trace.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    sent = [row for row in rows if row["send_status"] == "submitted"]
    assert len(sent) == 999 and [row["tick_id"] for row in sent] == list(range(sent[0]["tick_id"], sent[-1]["tick_id"] + 1))
    assert rows[-1]["send_status"] == "unknown" and rows[-1]["failure_reason"] == "user_stop"
    profile = json.loads((ROOT / "b601_student_default.json").read_bytes())
    assert hashlib.sha256((ROOT / profile["checkpoint"]).read_bytes()).hexdigest() == profile["sha256"]
    settings = json.loads((ROOT / profile["settings_file"]).read_bytes())
    recovery = json.loads((ROOT / "outputs/student_endurance_20261117/recovery_settings.json").read_bytes())
    assert recovery["enabled"]["duration"] and float(settings["values"]["max_run_time_s"]) == 180
    assert float(recovery["values"]["max_run_time_s"]) == 60
    recovery["values"]["max_run_time_s"] = settings["values"]["max_run_time_s"]
    assert recovery == settings
    print(json.dumps(dict(run_id=RUN_ID, trace_sha256=hashlib.sha256(raw).hexdigest(), submitted=len(sent),
                          terminal_excluded=rows[-1]["send_status"], model_sha256=profile["sha256"],
                          recovery_duration_only_change=True, axes={name: analyze_axis(name, sent) for name in AXES}), indent=2))


if __name__ == "__main__":
    main()
