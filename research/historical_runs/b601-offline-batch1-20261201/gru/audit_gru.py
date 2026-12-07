"""Score the fixed local GRU on the ten recorded Teacher timelines, without device I/O."""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def write_csv(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def direction(value):
    if value < -0.02:
        return "open"
    if value > 0.02:
        return "close"
    return "still"


def equal(a, b):
    assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-8), (a, b)


def check_manual_window(window, rows, normalization, feature_names):
    """Build physical channels independently, including sign, age, mask and padding."""
    values = []
    for r in rows:
        mean = (r["force_left_N"] + r["force_right_N"]) / 2
        channels = dict(
            force_left_N=r["force_left_N"], force_right_N=r["force_right_N"], force_mean_N=mean,
            force_target_effective_N=r["force_target_effective_N"],
            force_target_N=r["force_target_effective_N"], force_error_N=r["force_target_effective_N"] - mean,
            reference_lead_deg=r["close_sign"] * (r["q_prev_sent_deg"] - r["q_measured_deg"]),
            dt_control_s=r["dt_control_s"], force_age_s=(r["decision_anchor_ns"] - r["force_timestamp_ns"]) / 1e9,
            contact_estimate=float(mean >= r["contact_force_threshold_N"]),
        )
        values.append([channels[name] for name in feature_names])
    expected = np.zeros((20, 10), dtype=np.float32)
    expected[-len(rows):, :-1] = (np.asarray(values) - normalization["feature_mean"]) / normalization["feature_scale"]
    expected[-len(rows):, -1] = 1
    np.testing.assert_array_equal(expected, window)


def audit_episode(ep, ann, dataset, model):
    from lerobot.force_control.config import SafetyConfig, TeacherConfig
    from lerobot.force_student.causal import FEATURES, OwnerObservationContext

    manifest_path = dataset / ep["manifest"]
    m = read_json(manifest_path)
    assert m["status"] == "complete" and m["task_result"] == "success"
    assert m["episode_uid"] == ep["episode_uid"] == ann["episode_uid"]
    assert ep["run_uid"] == ann["run_uid"] and str(ep["frames"]) == ann["frames"]
    assert m["joint_names"][-1] == "gripper"
    cf = m["files"]["control"]
    ff = m["files"]["frames"]
    ctrl_path, frames_path = dataset / cf["path"], dataset / ff["path"]
    assert digest(ctrl_path) == ep["control_sha256"] == cf["sha256"]
    assert digest(frames_path) == ep["frames_sha256"] == ff["sha256"]
    with frames_path.open("rb") as fp:
        frames = {r["control_tick_id"]: r for r in map(json.loads, fp)}
    assert len(frames) == ep["frames"] == ff["rows"]
    assert [r["frame_index"] for r in frames.values()] == list(range(len(frames)))
    cfg = m["provenance"]["run_config"]
    teacher = TeacherConfig(**cfg["teacher"])
    safety = SafetyConfig(**cfg["safety"])
    assert teacher.force_target_N == ep["target_N"]
    context = OwnerObservationContext(ep["run_uid"], cfg["b601"]["control"]["calibration_file"], round(safety.max_dt_s*1e9))
    model.bind_context(context)
    observed = deque(maxlen=20)
    records = []
    frame_ticks_seen = set()
    stages = Counter()
    history_counts = Counter()
    reset = previous_tick = None
    prev_success = None
    n_observed = n_control = 0
    air0, air1 = int(ann["air_start"]), int(ann["air_stop_exclusive"])
    gain = f"{teacher.kp_deg_per_N:g}/{teacher.ki_deg_per_N_s:g}"
    with ctrl_path.open("rb") as fp:
        for row in map(json.loads, fp):
            tick = row["tick_id"]
            assert row["run_uid"] == ep["run_uid"] and (previous_tick is None or tick == previous_tick + 1)
            previous_tick = tick
            n_control += 1
            assert not row.get("parameter_update")
            assert row.get("student_observation") is None and row.get("student_prediction") is None
            frame = frames.get(tick)
            if frame is not None:
                assert row["decision_anchor_ns"] == frame["decision_anchor_ns"]
                for name, value in zip(m["joint_names"], frame["action_deg"], strict=True):
                    equal(row["submitted_action"][name + ".pos"], value)
                assert frame["tactile_N"] == [row["force_left_N"], row["force_right_N"]]
                frame_ticks_seen.add(tick)
            stage = row.get("feedback_stage")
            if row.get("gripper_action_source") is not None:
                owner = SimpleNamespace(epoch=row["epoch"], mode=row["mode"], student_mode="shadow",
                    event=row.get("event"), last_tick_start=row.get("control_reference_reset_ns"),
                    controller=SimpleNamespace(config=teacher, close_sign=row["close_sign"]),
                    safety=SimpleNamespace(config=safety),
                    config=SimpleNamespace(software_calibration_id=row["calibration_id"], force_metric=row["force_metric"]))
                evidence = model.observe(row, owner=owner)
                if evidence["reset"] is not None or model.window is None:
                    observed.clear()
                if model.window is not None:
                    assert max(row["force_timestamp_ns"], row["force_arrival_timestamp_ns"], row["feedback_received_ns"]) <= row["decision_anchor_ns"]
                    observed.append(row)
                    assert len(observed) == evidence["count"]
                    n_observed += 1
            if stage == "reset":
                assert reset is None and row["send_status"] == "submitted"
                assert frame["frame_index"] == int(ann["teacher_hold_on"])
                assert [row[k] for k in ("delta_i_deg", "delta_p_deg", "delta_setpoint_deg")] == [0.0] * 3
                reset = row
            if stage == "force_feedback":
                assert reset is not None and frame is not None and row["send_status"] == "submitted"
                assert row["gripper_action_source"] == "teacher" and row["label_valid"] and row["action_label_valid"]
                assert not row["clip_flags"] and not row["safety_override"]
                assert prev_success["tick_id"] == row["prev_successful_tick_id"]
                assert prev_success["q_sent_deg"] == row["q_prev_sent_deg"]
                assert model.window is not None
                check_manual_window(model.window, observed, model.normalization, FEATURES)
                suggestion = model.predict(row)
                dt = row["dt_control_s"]
                teacher_delta = row["close_sign"] * (row["q_sent_deg"] - row["q_prev_sent_deg"])
                equal(teacher_delta, row["u_label_deg_s"] * dt)
                gru = suggestion["rate_deg_s"] * dt
                equal(gru, row["close_sign"] * (suggestion["candidate_deg"] - row["q_prev_sent_deg"]))
                equal(row["force_mean_N"], sum(frame["tactile_N"])/2)
                error = row["force_target_effective_N"] - row["force_mean_N"]
                after_reset = (row["decision_anchor_ns"] - reset["send_end_ns"]) / 1e9
                assert after_reset > 0
                f = frame["frame_index"]
                records.append(dict(run=ann["run"], object=ep["object_id"], target_N=ep["target_N"], kp_ki=gain,
                    frame=f, tick=tick, anchor_ns=row["decision_anchor_ns"], dt_s=dt, after_reset_s=after_reset,
                    first_200ms=after_reset <= .2, under=error > .5, over=error < -.5, core_air=air0 <= f < air1,
                    air_in_band=air0 <= f < air1 and abs(error) <= .5,
                    force_left_N=row["force_left_N"], force_right_N=row["force_right_N"],
                    force_N=row["force_mean_N"], error_N=error,
                    previous_submitted_force_N=prev_success["force_mean_N"], trend_N=row["force_mean_N"] - prev_success["force_mean_N"],
                    teacher_i_deg=row["delta_i_deg"], teacher_p_deg=row["delta_p_deg"], setpoint_deg=row["delta_setpoint_deg"],
                    q_previous_deg=row["q_prev_sent_deg"], q_teacher_sent_deg=row["q_sent_deg"],
                    signed_lead_deg=row["close_sign"]*(row["q_prev_sent_deg"] - row["q_measured_deg"]),
                    gru_candidate_deg=suggestion["candidate_deg"], gru_rate_deg_s=suggestion["rate_deg_s"], teacher_rate_deg_s=row["u_label_deg_s"],
                    gru_delta_deg=gru, teacher_delta_deg=teacher_delta, residual_deg=gru-teacher_delta,
                    gru_abs_error_deg=abs(gru-teacher_delta), zero_abs_error_deg=abs(teacher_delta),
                    gru_direction=direction(gru), teacher_direction=direction(teacher_delta),
                    history_count=evidence["count"], window_sha256=evidence["window_sha256"]))
                history_counts[evidence["count"]] += 1
            stages[stage] += 1
            model.finish(row)
            if row.get("send_status") == "submitted":
                prev_success = row
    assert frame_ticks_seen == set(frames) and n_control == cf["rows"]
    assert stages["reset"] == 1 and len(records) == stages["force_feedback"] == ep["gripper_frame_counts"]["teacher"]
    assert records[0]["tick"] == reset["tick_id"] + 1 and records[0]["history_count"] == 20
    assert sum(r["core_air"] for r in records) == air1 - air0
    receipt = dict(run=ann["run"], controls=n_control, frames=len(frames), scored=len(records), observed_windows=n_observed,
        stage_counts={str(k): v for k, v in stages.items()}, feedback_history_counts=dict(history_counts),
        air_span=[air0, air1], root=str(dataset), manifest_sha256=digest(manifest_path), control_sha256=cf["sha256"],
        frames_sha256=ff["sha256"], history_gap_ms=safety.max_dt_s*1000)
    return records, receipt


PHASES = ("all", "first_200ms", "under", "over", "core_air", "air_in_band")
DIRECTIONS = ("open", "still", "close")


def summarize(records, run):
    result = []
    for phase in PHASES:
        rows = [r for r in records if phase == "all" or r[phase]]
        confusion = Counter((r["teacher_direction"], r["gru_direction"]) for r in rows)
        s = dict(run=run, object=records[0]["object"] if run != "ALL" else "",
                 target_N=records[0]["target_N"] if run != "ALL" else "", phase=phase, n=len(rows))
        for field, source in (("mae_gru_deg","gru_abs_error_deg"), ("mae_zero_deg","zero_abs_error_deg"),
                              ("bias_deg","residual_deg"), ("teacher_mean_delta_deg","teacher_delta_deg"),
                              ("gru_mean_delta_deg","gru_delta_deg")):
            s[field] = float(np.mean([r[source] for r in rows])) if rows else None
        s["mae_advantage_vs_zero_deg"] = s["mae_zero_deg"]-s["mae_gru_deg"] if rows else None
        s["gru_closer_n"] = sum(r["gru_abs_error_deg"] < r["zero_abs_error_deg"] for r in rows)
        s["direction_agree_n"] = sum(confusion[t,t] for t in DIRECTIONS)
        s["material_opposite_n"] = confusion["open","close"] + confusion["close","open"]
        s["both_moving_n"] = sum(confusion[t,g] for t in ("open","close") for g in ("open","close"))
        for t in DIRECTIONS:
            for g in DIRECTIONS:
                s[f"teacher_{t}_gru_{g}"] = confusion[t,g]
        worst = max(rows, key=lambda r: r["gru_abs_error_deg"], default={})
        for key in ("run", "tick", "frame", "force_left_N", "force_right_N", "force_N", "trend_N",
                    "teacher_i_deg", "teacher_p_deg", "teacher_delta_deg", "gru_delta_deg", "gru_abs_error_deg"):
            s["worst_" + key] = worst.get(key)
        result.append(s)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path("C:/Users/BEAR/Desktop/lerobot-force-vla"))
    p.add_argument("--data", type=Path, default=Path("C:/Users/BEAR/work/force-vla/data/b601_demos"))
    p.add_argument("--annotations", type=Path, default=Path("C:/Users/BEAR/work/force-vla/runs/pi0-b601-history-learning-20261201/annotations.csv"))
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from lerobot.force_student.causal import CausalRegressionInference
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    index = args.repo / "outputs/model_development_20261126/teacher_pilot_index.json"
    cfg = read_json(args.repo / "b601_student_default.json")
    ckpt = args.repo / cfg["checkpoint"]
    model = CausalRegressionInference(ckpt)
    assert model.identity["sha256"] == cfg["sha256"] == "1a3fcc2e3de085c84886f5a4137a2a026814e8dcbb5c737cbedc4cf61646249d"
    episodes = read_json(index)["episodes"]
    annotations = {row["run_uid"]: row for row in read_csv(args.annotations)}
    assert len(episodes) == len(annotations) == 10
    all_rows, summary, checks = [], [], []
    for ep in episodes:
        ann = annotations[ep["run_uid"]]
        assert ep["root"] == "outputs/" + ann["root"]
        rows, receipt = audit_episode(ep, ann, args.data / ann["root"], model)
        all_rows.extend(rows)
        summary.extend(summarize(rows, ann["run"]))
        checks.append(receipt)
    assert sum(c["frames"] for c in checks) == 14117 and len(all_rows) == 2735
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "ticks.csv", all_rows)
    write_csv(args.output / "by_run_phase.csv", summary)
    write_csv(args.output / "pooled_by_phase.csv", summarize(all_rows, "ALL"))
    write_csv(args.output / "worst_by_run.csv", [max((r for r in all_rows if r["run"]==c["run"]),key=lambda r:r["gru_abs_error_deg"]) for c in checks])
    receipt = dict(checkpoint=model.identity, train_index=str(index), index_sha256=digest(index),
        annotations=str(args.annotations), annotations_sha256=digest(args.annotations), scored=len(all_rows), runs=checks,
        torch=torch.__version__, numpy=np.__version__, source_sha256={path: digest(args.repo/path) for path in (
            "src/lerobot/force_student/causal.py","src/lerobot/force_student/data.py","src/lerobot/force_student/model.py")})
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("Scored", len(all_rows), "one-step corrections across", len(checks), "runs.")


if __name__ == "__main__":
    main()
