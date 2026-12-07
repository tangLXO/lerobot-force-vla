"""One reviewed gripper stage; default only validates files, never opens hardware."""
import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "outputs/empty_contact_ip_timing_20261117"))
import compare as bench

from lerobot.force_student.causal import CausalRegressionInference
from lerobot.force_student.causal_replay import replay_causal_trace
from lerobot.scripts.lerobot_force_teacher import StudentDeploymentConfig

CHECKPOINT = Path(r"C:\Users\BEAR\Desktop\force-vla-cerebellum-offline-20261111\run_006_causal_history\regression_causal_seed42.pt")


def prepare(stage, mode="shadow", checkpoint_path=CHECKPOINT):
    setup = bench.setup
    settings = ROOT / "b601_capture_parameters.json"
    values, enabled, calibration = setup.read_settings(settings)
    gripper = setup.B601GripperCalibration.load(calibration)
    arm = setup.B601ArmCalibration.load(calibration, {j.name: j.motor_id for j in setup.DEFAULT_B601_JOINTS})
    profile = setup.build_config(values, enabled, gripper, stage / "run/stream", initial_mode="approach")
    expected = bench.read(ROOT / "outputs/bottle_contact_ip_timing_5s_20261117/protocol.json")
    if asdict(profile.teacher) != expected["teacher"] or asdict(profile.safety) != expected["safety"]:
        raise RuntimeError("Current Teacher/Safety differs from the reviewed bottle parameters")
    if tuple(profile.runtime.joint_names) != ("gripper",) or profile.recording is not None:
        raise RuntimeError("Expected gripper-only stage without dataset recording")
    checkpoint = CausalRegressionInference(checkpoint_path)
    coordinate = "b601_calibration_sha256:" + bench.digest(Path(calibration))
    student = StudentDeploymentConfig(checkpoint=checkpoint_path, mode=mode,
        history_contract="causal_contact_observation_v1", coordinate_token=coordinate, history_max_gap_ms=60.0)
    profile = replace(profile, duration_s=8.5, student=student,
        runtime=replace(profile.runtime, object_id="bottle", contact_condition_id="soft_pad_supported_bottle"))
    opening = replace(profile, student=None, initial_mode="position", initial_position_deg=expected["opening_start_deg"],
        initial_position_speed_deg_s=float(values["position_speed_deg_s"]), duration_s=3.0)
    profile.validate()
    opening.validate()
    inputs = [settings, Path(calibration), checkpoint_path, Path(__file__).resolve(),
        *(ROOT / "src/lerobot" / p for p in ("force_control/runtime.py", "force_control/teacher.py", "force_control/safety.py",
          "force_student/causal.py", "force_student/data.py", "force_student/causal_replay.py", "scripts/lerobot_force_teacher.py"))]
    protocol = {"stage": mode, "hold_s": 5.0, "start_position_deg": expected["opening_start_deg"],
        "checkpoint": checkpoint.identity, "input_sha256": {str(p): bench.digest(p) for p in inputs},
        "teacher": asdict(profile.teacher), "safety": asdict(profile.safety),
        "scope": "Supported soft-pad bottle; gripper only; " + ("Teacher executes, Student only observes/predicts" if mode == "shadow" else "Student executes after pure reset") + "; no disturbance or release tail"}
    return profile, opening, protocol, values, enabled, calibration, gripper, arm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--mode", choices=("shadow", "student"), default="shadow")
    parser.add_argument("--stage", default="01_teacher_shadow")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    if Path(args.stage).name != args.stage:
        raise ValueError("Stage must be a directory name")
    stage = OUT / args.stage
    stage.mkdir(exist_ok=True)
    if (stage / "run").exists() or (stage / "opening/run").exists() or (OUT / "STOP").exists():
        raise RuntimeError("Existing run or stop marker; no automatic retry")
    profile, opening, protocol, values, enabled, calibration, gripper, arm = prepare(stage, args.mode, args.checkpoint)
    setup, prior = bench.setup, bench.prior
    draft = {"config": setup.draccus.encode(profile), "calibration": asdict(gripper), "operator_values": values,
        "operator_toggles": enabled, "executable": False, "consumed": False, "scope": protocol["scope"]}
    bench.save(stage / "reviewed.json", draft)
    review = setup.run(stage / "run", reviewed_config=stage / "reviewed.json")
    bench.save(stage / "offline_review.json", review)
    bench.save(stage / "protocol.json", protocol)
    if not args.execute:
        print(json.dumps({"offline_review": True, "transport_opened": review["transport_opened"],
                          "mode": args.mode, "hold_s": 5, "checkpoint_sha256": protocol["checkpoint"]["sha256"]}))
        return
    bench.OUT = prior.OUT = OUT
    bench.START = prior.START = protocol["start_position_deg"]
    bench.HOLD_END = 5_000_000_000
    v = setup.parse_values(values, enabled)
    threshold = profile.teacher.contact_force_threshold_N

    def execute(folder, config, reference, positioning):
        if (OUT / "STOP").exists() or any(bench.digest(Path(p)) != h for p, h in protocol["input_sha256"].items()):
            raise RuntimeError("Stop marker or input drift")
        prepared = {**draft, "config": setup.draccus.encode(replace(config, trace_root=folder / "run/stream")),
                    "reference": reference, "executable": True, "consumed": False}
        reviewed = folder / "reviewed.json"
        bench.save(reviewed, prepared)
        live = bench.Live(positioning, threshold)
        try:
            result = setup.run(folder / "run", execute=True, reviewed_config=reviewed, live=live)
        finally:
            bench.save(reviewed, {**prepared, "executable": False, "consumed": True})
            bench.save(folder / "end_reason.json", {"reason": live.end_reason})
        if not result.get("shutdown_evidence", {}).get("transport_closed"):
            raise RuntimeError("Owner transport closure unconfirmed; do not open another connection")
        post = folder / "post"
        post.mkdir()
        prior.physical_checks(post, v, arm, gripper)
        expected = "opening_position_reached" if positioning else "measurement_window_complete"
        if not result.get("valid") or result.get("errors") or live.end_reason != expected:
            raise RuntimeError(f"Stage incomplete: {live.end_reason}; {result.get('errors')}")

    pre = stage / "pre"
    pre.mkdir()
    samples = prior.physical_checks(pre, v, arm, gripper)
    if not prior.open_start(samples, threshold):
        if samples[-1]["q_measured_deg"] < prior.START:
            raise RuntimeError("Preparation may only open to the reviewed start")
        prep = stage / "opening"
        prep.mkdir()
        execute(prep, opening, samples[-1], True)
        ready = stage / "ready"
        ready.mkdir()
        samples = prior.physical_checks(ready, v, arm, gripper)
    if not prior.open_start(samples, threshold):
        raise RuntimeError("Common noncontact start not confirmed")
    execute(stage, profile, samples[-1], False)
    result = replay_causal_trace(stage / "run/stream/control.jsonl", args.checkpoint, stage / "replay", export_windows=True)
    rows = bench.lines(stage / "run/stream/control.jsonl")
    reset = next(r for r in rows if r.get("feedback_stage") == "reset")
    predictions = [r for r in rows if r.get("student_prediction") is not None]
    assert reset.get("student_prediction") is None
    assert predictions[0]["tick_id"] == reset["tick_id"] + 1
    assert not any(r.get("student_error") for r in rows)
    assert all(r.get("student_mode") == args.mode for r in predictions)
    if args.mode == "student":
        assert all(r["delta_i_deg"] == r["delta_p_deg"] == r["delta_setpoint_deg"] == 0 for r in predictions)
    bench.save(stage / "verification.json", {"replay": result, "first_prediction_tick": predictions[0]["tick_id"],
        "reset_tick": reset["tick_id"], "prediction_count": len(predictions), "teacher_executed": args.mode == "shadow"})
    print(json.dumps({"matched": result["matched"], "predictions": len(predictions)}))


if __name__ == "__main__":
    main()
