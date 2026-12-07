"""Read-only seven-axis preflight and bounded GUI settings; no motor commands."""
import hashlib
import json
import sys
import threading
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "examples/force_teacher"))
import draccus
from build_operator_teleoperation_profile import build_operator_document
from b601_full_arm_recovery import query_disabled_arm
from lerobot.force_control.tuning import read_settings, parse_values
from lerobot.robots.rebot_b601_follower.arm_calibration import B601ArmCalibration
from lerobot.robots.rebot_b601_follower.calibration import B601GripperCalibration
from lerobot.robots.rebot_b601_follower.readonly_transport import DEFAULT_B601_JOINTS
from lerobot.scripts.lerobot_force_teacher import ForceTeacherRunConfig, StudentDeploymentConfig
from lerobot.teleoperators.rebot_102_leader import RebotArm102Leader, RebotArm102LeaderTeleopConfig


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    settings = ROOT / "b601_capture_parameters.json"
    original = settings.read_bytes()
    document = json.loads(original)
    document["values"]["max_run_time_s"] = "20"
    document["enabled"]["duration"] = True
    save("desktop_settings.json", document)
    arm_settings = []
    values, enabled, calibration = read_settings(OUT / "desktop_settings.json", on_arm_settings=arm_settings.append)
    v = parse_values(values, enabled)
    gripper = B601GripperCalibration.load(calibration)
    arm = B601ArmCalibration.load(calibration, {j.name: j.motor_id for j in DEFAULT_B601_JOINTS})
    cfg, metadata = build_operator_document(values, enabled, gripper, supported_arm=True, arm_settings=arm_settings[0])
    config = draccus.decode(ForceTeacherRunConfig, cfg)
    checkpoint = ROOT / "outputs/student_closed_loop_20261117/paired_finetune/force.pt"
    config.student = StudentDeploymentConfig(checkpoint=checkpoint, mode="student", history_contract="causal_contact_observation_v1",
        coordinate_token="b601_calibration_sha256:" + hashlib.sha256(Path(calibration).read_bytes()).hexdigest(),
        history_max_gap_ms=config.safety.max_dt_s * 1000)
    config.validate()
    assert len(config.runtime.joint_names) == 7 and config.initial_mode == "hybrid"
    save("startup_config_offline.json", draccus.encode(config))
    disabled = query_disabled_arm(v["port"], arm, baudrate=v["baudrate"], mapping_budget_s=v["startup_budget_s"],
        feedback_budget_s=v["monitor_feedback_budget_ms"] / 1000, max_age_s=v["start_feedback_max_age_ms"] / 1000,
        stop=threading.Event())
    save("pre_disabled.json", disabled)
    if not disabled["complete"]:
        raise RuntimeError(disabled["errors"])
    leader = RebotArm102Leader(RebotArm102LeaderTeleopConfig(port=config.leader_port, baudrate=config.leader_baudrate,
        readonly_transport=config.leader_readonly_transport, joint_ids=config.leader_joint_ids,
        joint_directions=config.leader_joint_directions, joint_ranges=config.leader_joint_ranges))
    try:
        leader.connect_readonly()
        snapshot = leader.read_action_snapshot(max_read_duration_s=config.leader_read_budget_s)
        save("leader_readonly.json", asdict(snapshot))
    finally:
        if leader.is_connected:
            leader.disconnect()
    actual = {r["name"]: r["position_deg"] for r in disabled["feedback"]["feedback"]}
    goals = dict(snapshot.action_deg)
    positions = [{"joint": n, "follower_deg": actual[n], "leader_mapped_deg": goals[n + ".pos"],
                  "difference_deg": goals[n + ".pos"] - actual[n]} for n in config.runtime.joint_names]
    summary = {"positions": positions, "leader_disconnected": not leader.is_connected, "all_axes_disabled": True,
        "follower_port": v["port"], "leader_port": config.leader_port, "duration_s": 20,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "source_settings_sha256": hashlib.sha256(original).hexdigest(), "hardware_motion": False,
        "alignment_gate": config.b601.operator_teleoperation.alignment_tolerance_deg,
        "note": "Read-only poses are sequential observations. Startup must use fresh feedback; no offset or limit changed."}
    save("preflight.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
