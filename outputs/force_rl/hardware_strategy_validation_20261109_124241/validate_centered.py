"""Run a matched frozen actor intercept trial on the existing gripper Owner."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.environ["TEMP"])
from b601_resume_warm_e75d6781893949bab2ec99177492b039 import (
    emit, row_info, run_with_preflight, wait_command, wait_snapshot,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "hardware_full_steps_20261109_114700"))
from run_confirmed import active_row, digest, prepare_initial_hold

from b601_session import SessionController
from lerobot.force_control.tuning import save_settings
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import load_policy

TARGETS = (5, 5, 3, 10, 1, 5, 3, 10, 1)
HOLD_S = 30.


def evaluate(session, command, expected_model):
    row = wait_command(session, command, lambda r: r.get("rl", {}).get("evaluation_index") is not None)
    last = -1
    deadline = time.monotonic() + HOLD_S * len(TARGETS) + 25.
    emit("evaluation_start", controller=command, **row_info(row))
    while time.monotonic() < deadline:
        row = active_row(session)
        info = row["rl"]
        assert info["learner"].get("actor_updates", 0) == 0
        index = info["evaluation_index"]
        if info["requested_stage"] == "ip" and index is None:
            assert last == len(TARGETS) - 1, last
            emit("evaluation_complete", controller=command, tested_model=expected_model, **row_info(row))
            return
        assert info["requested_stage"] == command
        assert info["model"] == expected_model, row_info(row)
        if index != last:
            assert index == last + 1 and row["force_target_effective_N"] == TARGETS[index], row_info(row)
            last = index
            emit("evaluation_segment", controller=command, **row_info(row))
        time.sleep(.035)
    raise TimeoutError(f"{command} did not complete")


def main(prior, output):
    draft = json.loads((prior / "reviewed.json").read_bytes())
    source = prior / "run/rl"
    previous_result = json.loads((prior / "run/result.json").read_bytes())
    assert previous_result["shutdown_evidence"]["fault_disposition"]["disabled_feedback_observed"]
    assert previous_result["shutdown_evidence"]["transport_closed"]
    candidate = ROOT / "actor_critic_diagnosis_20261109/actor_centered_policy.pt"
    baseline = source / "actor_00036700.pt"
    settings = json.loads((source / "config.json").read_bytes())
    settings["session"].update(evaluation_hold_s=HOLD_S, evaluation_targets_N=list(TARGETS), evaluation_rounds=1)
    settings_path = output / "session_settings.json"
    settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    config = RLConfig.load(settings_path)
    actor, norm, scale, contract = load_policy(candidate)
    old_actor, old_norm, old_scale, old_contract = load_policy(baseline)
    assert config.action == scale == old_scale
    assert config.model == actor.config == old_actor.config
    assert contract == old_contract and contract["sac_updates"] == 36700
    delta = [k for k, v in actor.state_dict().items() if not v.equal(old_actor.state_dict()[k])]
    assert delta == ["mean.bias"], delta
    candidate_hash = digest(candidate)
    expected_model = f"deploy:{candidate_hash[:12]}"
    plan = {
        "schedule": TARGETS, "hold_s": HOLD_S, "candidate": str(candidate.resolve()),
        "candidate_sha256": candidate_hash, "source_actor_sha256": digest(baseline),
        "parameter_changed": "mean.bias", "delta": (actor.mean.bias - old_actor.mean.bias).item(),
        "active_model": expected_model,
        "comparison": ["I-P", "actor_centered"],
        "weights_frozen": True,
    }
    (output / "validation_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    emit("policies_verified", **plan)
    operator = output / "operator_settings.json"
    save_settings(operator, draft["operator_values"], draft["operator_toggles"], draft["calibration"]["path"])
    session = SessionController(
        settings_path=operator, calibration_path=draft["calibration"]["path"],
        output_root=output, gripper_only=True, services={"run_in_process": run_with_preflight},
    )
    session.set_preview_enabled(False)
    session.start()
    try:
        wait_snapshot(session, lambda s: s.state == "disconnected", 10)
        request = session.request("connect")
        snap = wait_snapshot(session, lambda s: s.state == "monitoring" and s.telemetry.get("joint_valid")
                             and s.telemetry.get("force_valid"), 20, request=request)
        row = snap.telemetry
        cfg = draft["config"]
        profile = cfg["b601"]["control"]["profiles"][0]
        safety = cfg["safety"]
        lower = max(profile["minimum_deg"], safety["soft_q_min_deg"])
        upper = min(profile["maximum_deg"], safety["soft_q_max_deg"])
        assert row["joint_status_code"] == 0 and lower <= row["q_measured_deg"] <= upper
        emit("fresh_readonly", angle_deg=row["q_measured_deg"], drive_status=row["joint_status_code"],
             force_N=row["force_mean_N"])
        request = session.request("start", {
            "mode": "approach", "confirmed": True,
            "rl": {"settings": settings, "object_id": cfg["runtime"]["object_id"],
                   "bc_checkpoint": str(source / "bc.pt"), "deployment_checkpoint": str(candidate.resolve())},
        })
        snap = wait_snapshot(session, lambda s: s.state == "running" or bool(s.log_path), 205, request=request)
        assert snap.state == "running", (snap.state, snap.message, snap.error)
        wait_snapshot(session, lambda s: s.telemetry.get("phase") == "FORCE_TRACK"
                      and (s.telemetry.get("force_mean_N") or 0) >= 4.5, 15, active=True)
        prepare_initial_hold(session)
        evaluate(session, "evaluate_ip", None)
        prepare_initial_hold(session)
        wait_command(session, "shadow_bc", lambda r: r.get("rl", {}).get("shadow_bc_verified"))
        wait_command(session, "bc", lambda r: r.get("rl", {}).get("bc_submitted"))
        wait_command(session, "shadow", lambda r: r.get("rl", {}).get("shadow_deployment_verified"))
        wait_command(session, "ip", lambda r: r.get("rl", {}).get("requested_stage") == "ip")
        prepare_initial_hold(session)
        evaluate(session, "evaluate_sac", expected_model)
        request = session.request("rl_command", {"value": "finish"})
        emit("finish_requested")
        snap = wait_snapshot(session, lambda s: bool(s.log_path) and s.state == "disconnected",
                             180, request=request)
        emit("terminal", state=snap.state, exit_confirmed=snap.exit_confirmed,
             result=snap.log_path, errors=list(snap.result_errors))
    except BaseException as exc:
        emit("session_problem", error=repr(exc))
        session.stop()
        end = time.monotonic() + 120
        while time.monotonic() < end:
            snap = session.snapshot()
            if snap.state in {"disconnected", "recovery_required"}:
                emit("terminal", state=snap.state, exit_confirmed=snap.exit_confirmed,
                     result=snap.log_path, errors=list(snap.result_errors))
                break
            time.sleep(.05)
        raise
    finally:
        session.close()
        while not session.closed:
            time.sleep(.05)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[3] != "--operator-confirmed":
        raise SystemExit("Explicit on-site mechanical confirmation is required")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
