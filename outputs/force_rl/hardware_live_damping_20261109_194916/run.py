"""Resume the full B learner on B601, then evaluate the saved Actor on B601."""

import argparse
import json
import time
from pathlib import Path

from outputs.force_rl.hardware_long_validation_20261109_190715.run import (
    HOLD_S,
    MODELS,
    PLATEAUS,
    PRIOR,
    TARGETS,
    SessionController,
    active_row,
    digest,
    emit,
    evaluate,
    prepare_initial_hold,
    row_info,
    run_with_preflight,
    save_settings,
    wait_command,
    wait_snapshot,
    write_json,
)
from b601_resume_warm_e75d6781893949bab2ec99177492b039 import set_target

OUT = Path(__file__).resolve().parent
START_UPDATES = 39768
START_ACTOR = 31408
START_REPLAY = 69431
TRAIN = ((5, 90), *PLATEAUS[1:])


def train_hold(session, target, seconds, label):
    row = set_target(session, target)
    anchor = row["rl"]["target_segment_ns"]
    emit("train_segment", target=target, duration_s=seconds, label=label, **row_info(row))
    deadline = time.monotonic() + seconds + 15
    next_report = 15.
    while time.monotonic() < deadline:
        row = active_row(session)
        info = row["rl"]
        assert info["requested_stage"] == "train" and info["actor_updates_enabled"]
        assert row["force_target_effective_N"] == target and info["target_segment_ns"] == anchor
        elapsed = (row["decision_anchor_ns"] - anchor) * 1e-9
        if elapsed >= seconds:
            emit("train_segment_done", label=label, elapsed_s=elapsed, **row_info(row))
            return row
        if elapsed >= next_report:
            emit("train_progress", label=label, elapsed_s=elapsed, **row_info(row))
            next_report += 15.
        time.sleep(.04)
    raise TimeoutError(f"Training did not complete {label}")


def train(session):
    wait_command(session, "shadow_bc", lambda r: r.get("rl", {}).get("shadow_bc_verified"))
    wait_command(session, "bc", lambda r: r.get("rl", {}).get("bc_submitted"))
    row = wait_command(session, "train", lambda r: r.get("rl", {}).get("stage") == "critic_warmup"
                       and r.get("rl", {}).get("critic_ready"))
    emit("critic_started", **row_info(row))
    row = wait_snapshot(
        session, lambda s: (s.telemetry.get("rl", {}).get("learner", {}).get("updates") or 0) >= START_UPDATES + 100
        and (s.telemetry.get("rl", {}).get("learner", {}).get("replay_size") or 0) > START_REPLAY,
        30, active=True,
    ).telemetry
    assert row["rl"]["learner"]["actor_updates"] == START_ACTOR
    emit("critic_verified", **row_info(row))
    row = wait_command(session, "enable_actor", lambda r: r.get("rl", {}).get("actor_updates_enabled"))
    emit("actor_enabled", **row_info(row))
    for index, (target, seconds) in enumerate(TRAIN, start=1):
        row = train_hold(session, target, seconds, index)
    assert row["rl"]["learner"]["actor_updates"] > START_ACTOR
    assert row["rl"]["learner"]["replay_size"] > START_REPLAY
    emit("training_complete", **row_info(row))
    wait_command(session, "pause", lambda r: r.get("rl", {}).get("requested_stage") == "pause")


def run_stage(folder, settings, actor, resume=None):
    folder.mkdir(exist_ok=False)
    draft = json.loads((PRIOR / "reviewed.json").read_bytes())
    cfg = draft["config"]
    bc = PRIOR / "run/rl/bc.pt"
    operator = folder / "operator_settings.json"
    save_settings(operator, draft["operator_values"], draft["operator_toggles"], draft["calibration"]["path"])
    write_json(folder / "session_settings.json", settings)
    model_hash = digest(actor)
    model = f"deploy:{model_hash[:12]}"
    write_json(folder / "validation_plan.json", {
        "arm": "trained_B", "model": model, "candidate": str(actor), "sha256": model_hash,
        "ip_baseline": False, "weights_frozen": resume is None, "plateaus": PLATEAUS,
        "schedule": TARGETS, "hold_s": HOLD_S, "training_plateaus": TRAIN if resume else None,
        "action": settings["action"],
    })
    rl = {"settings": settings, "object_id": cfg["runtime"]["object_id"],
          "bc_checkpoint": str(bc), "deployment_checkpoint": str(actor)}
    if resume:
        rl["resume_checkpoint"] = str(resume)
        emit("source_verified", checkpoint=str(resume), sha256=digest(resume),
             previous_actor_updates=START_ACTOR, previous_critic_updates=START_UPDATES,
             reward=settings["reward"]["force_damping_weight"])
    session = SessionController(
        settings_path=operator, calibration_path=draft["calibration"]["path"],
        output_root=folder, gripper_only=True, services={"run_in_process": run_with_preflight},
    )
    session.set_preview_enabled(False)
    session.start()
    try:
        wait_snapshot(session, lambda s: s.state == "disconnected", 10)
        request = session.request("connect")
        snap = wait_snapshot(session, lambda s: s.state == "monitoring" and s.telemetry.get("joint_valid")
                             and s.telemetry.get("force_valid"), 20, request=request)
        row = snap.telemetry
        profile = cfg["b601"]["control"]["profiles"][0]
        safety = cfg["safety"]
        lower = max(profile["minimum_deg"], safety["soft_q_min_deg"])
        upper = min(profile["maximum_deg"], safety["soft_q_max_deg"])
        assert row["joint_status_code"] == 0 and lower <= row["q_measured_deg"] <= upper
        emit("fresh_readonly", mode=folder.name, angle_deg=row["q_measured_deg"],
             status=row["joint_status_code"], force_N=row["force_mean_N"])
        request = session.request("start", {"mode": "approach", "confirmed": True, "rl": rl})
        snap = wait_snapshot(session, lambda s: s.state == "running" or bool(s.log_path), 205, request=request)
        assert snap.state == "running", (snap.state, snap.message, snap.error)
        wait_snapshot(session, lambda s: s.telemetry.get("phase") == "FORCE_TRACK"
                      and (s.telemetry.get("force_mean_N") or 0) >= 4.5, 15, active=True)
        if resume:
            train(session)
        else:
            wait_command(session, "shadow_bc", lambda r: r.get("rl", {}).get("shadow_bc_verified"))
            wait_command(session, "bc", lambda r: r.get("rl", {}).get("bc_submitted"))
            wait_command(session, "shadow", lambda r: r.get("rl", {}).get("shadow_deployment_verified"))
            wait_command(session, "ip", lambda r: r.get("rl", {}).get("requested_stage") == "ip")
            prepare_initial_hold(session)
            evaluate(session, "trained_B", "evaluate_sac", model)
        request = session.request("rl_command", {"value": "finish"})
        emit("finish_requested", mode=folder.name)
        snap = wait_snapshot(session, lambda s: bool(s.log_path) and s.state == "disconnected", 180, request=request)
        emit("terminal", mode=folder.name, state=snap.state, exit_confirmed=snap.exit_confirmed,
             result=snap.log_path, errors=list(snap.result_errors))
        result_path = Path(snap.log_path)
        result = json.loads(result_path.read_bytes())
        shutdown = result["shutdown_evidence"]
        assert shutdown["fault_disposition"]["disabled_feedback_observed"] and shutdown["transport_closed"]
        assert result["complete"] and not result["errors"], result["errors"]
        return result_path
    except BaseException as exc:
        emit("session_problem", mode=folder.name, error=repr(exc))
        session.stop()
        end = time.monotonic() + 120
        while time.monotonic() < end:
            snap = session.snapshot()
            if snap.state in {"disconnected", "recovery_required"}:
                emit("terminal", mode=folder.name, state=snap.state, exit_confirmed=snap.exit_confirmed,
                     result=snap.log_path, errors=list(snap.result_errors))
                break
            time.sleep(.05)
        raise
    finally:
        session.close()
        while not session.closed:
            time.sleep(.05)


def main():
    settings = json.loads((MODELS / "B_config.json").read_bytes())
    settings["session"].update(target_hold_s=180.0, evaluation_hold_s=HOLD_S, evaluation_targets_N=TARGETS,
                               evaluation_interval_s=settings["session"]["training_budget_s"])
    result_path = run_stage(OUT / "train", settings, MODELS / "B_actor1500.pt", MODELS / "B_last.pt")
    result = json.loads(result_path.read_bytes())
    saved = result["rl_final"]["rl"]["saved"]
    assert saved["updates"] > START_UPDATES and saved["actor_updates"] > START_ACTOR
    actor = Path(saved["deployment_path"])
    assert actor.is_file()
    emit("trained_checkpoint_saved", checkpoint=saved["path"], actor=str(actor), actor_hash=digest(actor),
         updates=saved["updates"], actor_updates=saved["actor_updates"])
    run_stage(OUT / "trained_B", settings, actor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator-confirmed", action="store_true", required=True)
    parser.parse_args()
    main()
