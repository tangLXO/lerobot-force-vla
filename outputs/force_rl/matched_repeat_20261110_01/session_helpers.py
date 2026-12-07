import hashlib
import json
import sys
import time
from pathlib import Path

from b601_session import SessionController
from lerobot.force_control.tuning import save_settings


def emit(event, **data):
    print(json.dumps({"event": event, **data}, ensure_ascii=True), flush=True)


def require_command(session, request):
    snapshot = session.snapshot()
    for outcome in snapshot.operation_results:
        if outcome["request_id"] == request and not outcome["success"]:
            raise RuntimeError(snapshot.error or outcome["message"])


def wait_snapshot(session, predicate, timeout, *, request=None, active=False):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snapshot = session.snapshot()
        if request:
            require_command(session, request)
        if active:
            row = snapshot.telemetry
            if snapshot.state != "running" or row.get("phase") == "FAULT":
                raise RuntimeError(f"Session stopped: {row.get('failure_reason') or snapshot.error or snapshot.message}")
            error = row.get("rl", {}).get("request_error")
            if error:
                raise RuntimeError(error)
        if snapshot.state == "recovery_required":
            raise RuntimeError(snapshot.error or snapshot.message)
        if predicate(snapshot):
            return snapshot
        time.sleep(0.025)
    snapshot = session.snapshot()
    raise TimeoutError(f"{snapshot.state}: {snapshot.message} {snapshot.error}")


def row_info(row):
    rl = row.get("rl", {})
    learner = rl.get("learner", {})
    return dict(phase=row.get("phase"), target_N=row.get("force_target_effective_N"),
                force_N=row.get("force_mean_N"), model=rl.get("model"),
                stage=rl.get("stage"), critic_updates=learner.get("updates"),
                actor_updates=learner.get("actor_updates"), replay_size=learner.get("replay_size"),
                contact_s=rl.get("contact_s"), evaluation_index=rl.get("evaluation_index"))


def wait_command(session, value, condition, timeout=10):
    request = session.request("rl_command", {"value": value})
    return wait_snapshot(session, lambda s: condition(s.telemetry), timeout, request=request, active=True).telemetry


def set_target(session, target):
    anchor = session.snapshot().telemetry.get("rl", {}).get("target_segment_ns")
    request = session.request("target", {"value": target})
    return wait_snapshot(
        session, lambda s: s.telemetry.get("force_target_effective_N") == target
        and s.telemetry.get("rl", {}).get("target_segment_ns") != anchor,
        8, request=request, active=True,
    ).telemetry


def train_hold(session, target, seconds, label):
    row = set_target(session, target)
    emit("train_segment", label=label, **row_info(row))
    start_ns = row["rl"]["target_segment_ns"]
    next_report = time.monotonic() + 15
    deadline = time.monotonic() + seconds + 12
    while time.monotonic() < deadline:
        snapshot = session.snapshot()
        row = snapshot.telemetry
        if snapshot.state != "running" or row.get("phase") == "FAULT":
            raise RuntimeError(f"Session stopped: {row.get('failure_reason') or snapshot.error or snapshot.message}")
        rl = row.get("rl", {})
        if rl.get("requested_stage") != "train" or row.get("force_target_effective_N") != target:
            raise RuntimeError("The scheduled training segment changed unexpectedly")
        stamp = row.get("decision_anchor_ns")
        if stamp is not None and stamp - start_ns >= seconds * 1e9:
            emit("train_segment_done", label=label, **row_info(row))
            return
        if time.monotonic() >= next_report:
            emit("train_progress", label=label, **row_info(row))
            next_report += 15
        time.sleep(0.04)
    raise TimeoutError(f"Training telemetry did not complete {label}")


def evaluate(session, settings):
    row = wait_command(session, "evaluate_sac", lambda row: row.get("rl", {}).get("evaluation_index") is not None)
    model = row.get("rl", {}).get("model")
    emit("evaluation_started", **row_info(row))
    index = None
    last_report = time.monotonic()
    deadline = last_report + settings["evaluation_hold_s"] * len(settings["evaluation_targets_N"]) * settings["evaluation_rounds"] + 25
    while time.monotonic() < deadline:
        snapshot = session.snapshot()
        row = snapshot.telemetry
        if snapshot.state != "running" or row.get("phase") == "FAULT":
            raise RuntimeError(f"Session stopped: {row.get('failure_reason') or snapshot.error or snapshot.message}")
        rl = row.get("rl", {})
        if rl.get("requested_stage") == "ip" and rl.get("evaluation_index") is None:
            emit("evaluation_complete", frozen_model=model, **row_info(row))
            return
        if rl.get("evaluation_index") != index or time.monotonic() - last_report >= 25:
            index = rl.get("evaluation_index")
            emit("evaluation_progress", **row_info(row))
            last_report = time.monotonic()
        time.sleep(0.04)
    raise TimeoutError("Frozen evaluation did not complete")


def preflight_worker(output, reviewed_config, live, result_queue):
    import threading
    from b601_tuner_process import control_worker
    from lerobot.datasets.sensor_spool import SensorParquetSpoolWriter
    from lerobot.force_rl.session import RLSession

    first_raw = threading.Event()
    times = {}
    original_flush = SensorParquetSpoolWriter.flush
    original_start = RLSession.start_evidence

    def flush(spool):
        first = spool.root.name == "gripper_force" and spool.fragment_count == 0 and bool(spool._rows)
        if first:
            times["first_raw_flush_start_ns"] = time.perf_counter_ns()
        result = original_flush(spool)
        if first:
            times["first_raw_flush_end_ns"] = time.perf_counter_ns()
            first_raw.set()
        return result

    def start_evidence(self, sensor, owner, *, force_instance, timeout_s):
        original_start(self, sensor, owner, force_instance=force_instance, timeout_s=timeout_s)
        if not first_raw.wait(timeout_s):
            self.sidecar.check_health()
            raise TimeoutError("First Raw fragment did not complete before Owner startup")
        times["evidence_preflight_complete_ns"] = time.perf_counter_ns()
        emit("first_raw_fragment_ready", duration_ms=(times["first_raw_flush_end_ns"] - times["first_raw_flush_start_ns"]) / 1e6)

    SensorParquetSpoolWriter.flush = flush
    RLSession.start_evidence = start_evidence
    try:
        control_worker(output, reviewed_config, live, result_queue)
    finally:
        SensorParquetSpoolWriter.flush = original_flush
        RLSession.start_evidence = original_start
        if Path(output).is_dir():
            (Path(output) / "raw_flush_preflight.json").write_text(json.dumps(times, indent=2), encoding="utf-8")


def run_with_preflight(output, *, reviewed_config, live):
    from b601_tuner_process import run_in_process
    return run_in_process(output, reviewed_config=reviewed_config, live=live, worker=preflight_worker)


def main(prior, output):
    draft = json.loads((prior / "reviewed.json").read_text(encoding="utf-8"))
    cfg = draft["config"]
    source = (prior / "run" / "rl").resolve()
    prior_result = json.loads((prior / "run" / "result.json").read_text(encoding="utf-8"))
    saved = prior_result["rl_final"]["rl"]["saved"]
    checkpoint = source / "last.pt"
    settings = json.loads((source / "config.json").read_text(encoding="utf-8"))
    with (source / "bc.pt").open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == saved["progress"]["bc_sha256"]
    assert (source / "deployment.pt").is_file() and checkpoint.is_file()
    assert saved["updates"] == 22309 and saved["actor_updates"] == 15451
    assert cfg["teacher"]["force_target_N"] == 5 and cfg["runtime"]["joint_names"] == ["gripper"]
    assert settings["action"] == {"opening_deg_s": 3000.0, "closing_deg_s": 3000.0,
                                  "learning_scale_deg_s": 20, "policy_limit_deg_s": 400}
    assert settings["session"]["training_budget_s"] > saved["progress"]["contact_s"] + 150
    output.mkdir(parents=True, exist_ok=False)
    operator_settings = output / "operator_settings.json"
    save_settings(operator_settings, draft["operator_values"], draft["operator_toggles"], draft["calibration"]["path"])
    session = SessionController(
        settings_path=operator_settings, calibration_path=draft["calibration"]["path"],
        output_root=output, gripper_only=True, services={"run_in_process": run_with_preflight},
    )
    session.set_preview_enabled(False)
    session.start()
    problem = None
    try:
        wait_snapshot(session, lambda s: s.state == "disconnected", 10)
        connect = session.request("connect")
        snap = wait_snapshot(session, lambda s: s.state == "monitoring" and s.telemetry.get("joint_valid"), 15, request=connect)
        row = snap.telemetry
        lower, upper = (cfg["b601"]["control"]["profiles"][0][k] for k in ("minimum_deg", "maximum_deg"))
        if row.get("joint_status_code") != 0 or not lower <= row["q_measured_deg"] <= upper:
            raise RuntimeError(f"Read-only reference outside enabled-start contract: {dict(row)}")
        emit("fresh_readonly", angle_deg=row["q_measured_deg"], drive_status=row["joint_status_code"],
             force_N=row["force_mean_N"])
        request = session.request("start", {
            "mode": "approach", "confirmed": True,
            "rl": {"settings": settings, "object_id": cfg["runtime"]["object_id"],
                   "bc_checkpoint": str(source / "bc.pt"),
                   "deployment_checkpoint": str(source / "deployment.pt"),
                   "resume_checkpoint": str(checkpoint)},
        })
        snap = wait_snapshot(session, lambda s: s.state == "running" or bool(s.log_path), 205, request=request)
        if snap.state != "running":
            raise RuntimeError(f"Session stopped during startup: {snap.error or snap.message}")
        emit("running", **row_info(snap.telemetry))
        wait_snapshot(session, lambda s: s.telemetry.get("phase") == "FORCE_TRACK"
                      and (s.telemetry.get("force_mean_N") or 0) >= 4.5, 12, active=True)
        row = wait_command(session, "shadow_bc", lambda r: r.get("rl", {}).get("shadow_bc_verified"))
        emit("shadow_verified", **row_info(row))
        row = wait_command(session, "bc", lambda r: r.get("rl", {}).get("bc_submitted"))
        emit("bc_takeover", **row_info(row))
        row = wait_command(session, "train", lambda r: r.get("rl", {}).get("stage") == "critic_warmup"
                           and r.get("rl", {}).get("critic_ready"))
        emit("critic_resumed", **row_info(row))
        row = wait_command(session, "enable_actor", lambda r: r.get("rl", {}).get("actor_updates_enabled"))
        emit("actor_enabled", **row_info(row))
        train_hold(session, 5.0, 60, "5N_hold")
        for number in range(1, 4):
            train_hold(session, 10.0, 15, f"drop_{number}_10N")
            train_hold(session, 1.0, 15, f"drop_{number}_1N")
        evaluate(session, settings["session"])
        request = session.request("rl_command", {"value": "finish"})
        emit("finish_requested")
        snap = wait_snapshot(session, lambda s: bool(s.log_path) and s.state == "disconnected", 90, request=request)
        emit("terminal", state=snap.state, exit_confirmed=snap.exit_confirmed,
             result=snap.log_path, errors=list(snap.result_errors))
    except BaseException as exc:
        problem = exc
        emit("session_problem", error=repr(exc))
        session.stop()
        deadline = time.monotonic() + 75
        while time.monotonic() < deadline:
            snap = session.snapshot()
            if snap.state in {"disconnected", "recovery_required"}:
                emit("terminal", state=snap.state, exit_confirmed=snap.exit_confirmed,
                     result=snap.log_path, errors=list(snap.result_errors))
                break
            time.sleep(0.05)
    finally:
        session.close()
        while not session.closed:
            time.sleep(0.05)
    if problem is not None:
        raise problem


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())

