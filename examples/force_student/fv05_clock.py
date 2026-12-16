"""Deterministic simulated timestamps for exercising the real Owner state machine and release schedule.

All reads, writes and samples come from FV04 in-memory fixtures. This checks logic, not wall-clock deadlines.
"""

from __future__ import annotations

import time
from dataclasses import asdict, replace

from fv04_bench import save_json
from fv04_host import trace_evidence
from fv04_owner import Clock, Device, Plant, Sensor

from lerobot.force_control.async_plan import Attempt
from lerobot.force_control.owner import OwnerService
from lerobot.force_control.runtime import ForceRuntime
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_control.trace import BenchTrace
from lerobot.force_rl.fv05_data import MS
from lerobot.force_student.fv04_online import Grasp, Permission
from lerobot.force_student.fv04_scoring import force_passed
from lerobot.force_student.portable_feedback import FORCE_DEFINITION, PortableCondition, SourceStamp


def clock_rehearsal(folder, assembled):
    """Exercise the same deployment attach, single Owner, native guard, score and output reloader."""
    cfg, agent, score, win, info = assembled
    if win.evidence != "mock":
        raise ValueError("Controlled clocks are never eligible for physical preflight")
    cfg = replace(
        cfg,
        trace_root=folder / "trace",
        backend="fake",
        b601=None,
        sensors={},
        dry_run=True,
        allow_motion=False,
        fake_sample_rate_hz=400,
        fake_response_time_s=0.042,
    )
    cfg.validate()
    folder.mkdir(parents=True, exist_ok=False)
    save_json(folder / "preflight.json", info)
    clock = Clock()
    clock.now = time.perf_counter_ns()
    plant = Plant(
        position_deg=info["fixture_start"],
        contact_position_deg=info["fixture_contact"],
        stiffness_N_deg=info["fixture_slope"],
        response_time_s=0.042,
    )
    sensor = Sensor(plant, sample_rate_hz=400)
    device = Device(plant, clock=clock)
    meta = {
        "config": asdict(cfg),
        "controller_algorithm": "ip",
        "software_status": "software_tested",
        "hardware_status": "hardware_not_tested",
        "backend": "fake",
        "fv05_clock": "controlled_substeps",
        "force_instance": cfg.runtime.force_instance,
        "left_feature": cfg.runtime.left_feature,
        "right_feature": cfg.runtime.right_feature,
        "force_max_age_ms": cfg.safety.force_max_age_ms,
        "joint_feedback_max_age_ms": cfg.safety.joint_feedback_max_age_ms,
    }
    trace = BenchTrace(
        cfg.trace_root,
        sensor,
        meta,
        capacity=cfg.queue_capacity,
        raw_capacity=cfg.raw_queue_capacity,
        join_timeout_s=cfg.trace_join_timeout_s,
    )
    rt = ForceRuntime(
        device,
        sensor,
        ForceTeacher(cfg.teacher, cfg.close_sign),
        SafetySupervisor(cfg.safety, cfg.close_sign),
        trace,
        cfg.runtime,
        clock=clock,
        student_mode="student" if agent.learned else "teacher",
    )
    service = OwnerService(rt)
    attempt = Attempt("sim_clock", 1, trace.run_uid, 0, cfg.runtime.object_id)
    stamp = SourceStamp(attempt, 1, clock(), clock() + 15_000 * MS + win.duration_ns, "simulated")
    context = Grasp(
        PortableCondition("C0", "simulated", score.target_n, FORCE_DEFINITION),
        stamp,
        clock(),
        win.parent_sha256,
        info["calibration_sha256"],
        win,
    )
    permission = Permission(stamp, clock(), True)
    if agent.learned:
        cfg.student.attach(rt, fv04_context=context, fv04_permission=permission)
        active = rt.student
    else:
        rt.set_fv04_comparison(agent, context=context)
        agent.authorize(permission)
        trace.metadata["fv04_comparison"] = agent.identity
        active = agent

    def emit(t):
        left, right = plant.substep()
        return sensor._publish_sample(
            {"left.normal_force": left, "right.normal_force": right},
            timestamp_ns=t,
            arrival_timestamp_ns=t + 150_000,
        )

    trace.start()
    opened = False
    origin = clock()
    try:
        clock.now += MS
        first = emit(clock() - 500_000)
        active.supported_start(rt, first, clock())
        rt.open()
        opened = True
        for k in range(90 + win.duration_ns // (20 * MS)):
            clock.now = origin + MS + (k + 1) * 20 * MS
            for offset in range(7, -1, -1):
                emit(clock() - offset * 2_500_000 - 500_000)
            if k == 0:
                service.post("arm")
            if k == 1:
                service.post("start", {"mode": "approach", "position_deg": None})
            if active.first_touch and active.terminal_boundary(clock(), clock()) is not None:
                # Do not call a real-time sleep with a simulated clock. Acquire the last bracket and
                # exhaust the same peak guards without authorizing another position write.
                rt._check_force_peaks()
                while clock() < active.end_ns:
                    clock.now += 2_500_000
                    emit(clock() - 500_000)
                    rt._check_force_peaks()
                break
            row = rt.tick()
            if row["phase"] == "FAULT":
                raise RuntimeError(row["failure_reason"])
        else:
            raise ValueError("Unfinished controlled mock")
    finally:
        if opened:
            rt.request_stop("fv04_supported_window_end")
            rt.tick(communication_only=True, io_error="fv04_supported_window_end")
            rt.close()
        trace.close(
            terminal_state=rt.latest_row["phase"] if rt.latest_row else "not_started", complete=opened
        )
    v = trace_evidence(cfg.trace_root, agent, score)
    s = v["score"]
    q = s["primary"]
    valid = bool(s["complete"] and v["validation"]["valid"] and q["coverage"] >= 0.95)
    passed = bool(valid and force_passed(q, 0.8))
    v.update(
        controller=info,
        physical=False,
        code=info["revision"],
        outcome=s["status"],
        window_pass=valid,
        force_pass=passed,
        fv05_clock="controlled_substeps",
    )
    save_json(folder / "execution.json", v)
    return v
