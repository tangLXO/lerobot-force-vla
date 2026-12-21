"""One explicitly requested, post-stop position return. Independent of feedback and its scoring window."""

from __future__ import annotations

import json
import math
import time
import uuid
from contextlib import nullcontext
from dataclasses import asdict, replace
from unittest.mock import patch

from fv04_approach import StopChannel, inspect_open, profile
from fv04_bench import revision, save_json
from fv04_observed import read
from fv04_regrasp import (
    STATION_PROBE,
    exclusive,
    local_read,
    pin_sources,
    readiness,
    stop_pending,
    unchanged,
)

from lerobot.force_control.fake_hardware import FakePlant
from lerobot.force_control.opening import FirstPosition, OpeningGuard, OpeningPosition
from lerobot.force_control.trace import validate_trace
from lerobot.force_student.fv04_station import (
    FIXED_PLACEMENT,
    RETURN_LIMITS,
    check_cycle_return,
    check_opening_start,
    check_return_read,
    digest,
    read_bound,
    return_limits,
)
from lerobot.force_student.pilot_data import sha256_file
from lerobot.scripts import lerobot_force_teacher as runner

# The same opening trajectory must work from both the old calibrated states and the field range.
MOCK_STARTS = (
    (-237.20, 2.0, 0.275, 0.04),
    (-236.61, 2.0, 0.275, 0.06),
    (-239.20, 3.0, 0.90, 0.05),
    (-234.00, 3.0, 0.275, 0.12),
    (-241.00, 2.0, 0.90, 0.12),
    (-228.00, 3.0, 0.25, 0.15),
)


def config(
    desktop,
    root,
    dest,
    start,
    *,
    physical,
    goal_deg=None,
    first=False,
    travel=None,
    timeout=None,
    station=None,
):
    if station is None:
        base, _, _, _, info = profile(desktop, root, dest, teacher_limits=True, model=None)
        limits = return_limits(goal_deg, travel=travel, timeout=timeout)
        if first and limits != return_limits(goal_deg):
            raise ValueError("First positioning travel cannot be extended")
    else:
        from lerobot.force_student.fv01a import capture_return, position_limits

        base, info = station
        base = replace(base, trace_root=dest / "trace")
        if info["profile"] != "01-A" or travel is not None or timeout is not None:
            raise ValueError("Expected an attended 01-A position profile")
        limits = capture_return(info)
        if first:
            limits = position_limits(limits["goal_deg"])
        if goal_deg is not None and limits["goal_deg"] != goal_deg:
            raise ValueError("Changed 01-A return goal")
        if not base.safety.soft_q_min_deg <= start <= base.safety.soft_q_max_deg:
            raise ValueError("定位起点超出工位软限位")
    kind = FirstPosition if first else OpeningPosition
    move = kind(measured_deg=start, **limits)
    if first and station is not None:
        cap = base.safety.max_open_speed_deg_s if move.direction < 0 else base.safety.max_close_speed_deg_s
        if move.speed_deg_s > cap:
            raise ValueError("首抓定位速度超出当前工位速度上限")
    if not base.safety.soft_q_min_deg < move.goal_deg < base.safety.soft_q_max_deg:
        raise ValueError("Opening target outside the loaded station profile")
    cfg = replace(
        base,
        teacher=replace(base.teacher, force_target_N=0.0),
        initial_mode="position",
        initial_position_deg=move.goal_deg,
        initial_position_speed_deg_s=move.speed_deg_s,
        duration_s=move.max_seconds,
        student=None,
        runtime=replace(
            base.runtime,
            object_id="fv05_initial_position" if first else "fv04_attended_unload",
            contact_condition_id="unloaded_initial" if first else "supported_post_stop",
        ),
    )
    if not physical:
        cfg = replace(
            cfg,
            backend="fake",
            b601=None,
            sensors={},
            dry_run=True,
            allow_motion=False,
            fake_sample_rate_hz=400,
        )
    cfg.validate()
    if (
        cfg.safety != base.safety
        or cfg.teacher != replace(base.teacher, force_target_N=0.0)
        or cfg.runtime.joint_names != ("gripper",)
    ):
        raise ValueError("Return profile differs")
    return (
        cfg,
        move,
        {
            "code": revision(),
            "limits": limits,
            "safety": info["safety"],
            "teacher": asdict(cfg.teacher),
            "settings_sha256": info["settings_sha256"],
            "calibration_sha256": info["calibration_sha256"],
            "profile_sha256": info["original_profile_sha256"] if station is None else info["settings_sha256"],
            "runtime": asdict(cfg.runtime),
        },
    )


class SupervisedStop(StopChannel):
    """Latch operator disconnection even if writing the STOP file failed."""

    def __init__(self, site, d, abort):
        super().__init__(d / "STOP", batch_stop=site / "STOP")
        self.abort = abort

    def check_site_stop(self):
        if self.abort is not None and self.abort.is_set():
            self.request_local_stop("operator_channel_lost")
        return super().check_site_stop()


def position_unloaded(desktop, root, probe, d, grant, info, abort, *, notify, station=None, supervisor=None):
    """Execute the first-grasp positioning once, using its own stop channel and no training samples."""
    from lerobot.force_student.fv05_station import first_position_plan, verify_first_position

    site = d.parent
    live = SupervisedStop(site, d, abort)
    if supervisor is not None:
        live.stream_ticks = getattr(supervisor, "stream_ticks", False)
        live.batch_force = getattr(supervisor, "batch_force", None)
        supervisor.live = live
    stop_pending(site, d, live)
    dest = d / "initial-01"
    dest.mkdir(exist_ok=False)
    limits = grant["first_position"]
    goal = limits["goal_deg"]
    path = d / "open-passive.json"
    original, state = local_read(probe, desktop, dest / "before.json", live=live)
    stop_pending(site, d, live)
    move = first_position_plan(
        original, info["settings_sha256"], info["safety"], limits, collection=grant.get("purpose") == "01-A"
    )
    if inspect_open(original, info):
        raise ValueError("首抓定位前无法确认空载、开位或失能")
    receipt = {"scope": digest(grant), "before": sha256_file(dest / "before.json"), "moved": move is not None}
    if move is None:
        notify("initial", f"首抓已在设定开位 {goal:g}° ±1° 内，跳过定位。")
        pre = original
        exclusive(path, original)
    else:
        cfg, planned_move, profile = config(
            desktop, root, dest, move.measured_deg, physical=True, goal_deg=goal, first=True, station=station
        )
        if planned_move != move:
            raise ValueError("首抓定位与本批设定不一致")
        exclusive(dest / "profile.json", profile)
        exclusive(
            dest / "bound.json",
            {
                "before": receipt["before"],
                "approval": sha256_file(d / "approval.json"),
                "profile": sha256_file(dest / "profile.json"),
            },
        )
        if supervisor is None:
            unchanged(grant["code"])
        else:
            supervisor.verify()
        stop_pending(site, d, live)
        direction = "张开" if move.direction == -1 else "收拢"
        notify("initial", f"首抓自动定位，空载{direction} {move.measured_deg:.2f}° → {goal:g}°")
        motion = run_motion(cfg, move, live, dest)
        shutdown = motion.get("shutdown") or {}
        if not motion["released"] or not shutdown.get("transport_closed"):
            raise RuntimeError("首抓定位后资源关闭未确认，请现场核实。")
        if not motion["valid"] or live.observed_stop_ns is not None:
            reason = (
                motion.get("error")
                or motion.get("audit_error")
                or motion.get("faults")
                or motion.get("interruption")
            )
            raise RuntimeError(f"首抓定位中止，未开始抓取。{reason}")
        disposition = shutdown.get("fault_disposition") or {}
        if not disposition.get("disabled_feedback_observed") or disposition.get("error"):
            raise RuntimeError("首抓定位未确认夹爪失能，禁止开始采集")
        # A successful position ends its own Owner session. Never clear its stop event.
        handoff = SupervisedStop(site, d, abort)
        stop_pending(site, d, handoff)
        if station is None:
            notify("initial", "定位结束，独立核对实际角度、双指空载和七轴失能。")
        pre, state = local_read(probe, desktop, path, live=live)
        stop_pending(site, d, handoff)
        receipt.update(
            owner=sha256_file(dest / "owner-claimed.json"), motion=sha256_file(dest / "return.json")
        )
    check_return_read(pre, info["settings_sha256"], ending=True, goal_deg=goal)
    receipt["after"] = sha256_file(path)
    exclusive(dest / "closed.json", receipt)
    verify_first_position(d, grant, info, pre)
    if station is None:
        notify("initial", f"首抓起点核实通过，实测 {state['gripper_last_deg']:.2f}°，继续抓取。")
    return pre, state


def read_rows(path, name):
    return [json.loads(line) for line in (path / name).read_bytes().splitlines()]


def verify_return(path, move, physical):
    """Audit the complete Owner writes, not just the requested target or elapsed time."""
    meta = read(path / "manifest.json")["metadata"]
    rows = read_rows(path, "control.jsonl")
    raw = read_rows(path, "raw_force.jsonl")
    sent = [r for r in rows if r.get("send_status") == "submitted"]
    faults = [r["failure_reason"] for r in rows if r["phase"] == "FAULT"]
    count = len(sent)
    if not validate_trace(path, require_complete=False)["valid"] or not raw:
        raise ValueError("Return trace does not validate")
    if (
        meta["opening_position"] != asdict(move)
        or meta["backend"] != ("b601" if physical else "fake")
        or (meta["opening_reached"] and meta["cleanup_errors"])
        or any(r["send_status"] == "unknown" for r in rows)
    ):
        raise ValueError("Unconfirmed return transport")
    previous = None
    direction = move.direction
    initial = isinstance(move, FirstPosition)
    if initial and (
        meta["config"]["runtime"]["object_id"] != "fv05_initial_position"
        or any(
            not sample["is_valid"]
            or not all(
                abs(sample["values"][side + ".normal_force"]) < move.unloaded_n for side in ("left", "right")
            )
            for sample in raw
        )
    ):
        raise ValueError("首抓定位期间双指空载未确认")
    for r in sent:
        before = r["q_prev_sent_deg"]
        actual = r["q_sent_deg"]
        if (
            r["phase"] != "POSITION_HOLD"
            or r["tracking_tag"] != "position_hold"
            or r.get("student_prediction")
            or direction * (move.goal_deg - actual) < -1e-4
            or not -1e-4 <= direction * (actual - before) <= move.speed_deg_s * r["dt_control_s"] + 1e-4
            or direction * (actual - r["q_measured_deg"]) < -2e-4
            or r["label_valid"]
            or previous is not None
            and before != previous
            or abs(actual - r["q_after_safety_deg"]) > 1e-4
            or r["safety_override"]
            or r.get("submission_deadline_miss")
            or not r["send_start_ns"] <= r["send_end_ns"] <= r["effective_send_deadline_ns"]
        ):
            raise ValueError("Unverified direction, profile, timing or receipt")
        previous = actual
    endpoints = [r for r in rows if r.get("opening_observed_endpoint")]
    if len(endpoints) > 1:
        raise ValueError("Multiple position endpoints")
    end = endpoints[0] if endpoints else {}
    if meta["opening_reached"]:
        if not end or not count or not faults:
            raise ValueError("Missing position endpoint or termination")
        last = sent[-1]
        native = {r["sequence"]: r for r in raw}
        bridge = meta["opening_bridge"]
        start = bridge["from_sequence"]
        stop = end["opening_last_native"]
        if (
            bridge["to_exclusive"] - start != bridge["checked"]
            or len(native) != len(raw)
            or sorted(native) != list(range(start, start + len(raw)))
            or end["send_status"] in ("submitted", "unknown")
            or end["q_sent_deg"] is not None
            or end["tick_id"] <= last["tick_id"]
            or end["feedback_received_ns"] <= last["feedback_received_ns"]
            or abs(end["q_measured_deg"] - move.goal_deg) > move.tolerance_deg
            or end["q_prev_sent_deg"] != last["q_sent_deg"]
            or abs(last["q_sent_deg"] - move.goal_deg) > 1e-4
            or max(abs(end["force_left_N"]), abs(end["force_right_N"])) >= move.unloaded_n
            or (meta["opening_deadline_ns"] is None) != (move.max_seconds is None)
            or (move.max_seconds is not None and meta["opening_deadline_ns"] <= end["decision_anchor_ns"])
        ):
            raise ValueError("Invalid independent endpoint readback")
        confirmations = {}
        consecutive = 0
        last_time = -1
        for seq in range(start, stop + 1):
            samp = native[seq]
            left, right = (samp["values"][k + ".normal_force"] for k in ("left", "right"))
            if (
                not samp["is_valid"]
                or not last_time < samp["timestamp_ns"] <= samp["arrival_timestamp_ns"]
                or not all(math.isfinite(v) for v in (left, right))
                or left >= meta["config"]["safety"]["hard_force_limit_left_N"]
                or right >= meta["config"]["safety"]["hard_force_limit_right_N"]
            ):
                raise ValueError("Bad native sequence while opening")
            consecutive = consecutive + 1 if max(abs(left), abs(right)) < move.unloaded_n else 0
            confirmations[seq] = consecutive
            last_time = samp["timestamp_ns"]
        if consecutive < 5:
            raise ValueError("Insufficient terminal native observations")
        for row in [*sent, end]:
            if confirmations[row["opening_last_native"]] != row["opening_return_confirmations"]:
                raise ValueError("Endpoint evidence does not match the original samples")
            if row["force_sequence"] not in native or any(
                abs(
                    native[row["force_sequence"]]["values"][side + ".normal_force"]
                    - row["force_" + side + "_N"]
                )
                > 1e-8
                for side in ("left", "right")
            ):
                raise ValueError("Decision did not use its recorded sample")
        if physical:
            startup = meta["opening_startup"]
            if not startup["complete"] or startup["error"]:
                raise ValueError("No successful preload")
            commands = startup["commands"]
            if [c["stage"] for c in commands] != [
                "disabled_exit_probe",
                "disabled_target_preload",
                "enable_only",
                "enabled_initial_target",
            ]:
                raise ValueError("Unexpected startup")
            wire = startup["wire_position_deg"]
            guard = OpeningGuard(move)
            for q in [
                startup["poses"][-1]["position_deg"],
                *(x["feedback"]["position_deg"] for x in commands[1:]),
            ]:
                guard.guard_preload(q, wire)
            if (
                wire != sent[0]["q_prev_sent_deg"]
                or any(x["status"] != "submitted" for x in commands)
                or [x["feedback"]["status_code"] for x in commands] != [0, 0, 1, 1]
            ):
                raise ValueError("Startup did not align with the position trace")
    completed = bool(
        meta["opening_reached"]
        and set(faults) <= {"fv04_open_position_reached", "RuntimeError('fv04_open_position_reached')"}
    )
    return {
        "reached": completed,
        "submitted": count,
        "raw": len(raw),
        "observations": meta["opening_observations"],
        "last_deg": end.get("q_measured_deg", sent[-1]["q_measured_deg"] if sent else None),
        "last_wire_deg": previous,
        "faults": sorted(set(faults)),
        "fault_rows": len(faults),
        "cleanup_errors": meta["cleanup_errors"],
        "stroke_deg": direction * (previous - sent[0]["q_prev_sent_deg"]) if sent else 0.0,
        "largest_inward_step_deg": max((r["q_sent_deg"] - r["q_prev_sent_deg"] for r in sent), default=None),
        "control_ms": (sent[-1]["send_end_ns"] - sent[0]["decision_anchor_ns"]) / 1e6 if sent else None,
        "hashes": {k: sha256_file(path / k) for k in ("control.jsonl", "raw_force.jsonl", "manifest.json")},
    }


def run_motion(cfg, move, live, dest, *, mock=None):
    physical = mock is None
    if physical:
        if cfg.backend != "b601" or not cfg.allow_motion or cfg.dry_run:
            raise ValueError("Return scope missing")
        test = nullcontext()
    else:
        if cfg.backend != "fake" or cfg.b601 or cfg.sensors or cfg.allow_motion or not cfg.dry_run:
            raise ValueError("Fixture must stay disconnected")
        start, force, slope, delay = mock

        def loaded(**kw):
            kw.update(
                position_deg=start,
                contact_position_deg=start - force / slope,
                stiffness_N_deg=slope,
                response_time_s=delay,
            )
            return FakePlant(**kw)

        test = patch.object(runner, "FakePlant", new=loaded)
    result = {
        "code": revision(),
        "physical": physical,
        "limits": asdict(move),
        "fake_fixture": mock,
        "reached": False,
    }
    try:
        with test:
            runner.run(cfg, live=live, opening=move)
    except BaseException as ex:
        result["error"] = repr(ex)
    finally:
        result["released"] = bool(getattr(live, "resources_released", False))
        result["shutdown"] = live.shutdown
        result["interruption"] = live.observed_reason
        save_json(dest / "return.json", result)
    if (cfg.trace_root / "manifest.json").is_file():
        try:
            result.update(verify_return(cfg.trace_root, move, physical))
        except Exception as ex:
            result["audit_error"] = repr(ex)
            source = cfg.trace_root / "control.jsonl"
            if source.is_file():
                records = read_rows(cfg.trace_root, "control.jsonl")
                result["submitted"] = sum(r["send_status"] == "submitted" for r in records)
                result["unknown"] = sum(r["send_status"] == "unknown" for r in records)
                result["receipt_rows"] = len(records)
    result["valid"] = bool(
        result["reached"]
        and result["released"]
        and (live.shutdown or {}).get("transport_closed")
        and not result["interruption"]
        and not result.get("error")
        and not result.get("audit_error")
    )
    save_json(dest / "return.json", result)
    print(
        ("physical" if physical else "fixture")
        + (" initial" if isinstance(move, FirstPosition) else " return"),
        {
            k: result.get(k)
            for k in (
                "valid",
                "submitted",
                "last_deg",
                "largest_inward_step_deg",
                "faults",
                "error",
                "audit_error",
            )
        },
        flush=True,
    )
    return result


def test_move(desktop, root, dest, case, *, goal_deg=None, travel=None, timeout=None):
    dest.mkdir(parents=True, exist_ok=False)
    cfg, move, info = config(
        desktop, root, dest, case[0], physical=False, goal_deg=goal_deg, travel=travel, timeout=timeout
    )
    exclusive(dest / "profile.json", info)
    live = StopChannel(dest / "STOP")
    return run_motion(cfg, move, live, dest, mock=case)


def fixture_cases(lock):
    """Keep six stroke and load tests, spanning the registered range of opening goals."""
    limits = lock["return_limits"]
    if limits == RETURN_LIMITS:
        return [(case, limits) for case in MOCK_STARTS]
    if lock.get("purpose") in ("fv05_v3b_attended_screen", "fv05_v3b_attended"):
        from lerobot.force_student.fv05_screen import check_lock

        check_lock(lock)
        return [(case, limits) for case in (*MOCK_STARTS, (-205.0, 3.0, 0.275, 0.04))]
    from lerobot.force_student.fv05_station import validate_lock

    validate_lock(lock)
    from lerobot.force_rl.fv05_continuous import return_stroke

    goals = limits["goals_deg"]
    cases = []
    if "return_motion" in lock:
        travel = limits["max_travel_deg"]
        for i, (start, force, slope, delay) in enumerate(MOCK_STARTS):
            goal = goals[round(i * (len(goals) - 1) / (len(MOCK_STARTS) - 1))]
            stroke = min(start - RETURN_LIMITS["goal_deg"], travel)
            # Short custom strokes need a simulated contact that can unload within that distance.
            if force / slope >= stroke:
                slope = 2 * force / stroke
            cases.append(
                (
                    (goal + stroke, force, slope, delay),
                    return_limits(goal, travel=travel, timeout=limits["max_seconds"]),
                )
            )
        goal = min(goals)
        cases.append(
            (
                (goal + travel, 6.0, max(0.275, 12 / travel), 0.04),
                return_limits(goal, travel=travel, timeout=limits["max_seconds"]),
            )
        )
        return cases
    for i, (start, *load) in enumerate(MOCK_STARTS):
        goal = goals[round(i * (len(goals) - 1) / (len(MOCK_STARTS) - 1))]
        # Translate only the simulated contact geometry. The registered motion bounds stay fixed.
        case = (start + (goal - RETURN_LIMITS["goal_deg"]), *load)
        cases.append((case, return_limits(goal, travel=min(limits["max_travel_deg"], return_stroke(goal)))))
    if limits["max_travel_deg"] > RETURN_LIMITS["max_travel_deg"]:
        goal = min(goals)
        travel = limits["max_travel_deg"]
        cases.append(((goal + travel, 6.0, 0.275, 0.04), return_limits(goal, travel=travel)))
    return cases


def rehearse_returns(desktop, root, frozen):
    lock = read(frozen / "lock.json")
    unchanged(lock["code"])
    samples = []
    for i, (case, limits) in enumerate(fixture_cases(lock)):
        dest = frozen / "opening" / f"R{i + 1:02d}"
        r = test_move(
            desktop,
            root,
            dest,
            case,
            goal_deg=limits["goal_deg"],
            travel=limits["max_travel_deg"],
            timeout=limits["max_seconds"],
        )
        samples.append(
            {"index": i, "name": dest.name, "passed": r["valid"], "sha256": sha256_file(dest / "return.json")}
        )
    exclusive(
        frozen / "opening.json", {"cases": samples, "version": revision(), "limits": lock["return_limits"]}
    )
    verify_fixtures(frozen)


def verify_fixtures(frozen):
    doc = read(frozen / "opening.json")
    lock = read(frozen / "lock.json")
    if doc["version"] != revision() or doc["limits"] != lock["return_limits"]:
        raise ValueError("Different return code")
    for i, (record, (case, limits)) in enumerate(zip(doc["cases"], fixture_cases(lock), strict=True)):
        dest = frozen / "opening" / f"R{i + 1:02d}"
        r = read(dest / "return.json")
        if (
            sha256_file(dest / "return.json") != record["sha256"]
            or not record["passed"]
            or not r["valid"]
            or tuple(r["fake_fixture"]) != case
            or r["limits"] != {**limits, "measured_deg": case[0]}
            or r["physical"]
            or r["code"] != doc["version"]
        ):
            raise ValueError("Return rehearsal needs review")
        a = verify_return(dest / "trace", OpeningPosition(measured_deg=case[0], **limits), False)
        if any(r[k] != v for k, v in a.items()):
            raise ValueError("Altered return receipt")
    return sha256_file(frozen / "opening.json")


def local_return_request(site, item, auth, *, ordinal=None):
    """Issue one distinct return record and distinguish a click from a supervised sequence."""
    scheduled = auth.get("mode") == FIXED_PLACEMENT
    if scheduled != (ordinal is not None):
        raise ValueError("Incorrect return mode")
    limits = RETURN_LIMITS
    if auth.get("purpose") == "fv05_between_grasp":
        from lerobot.force_student.fv05_station import approved_return

        limits = approved_return(auth, item)
    d = site / item["station"]
    return {
        "id": uuid.uuid4().hex,
        "batch": auth["authority_id"],
        "site": site.resolve().as_posix(),
        "when": time.perf_counter_ns(),
        "item": item,
        "grasp": sha256_file(d / "closed.json"),
        "limits": limits,
        "settings_sha256": read(d / "physical-01/preflight.json")["settings_sha256"],
        "explicit_one_return": True,
        "trigger": FIXED_PLACEMENT if scheduled else "explicit_local_click",
        "ordinal": ordinal,
        "scope": digest(auth),
        **({} if auth.get("purpose") == "01-A" else {"rehearsal": auth["opening_rehearsal"]}),
    }


def return_after_grasp(desktop, root, frozen, site, item, request, notify, live):
    """Independent operator request, pre-read, one Owner, stop and post-read. No retry or force target."""
    auth = readiness(site, frozen / "lock.json", request)
    unchanged(auth["code"])
    check_cycle_return(site, auth, read(frozen / "lock.json"), request, item)
    d = site / item["station"]
    result = read(d / "closed.json")
    if (
        request["batch"] != auth["authority_id"]
        or request["site"] != site.resolve().as_posix()
        or not auth["opening_authorization"].strip()
        or request["rehearsal"] != sha256_file(frozen / "opening.json")
        or request["rehearsal"] != auth["opening_rehearsal"]
        or request["item"] != item
        or request["limits"] != RETURN_LIMITS
        or request["grasp"] != sha256_file(d / "closed.json")
        or not request["explicit_one_return"]
        or not 0 <= time.perf_counter_ns() - request["when"] < 30_000_000_000
        or not all(result[k] is True for k in ("disabled", "closed", "resources_released", "reviewed"))
        or result["operator_stop"]
        or result["item"] != item
        or (d / "observed.json").exists()
        or live.stopfile != d / "STOP"
        or live.batch_stop != site / "STOP"
        or item["number"] > auth["through"]
    ):
        raise ValueError("No live post-stop permission for this return")
    return outward_once(desktop, root, site, d, result, request, notify, live)


def outward_once(desktop, root, site, d, result, request, notify, live, *, station=None):
    """Shared guarded trajectory. The physical Owner checks each type of grant before opening a port."""
    from lerobot.force_student.fv04_station import opening_manifest

    item = request["item"]
    limits = RETURN_LIMITS
    if request.get("trigger") == "01-A" and station is not None:
        limits = station[1]["return_limits"]
    elif request.get("trigger") == "fv05_v3b_screen_outward":
        from lerobot.force_student.fv05_screen import LIMITS

        limits = LIMITS
    elif request.get("trigger") == "fv05_batch_return":
        from lerobot.force_student.fv05_station import approved_return

        limits = approved_return(read(d / "batch.json"), item)
    elif request.get("trigger") == "fv05_gap_open":
        from lerobot.force_student.fv05_station import approved_return, gap_opening

        _, prior, _ = gap_opening(site, request)
        limits = approved_return(prior, item)
    if request["limits"] != limits:
        raise ValueError("Return request differs from the approved goal")
    goal = limits["goal_deg"]
    dest = d / "opening-01"
    if request.get("trigger") == "01-A" and station is not None:
        probe = STATION_PROBE
    else:
        if station is not None:
            raise ValueError("Unexpected return profile")
        probe, _ = pin_sources(desktop, root)
    stop_pending(site, d, live)
    dest.mkdir(exist_ok=False)
    exclusive(dest / "request.json", request)
    if station is not None:
        # 01-A returns immediately after the independent post-stop observation.
        pre = read_bound(d, result, "post-stop.json", "post")
        before_hash = result["post"]
    else:
        notify("read", "开位前独立核验，请保持承托并远离夹点")
        stop_pending(site, d, live)
        pre, _ = local_read(probe, desktop, dest / "unload-before.json")
        before_hash = sha256_file(dest / "unload-before.json")
    state = check_opening_start(pre, request["settings_sha256"], limits)
    reference = result["after_deg"]
    if request.get("trigger") in ("fv05_step_separate_open", "fv05_gap_open"):
        from lerobot.force_student.fv05_station import rechecked_start

        reference = rechecked_start(site, request, pre)
    if abs(state["deg"] - reference) > RETURN_LIMITS["tolerance_deg"]:
        raise ValueError("Gripper position changed since the independent stop readback")
    cfg, move, info = config(
        desktop,
        root,
        dest,
        state["deg"],
        physical=True,
        goal_deg=goal,
        travel=limits["max_travel_deg"],
        timeout=limits["max_seconds"],
        station=station,
    )
    exclusive(dest / "profile.json", info)
    exclusive(
        dest / "bound.json",
        {
            "request": sha256_file(dest / "request.json"),
            "before": before_hash,
            "profile": sha256_file(dest / "profile.json"),
        },
    )
    stop_pending(site, d, live)
    notify(
        "active",
        f"正在回开至 {goal:g}°，请勿触碰"
        if move.max_seconds is None
        else f"正在向外回到 {goal:g}°，上限 {move.max_travel_deg:g}°，超时 {move.max_seconds:g} 秒。勿触碰，异常立即急停",
    )
    motion = run_motion(cfg, move, live, dest)
    shutdown = motion["shutdown"] or {}
    if not motion["released"] or not shutdown.get("transport_closed"):
        raise RuntimeError("开位会话资源关闭未核实。请在现场核查。")
    if station is None:
        notify("post", "开位已请求停止，独立复核失能与双指空载")
    try:
        post, _ = local_read(probe, desktop, dest / "unload-after.json", live=live)
        ended = check_return_read(post, request["settings_sha256"], ending=True, goal_deg=goal)
    except (ValueError, RuntimeError) as exc:
        if station is None or motion["valid"]:
            raise
        reason = motion.get("error") or motion.get("audit_error") or motion.get("faults")
        raise RuntimeError(f"回开中止（{reason}），停后未确认卸载（{exc}）") from exc
    if (
        not motion["valid"]
        or live.observed_stop_ns is not None
        or (site / "STOP").exists()
        or (d / "STOP").exists()
    ):
        raise RuntimeError("开位回执或停止状态需复核，不能自动重试。")
    closed = {
        "request": sha256_file(dest / "request.json"),
        "before": before_hash,
        "motion": sha256_file(dest / "return.json"),
        "after": sha256_file(dest / "unload-after.json"),
        "state": ended,
        "item": item,
    }
    exclusive(dest / "closed.json", closed)
    if station is None:
        opening_manifest(d)
    return ended


def review_opening(parent):
    """Revalidate the separate post-score evidence before attributing any trial to a completed handoff."""
    from lerobot.force_student.fv04_station import opening_manifest

    dest = parent / "opening-01"
    cycles = (parent / "reviewed.json").is_file()
    event = read(parent / ("reviewed.json" if cycles else "observed.json"))
    end = read(dest / "closed.json")
    outcome = read(dest / "return.json")
    if (
        opening_manifest(parent) != event["opening_sha256"]
        or event["checked_ns" if cycles else "operator_confirmed_ns"]
        <= read(dest / "unload-after.json")["raw_force"][-1]["arrival_timestamp_ns"]
    ):
        raise ValueError("Unverified unload observation")
    replay = verify_return(dest / "trace", OpeningPosition(**outcome["limits"]), True)
    if not replay["reached"] or any(outcome[k] != v for k, v in replay.items()):
        raise ValueError("Changed outward move")
    return {
        "opening_before_deg": outcome["limits"]["measured_deg"],
        "opening_after_deg": end["state"]["deg"],
        "opening_force_N": end["state"]["mean_N"],
        "opening_submitted": outcome["submitted"],
        "opening_sha256": event["opening_sha256"],
        "opening_control_ms": outcome["control_ms"],
    }
