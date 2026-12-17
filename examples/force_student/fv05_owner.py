"""FV05 station assembly, fake-only CLI, and independent trace verification for both backends."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from fv04_approach import profile
from fv04_bench import save_json
from fv04_bench_audit import read_stream, rescore
from fv04_bottles_audit import check_limited_writes, signed_ip
from fv04_regrasp import ONSET, STIFF
from fv04_supported import session
from fv05_history import recording, student_stream
from fv05_sim import SIM_TEMPLATE

from lerobot.force_control.trace import validate_trace
from lerobot.force_rl import fv05_bursts
from lerobot.force_rl.fv05_continuous import (
    CONTINUOUS_FORCE_GAP_NS,
    LEGACY_FORCE_GAP_NS,
    ROLE as CONTINUOUS_ROLE,
    RandomCycle,
)
from lerobot.force_rl.fv05_data import MS, WINDOW, Band, Episode, band_intervals, partition
from lerobot.force_rl.fv05_pilot import ROLE as PILOT_ROLE, pilot_plan
from lerobot.force_rl.fv05_plan import Slot, plan
from lerobot.force_rl.fv05_retest import ROLE, epoch, retest_plan
from lerobot.force_rl.fv05_reward import RandomUtility, Utility, recovery
from lerobot.force_student.fv04_ds42 import DS_SOURCE, SOURCE_IP
from lerobot.force_student.fv04_online import ClassicalFeedback, successful_write
from lerobot.force_student.fv04_scoring import CycleScore, RandomCycleScore, Window, first_interruption
from lerobot.force_student.fv04_station import RETURN_LIMITS, digest
from lerobot.force_student.fv05_cycle import HOLD_NS, NS, Cycle, cycle_for
from lerobot.force_student.fv05_online import (
    ContinuousWindow,
    LearningFeedback,
    LearningWindow,
    PilotWindow,
    RetestWindow,
    Sequence,
)
from lerobot.force_student.pilot_data import sha256_file

PROFILE = "fv05_supported_online_v1"


def _scoring_window(base, cycle, *, continuous=False):
    if continuous:
        base = replace(base, max_gap_ns=CONTINUOUS_FORCE_GAP_NS)
    if cycle is None:
        return base
    if isinstance(cycle, RandomCycle):
        return RandomCycleScore(**asdict(replace(base, duration_ns=cycle.duration_ns)), cycle=cycle)
    return CycleScore(**asdict(replace(base, duration_ns=HOLD_NS)))


def assemble(
    desktop,
    root,
    folder,
    slot: Slot,
    *,
    bottle,
    target,
    actor_path,
    version,
    template,
    evidence,
    cycle=None,
    program=None,
):
    """Compose FV04 hard limits, single target and verified policy. This function opens no transport."""
    retest = slot.purpose == ROLE
    pilot = slot.purpose == PILOT_ROLE
    continuous = slot.purpose == CONTINUOUS_ROLE
    registered_cycle = None
    if continuous:
        window_type = ContinuousWindow
        user_program = ContinuousWindow.read_program(program)
        if (
            bottle != "B"
            or version != slot.version
            or not cycle
            or template is None
            or slot != user_program.slot(slot.number)
        ):
            raise ValueError("Unexpected continuous configuration")
        if user_program.random is not None:
            registered_cycle = user_program.cycle(slot.number)
    else:
        if program is not None:
            raise ValueError("Unexpected program for a non-continuous study")
        window_type = PilotWindow if pilot else RetestWindow if retest else LearningWindow
        registered = pilot_plan() if pilot else retest_plan() if retest else plan()
        if slot not in registered:
            raise ValueError("Unknown FV05 slot, contact profile or target")
    if pilot and (bottle != "B" or version != "S0" or not cycle or template is None):
        raise ValueError("Unexpected pilot configuration")
    if retest and (
        bottle != "B"
        or version != slot.version
        or template is not None
        or evidence != "physical"
        or not cycle
    ):
        raise ValueError("Unexpected frozen comparison configuration")
    if registered_cycle is not None:
        if target != registered_cycle.initial or cycle != asdict(registered_cycle):
            raise ValueError("Continuous cycle differs from its approved pair")
        cycle = registered_cycle
    elif bottle not in ("A", "B") or target not in (2.0, 3.0):
        raise ValueError("Unknown FV05 slot, contact profile or target")
    elif cycle is not None:
        cycle = Cycle(**cycle)
        if cycle != cycle_for(slot, target):
            raise ValueError("Unscheduled target or intervention")
    classic = slot.method == "T"
    if classic != (actor_path is None) or (classic and version != "T"):
        raise ValueError("Choose exactly one feedback source")
    cfg, _, score, protection, info = profile(
        desktop, root, folder, teacher_limits=True, model=None if classic else DS_SOURCE
    )
    score = _scoring_window(replace(score, target_n=float(target)), cycle, continuous=continuous)
    if cycle is not None:
        if isinstance(cycle, RandomCycle):
            for goal in cycle.goals:
                cfg.teacher.validate_target(goal)
        protection = replace(protection, duration_ns=score.duration_ns)
        duration_s = (protection.approach_ns + score.duration_ns) / NS + 1.0
        cfg = replace(
            cfg,
            duration_s=duration_s,
            queue_capacity=max(cfg.queue_capacity, math.ceil(duration_s * cfg.runtime.control_hz)),
            raw_queue_capacity=max(16384, cfg.raw_queue_capacity, math.ceil(duration_s * 400)),
        )
    runtime = replace(
        cfg.runtime,
        object_id="development_bottle_" + bottle,
        contact_condition_id="supported_bottle_body_" + bottle,
    )
    teacher = replace(cfg.teacher, force_target_N=float(target))
    if classic:
        teacher = replace(teacher, kp_deg_per_N=SOURCE_IP[0], ki_deg_per_N_s=SOURCE_IP[1])
        controller = ClassicalFeedback(teacher)
        sha = controller.identity["sha256"]
    else:
        sha = sha256_file(actor_path)
        cfg = replace(cfg, student=replace(cfg.student, checkpoint=actor_path, checkpoint_sha256=sha))
    cfg = replace(cfg, teacher=teacher, runtime=runtime)
    cfg.validate()
    win = window_type(
        **{
            **asdict(protection),
            "last_slot_min_ns": 10 * MS,
            "scoring_sha256": hashlib.sha256(json.dumps(asdict(score), sort_keys=True).encode()).hexdigest(),
            **({"program": program} if continuous else {}),
        },
        number=slot.number,
        actual_version=version,
        parent_sha256=sha,
        evidence=evidence,
        exposure=template,
        cycle=cycle,
    )
    if not classic:
        controller = LearningFeedback(actor_path, win)
    info.update(
        profile=PROFILE,
        slot=bottle,
        method=slot.method,
        plan=asdict(slot),
        target_N=float(target),
        policy=controller.identity,
        teacher=asdict(teacher),
        runtime=asdict(runtime),
        score=asdict(score),
        supported=asdict(win),
        fixture_slope=STIFF[bottle],
        fixture_contact=ONSET[bottle],
        fixture_start=user_program.start_at(slot.number) if continuous else RETURN_LIMITS["goal_deg"],
        stop_on_contact_loss=True,
        prewrite_min_ns=win.minimum_write_ns,
        adaptive=None,
        adaptive_sha256=None,
    )
    if (
        not cfg.b601.preflight_report(cfg.safety, cfg.runtime)["configuration_valid"]
        or cfg.runtime.joint_names != ("gripper",)
        or not cfg.explicit_arm
        or cfg.close_sign != 1
    ):
        raise ValueError("Different calibrated Owner profile")
    return cfg, controller, score, win, info


def rehearsal(folder, assembled):
    """Use fake backend with no physical connection or sensor configuration."""
    cfg, ctrl, score, win, info = assembled
    dry = replace(
        cfg,
        trace_root=folder / "trace",
        backend="fake",
        b601=None,
        sensors={},
        dry_run=True,
        allow_motion=False,
    )
    if dry.backend != "fake" or dry.b601 or dry.sensors or not dry.dry_run or dry.allow_motion:
        raise ValueError("Only a mock can be rehearsed")
    folder.mkdir(parents=True, exist_ok=False)
    save_json(folder / "preflight.json", info)
    # Finish the preceding offline training graph before starting the real-time mock clock.
    gc.collect(2)
    # runner binds the supplied comparator in place. Never consume the one-shot
    # controller reserved for the real grasp during the isolated preflight.
    if isinstance(ctrl, ClassicalFeedback):
        if ctrl.context is not None or ctrl.ended or ctrl.adaptive is not None:
            raise ValueError("Expected a fresh fixed Teacher before the isolated rehearsal")
        ctrl = ClassicalFeedback(cfg.teacher)
        if ctrl.identity != info["policy"]:
            raise ValueError("Rehearsal does not match the selected Teacher")
    return session(dry, ctrl, score, win, info, physical=False)


def _burst_audit(window, rows, start, episode):
    """Keep missed and interrupted events distinct from fully submitted, attributable events."""
    events = window.bursts
    boundaries = (0, *window.burst_deadlines_ns)
    report = [
        {
            **asdict(event),
            "event_index": i,
            "planned_ms": boundaries[event.stage] / MS + event.offset_ms,
            "actual_ms": None,
            "actual_offset_ms": None,
            "write_ms": None,
            "triggered": False,
            "decision_ticks": 0,
            "submitted_ticks": 0,
            "submitted_deg": 0.0,
            "attributed_ticks": 0 if episode is not None else None,
        }
        for i, event in enumerate(events)
    ]
    # Complete traces have already passed student_stream's byte and label replay.
    # A failed capture still deserves a schedule audit, without assigning credit.
    replay = Sequence(window) if episode is None else None
    credited = set(episode.anchor[episode.attributed].tolist()) if episode is not None else set()
    for row in rows:
        prediction = row.get("student_prediction")
        if not prediction:
            continue
        label = prediction["fv05"]
        elapsed = label["elapsed_ns"]
        if (
            start is None
            or row["decision_anchor_ns"] != start + elapsed
            or (replay is not None and replay.step(row, label["mean_deg"]) != label)
        ):
            raise ValueError("Probe schedule or contact time did not replay")
        i = label["event_index"]
        if i < 0:
            continue
        item = report[i]
        if item["decision_ticks"] != label["step"]:
            raise ValueError("Missing or repeated probe decision")
        if not item["triggered"]:
            item.update(
                triggered=True,
                actual_ms=elapsed / MS,
                actual_offset_ms=(elapsed - boundaries[item["stage"]]) / MS,
            )
        item["decision_ticks"] += 1
        write = successful_write(row)
        if write is not None:
            if item["write_ms"] is None:
                item["write_ms"] = (write - start) / MS
            item["submitted_ticks"] += 1
            item["submitted_deg"] += abs(label["perturb_deg"])
            if row["decision_anchor_ns"] in credited:
                item["attributed_ticks"] += 1
    for item in report:
        item["complete"] = item["submitted_ticks"] == item["ticks"]
        item["success"] = item["complete"] and item["attributed_ticks"] == item["ticks"]
    return report


def _probe_coverage(window, events, feedback_ticks, episode):
    """Separate the 50 Hz plan from submissions and from unmodified, attributable offsets."""
    program = window.read_program(window.program)
    nominal = fv05_bursts.nominal_ticks(program.dwell_s)
    planned = sum(item["ticks"] for item in events)
    submitted = sum(item["submitted_ticks"] for item in events)
    if submitted > feedback_ticks or submitted > planned:
        raise ValueError("More probe submissions than valid feedback or scheduled decisions")
    attributed = attributed_deg = None
    if episode is not None:
        credited = episode.attributed
        attributed = int(credited.sum())
        if (
            feedback_ticks != len(episode.anchor)
            or submitted != int(np.count_nonzero(episode.event_ids >= 0))
            or attributed != sum(item["attributed_ticks"] for item in events)
        ):
            raise ValueError("Probe coverage disagrees with the submitted trajectory")
        attributed_deg = float(np.abs(episode.sent[credited] - episode.mean[credited]).sum())
    return {
        "complete": episode is not None,
        "budget_deg": program.bursts.get("budget_deg", fv05_bursts.MAX_DEG),
        "target_pct": program.bursts.get("coverage_pct"),
        "planned_feedback_ticks": nominal,
        "planned_ticks": planned,
        "planned_pct": 100 * planned / nominal,
        "planned_deg": program.burst_total_deg(),
        "feedback_ticks": feedback_ticks,
        "submitted_ticks": submitted,
        "submitted_pct": 100 * submitted / feedback_ticks if feedback_ticks else None,
        # Nominal offsets of successfully submitted proposals, including any later clipping.
        "submitted_deg": math.fsum(item["submitted_deg"] for item in events),
        "attributed_ticks": attributed,
        "attributed_pct": 100 * attributed / feedback_ticks
        if feedback_ticks and attributed is not None
        else None,
        "attributed_deg": attributed_deg,
    }


def verify(folder, assembled, *, physical):
    """Trace-to-policy binding for one slot. A bad score and an unverifiable attempt are different."""
    cfg, ctrl, expected, window, contract = assembled
    manifest = json.loads((folder / "trace/manifest.json").read_bytes())
    meta = manifest["metadata"]
    if not (meta.get("fv04_supported") or {}).get("contract"):
        # Startup can end before the Owner has registered a control window.
        # Keep the initiating error and never treat an absent window as a valid attempt.
        execution = json.loads((folder / "execution.json").read_bytes())
        reason = execution.get("failure") or execution.get("trace_error") or manifest.get("failure_reason")
        if "Grant shorter than approach and hold" in str(reason):
            reason = "采集启动超时，剩余许可时间不足以覆盖接近和整抓保持，未开始抓取。"
        raise ValueError(f"{folder.parent.name} 未建立控制窗口。{reason or '缺少控制窗口记录'}")
    rows, raw, guard, v = recording(folder) if physical else read_stream(folder)
    info = v["controller"]
    s = rescore(rows, raw, guard, v)
    target = contract["target_N"]
    slot = window.slot
    if (
        digest(info) != digest(contract)
        or info != json.loads((folder / "preflight.json").read_bytes())
        or info["revision"] != v["code"]
        or info["plan"] != asdict(slot)
        or info["profile"] != PROFILE
        or info["policy"] != ctrl.identity
        or v["identity"]["sha256"] != window.parent_sha256
        or v["physical"] != physical
        or (physical and window.evidence != "physical")
        or meta["config"]["safety"] != info["safety"]
        or meta["config"]["teacher"] != info["teacher"]
        or meta["config"]["runtime"] != info["runtime"]
        or meta["fv04_supported"]["contract"] != asdict(window)
        or s != v["score"]
        or s["evidence_errors"]
        or s["window"] != asdict(expected)
        or expected
        != _scoring_window(
            Window(target, WINDOW, 400 * MS, 0.25, LEGACY_FORCE_GAP_NS, 0.1, 40 * MS),
            window.cycle,
            continuous=isinstance(window, ContinuousWindow),
        )
        or not validate_trace(folder / "trace", require_complete=False)["valid"]
    ):
        raise ValueError("Mismatched FV05 scope, controller, clock or trace")
    verified = bool(
        s["complete"]
        and v["validation"]["valid"]
        and s["primary"]["coverage"] >= 0.95
        and not v.get("failure")
    )
    passed = verified and all(
        bool(seg["settled_ns"] and seg["in_band"] >= 0.8)
        for seg in s["primary"].get("segments", [s["primary"]])
    )
    if v["window_pass"] != verified or v["force_pass"] != passed:
        raise ValueError("Incorrect execution or force decision")
    q = s["primary"]
    start, end = q["start_ns"], q["end_ns"]
    result = {
        "number": slot.number,
        "block": slot.block,
        "method": slot.method,
        "version": window.actual_version,
        "parent": window.parent_sha256,
        "backend": meta["backend"],
        "timebase": meta.get("fv05_clock", "wall_time"),
        "condition": slot.condition,
        "target_N": target,
        "uid": rows[0]["run_uid"],
        "complete": verified,
        "passed": passed,
        "accepted": s["accepted"],
        "score_ms": q["in_band"] * window.duration_ns / MS,
        "coverage": q["coverage"],
        "over_N": q["overshoot_N"],
        "peak_left_N": q["peak_left_N"],
        "peak_right_N": q["peak_right_N"],
        "mae_N": q["observed_mae_N"],
        "build_ms": s["build_ms"],
        "intervention": s["intervention"],
        "reason": s["status"],
        "failed": s["failures"],
        "actual_end": "unknown",
        "unloaded": None,
        "sign": slot.sign,
        "visible": slot.learn,
        "sha256": sha256_file(folder / "execution.json"),
    }
    native = next((r["fv04_first_native_failure"] for r in rows if r.get("fv04_first_native_failure")), None)
    lost = bool(native and "below supported contact" in native["reason"])
    limit = bool(native and "Unsupported native force" in native["reason"])
    result["actual_end"] = (
        "timed" if verified else "lost_contact" if lost else "limit" if limit else "unknown"
    )
    result["lost_contact"] = lost
    result["control_sha256"] = v["stream_sha256"]["control.jsonl"]
    result["raw_sha256"] = v["stream_sha256"]["raw_force.jsonl"]
    if s["intervention"]:
        result["actual_end"] = "intervention"
    bursts = window.bursts if isinstance(window, ContinuousWindow) else ()

    def finish(episode=None):
        if bursts:
            result["bursts"] = _burst_audit(window, rows, start, episode)
            result["probe_coverage"] = _probe_coverage(window, result["bursts"], s["accepted"], episode)
        return result, episode

    if start is None or s["first_submit_ns"] is None:
        result["score_ms"] = 0.0 if s["status"] in ("reset_failed", "no_accepted_action") else None
        return finish()
    cut, _ = first_interruption(rows, raw, guard, start, end, s["reset_ns"])
    stop = min(end, cut if cut is not None else max(r[2] for r in raw))
    _, ts, arr, left, right = map(np.asarray, zip(*raw, strict=True))
    force = np.column_stack((left, right))
    utility = None
    if window.cycle:
        if not verified or stop != end:
            return finish()
        segments = q["segments"]
        edges = np.array([x["start_ns"] for x in segments] + [end])
        write = next(
            successful_write(r)
            for r in rows
            if r.get("feedback_stage") == "force_feedback" and successful_write(r) is not None
        )
        args = (edges, target, window.cycle.probe_stage, write, ts, arr, force.mean(axis=1))
        if isinstance(window.cycle, RandomCycle):
            utility = RandomUtility(
                *args,
                goals=np.asarray(window.cycle.goals),
                dwell_s=np.asarray(window.cycle.dwell_s),
                max_gap_ns=expected.max_gap_ns,
            )
        else:
            utility = Utility(*args, max_gap_ns=expected.max_gap_ns)
        bands = [
            band_intervals(
                ts,
                arr,
                force,
                x["target_N"],
                x["start_ns"],
                x["end_ns"],
                cycle_segment=window.cycle if isinstance(window.cycle, RandomCycle) else True,
                max_gap_ns=expected.max_gap_ns,
            )
            for x in segments
        ]
        band = Band(*(np.concatenate([getattr(b, key) for b in bands]) for key in ("left", "right", "gaps")))
        measures = utility.metrics()
        for seg, metric in zip(segments, measures, strict=True):
            metric.update(
                band=seg["in_band"],
                coverage=seg["coverage"],
                confirmed_ms=(seg["settled_ns"] - seg["start_ns"]) / MS if seg["settled_ns"] else None,
            )
        result.update(
            segments=measures,
            first_3s_ms=q["initial_3s"]["in_band"] * 3000,
            utility=float(np.mean([m["utility"] for m in measures])),
            reward_protocol=window.cycle.protocol,
            probe=window.cycle.probe,
            external_recovery=None,
            over_N=max(m["directional_overshoot_N"] for m in measures),
        )
    else:
        band = band_intervals(ts, arr, force, target, start, stop)
    if s["intervention"]:
        result["actual_end"] = "intervention"
        return finish()
    if abs(band.after_ms(start) - result["score_ms"]) > 1e-7:
        raise ValueError("Independent physical reward disagrees")
    active = [
        r for r in rows if r.get("feedback_stage") == "force_feedback" and successful_write(r) is not None
    ]
    if any(successful_write(r) >= stop for r in active):
        raise ValueError("An action was submitted after the score cutoff")
    if slot.method == "T":
        if meta.get("student_checkpoint") or meta.get("fv04_comparison") != ctrl.identity or cfg.student:
            raise ValueError("A learned action contaminated T")
        law = signed_ip(rows, info, SOURCE_IP)
        if law["ip_verified"] != s["accepted"]:
            raise ValueError("Missing Teacher submissions")
        result["formula_error"] = float(law["formula_diff_deg"])
        return finish()
    if (
        meta.get("student_checkpoint") != ctrl.identity
        or meta.get("fv04_comparison")
        or meta["config"]["student"]["checkpoint_sha256"] != window.parent_sha256
        or sha256_file(cfg.student.checkpoint) != window.parent_sha256
    ):
        raise ValueError("Unpinned learner or shared Teacher")
    checker = ctrl.verifier()
    x, active, checks = student_stream(
        rows, raw, v, ctrl, offset=lambda _p, row, _x, mean: checker(row, mean)
    )
    reset = next(r for r in rows if r.get("feedback_stage") == "reset" and successful_write(r) is not None)
    labels = [r["student_prediction"]["fv05"] for r in active]
    proposals = np.array([p["proposal_deg"] for p in labels])
    delta, _, _, actual, before = check_limited_writes(active, reset, info, proposals)
    anchor = np.array([r["decision_anchor_ns"] for r in active])
    clock = partition(anchor, stop, band, known_end=verified or lost or limit, utility=utility)
    if isinstance(window, RetestWindow) and (
        window.exposure is not None
        or slot.learn
        or slot.sign
        or any(p["triggered"] or p["perturb_deg"] != 0 for p in labels)
    ):
        raise ValueError("Unexpected exploration in a frozen retest")
    version = 0 if window.actual_version == "S0" else epoch(window.actual_version)
    episode = Episode(
        result["uid"],
        "physical" if physical else "mock",
        slot.learn,
        slot.condition,
        slot.block,
        {"": 0, "+": 1, "-": -1}[slot.sign],
        window.parent_sha256,
        version,
        start,
        stop,
        result["actual_end"],
        x,
        anchor,
        np.array([successful_write(r) for r in active]),
        before,
        np.array([p["mean_deg"] for p in labels]),
        np.array([p["perturb_deg"] for p in labels]),
        proposals,
        actual - before,
        band,
        clock,
        utility,
        bursts=bursts,
        burst_budget_deg=window.burst_budget_deg if bursts else None,
    )
    if bursts and not np.array_equal(episode.event_ids, [p["event_index"] for p in labels]):
        raise ValueError("Recorded event index did not match the submitted trajectory")
    result.update(
        checked=checks,
        wire_error_deg=float(delta.max()),
        eligible=episode.valid_count,
        attributed=int(episode.attributed.sum()),
        bootstrap=int((clock.successor_ns != -1).sum()),
        reward_ms=band.after_ms(anchor[0]) if utility else float(clock.reward.sum()) * 3000,
        prefix_ms=float(band.cumulative(anchor[0])) / MS,
    )
    if utility:
        result["integrated_utility"] = float(clock.reward.sum())
        if abs(result["integrated_utility"] - result["utility"]) > 1e-9:
            raise ValueError("Decision rewards do not conserve the integrated score")
        if window.cycle.probe == "hold" and episode.attributed.sum() == window.exposure.ticks:
            stamps = episode.write[episode.attributed]
            off = stamps[-1] + 20 * MS
            if isinstance(window.cycle, RandomCycle) and off + 3400 * MS > end:
                result.update(action_response=None, action_response_missing="less than 3400 ms after probe")
            else:
                result["action_response"] = recovery(
                    ts,
                    arr,
                    force.mean(axis=1),
                    window.cycle.at(window.cycle.probe_stage),
                    stamps[0],
                    off,
                    source="action_probe",
                    max_gap_ns=expected.max_gap_ns,
                )
    result["clock_error_ms"] = result["score_ms"] - result["reward_ms"] - result["prefix_ms"]
    return finish(episode)


def mock(desktop, root, data, policies, out, number):
    slot = plan()[number - 1]
    path = out / f"F{number:03}"
    bottle = {"X": "A", "Y": "B"}[slot.condition]
    weight = {"S": data / "S0.pt", "A": policies / "A.pt", "R": policies / "R.pt", "T": None}[slot.method]
    parts = assemble(
        desktop,
        root,
        path,
        slot,
        bottle=bottle,
        target=2.0,
        actor_path=weight,
        version=slot.version,
        template=SIM_TEMPLATE if slot.learn else None,
        evidence="mock",
    )
    rehearsal(path, parts)
    result, e = verify(path, parts, physical=False)
    save_json(path / "audit.json", result)
    if e is not None:
        torch.save(e.state(), path / "episode.pt")
    print(number, slot.method, result["score_ms"], result.get("attributed"), flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("desktop", "root", "data", "policies", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--slots", type=int, nargs="+", default=list(range(1, 17)))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for number in args.slots:
        mock(args.desktop, args.root, args.data, args.policies, args.out, number)
