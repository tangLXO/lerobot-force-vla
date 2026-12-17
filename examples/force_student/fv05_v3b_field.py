"""Counterbalanced S0/v3b screening and a separate no-device rehearsal."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from fv04_approach import profile
from fv04_regrasp import ONSET, STIFF
from fv05_clock import clock_rehearsal

from lerobot.force_rl.fv05_reward_v3 import confirm_time
from lerobot.force_rl.fv05_v3b.common import MS, STUDY, bound, original, paths, read, save, sha, table
from lerobot.force_rl.fv05_v3b.data import read_force
from lerobot.force_student.fv04 import CONTRACT
from lerobot.force_student.fv04_online import successful_write
from lerobot.force_student.fv04_scoring import Window
from lerobot.force_student.fv04_station import RETURN_LIMITS
from lerobot.force_student.fv05_online_v3b import JointDeployment, JointWindow
from lerobot.scripts.lerobot_force_teacher import StudentDeploymentConfig


def schedule(shas: dict, seed=20261217):
    """Exactly three independent repositions per arm/cell; six pairs in each order."""
    rng = random.Random(seed)
    cells = [(b, g) for b in "AB" for g in (2.0, 3.0)]
    rng.shuffle(cells)
    order = {}
    for i, cell in enumerate(cells):
        first = [0, 1, i % 2]
        rng.shuffle(first)
        order[cell] = first
    plan = []
    for repeat in range(3):
        rng.shuffle(cells)
        for b, g in cells:
            methods = ["S0", "v3b"]
            if order[b, g][repeat]:
                methods.reverse()
            for method in methods:
                n = len(plan) + 1
                plan.append(
                    {
                        "number": n,
                        "pair": f"{b}-{g:g}-{repeat + 1}",
                        "slot": b,
                        "goal": g,
                        "repeat": repeat + 1,
                        "model": method,
                        "sha256": shas[method],
                        "seconds": 5,
                        "role": "screen",
                        "reposition_each": True,
                        "allow_replay": False,
                        "exploration": False,
                        "update": False,
                        "design_only": True,
                    }
                )
    bins = Counter((p["slot"], p["goal"], p["model"]) for p in plan)
    if len(bins) != 8 or set(bins.values()) != {3} or sum(p["model"] == "S0" for p in plan[::2]) != 6:
        raise ValueError("Unbalanced design")
    return plan


def assemble_mock(desktop, target, item, actor_path):
    """Always discard physical handles, including for an update rehearsal."""
    return assemble_screen(
        desktop, target, item, actor_path, physical=False, start_deg=RETURN_LIMITS["goal_deg"]
    )


def assemble_screen(desktop, target, item, actor_path, *, physical, start_deg):
    """Construct one verified configuration without opening a transport."""
    from lerobot.force_student.fv05_screen import LIMITS, WEIGHTS

    if physical and "phase" in item:
        from lerobot.force_student.fv05_v3b_learning import EVALUATE, follow_order, verify_child

        child = verify_child() if item["phase"] == EVALUATE else None
        if (
            start_deg != LIMITS["goal_deg"]
            or item != follow_order(item["phase"], child)[item["number"] - 1]["plan"]
        ):
            raise ValueError("Unregistered independent learning or evaluation attempt")
    elif physical and (
        start_deg != LIMITS["goal_deg"]
        or item["role"] != "screen"
        or item["design_only"] is not False
        or type(item.get("reposition_each")) is not bool
        or {**item, "reposition_each": True}
        != {**schedule(WEIGHTS)[item["number"] - 1], "design_only": False}
    ):
        raise ValueError("Not an enrolled single-target screening item")
    cfg, _, _, original_window, info = profile(desktop, None, target, teacher_limits=True, model=None)
    name, goal = item["slot"], item["goal"]
    score = Window(goal, 5000 * MS, 400 * MS, 0.10, 15 * MS, 0.1, 40 * MS)
    bound(actor_path, item["sha256"])
    w = JointWindow(
        score.duration_ns,
        original_window.minimum_contact_n,
        original_window.speed_deg_s,
        hashlib.sha256(json.dumps(asdict(score), sort_keys=True).encode()).hexdigest(),
        original_window.approach_ns,
        last_slot_min_ns=10 * MS,
        parent_sha256=item["sha256"],
        model=item["model"],
        slot=name,
        goal=goal,
        role=item["role"],
        number=item["number"],
        evidence="physical" if physical else "mock",
    )
    agent = JointDeployment(actor_path, w)
    runtime = replace(
        cfg.runtime,
        object_id="development_bottle_" + name,
        contact_condition_id="supported_bottle_body_" + name,
    )
    if not physical:
        cfg = replace(cfg, backend="fake", b601=None, sensors={}, dry_run=True, allow_motion=False)
    elif (
        cfg.backend != "b601"
        or cfg.dry_run
        or not cfg.explicit_arm
        or not cfg.allow_motion
        or not cfg.b601.preflight_report(cfg.safety, runtime)["configuration_valid"]
    ):
        raise ValueError("Original physical profile not available")
    cfg = replace(
        cfg,
        duration_s=12.0,
        runtime=runtime,
        teacher=replace(cfg.teacher, force_target_N=goal),
        student=StudentDeploymentConfig(
            actor_path, "student", CONTRACT, info["calibration_sha256"], 60, False, item["sha256"]
        ),
        queue_capacity=max(700, cfg.queue_capacity),
        raw_queue_capacity=max(16384, cfg.raw_queue_capacity),
    )
    cfg.validate()
    info.update(
        profile=STUDY,
        slot=name,
        method=item["model"],
        plan=item,
        target_N=goal,
        policy=agent.identity,
        teacher=asdict(cfg.teacher),
        runtime=asdict(runtime),
        score=asdict(score),
        supported=asdict(w),
        fixture_slope=STIFF[name],
        fixture_contact=ONSET[name],
        fixture_start=start_deg,
        stop_on_contact_loss=True,
        prewrite_min_ns=w.minimum_write_ns,
    )
    return cfg, agent, score, w, info


def measures(path: Path, v, goal):
    s = v["score"]
    t0, end = s["primary"]["start_ns"], s["primary"]["end_ns"]
    uid = v["identity"]["evidence"]["run_uid"]
    raw = read_force(path / "trace", uid)
    _, ts, arr, left, right = map(np.asarray, zip(*raw, strict=True))
    mask = (ts > t0) & (arr <= end)
    t = ts[mask]
    mean = (left[mask] + right[mask]) / 2
    hit = confirm_time(t, mean, goal, max_gap_ns=15 * MS)
    dt = np.maximum(0, t[1:] - np.maximum(t[:-1], end - 2000 * MS))
    valid_tail = bool(v["window_pass"] and dt.sum() >= 1985 * MS)
    err = abs(mean[:-1] - goal)
    return {
        "uid": uid,
        "accepted": s["accepted"],
        "replay_equal": v["replay_equal"],
        "window": v["window_pass"],
        "original_pass": v["force_pass"],
        "t10_ms": (hit - t0) / MS if hit else None,
        "cap_ms": min(3000, (hit - t0) / MS) if hit else 3000,
        "overshoot_N": max(0.0, float(mean.max() - goal)),
        "late_mae_N": float(err @ dt / dt.sum()) if valid_tail else None,
        "band03": float((err <= 0.03) @ dt / dt.sum()) if valid_tail else None,
        "late_std_N": float(mean[t >= end - 2000 * MS].std()) if valid_tail else None,
        "left_peak_N": float(left[mask].max()),
        "right_peak_N": float(right[mask].max()),
        "contact_loss": bool((mean < 0.1).any()),
        "failures": s["failures"] if not v["window_pass"] else [],
    }


def check_control(folder, v, item):
    """Require the requested frozen policy on every accepted feedback submission."""
    count = 0
    uid = v["identity"]["evidence"]["run_uid"]
    with (folder / "trace" / "control.jsonl").open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            if row["run_uid"] != uid:
                raise ValueError("Unexpected UID during the window")
            if row.get("feedback_stage") != "force_feedback":
                continue
            submitted = successful_write(row)
            if submitted is None and not row.get("student_prediction"):
                continue
            prediction = row.get("student_prediction")
            if (
                not prediction
                or submitted is None
                or row["teacher_active"]
                or row["gripper_action_source"] != "student"
                or row["close_sign"] != 1
                or prediction["sha256"] != item["sha256"]
                or row["force_target_effective_N"] != item["goal"]
                or prediction["target_N"] != item["goal"]
                or prediction["decision_ns"] != row["decision_anchor_ns"]
                or not row["force_timestamp_ns"]
                <= row["force_arrival_timestamp_ns"]
                <= prediction["decision_ns"]
                <= submitted
                or abs(row["q_sent_deg"] - row["q_prev_sent_deg"] - prediction["delta_close_deg"]) > 1e-4
            ):
                raise ValueError(f"Unattributed mock feedback at tick {row['tick_id']}")
            count += 1
    if count != v["score"]["accepted"]:
        raise ValueError("The Owner, score, and successful submission counts disagree")
    return count


def rehearse(cfg, out=None, *, reports=True):
    """Never open a motor, sensor or serial endpoint. The fixture does not verify a physical release."""
    torch.set_num_threads(1)
    base, _, main = paths(cfg)
    out = main if out is None else out
    ref = read(out / "candidate.json")
    agent_paths = {"S0": original(cfg)[0], "v3b": bound(out / ref["file"], ref["sha256"])}
    checks = read(out / "reload.json")
    if not checks["ok"] or checks["sha256"] != ref["sha256"]:
        raise ValueError("Candidate has not passed independent CPU verification")
    plan = schedule({key: sha(path) for key, path in agent_paths.items()})
    if reports:
        table(out / "field_plan.csv", plan)
    results = []
    for item in plan:
        folder = out / "rehearsal" / f"mock-{item['number']:02}"
        path = agent_paths[item["model"]]
        try:
            if not folder.exists():
                assembly = assemble_mock(base.parents[2], folder, item, path)
                v = clock_rehearsal(folder, assembly)
            else:
                v = read(folder / "execution.json")
            if (
                v["physical"]
                or v["controller"]["plan"] != item
                or v["identity"]["sha256"] != item["sha256"]
                or not v["validation"]["valid"]
            ):
                raise ValueError("Wrong rehearsal trace or identity")
            for key, expected in v["stream_sha256"].items():
                bound(folder / "trace" / key, expected)
            data = measures(folder, v, item["goal"])
            data["verified_student_writes"] = check_control(folder, v, item)
        except Exception as e:
            data = {"window": False, "error": repr(e)}
            save(folder / "error.json", data)
        results.append(dict(**item, **data))
        print(
            f"Mock {item['number']}/24: {item['model']} {item['slot']} {item['goal']} N "
            f"window={data['window']} {data.get('error', '')}",
            flush=True,
        )
    table(out / "mock_trials.csv", results, list(dict.fromkeys(k for r in results for k in r)))
    report = {
        "design_only": True,
        "physical_count": 0,
        "n": len(results),
        "ok": all(
            r["window"] and r.get("accepted") == r.get("replay_equal") and r.get("accepted", 0) > 0
            for r in results
        ),
        "candidate_sha256": ref["sha256"],
        "models": {},
    }
    for method in ("S0", "v3b"):
        group = [r for r in results if r["model"] == method and r["window"]]
        report["models"][method] = {
            "complete": len(group),
            "verified_student_writes": sum(r["verified_student_writes"] for r in group),
            "confirmed": sum(r["t10_ms"] is not None for r in group),
            "accepted": sum(r["accepted"] for r in group),
        }
    save(out / "rehearsal.json", report)
    if not report["ok"]:
        raise ValueError("Incomplete mock screen, see mock_trials.csv")
    return report


def rehearse_update(cfg, out, name):
    """New, training-only in-memory record, strictly isolated from all 24 frozen slots."""
    from lerobot.force_rl.fv05_v3b.continual import fit_fresh, verified_episode
    from lerobot.force_student.fv04 import load_policy

    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Expected a fresh rehearsal name")
    torch.set_num_threads(1)
    folder = out / "diagnostics" / name
    if folder.exists():
        raise FileExistsError("Use an unused rehearsal directory")
    rec = read(out / "candidate.json")
    actor = bound(out / rec["file"], rec["sha256"])
    checkpoint = load_policy(actor)[0]
    receipt = read(out / "rehearsal.json")
    if (
        receipt["ok"] is not True
        or receipt["candidate_sha256"] != rec["sha256"]
        or receipt["physical_count"] != 0
        or receipt["n"] != 24
    ):
        raise ValueError("Missing Owner check")
    rejected = set()
    for screen in sorted((out / "rehearsal").glob("mock-*")):
        trial = read(screen / "execution.json")
        try:
            verified_episode(screen, trial["identity"]["sha256"], checkpoint, physical=False)
        except ValueError as exc:
            if "cannot train" not in str(exc):
                raise
            rejected.add(trial["identity"]["evidence"]["run_uid"])
        else:
            raise AssertionError("Screen episode was not rejected")
    if len(rejected) != 24 or rejected.intersection(rec["origin"]["training_uids"]):
        raise ValueError("Reused frozen or training UID")
    item = {
        "number": 1,
        "slot": "B",
        "goal": 2.0,
        "model": "v3b",
        "sha256": rec["sha256"],
        "seconds": 5,
        "role": "learning",
        "allow_replay": True,
        "exploration": False,
        "update": True,
        "design_only": True,
    }
    episode = folder / "learning-only"
    assembly = assemble_mock(paths(cfg)[0].parents[2], episode, item, actor)
    clock_rehearsal(episode, assembly)
    try:
        verified_episode(episode, rec["sha256"], checkpoint, physical=True)
    except ValueError:
        pass
    else:
        raise AssertionError("A mock episode entered the physical path")
    summary = fit_fresh(cfg, out, folder / "step", [episode], mock=True)
    bound(actor, rec["sha256"])
    summary.update(screen_rejected=len(rejected), mock_as_physical_rejected=True, unchanged_parent=True)
    save(folder / "summary.json", summary)
    return summary
