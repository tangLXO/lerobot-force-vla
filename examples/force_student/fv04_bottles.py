"""One fixed-goal comparison through the original bench Owner. Only offline modes accept a schedule."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
import torch
from fv04_approach import StopChannel, inspect_open, monitored_profile, profile
from fv04_bench import ROOT, TASK, benchmark_inputs, revision, save_json
from fv04_evaluate import checkpoint
from fv04_field_plan import orders
from fv04_station_model import MODERATE, PROFILES
from fv04_supported import NS, read, session
from stage7_contact import local_slope

from lerobot.force_rl.adaptive_ip import AdaptiveIP, AdaptiveIPConfig
from lerobot.force_student.fv04 import CONTRACT, RELATIVE
from lerobot.force_student.fv04_online import ClassicalFeedback
from lerobot.force_student.inference import load_inference
from lerobot.force_student.pilot_data import sha256_file

SUMMARY = "MLP-Summary"
HISTORY = "MLP-History"
TARGETS = {"F1": 3.0, "F2": 5.0}
METHODS = ("fixed", "adaptive", SUMMARY, HISTORY)
CALIBRATE = "calibration"
WEIGHTS = {
    SUMMARY: (100, PROFILES[MODERATE][2]),
    HISTORY: (55, "c94d52470c587ada0a1ff71a182daa9ad64dd0f9ae58c4e63c42e8cc54fd0e2f"),
}
TUNE = "95d6f93d1db58f710046ece4c5141b00f0f29c90190dc25369b2d0211fdae360"
SIMULATED = {"A": 0.55, "B": 1.05}
START = {1: -244.5, 2: -243.25, 3: -246.5}


def allocation():
    path = TASK / "next/evaluation.csv"
    plan = pd.read_csv(path)
    pd.testing.assert_frame_equal(plan, orders()[1])
    if len(plan) != 48 or set(plan.method) != set(METHODS) or set(plan.status) != {"planned_only"}:
        raise ValueError("Changed intended order")
    return plan


def key_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def build(desktop, root, folder, method, slot, target, cycle, *, physical=False, estimated=None):
    if (
        method not in (*METHODS, CALIBRATE)
        or slot not in SIMULATED
        or target not in TARGETS.values()
        or cycle not in START
    ):
        raise ValueError("Unknown attempt, target or model")
    if physical and method != CALIBRATE:
        raise ValueError("No physical comparison without its own locked protocol")
    if method == CALIBRATE and target != 3.0:
        raise ValueError("Initial calibration is separate and restricted to the low target")
    # Inherit the stationary setup only after matching the original Teacher's file fingerprints.
    base, _, w, g, info = profile(desktop, root, folder, teacher_limits=True, model=MODERATE)
    _, info = monitored_profile(g, info)
    w = replace(w, target_n=target)
    g = replace(
        g,
        last_slot_min_ns=5_000_000,
        scoring_sha256=hashlib.sha256(json.dumps(asdict(w), sort_keys=True).encode()).hexdigest(),
    )
    obj = "development_bottle_" + slot
    runtime = replace(base.runtime, object_id=obj, contact_condition_id="supported_bottle_body_" + slot)
    path = root / "aligned_clock/open/tuning.json"
    if sha256_file(path) != TUNE:
        raise ValueError("Changed gain selection")
    tuning = read(path)
    teacher = replace(base.teacher, force_target_N=target)
    student = None
    calibration = None
    if method in WEIGHTS:
        epoch, digest = WEIGHTS[method]
        path, sha = checkpoint(root / "aligned_clock/aligned/open_b", f"{method}_s42", "best")
        if sha != digest:
            raise ValueError("Different approved weights")
        student = replace(base.student, checkpoint=path, checkpoint_sha256=sha)
        agent = load_inference(path, history_contract=CONTRACT)
        if (
            agent.identity["method"] != method
            or agent.identity["epoch"] != epoch
            or agent.identity["training_source"] != MODERATE
            or agent.identity["seed"] != 42
            or agent.identity["normalization"] != RELATIVE
            or agent.identity["sha256"] != digest
        ):
            raise ValueError("Invalid paired checkpoint")
    else:
        if method != CALIBRATE:
            kp, ki = tuning[method]["pair"]
            if (kp, ki) != (2.0, 50.0):
                raise ValueError("Unrecognized tuning")
            teacher = replace(teacher, kp_deg_per_N=kp, ki_deg_per_N_s=ki)
        estimate = None
        if method == "adaptive":
            if estimated is None:
                if physical:
                    raise ValueError("Physical comparison cannot use a simulation slope")
                _, bench_cfg, bench_cal = benchmark_inputs()
                params = AdaptiveIPConfig(
                    "simulation",
                    "paired-fake",
                    tuning["reference"],
                    bench_cal["excitation_deg"],
                    bench_cal["contact_proxy_N"],
                    *bench_cfg["adaptive_multiplier_bounds"],
                    bench_cfg["estimate_expiry_ms"],
                )
                estimate = AdaptiveIP(params, local_slope)
            else:
                estimate = AdaptiveIP.load(estimated, hardware=True, estimate_slope=local_slope)
            calibration = asdict(estimate.config)
        agent = ClassicalFeedback(teacher, estimate)
    cfg = replace(base, runtime=runtime, teacher=teacher, student=student)
    if not physical:
        cfg = replace(cfg, backend="fake", b601=None, sensors={}, dry_run=True, allow_motion=False)
    cfg.validate()
    if (
        cfg.safety != base.safety
        or (cfg.runtime.joint_names != ("gripper",))
        or teacher.contact_force_threshold_N != 0.1
    ):
        raise ValueError("Changed safety or scope")
    info.update(
        profile="bottles_teacher_supported_v1",
        slot=slot,
        condition=runtime.contact_condition_id,
        method=method,
        target_N=target,
        policy=agent.identity,
        teacher=asdict(teacher),
        runtime=asdict(runtime),
        score=asdict(w),
        supported=asdict(g),
        adaptive=calibration,
        tune_sha256=TUNE if method in ("fixed", "adaptive") else None,
        fixture_slope=SIMULATED[slot],
        fixture_contact=-238.5,
        fixture_start=START[cycle],
    )
    return cfg, agent, w, g, info


def one_fake(desktop, root, dest, method, slot, target, cycle=1, estimated=None):
    dest.mkdir(parents=True, exist_ok=False)
    cfg, agent, w, g, info = build(desktop, root, dest, method, slot, target, cycle, estimated=estimated)
    if cfg.backend != "fake" or cfg.allow_motion or cfg.b601 is not None or not cfg.dry_run or cfg.sensors:
        raise ValueError("Only the isolated fixture is allowed")
    save_json(dest / "preflight.json", info)
    result = session(cfg, agent, w, g, info, physical=False)
    if result["physical"]:
        raise ValueError("Unrecognized fixture")
    return result


def scheduled_fake(desktop, root, dest):
    plan = allocation()
    dest.mkdir(parents=True, exist_ok=False)
    code = revision()
    save_json(
        dest / "planned.json",
        {
            "code": code,
            "scope": "in_memory_only",
            "attempts": plan.to_dict("records"),
            "weights": WEIGHTS,
            "targets": TARGETS,
            "slope_assumptions": SIMULATED,
            "gap_start": START,
        },
    )
    files = []
    for line in plan.itertuples():
        if revision() != code:
            raise ValueError("Changed version during the matched experiment")
        run = dest / line.attempt
        v = one_fake(desktop, root, run, line.method, line.object_slot, TARGETS[line.target_slot], line.cycle)
        files.append({"attempt": line.attempt, "receipt": sha256_file(run / "execution.json")})
        print(
            line.attempt,
            line.method,
            line.object_slot,
            line.target_slot,
            v.get("outcome"),
            v["force_pass"],
            flush=True,
        )
        if line.number in (32, 48):
            save_json(
                dest / f"through_{line.number}.json",
                {"plan": sha256_file(dest / "planned.json"), "receipts": files},
            )
    return files


def scope(approval, info, mock, slot, station_id):
    """The 3 N identification session is not a grant for any of the scheduled comparisons."""
    if (
        approval.get("station") != station_id
        or approval.get("slot") != slot
        or approval.get("code") != info["revision"]
        or approval.get("contract_sha256") != key_digest(info)
        or approval.get("profile") != "bottles_teacher_supported_v1"
        or approval.get("purpose") != "independent_response_check"
        or not isinstance(approval.get("authorization_source"), str)
        or not approval["authorization_source"].strip()
        or not isinstance(approval.get("grasp_point"), str)
        or not approval["grasp_point"].strip()
        or approval.get("method") != CALIBRATE
        or approval.get("target_N") != 3.0
        or info["target_N"] != 3.0
        or info["method"] != CALIBRATE
        or info["slot"] != slot
        or info["teacher"]["kp_deg_per_N"] != 2.5
        or info["teacher"]["ki_deg_per_N_s"] != 12
        or info["policy"]["method"] != "fixed_ip"
        or info["adaptive"] is not None
        or mock["physical"]
        or not mock["window_pass"]
        or key_digest(mock["controller"]) != key_digest(info)
        or mock["code"] != info["revision"]
        or mock["identity"]["sha256"] != info["policy"]["sha256"]
        or any(
            approval.get(k) is not True
            for k in (
                "independent_support",
                "hands_clear",
                "stop_ready",
                "stationary_arm",
                "single_attempt",
                "teacher_limits",
                "bottle_body",
                "unloaded_start",
                "intact_and_closed",
                "post_readback",
            )
        )
    ):
        raise ValueError("Mismatched site, attempt, position, target, settings or authority")


def one_calibration(desktop, root, site, slot):
    """Consume only a fresh site approval with the matching isolated bench and disabled readback."""
    d = site / "physical-01"
    if (site / "STOP").exists() or (site / "physical-consumed.json").exists() or d.exists():
        raise ValueError("Attempt already started, stopped, or consumed")
    site = site.resolve()
    approval_bytes = (site / "approval.json").read_bytes()
    approval = json.loads(approval_bytes)
    if approval["station_path"] != site.as_posix():
        raise ValueError("The grant is only valid in its original directory")
    mock_bytes = (site / "isolated-mock/execution.json").read_bytes()
    mock = json.loads(mock_bytes)
    cfg, agent, w, g, info = build(desktop, root, d, CALIBRATE, slot, 3.0, 1, physical=True)
    scope(approval, info, mock, slot, site.name)
    passive_bytes = (site / "open-passive.json").read_bytes()
    pre = json.loads(passive_bytes)
    problems = inspect_open(pre, info)
    if (
        problems
        or not 0 < time.perf_counter_ns() - pre["raw_force"][-1]["arrival_timestamp_ns"] < 30 * NS
        or (site / "STOP").exists()
    ):
        raise ValueError(f"Unverified or stale passive measurement: {problems}")
    d.mkdir(exist_ok=False)
    save_json(d / "preflight.json", info)
    with (site / "physical-consumed.json").open("x", encoding="utf8") as stream:
        json.dump(
            {
                "authority_id": approval["authority_id"],
                "approval": hashlib.sha256(approval_bytes).hexdigest(),
                "passive": hashlib.sha256(passive_bytes).hexdigest(),
                "mock": hashlib.sha256(mock_bytes).hexdigest(),
                "contract": sha256_file(d / "preflight.json"),
                "target": w.target_n,
                "session": d.name,
                "purpose": "independent_response_check",
            },
            stream,
        )
    if (site / "STOP").exists():
        raise RuntimeError("Site stop requested")
    return session(cfg, agent, w, g, info, physical=True, live=StopChannel(site / "STOP"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["schedule-fake", "calibration-fake", "single-calibration"])
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--desktop", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--slot", choices=list(SIMULATED))
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.mode == "schedule-fake":
        if args.slot:
            p.error("The registered simulation covers both fixtures")
        scheduled_fake(args.desktop, args.root, args.out)
        return
    if not args.slot:
        p.error("One bottle position must be identified")
    if args.mode == "calibration-fake":
        result = one_fake(args.desktop, args.root, args.out / "isolated-mock", CALIBRATE, args.slot, 3.0)
    else:
        result = one_calibration(args.desktop, args.root, args.out, args.slot)
    if not result["window_pass"]:
        raise SystemExit(1)
