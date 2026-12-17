"""One offline candidate, strict CPU reload, packet checks and no device access."""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from lerobot.force_control.config import SafetyConfig
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.types import ControlInputs, ControlPhase, ForceObservation, TeacherProposal
from lerobot.force_student.fv04 import features, load_policy, specification
from lerobot.force_student.fv05_live import live_features
from lerobot.force_student.task_condition import FeedbackAction
from lerobot.robots.rebot_b601_follower.control_protocol import B601JointCommandProfile, encode_position

from .common import LEVELS, S0, STUDY, bound, fingerprint, original, paths, read, save, sha
from .data import histories, read_force, source_files
from .learning import (
    Corpus,
    architecture,
    atomic_checkpoint,
    load_state,
    parameter_delta,
    replay_resume,
    restore,
)


def export(cfg: dict, c: Corpus, state_path: Path, level: float, destination: Path, *, parent=S0):
    """A deployment copy is not a grant, a live pointer, or a trainer checkpoint."""
    state = load_state(state_path)
    hashes = state["hashes"]
    out = paths(cfg)[-1]
    if (state["study"] != STUDY or state.get("evidence","physical") != "physical"
            or state["steps"] <= 0 or level not in LEVELS
            or state["parent"] != parent or not state["train_uids"]
            or hashes["manifest"] != sha(out/"manifest.json") or hashes["labels"] != sha(out/"scores.npz")
            or hashes["config"] != fingerprint(state["config"])):
        raise ValueError("Training snapshot has different approved inputs")
    net = architecture(c, state["history"], state["config"].get("local",False))
    net.load_state_dict(state["network"], strict=True)
    deploy = net.deploy(level)
    changes = parameter_delta(c.base.state_dict(), deploy)
    if not all(delta > 0 for delta in changes.values()):
        raise ValueError("Missing original layer update")
    origin = {"study": STUDY, "source": "fv05_v3b_joint", "parent": parent, "s0": S0, "evidence": "physical_replay",
                  "training_uids": state["train_uids"], "epoch": state["epoch"], "updates": state["steps"],
                  "seed": state["config"]["seed"], "q": level, "hashes": hashes, "research_only": True,
                  "training_state_sha256": sha(state_path), "history": state["history"]}
    document = {"model": deploy.state_dict(), "specification": specification(deploy.method, deploy.normalization),
                    "provenance": origin}
    destination.mkdir(parents=True, exist_ok=True)
    file = destination/"candidate.pt"
    if file.exists():
        prior = load_state(file)
        if (prior["provenance"] != origin or prior["specification"] != document["specification"]
                or any(not torch.equal(v, prior["model"][k]) for k,v in document["model"].items())):
            raise FileExistsError("An immutable candidate is already present. Use a different run ID.")
    else:
        atomic_checkpoint(file, document)
    record = {"file": file.name, "sha256": sha(file), "training_state": state_path.relative_to(destination).as_posix(),
                  "origin": origin, "layers_vs_s0": changes, "params": sum(p.numel() for p in deploy.parameters()),
                  "enabled": int(deploy.gate.sum()), "uncommitted_no_device": True}
    save(destination/"candidate.json", record)
    return record


def proposal(inputs, delta, goal):
    angle = FeedbackAction(delta).absolute_target(inputs.q_prev_sent_deg, 1)
    return TeacherProposal(
        0, ControlPhase.FORCE_TRACK, ControlPhase.FORCE_TRACK, inputs, True, goal, 0,
        goal - inputs.force.mean_N, 0., 0., delta, delta / inputs.dt_control_s, angle,
        tracking_tag="student", teacher_feedback_active=False, delta_student_deg=delta,
    )


def encode(inputs, delta, goal, profile, mapping, safety):
    """Real direction, safety intersection and FORCE_POS packet. No transport is constructed."""
    decision = safety.apply(inputs, proposal(inputs, delta, goal))
    if decision.needs_fault_disposition or decision.q_after_safety_deg is None:
        raise ValueError(f"Rejected command: {decision.fault_reason}")
    frame = encode_position(7, decision.q_after_safety_deg, inputs.q_measured_deg, profile, mapping)
    return frame.packet, decision.safety_override


def observation(r):
    if r["close_sign"] != 1:
        raise ValueError("Unexpected closure convention")
    return ControlInputs(
        r["decision_anchor_ns"], r["dt_control_s"], r["q_measured_deg"], r["q_prev_sent_deg"],
        ForceObservation(r["force_left_N"], r["force_right_N"], r["force_timestamp_ns"],
                         r["force_arrival_timestamp_ns"], r["force_sequence"], r["force_valid"]),
        r["joint_receive_timestamp_ns"], r["joint_receive_sequence"], r["feedback_valid"],
    )


def check_invalid(actor, x, inputs, guard, profile, mapping):
    checks = []
    for key in ("short", "nan"):
        bad = x[:, :-1] if key == "short" else np.full_like(x, np.nan)
        try:
            actor.predict(bad)
        except ValueError:
            checks.append(key)
        else:
            raise ValueError(f"Invalid feedback accepted: {key}")
    for key, invalid in (
        ("future", replace(inputs.force, arrival_timestamp_ns=inputs.now_ns+1)),
        ("stale", replace(inputs.force, timestamp_ns=inputs.now_ns-100_000_000)),
        ("left_limit", replace(inputs.force, left_N=guard.hard_force_limit_left_N)),
        ("right_limit", replace(inputs.force, right_N=guard.hard_force_limit_right_N)),
        ("invalid_force", replace(inputs.force, is_valid=False)),
    ):
        safety = SafetySupervisor(guard, 1)
        if not safety.check_inputs(replace(inputs, force=invalid)):
            raise ValueError(f"Unprotected invalid sample: {key}")
        checks.append(key)
    for sign in (-1,1):
        frame, _ = encode(inputs, sign * 0.1, 2., profile, mapping, SafetySupervisor(guard, 1))
        opposite, _ = encode(inputs, -sign * 0.1, 2., profile, mapping, SafetySupervisor(guard, 1))
        if frame == opposite or sign * (proposal(inputs, sign*.1, 2.).q_candidate_deg-inputs.q_prev_sent_deg) <= 0:
            raise ValueError("Wrong signed action")
        packet, _ = encode(inputs, sign * 1000., 2., profile, mapping, SafetySupervisor(guard, 1))
        if not packet:
            raise ValueError("No packet at the command boundary")
    return checks + ["positive_close", "negative_open", "extreme_limits"]


def percentiles(values):
    percent = np.percentile(values, [50,95,99,100])
    return dict(zip(("p50","p95","p99","max"), map(float,percent), strict=True))


@torch.inference_mode()
def wire_replay(net, actor, level, rows, tolerance):
    """Wall-clock from reconstruction of a real causal feature vector through command bytes.

    Read/parse and recorded history assembly are outside the timer; no USB transmission occurs.
    Cover initial, resumed, late and legacy B23 records, with independent warmup per grasp.
    """
    durations, mismatch, clipped, count, worst = [], 0, 0, 0, 0.
    tests = []
    for index in (0, 4, 6, 38, 39, 56, 81, 94, 103):
        r = rows[index]
        base, trace = source_files(r)
        setup = read(trace.parent/"preflight.json")
        physical = read(trace.parent/"execution.json")
        if physical["controller"] != setup:
            raise ValueError("Changed original FORCE_POS profile")
        regs = read(base/"post-stop.json")["mapping"]["registers"]
        by_id = {v["register_id"]:v["value"] for v in regs if v["name"]=="gripper"}
        mapping = tuple(by_id[i] for i in (21,22,23))
        guard = SafetyConfig(**setup["safety"])
        profile = B601JointCommandProfile(**setup["gripper_profile"])
        if profile.mode != "force_pos":
            raise ValueError("Wrong position protocol")
        a, b = SafetySupervisor(guard, 1), SafetySupervisor(guard, 1)
        raw = read_force(trace, r["uid"])
        for k,(row, batch) in enumerate(histories(trace, r["uid"], raw)):
            inputs = observation(row)
            goal = row["force_target_effective_N"]
            start = time.perf_counter_ns()
            x = features(batch)
            encoded = time.perf_counter_ns()
            y = float(actor.predict(x)[0])
            predicted = time.perf_counter_ns()
            packet, clipped_now = encode(inputs, y, goal, profile, mapping, a)
            end = time.perf_counter_ns()
            if k >= 32:
                durations.append((encoded-start, predicted-encoded, end-predicted, end-start))
            if not np.array_equal(x, live_features(batch)):
                raise ValueError("Owner and offline features differ")
            full = float(net(torch.from_numpy(x), level)[0])
            old, _ = encode(inputs, full, goal, profile, mapping, b)
            worst = max(worst, abs(full-y))
            mismatch += int(packet != old)
            clipped += int(clipped_now)
            count += 1
            if not tests:
                tests = check_invalid(actor, x, inputs, guard, profile, mapping)
    ms = np.asarray(durations)*1e-6
    return {"n": count, "mismatch": mismatch, "max_abs_deg": worst, "safety_overrides": clipped,
                "ok": count>0 and not mismatch and worst <= tolerance, "invalid_and_sign_checks": tests,
                "wall_ms": {k:percentiles(ms[:,i]) for i,k in enumerate(("feature","model","safety_encode","total"))},
                "timing_n": len(ms), "over20ms": int((ms[:,3]>20.).sum()), "device_io": False}


def verify(cfg, destination=None):
    """Run from a clean interpreter. Never silently switch or overwrite a live policy."""
    torch.set_num_threads(1)
    out = paths(cfg)[-1] if destination is None else destination
    record = read(out/"candidate.json")
    path = bound(out/record["file"], record["sha256"])
    snapshot = bound(out/record["training_state"], record["origin"]["training_state_sha256"])
    state = load_state(snapshot)
    c = Corpus.load(cfg)
    if "update_evidence" in state:
        from .continual import memory
        bound(out/"new_experience.json",state["update_evidence"])
        c = memory(cfg,out,c)
        c.set_scales(state["scales"])
    net = restore(c, state["config"], state)[0].eval()
    policy, _, origin = load_policy(path)
    if (origin != record["origin"] or origin["study"] != STUDY or origin["s0"] != S0
            or state["hashes"] != origin["hashes"] or state["train_uids"] != origin["training_uids"]
            or sha(original(cfg)[0]) != S0 or len(list(policy.parameters())) != 6
            or sum(p.numel() for p in policy.parameters()) != 26881):
        raise ValueError("Mismatched inference artifact")
    level = origin["q"]
    recovered = replay_resume(c, state["config"], snapshot)
    tests = []
    orders = {}
    with torch.inference_mode():
        if not net.c.count_nonzero():
            raise ValueError("No condition learning")
        for q in [*LEVELS, *reversed(LEVELS)]:
            folded = net.deploy(q)
            checksum = hashlib.sha256(folded.action[2].bias.numpy().tobytes()).hexdigest()
            if q in orders:
                if orders[q] != checksum:
                    raise ValueError("Export order changed folded bias")
                continue
            orders[q] = checksum
            worst = 0.
            for x in c.x.split(4096):
                delta = net(x, q) - folded(x)
                worst = max(worst, float(delta.abs().max()))
            tests.append({"q": q, "n": len(c.x), "max_abs_deg": worst})
            if q == level:
                for key, v in folded.state_dict().items():
                    if not torch.equal(v, policy.state_dict()[key]):
                        raise ValueError(f"Loaded inference state differs in {key}")
    tolerance = cfg["float_tolerance_deg"]
    receipt = wire_replay(net, policy, level, c.top, tolerance)
    result = {"sha256": sha(path), "cpu_pid": os.getpid(), "q": level, "tolerance_deg": tolerance,
                  "ok": receipt["ok"] and all(r["max_abs_deg"] <= tolerance for r in tests),
                  "resume": recovered, "folds": tests, "wire": receipt}
    save(out/"reload.json", result)
    if not result["ok"]:
        raise ValueError("CPU replay changed one or more commands")
    return result
