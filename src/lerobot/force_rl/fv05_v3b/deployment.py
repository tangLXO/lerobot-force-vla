"""One offline candidate, strict CPU reload, packet checks and no device access."""

from __future__ import annotations

import gc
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
from lerobot.force_student.fv05_online_v3b import JointDeployment
from lerobot.force_student.task_condition import FeedbackAction
from lerobot.robots.rebot_b601_follower.control_protocol import B601JointCommandProfile, encode_position

from .common import LEVELS, S0, STUDY, archive, bound, fingerprint, original, paths, read, save, sha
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
    if (
        state["study"] != STUDY
        or state.get("evidence", "physical") != "physical"
        or state["steps"] <= 0
        or level not in LEVELS
        or state["parent"] != parent
        or not state["train_uids"]
        or hashes["manifest"] != sha(out / "manifest.json")
        or hashes["labels"] != sha(out / "scores.npz")
        or hashes["config"] != fingerprint(state["config"])
    ):
        raise ValueError("Training snapshot has different approved inputs")
    net = architecture(c, state["history"], state["config"].get("local", False))
    net.load_state_dict(state["network"], strict=True)
    deploy = net.deploy(level)
    changes = parameter_delta(c.base.state_dict(), deploy)
    if not all(delta > 0 for delta in changes.values()):
        raise ValueError("Missing original layer update")
    origin = {
        "study": STUDY,
        "source": "fv05_v3b_joint",
        "parent": parent,
        "s0": S0,
        "evidence": "physical_replay",
        "training_uids": state["train_uids"],
        "epoch": state["epoch"],
        "updates": state["steps"],
        "seed": state["config"]["seed"],
        "q": level,
        "hashes": hashes,
        "research_only": True,
        "training_state_sha256": sha(state_path),
        "history": state["history"],
    }
    document = {
        "model": deploy.state_dict(),
        "specification": specification(deploy.method, deploy.normalization),
        "provenance": origin,
    }
    destination.mkdir(parents=True, exist_ok=True)
    file = destination / "candidate.pt"
    if file.exists():
        prior = load_state(file)
        if (
            prior["provenance"] != origin
            or prior["specification"] != document["specification"]
            or any(not torch.equal(v, prior["model"][k]) for k, v in document["model"].items())
        ):
            raise FileExistsError("An immutable candidate is already present. Use a different run ID.")
    else:
        atomic_checkpoint(file, document)
    record = {
        "file": file.name,
        "sha256": sha(file),
        "training_state": state_path.relative_to(destination).as_posix(),
        "origin": origin,
        "layers_vs_s0": changes,
        "params": sum(p.numel() for p in deploy.parameters()),
        "enabled": int(deploy.gate.sum()),
        "uncommitted_no_device": True,
    }
    save(destination / "candidate.json", record)
    return record


def proposal(inputs, delta, goal):
    """Translate a signed action to the same absolute target used by Owner."""
    angle = FeedbackAction(delta).absolute_target(inputs.q_prev_sent_deg, 1)
    return TeacherProposal(
        0,
        ControlPhase.FORCE_TRACK,
        ControlPhase.FORCE_TRACK,
        inputs,
        True,
        goal,
        0,
        goal - inputs.force.mean_N,
        0.0,
        0.0,
        delta,
        delta / inputs.dt_control_s,
        angle,
        tracking_tag="student",
        teacher_feedback_active=False,
        delta_student_deg=delta,
    )


def encode(inputs, delta, goal, profile, mapping, safety):
    """Real direction, safety intersection and FORCE_POS packet. No transport is constructed."""
    decision = safety.apply(inputs, proposal(inputs, delta, goal))
    if decision.needs_fault_disposition or decision.q_after_safety_deg is None:
        raise ValueError(f"Rejected command: {decision.fault_reason}")
    frame = encode_position(7, decision.q_after_safety_deg, inputs.q_measured_deg, profile, mapping)
    return frame.packet, decision.safety_override


def observation(r):
    """Rebuild one measured input without reading a device."""
    if r["close_sign"] != 1:
        raise ValueError("Unexpected closure convention")
    return ControlInputs(
        r["decision_anchor_ns"],
        r["dt_control_s"],
        r["q_measured_deg"],
        r["q_prev_sent_deg"],
        ForceObservation(
            r["force_left_N"],
            r["force_right_N"],
            r["force_timestamp_ns"],
            r["force_arrival_timestamp_ns"],
            r["force_sequence"],
            r["force_valid"],
        ),
        r["joint_receive_timestamp_ns"],
        r["joint_receive_sequence"],
        r["feedback_valid"],
    )


def check_invalid(actor, x, inputs, guard, profile, mapping):
    """Exercise invalid observations, both command signs and extreme proposals."""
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
        ("future", replace(inputs.force, arrival_timestamp_ns=inputs.now_ns + 1)),
        ("stale", replace(inputs.force, timestamp_ns=inputs.now_ns - 100_000_000)),
        ("left_limit", replace(inputs.force, left_N=guard.hard_force_limit_left_N)),
        ("right_limit", replace(inputs.force, right_N=guard.hard_force_limit_right_N)),
        ("invalid_force", replace(inputs.force, is_valid=False)),
    ):
        safety = SafetySupervisor(guard, 1)
        if not safety.check_inputs(replace(inputs, force=invalid)):
            raise ValueError(f"Unprotected invalid sample: {key}")
        checks.append(key)
    for sign in (-1, 1):
        frame, _ = encode(inputs, sign * 0.1, 2.0, profile, mapping, SafetySupervisor(guard, 1))
        opposite, _ = encode(inputs, -sign * 0.1, 2.0, profile, mapping, SafetySupervisor(guard, 1))
        if (
            frame == opposite
            or sign * (proposal(inputs, sign * 0.1, 2.0).q_candidate_deg - inputs.q_prev_sent_deg) <= 0
        ):
            raise ValueError("Wrong signed action")
        packet, _ = encode(inputs, sign * 1000.0, 2.0, profile, mapping, SafetySupervisor(guard, 1))
        if not packet:
            raise ValueError("No packet at the command boundary")
    return checks + ["positive_close", "negative_open", "extreme_limits"]


def percentiles(values):
    """Summarize measured latency including the single worst tick."""
    percent = np.percentile(values, [50, 95, 99, 100])
    return dict(zip(("p50", "p95", "p99", "max"), map(float, percent), strict=True))


@torch.inference_mode()
def wire_replay(net, actor, level, rows, tolerance, *, indices=None, trace_times=None):
    """Wall-clock from reconstruction of a real causal feature vector through command bytes.

    Read/parse and recorded history assembly are outside the timer; no USB transmission occurs.
    Cover initial, resumed, late and legacy B23 records, with independent warmup per grasp.
    """
    durations, mismatch, clipped, count, worst = [], 0, 0, 0, 0.0
    tests, overruns = [], []
    for index in (0, 4, 6, 38, 39, 56, 81, 94, 103) if indices is None else indices:
        r = rows[index]
        base, trace = source_files(r)
        setup = read(trace.parent / "preflight.json")
        physical = read(trace.parent / "execution.json")
        if physical["controller"] != setup:
            raise ValueError("Changed original FORCE_POS profile")
        regs = read(base / "post-stop.json")["mapping"]["registers"]
        by_id = {v["register_id"]: v["value"] for v in regs if v["name"] == "gripper"}
        mapping = tuple(by_id[i] for i in (21, 22, 23))
        guard = SafetyConfig(**setup["safety"])
        profile = B601JointCommandProfile(**setup["gripper_profile"])
        if profile.mode != "force_pos":
            raise ValueError("Wrong position protocol")
        a, b = SafetySupervisor(guard, 1), SafetySupervisor(guard, 1)
        raw = read_force(trace, r["uid"])
        for k, (row, batch) in enumerate(histories(trace, r["uid"], raw)):
            inputs = observation(row)
            goal = row["force_target_effective_N"]
            if trace_times is not None:
                gc_before = tuple(item["collections"] for item in gc.get_stats())
                work = time.thread_time_ns()
            start = time.perf_counter_ns()
            x = JointDeployment.single_features(batch)
            encoded = time.perf_counter_ns()
            y = float(actor.predict(x)[0])
            predicted = time.perf_counter_ns()
            packet, clipped_now = encode(inputs, y, goal, profile, mapping, a)
            end = time.perf_counter_ns()
            if trace_times is not None:
                cpu = time.thread_time_ns() - work
                delta_gc = tuple(
                    item["collections"] - n for item, n in zip(gc.get_stats(), gc_before, strict=True)
                )
                trace_times.append(
                    (
                        index,
                        row["tick_id"],
                        int(k >= 32),
                        encoded - start,
                        predicted - encoded,
                        end - predicted,
                        end - start,
                        cpu,
                        *delta_gc,
                    )
                )
            if k >= 32:
                durations.append((encoded - start, predicted - encoded, end - predicted, end - start))
                if end - start > 20_000_000:
                    overruns.append({"uid": r["uid"], "tick": row["tick_id"], "durations_ns": durations[-1]})
            reference = features(batch)
            if x.tobytes() != reference.tobytes():
                columns = np.flatnonzero(x.view("i4")[0] != reference.view("i4")[0])
                raise ValueError(
                    f"Owner and offline features differ at {index=} tick {row['tick_id']} {columns=}"
                )
            full = float(net(torch.from_numpy(x), level)[0])
            old, _ = encode(inputs, full, goal, profile, mapping, b)
            worst = max(worst, abs(full - y))
            mismatch += int(packet != old)
            clipped += int(clipped_now)
            count += 1
            if not tests:
                tests = check_invalid(actor, x, inputs, guard, profile, mapping)
    ms = np.asarray(durations) * 1e-6
    return {
        "n": count,
        "mismatch": mismatch,
        "max_abs_deg": worst,
        "safety_overrides": clipped,
        "ok": count > 0 and not mismatch and worst <= tolerance,
        "invalid_and_sign_checks": tests,
        "wall_ms": {
            k: percentiles(ms[:, i]) for i, k in enumerate(("feature", "model", "safety_encode", "total"))
        },
        "timing_n": len(ms),
        "over20ms": int((ms[:, 3] > 20.0).sum()),
        "overruns": overruns,
        "encoder": JointDeployment.single_features.__name__,
        "device_io": False,
    }


def verify(cfg, destination=None):
    """Run from a clean interpreter. Never silently switch or overwrite a live policy."""
    torch.set_num_threads(1)
    out = paths(cfg)[-1] if destination is None else destination
    record = read(out / "candidate.json")
    path = bound(out / record["file"], record["sha256"])
    snapshot = bound(out / record["training_state"], record["origin"]["training_state_sha256"])
    state = load_state(snapshot)
    c = Corpus.load(cfg)
    if "update_evidence" in state:
        from .continual import memory

        bound(out / "new_experience.json", state["update_evidence"])
        c = memory(cfg, out, c, state)
        c.set_scales(state["scales"])
    net = restore(c, state["config"], state)[0].eval()
    policy, _, origin = load_policy(path)
    base_dir = paths(cfg)[-1]
    expected = {
        "manifest": sha(base_dir / "manifest.json"),
        "labels": sha(base_dir / "scores.npz"),
        "config": fingerprint(state["config"]),
    }
    if (
        origin != record["origin"]
        or origin["study"] != STUDY
        or origin["s0"] != S0
        or state["hashes"] != origin["hashes"]
        or state["train_uids"] != origin["training_uids"]
        or state["hashes"] != expected
        or state["train_uids"] != [r["uid"] for r in c.top if r["split"] == "train"]
        or state["parent"] != origin["parent"]
        or state.get("evidence", "physical") != "physical"
        or (state["parent"] != S0 and "update_evidence" not in state)
        or origin["evidence"] != "physical_replay"
        or (state["steps"], state["epoch"]) != (origin["updates"], origin["epoch"])
        or sha(original(cfg)[0]) != S0
        or len(list(policy.parameters())) != 6
        or sum(p.numel() for p in policy.parameters()) != 26881
    ):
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
            checksum = hashlib.sha256(
                b"".join(t.numpy().tobytes() for t in folded.state_dict().values())
            ).hexdigest()
            if q in orders:
                if orders[q] != checksum:
                    raise ValueError("Export order changed the deployed tensors")
                continue
            orders[q] = checksum
            worst = 0.0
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
    result = {
        "sha256": sha(path),
        "cpu_pid": os.getpid(),
        "q": level,
        "tolerance_deg": tolerance,
        "ok": receipt["ok"] and all(r["max_abs_deg"] <= tolerance for r in tests),
        "resume": recovered,
        "latency_overruns": receipt["over20ms"],
        "folded_state_order_independent": True,
        "folds": tests,
        "wire": receipt,
    }
    save(out / "reload.json", result)
    if not result["ok"]:
        raise ValueError("CPU replay changed one or more commands")
    return result


def full_replay(cfg, out):
    """Replay every original decision with a per-grasp checkpoint and no device handles."""
    from .continual import verified_parent

    record, state, actor = verified_parent(cfg, out)
    c = Corpus.load(cfg)
    net = restore(c, state["config"], state)[0].eval()
    stamp = fingerprint(
        [
            record["sha256"],
            sha(Path(__file__)),
            sha(Path(__file__).parents[2] / "force_student" / "fv05_online_v3b.py"),
        ]
    )
    root = out / "timings" / stamp[:12]
    level = record["origin"]["q"]
    blocks = []
    reports = []
    for index, r in enumerate(c.top):
        path = root / f"{index:03}.npz"
        receipt = path.with_suffix(".json")
        if path.exists() and receipt.exists():
            item = read(receipt)
            if item["stamp"] != stamp or item["uid"] != r["uid"]:
                raise ValueError("Wrong replay UID or code revision")
            with np.load(bound(path, item["hash"]), allow_pickle=False) as data:
                measured = data["timing"]
            result = item["wire"]
        else:
            times = []
            result = wire_replay(
                net, actor, level, c.top, cfg["float_tolerance_deg"], indices=(index,), trace_times=times
            )
            measured = np.asarray(times, dtype=np.int64)
            archive(path, timing=measured)
            save(receipt, {"stamp": stamp, "uid": r["uid"], "wire": result, "hash": sha(path)})
        if len(measured) != r["accepted"] or not result["ok"]:
            raise ValueError(f"Divergence in {r['uid']}")
        blocks.append(measured)
        reports.append(result)
        if index % 10 == 0 or index + 1 == len(c.top):
            print(f"Encoded {index + 1}/{len(c.top)} grasps", flush=True)
    times = np.concatenate(blocks)
    keep = times[:, 2] > 0
    warmed = times[keep]
    misses = warmed[warmed[:, 6] > 20_000_000]
    names = [
        "grasp",
        "tick",
        "warmed",
        "feature_ns",
        "model_ns",
        "safety_encode_ns",
        "wall_ns",
        "thread_ns",
        "gc0",
        "gc1",
        "gc2",
    ]
    prior = read(out / "reload.json")["wire"]["overruns"]
    by_uid = {r["uid"]: i for i, r in enumerate(c.top)}
    repeats = []
    for item in prior:
        t = times[(times[:, 0] == by_uid[item["uid"]]) & (times[:, 1] == item["tick"])]
        if len(t) != 1:
            raise ValueError("Missing previously slow tick")
        repeats.append({**item, "repeat_ns": dict(zip(names, t[0].tolist(), strict=True))})
    output = {
        "stamp": stamp,
        "sha256": record["sha256"],
        "n": len(times),
        "warmed": len(warmed),
        "wire_mismatch": sum(r["mismatch"] for r in reports),
        "max_abs_deg": max(r["max_abs_deg"] for r in reports),
        "safety_overrides": sum(r["safety_overrides"] for r in reports),
        "timing_columns": names,
        "device_io": False,
        "warmup_per_grasp": 32,
        "over20ms": len(misses),
        "prior_overruns": repeats,
        "gc_on_slow_ticks": int((misses[:, 8:].sum(1) > 0).sum()),
        "thread_clock_resolution": time.get_clock_info("thread_time").resolution,
        "wall_ms": {
            k: percentiles(warmed[:, i] * 1e-6)
            for i, k in enumerate(("feature", "model", "safety_encode", "total"), 3)
        },
        "misses": [dict(zip(names, row, strict=True)) for row in misses.tolist()],
    }
    save(out / "all_ticks.json", output)
    return {k: v for k, v in output.items() if k != "misses"}
