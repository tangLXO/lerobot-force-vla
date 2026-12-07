"""One changing dual-camera clip, alternating scheduling policies on a single warm school VLA service."""

import argparse
import bisect
import contextlib
import json
from collections import Counter
from pathlib import Path

import av
import grpc
import numpy as np
import torch

from lerobot.force_control.async_plan import PERIOD_NS, AsyncExecution, Attempt, Observation
from lerobot.force_control.local_arm_plan import LocalArmTracker
from lerobot.force_student.pilot_data import load_pilot_data

from ..stage7.brain_service import CAMERAS, CLOCK, FINISH, METHOD, OPTIONS, BrainService, ScriptedBrain
from ..stage7.local_b2 import DEFAULT_FOLDER, FrozenB2, _recorded_contexts
from ..stage7.local_runtime import ticks
from ..stage7.school_probe import CORPUS, ROOT, percentiles, school_channel, wait_ready
from ..stage7.transport import AsyncBrainLink, Request, query
from .continuous import VALID_PLAN_RESULTS, ContinuousChunks, commit_local_arm, valid_arm_rows
from .continuous_replay import OUT, episode, feedback_for

REMOTE = "work/force-vla/runs/b601-stage8-engineering/continuous"
START, STOP = 340, 675


def clip():
    entry, frames, limits = episode("7816e7b8")
    root = CORPUS / Path(entry["root"]).relative_to("outputs")
    images = [{} for _ in range(STOP - START)]
    for camera in CAMERAS:
        with av.open(str(root / entry["videos"][camera][0])) as movie:
            for i, frame in enumerate(movie.decode(movie.streams.video[0])):
                if i >= STOP:
                    break
                if i >= START:
                    if abs(float(frame.time) - i / 50) > 1e-5:
                        raise ValueError("Unexpected image clock")
                    pixels = frame.to_ndarray(format="rgb24")
                    pixels.flags.writeable = False
                    images[i - START][camera] = pixels
    if any(set(pair) != set(CAMERAS) for pair in images):
        raise ValueError("Incomplete dual-camera clip")
    (ep,) = [e for e in load_pilot_data(ROOT) if e.run_uid == entry["run_uid"]]
    contexts = {
        r.frame_index: (ctx, boundary)
        for r, ctx, boundary in _recorded_contexts(ep)
        if START <= r.frame_index < STOP
    }
    return entry, frames[START:STOP], limits, images, contexts


def continuous_pass(ch, auth, backend, data, method, repeat):
    entry, frames, limits, images, contexts = data
    scope = Attempt(entry["task"], 1, f"clip-{method}-{repeat}", 1, entry["object_id"])
    local = FrozenB2(DEFAULT_FOLDER)
    queue = AsyncExecution(scope, grant_age_ns=limits.command_ttl_ns, release_age_ns=limits.command_ttl_ns)
    tracker = LocalArmTracker(
        queue,
        limits.arm_profiles,
        feedback_age_ns=round(limits.safety.joint_feedback_max_age_ms * 1e6),
        decision_age_ns=round(limits.safety.decision_max_age_ms * 1e6),
        ttl_ns=limits.command_ttl_ns,
    )
    planner = ContinuousChunks(method, scope)
    link = AsyncBrainLink(ch, dict(auth)["b601-auth"], backend, timeout_s=2.0, workers=1)
    origin = CLOCK() + 80_000_000
    offset = origin - 5_000_000 - frames[0]["decision_anchor_ns"]
    stamps = [f["decision_anchor_ns"] + offset for f in frames]
    events, samples, switches, packets = [], [], [], []
    seq = 0
    end_of_received = 0
    last_submit = stopped = last_pred_frame = None

    def accept(delivery, now, after_clip=False):
        nonlocal end_of_received, stopped
        source = delivery.source
        error = delivery.error
        arm = None
        if not error:
            try:
                arm = delivery.chunk().arm
            except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
                error = "invalid_brain_reply_" + type(exc).__name__
        if error:
            disposition = "after_clip" if after_clip else planner.link_error(source)
            if disposition == "link_failed":
                if stopped is None:
                    stopped = {
                        "reason": "link_" + error,
                        "frame": None,
                        "source_ns": source.captured_ns,
                        "sequence": source.sequence,
                        "consumed_ns": now,
                    }
                queue.invalidate()
            events.append(
                {
                    "sequence": source.sequence,
                    "source_ns": source.captured_ns,
                    "link_error": error,
                    "disposition": disposition,
                    "consumed_ns": now,
                    "after_clip": after_clip,
                }
            )
            return
        age = (now - source.captured_ns) / 1e6
        if after_clip:
            verdict = "after_clip" if valid_arm_rows(arm.arm_deg) else "invalid_plan_after_clip"
        else:
            verdict = planner.delivery(arm, now, request_source=source)
        if verdict == "staged":
            end_of_received = max(end_of_received, arm.plan_start_ns + len(arm.arm_deg) * PERIOD_NS)
        array_index = None
        if verdict in VALID_PLAN_RESULTS or verdict == "after_clip":
            array_index = len(packets)
            packets.append(arm.arm_deg)
        events.append(
            {
                "sequence": source.sequence,
                "source_ns": source.captured_ns,
                "received_ns": delivery.timing["received_ns"],
                "consumed_ns": now,
                "source_frame": bisect.bisect_right(stamps, source.captured_ns) - 1 + START,
                "age_ms": age,
                "rpc_ms": delivery.timing["rpc_ms"],
                "forward_ms": delivery.timing["infer_ms"],
                "packet": verdict,
                "array_index": array_index,
                "after_clip": after_clip,
                "model_intent_present": delivery.response.get("intent") is not None,
            }
        )

    try:
        for slot, deadline, missed in ticks(origin, len(frames)):
            start = CLOCK()
            i = max(0, bisect.bisect_right(stamps, start) - 1)
            f = frames[i]
            fb = feedback_for(f, offset, limits)
            for delivery in link.drain():
                accept(delivery, CLOCK())
            now = CLOCK()
            if planner.wants_observation(now) and stamps[i] > planner.last_capture:
                source = Observation(scope, seq, stamps[i], tuple(f["state_deg"][:6]))
                request = Request(source, f["state_deg"][-1], images[i], entry["task"])
                if link.offer(request):
                    queue.observe(source, now)
                    planner.sent(source, now)
                    seq += 1
            selection, jump = planner.advance(now, fb, tracker, queue.offer_arm)
            if selection == "installed":
                switches.append({"slot": slot, "jump_deg": jump})
            current = planner.active is not None and planner.active.slot(now) is not None
            cmd, reason = tracker.propose(now, fb)
            wire_jump = None
            submitted = False
            checked_ns = submit_ns = None
            if stopped is None and cmd is not None:
                checked_ns = CLOCK()
                disposition = commit_local_arm(tracker, cmd, fb, scheduled_ns=deadline, submit_ns=checked_ns)
                if disposition == "submitted":
                    submit_ns = checked_ns
                    submitted = True
                    if last_submit:
                        wire_jump = max(abs(a - b) for a, b in zip(cmd.positions, last_submit, strict=True))
                    last_submit = cmd.positions
                else:
                    stopped = {
                        "slot": slot,
                        "frame": i + START,
                        "reason": disposition,
                        "check_ns": checked_ns,
                        "scheduled_ns": deadline,
                    }
            elif stopped is None and planner.active is not None:
                stopped = {"slot": slot, "frame": i + START, "reason": reason}
            # This shadow uses earlier successful Teacher writes. After an arm stop it still measures
            # the scheduler and local compute, without producing further ordinary arm/gripper submissions.
            ctx, boundary = contexts[i + START]
            prediction = None
            if last_pred_frame != i:
                if boundary:
                    local.reset()
                local.observe(ctx)
                if ctx.phase == "force_feedback":
                    prediction = local.predict(ctx).delta_close_deg
                last_pred_frame = i
            ended = CLOCK()
            samples.append(
                {
                    "slot": slot,
                    "frame": i + START,
                    "start_ns": start,
                    "end_ns": ended,
                    "missed": missed,
                    "raw_available": now < end_of_received,
                    "selected_slot": current,
                    "selection": selection,
                    "scheduled_ns": deadline,
                    "submit_check_ns": checked_ns,
                    "submit_ns": submit_ns,
                    "candidate_source_ns": cmd.slot.source.captured_ns if cmd is not None else None,
                    "candidate_slot_start_ns": cmd.slot.planned_ns if cmd is not None else None,
                    "submitted": submitted,
                    "jump_deg": wire_jump,
                    "shadow_delta_deg": prediction,
                    "loop_ms": (ended - start) / 1e6,
                    "wake_ms": (start - deadline) / 1e6,
                }
            )
    finally:
        link.close()
        for delivery in link.drain():
            accept(delivery, CLOCK(), after_clip=True)
    arrivals = [r for r in events if not r["after_clip"] and "packet" in r]
    availability = [False] * len(frames)
    for r in samples:
        availability[r["slot"]] = r["raw_available"]
    first = next((i for i, x in enumerate(availability) if x), len(availability))
    duration = (len(frames) * PERIOD_NS) / 1e9
    busy_intervals = [
        (r["received_ns"] - round(r["rpc_ms"] * 1e6), r["received_ns"]) for r in events if "rpc_ms" in r
    ]
    summary = {
        "method": method,
        "repeat": repeat,
        "backend": backend,
        "scheduled": len(frames),
        "dispatched": seq,
        "received_in_clip": len(arrivals),
        "installs": len(switches),
        "update_hz": len(switches) / duration,
        "raw_slots": sum(availability),
        "selected_slots": sum(r["selected_slot"] for r in samples),
        "startup_slots": first,
        "gaps_after_start": sum(
            a and not b for a, b in zip(availability[first:], availability[first + 1 :], strict=False)
        ),
        "direct_ttl_pass": sum(r["age_ms"] <= limits.command_ttl_ns / 1e6 for r in arrivals),
        "source_to_poll_ms": percentiles([r["age_ms"] for r in arrivals]),
        "replies": dict(Counter(r["packet"] for r in arrivals)),
        "overlap_jump_deg": percentiles([s["jump_deg"] for s in switches if s["jump_deg"] is not None]),
        "submitted_jump_deg": percentiles([r["jump_deg"] for r in samples if r["jump_deg"] is not None]),
        "submitted_arm_before_stop": sum(r["submitted"] for r in samples),
        "first_safety_stop": stopped,
        "loop_ms": percentiles([r["loop_ms"] for r in samples]),
        "missed_slots": len(frames) - len(samples),
        "local_shadow_predictions": sum(r["shadow_delta_deg"] is not None for r in samples),
        "shadow_computes_fully_inside_rpc": sum(
            r["shadow_delta_deg"] is not None
            and any(a <= r["start_ns"] and r["end_ns"] <= b for a, b in busy_intervals)
            for r in samples
        ),
        "no_model_gripper_or_grant": all(not r.get("model_intent_present") for r in events),
        "residual_in_flight": sum(r["after_clip"] for r in events),
    }
    return {"summary": summary, "events": events, "ticks": samples, "switches": switches}, packets


@contextlib.contextmanager
def scripted_endpoint():
    token = "stage8-local-bench"
    with (
        BrainService(ScriptedBrain(), token) as service,
        grpc.insecure_channel(f"127.0.0.1:{service.port}", options=OPTIONS) as ch,
    ):
        grpc.channel_ready_future(ch).result(timeout=5)
        yield ch, (("b601-auth", token),), {"backend": "scripted", "job": None}


def _check_output(output):
    for pattern in ("summary.json", "D?_*.json", "D?_*.npz"):
        existing = next(output.glob(pattern), None)
        if existing is not None:
            raise FileExistsError(f"Benchmark evidence already exists at {existing}. Choose a new directory.")


@contextlib.contextmanager
def _reserve_output(output):
    # Protect existing H100 evidence and keep simultaneous local runs from sharing a destination.
    _check_output(output)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".continuous-run.lock"
    with lock.open("x"):
        pass
    try:
        _check_output(output)
        yield
    finally:
        lock.unlink()


def run(job=None, output=None, wait=False, dry_preflight=False):
    torch.set_num_threads(1)
    if dry_preflight:
        data = clip()
        return print("ready", len(data[1]), len(data[3]), len(data[4]))
    destination = Path(output) if output is not None else OUT / ("live" if job else "local_transport")
    with _reserve_output(destination):
        _run_service(job, destination, wait)


def _run_service(job, output, wait):
    data = clip()
    if wait and job:
        wait_ready(job, remote=REMOTE)
    with school_channel(job, remote=REMOTE) if job else scripted_endpoint() as (ch, auth, info):
        summaries = []
        try:
            e, frames, _, images, _ = data
            backend = info["backend"]
            if job:
                trusted = json.loads(
                    (
                        ROOT / "outputs/b601_stage5_paired500/predictions/A6/step_000500/receipt.json"
                    ).read_bytes()
                )
                if (
                    info["model_sha256"] != trusted["identity"]["checkpoint_files"]["model.safetensors"]
                    or info["denoising_steps"] != 10
                ):
                    raise ValueError("Unexpected VLA model or decoding")
            q = frames[0]["state_deg"]
            source = Observation(Attempt(e["task"], 0, "warm", 1, e["object_id"]), 0, CLOCK(), tuple(q[:6]))
            query(ch.unary_unary(METHOD), auth, Request(source, q[-1], images[0], e["task"]), 8, backend)
            for index, method in enumerate(("D0", "D1", "D2", "D2", "D1", "D0")):
                repeat = 1 + int(index >= 3)
                result, packets = continuous_pass(ch, auth, backend, data, method, repeat)
                (output / f"{method}_{repeat}.json").write_text(
                    json.dumps(result, allow_nan=False), encoding="utf8"
                )
                np.savez_compressed(output / f"{method}_{repeat}.npz", arm_deg=np.asarray(packets))
                summaries.append(result["summary"])
                print(
                    method,
                    repeat,
                    result["summary"]["raw_slots"],
                    result["summary"]["first_safety_stop"],
                    flush=True,
                )
        finally:
            ch.unary_unary(FINISH)(b"", metadata=auth, timeout=5)
    report = {"service": info, "frames": [START, STOP], "run_uid": data[0]["run_uid"], "passes": summaries}
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job")
    p.add_argument("--wait", action="store_true")
    p.add_argument("--dry-preflight", action="store_true")
    p.add_argument("--output", type=Path)
    run(**vars(p.parse_args()))
