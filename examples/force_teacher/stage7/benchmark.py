"""Run the workstation loop with a gRPC brain, a memory actuator and synthetic or recorded inputs."""

import argparse
import csv
import hashlib
import json
import platform
import threading
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import grpc
import numpy as np
import pyarrow.parquet as pq
import torch

from lerobot.force_control.async_plan import PERIOD_NS, Attempt
from lerobot.force_student.task_condition import FeedbackAction
from lerobot.sensors.sensor import SensorSample

from .brain_service import CLOCK, OPTIONS, BrainService, ScriptedBrain
from .coordination import CoordinationLimits, TaskCondition
from .local_runtime import FrozenGRU, LocalRuntime, MeasuredState, MemoryActuator, ScriptedFeedback, ticks
from .school_probe import CORPUS, ROOT, percentiles, recordings
from .transport import AsyncBrainLink, FaultInjection

RUNS = CORPUS.parent.parent / "runs"
DEFAULT_WEIGHT = RUNS / "b601-algorithm-round3-20261201/gru/total_s42.pt"
NATIVE_NS = 2_500_000
ARM = (0.0, -60.0, -75.0, 0.0, 0.0, 0.0)


class TimedFeedback:
    def __init__(self, delegate):
        self.delegate = delegate
        self.times = []

    def reset(self):
        self.delegate.reset()

    def observe(self, context):
        self.began = CLOCK()
        if hasattr(self.delegate, "observe"):
            self.delegate.observe(context)

    def predict(self, context):
        start = CLOCK()
        value = self.delegate.predict(context)
        end = CLOCK()
        action = (
            {"delta_close_deg": value.delta_close_deg}
            if isinstance(value, FeedbackAction)
            else {"rate_deg_s": value}
        )
        self.times.append(
            {
                "now_ns": context.now_ns,
                "forward_ms": (end - start) / 1e6,
                "observation_and_feedback_ms": (end - self.began) / 1e6,
                **action,
            }
        )
        return value


class RecordedSegment:
    def __init__(self, corpus, entry, runs):
        with (runs / "pi0-b601-history-learning-20261201/annotations.csv").open(encoding="utf-8-sig") as fd:
            ann = next(r for r in csv.DictReader(fd) if r["run_uid"] == entry["run_uid"])
        root = corpus / Path(entry["root"]).relative_to("outputs")
        ep = entry["episode_uid"]
        self.config = json.loads((root / entry["manifest"]).read_bytes())["provenance"]["run_config"]
        frames = [json.loads(x) for x in (root / "teacher" / ep / "frames.jsonl").read_bytes().splitlines()]
        self.start_frame = int(ann["teacher_hold_on"]) - 38
        self.stop_frame = int(ann["teacher_effective_open"]) + 15
        self.frames = frames[self.start_frame : self.stop_frame]
        self.previous_frame = frames[self.start_frame - 1]
        self.start = self.frames[0]["decision_anchor_ns"]
        self.stamps = np.array([f["decision_anchor_ns"] - self.start for f in self.frames])
        self.release_ns = frames[int(ann["teacher_effective_open"])]["decision_anchor_ns"] - self.start
        rows = pq.read_table(
            root / f"raw/sensors/gripper_force/{ep}.parquet",
            columns=[
                "timestamp_ns",
                "arrival_timestamp_ns",
                "sequence",
                "values",
                "is_valid",
                "status",
                "error",
            ],
        )
        self.native = [
            SensorSample(**r)
            for r in rows.to_pylist()
            if self.start - 60_000_000 <= r["arrival_timestamp_ns"] <= self.frames[-1]["decision_anchor_ns"]
        ]

    def measured(self, instant, origin):
        i = int(np.searchsorted(self.stamps, instant - origin, side="right")) - 1
        row = self.frames[i] if i >= 0 else self.previous_frame
        # The six simulated axes have a fresh stationary reading. Only the gripper replays physical feedback.
        q = row["state_deg"]
        if not all(v["is_valid"] for v in row["joint_feedback"]):
            raise ValueError("Invalid recorded joint feedback in benchmark clip")
        gripper = next(v for v in row["joint_feedback"] if v["name"] == "gripper")
        if abs(gripper["position_deg"] - q[-1]) > 1e-4:
            raise ValueError("Recorded gripper feedback and measured state disagree")
        if origin + row["decision_anchor_ns"] - self.start > instant:
            raise ValueError("No available recorded state at the requested instant")
        return MeasuredState(ARM, q[-1], instant, origin + gripper["receive_timestamp_ns"] - self.start)


def native_producer(runtime, origin, duration, stop, record, samples, errors):
    try:
        if record is None:
            count = duration // NATIVE_NS + 32

            def stream():
                for i in range(count):
                    stamp = origin - 60_000_000 + i * NATIVE_NS
                    yield stamp, SensorSample(stamp, i)
        else:

            def stream():
                for sample in record.native:
                    yield origin + sample.arrival_timestamp_ns - record.start, sample

        for due, sample in stream():
            while not stop.is_set() and (remaining := (due - CLOCK()) / 1e9) > 0:
                time.sleep(min(remaining, 0.01))
            if stop.is_set():
                break
            actual = CLOCK()
            scope = runtime.owner.attempt
            if record is None:
                force = 1.0 if scope.owner_epoch == 1 and due >= origin + 500_000_000 else 0.0
                sample = SensorSample(
                    due,
                    sample.sequence,
                    {"left.normal_force": force, "right.normal_force": force},
                    arrival_timestamp_ns=actual,
                )
            else:
                sample = replace(
                    sample,
                    timestamp_ns=origin + sample.timestamp_ns - record.start,
                    arrival_timestamp_ns=actual,
                )
            if runtime.ring.publish(scope, sample):
                samples.append((sample.timestamp_ns, actual))
    except Exception as exc:
        errors.append(repr(exc))


def run_trial(kind, entry, camera_pair, output, *, record=None, weights=DEFAULT_WEIGHT, b2_dir=None):
    limits = (
        CoordinationLimits.recorded_b601()
        if record is None
        else CoordinationLimits.from_run_config(record.config)
    )
    actuator = MemoryActuator()
    model_sha = None
    if b2_dir is not None:
        from .local_b2 import FrozenB2

        delegate = FrozenB2(b2_dir)
        model_sha = hashlib.sha256((b2_dir / "weights/B2_s42.pt").read_bytes()).hexdigest()
    elif record is not None:
        delegate = FrozenGRU(weights, limits)
        model_sha = delegate.inference.identity["sha256"]
    else:
        delegate = ScriptedFeedback()
    feedback = TimedFeedback(delegate)
    count = 130 if record is None else int(record.stamps[-1] // PERIOD_NS) + 1
    token = "local-replay-only"
    rows, native, errors, lifecycle = [], [], [], []
    with (
        BrainService(ScriptedBrain(), token) as service,
        grpc.insecure_channel(f"127.0.0.1:{service.port}", options=OPTIONS) as ch,
    ):
        grpc.channel_ready_future(ch).result(timeout=3)
        link = AsyncBrainLink(ch, token, "scripted", timeout_s=0.45)
        runtime = LocalRuntime(link, feedback, actuator, limits=limits, link_timeout_s=0.45)
        attempt = Attempt(entry["run_uid"], 1, "grasp-1", 1, entry["object_id"])
        condition = TaskCondition("C0", target_force_N=entry["target_N"])
        began = CLOCK()
        assert runtime.activate(attempt, condition, now_ns=began) == "activated"
        origin = began + 85_000_000
        stop = threading.Event()
        producer = threading.Thread(
            target=native_producer, args=(runtime, origin, count * PERIOD_NS, stop, record, native, errors)
        )
        producer.start()
        dropped = restarted = duplicated = False
        try:
            for slot, due, skipped in ticks(origin, count):
                start = CLOCK()
                if kind == "link_faults" and slot >= 79 and runtime.owner.fault_reason and not restarted:
                    # A restored transport alone cannot revive the closed attempt.
                    duplicate = runtime.activate(attempt, condition, now_ns=CLOCK())
                    attempt = replace(attempt, owner_epoch=2, grasp="grasp-2")
                    opened = runtime.activate(attempt, condition, now_ns=CLOCK())
                    lifecycle.append(
                        {
                            "slot": slot,
                            "old": duplicate,
                            "new": opened,
                            "submissions": len(actuator.submissions),
                        }
                    )
                    restarted = True
                    # New scope needs its own real producer sample before starting its control clock.
                    continue
                measured = (
                    MeasuredState(ARM, -120.0, due - 5_000_000)
                    if record is None
                    else record.measured(start, origin)
                )
                if slot % 4 == 0 and not runtime.owner.fault_reason:
                    phase = "feedback"
                    if (record and due - origin >= record.release_ns) or (kind == "scripted" and slot >= 102):
                        phase = "release"
                    fault = FaultInjection()
                    if kind == "link_faults" and slot >= 4 and not duplicated:
                        fault = FaultInjection(return_delay_ms=180, copies=2)
                        duplicated = True
                    elif kind == "link_faults" and slot >= 60 and not dropped:
                        fault = FaultInjection(disconnect=True)
                        dropped = True
                    # The simulated camera snapshot precedes the scheduling opportunity by 5 ms.
                    # On the first new cycle its source must also lie within the new epoch.
                    capture = due - 5_000_000
                    remote_state = record.measured(capture, origin) if record else measured
                    runtime.request(
                        remote_state,
                        camera_pair,
                        entry["task"],
                        source_ns=capture,
                        mock_phase=phase,
                        fault=fault,
                    )
                last_sent = (
                    runtime.owner.action_history[-1].gripper_deg if runtime.owner.action_history else None
                )
                result = runtime.tick(measured, scheduled_ns=due)
                end = CLOCK()
                rows.append(
                    {
                        "slot": slot,
                        "epoch": attempt.owner_epoch,
                        "start_ns": start,
                        "lateness_ms": (start - due) / 1e6,
                        "loop_ms": (end - start) / 1e6,
                        "skipped": skipped,
                        "source": result.source,
                        "submitted": result.submitted,
                        "reason": result.reason,
                        "gripper_measured_deg": measured.gripper_deg,
                        "previous_submitted_deg": last_sent,
                        "submitted_gripper_deg": result.gripper_deg if result.submitted else None,
                    }
                )
        finally:
            stop.set()
            producer.join(timeout=3)
            link.close()
    if errors or producer.is_alive():
        raise RuntimeError(f"Native producer failed: {errors}")
    data = [(n[0], n[1]) for n in native]

    def intervals(sequence):
        return percentiles(np.diff(sequence) / 1e6)

    receipts = runtime.receipts
    success = [r for r in receipts if "rpc_ms" in r]
    simulated_faults = [
        {"reason": reason, "action": action, "joints": list(joints), "time_ns": ns}
        for ns, reason, action, joints in actuator.faults
    ]
    summary = {
        "kind": kind,
        "uid": entry["run_uid"],
        "data": "original_tactile_gripper_replay" if record else "synthetic",
        "brain_backend": "scripted",
        "local_feedback": type(feedback.delegate).__name__,
        "model_sha256": model_sha,
        "recorded_frame_interval": None if record is None else [record.start_frame, record.stop_frame],
        "arm_measurements": "stationary simulated pose",
        "rgb": "one previously decoded camera pair per trial",
        "tick_target": count,
        "executed": len(rows),
        "rearm_slots_without_action": len(lifecycle),
        "loop": percentiles([r["loop_ms"] for r in rows]),
        "active_loop": percentiles([r["loop_ms"] for r in rows if r["submitted"]]),
        "interval": intervals([r["start_ns"] for r in rows]),
        "lateness": percentiles([r["lateness_ms"] for r in rows]),
        "overruns_20ms": sum(r["loop_ms"] > 20 for r in rows),
        "missed_slots": sum(r["skipped"] for r in rows),
        "sources": dict(Counter(r["source"] for r in rows)),
        "submitted": sum(r["submitted"] for r in rows),
        "force_forward": percentiles([r["forward_ms"] for r in feedback.times]),
        "prepare_and_force": percentiles([r["observation_and_feedback_ms"] for r in feedback.times]),
        "native_samples": len(native),
        "native_interval": intervals([n[0] for n in data]),
        "native_publication_interval": intervals([n[1] for n in data]),
        "native_to_publish": percentiles([(b - a) / 1e6 for a, b in data]),
        "source_to_local_poll": percentiles([r["source_to_poll_ms"] for r in success]),
        "direct_ttl_exceeded": sum(r["source_to_poll_ms"] > 200 for r in success),
        "arms": dict(Counter(r["status"].get("arm", "link_fault") for r in receipts)),
        "watchdog_ms": 450,
        "rpc_budget_ms": 450,
        "queue_skips": link.skipped,
        "faults": simulated_faults,
        "tracking_error_limit_deg": limits.safety.max_command_tracking_error_deg,
        "rearm": lifecycle,
    }
    if result := [r for r in rows if r["reason"] not in {"waiting_for_arm", "submitted_to_simulator"}]:
        summary["other_reasons"] = dict(Counter(r["reason"] for r in result))
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{kind}.json").write_text(
        json.dumps(
            {"summary": summary, "ticks": rows, "model_calls": feedback.times, "network": receipts},
            indent=2,
            allow_nan=False,
        ),
        encoding="utf8",
    )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, default=CORPUS)
    p.add_argument("--runs", type=Path, default=RUNS)
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHT)
    p.add_argument("--b2-dir", type=Path, default=ROOT / "outputs/b601_algorithm_stage7/small_brain")
    p.add_argument("--b2-only", action="store_true", help="Repeat just the two B2 memory replays")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/b601_stage7_engineering/deployment")
    args = p.parse_args()
    torch.set_num_threads(1)
    clips = recordings(args.corpus, frames=(0,))
    summaries = []
    if not args.b2_only:
        for kind in ("scripted", "link_faults"):
            entry, _, _, pair, _ = clips[0]
            summaries.append(run_trial(kind, entry, pair, args.output))
    for entry, _, _, pair, _ in clips:
        rec = RecordedSegment(args.corpus, entry, args.runs)
        if not args.b2_only:
            summaries.append(
                run_trial(entry["run_uid"][:8], entry, pair, args.output, record=rec, weights=args.weights)
            )
        summaries.append(
            run_trial("b2_" + entry["run_uid"][:8], entry, pair, args.output, record=rec, b2_dir=args.b2_dir)
        )
    report = {
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cpu_threads": torch.get_num_threads(),
        "nominal_sensor_hz": 400,
        "nominal_action_hz": 50,
        "clock": "perf_counter_ns",
        "trials": summaries,
    }
    (args.output / "local_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )
    for s in summaries:
        print(s["kind"], s["submitted"], s["sources"], s["force_forward"], s["faults"], flush=True)


if __name__ == "__main__":
    main()
