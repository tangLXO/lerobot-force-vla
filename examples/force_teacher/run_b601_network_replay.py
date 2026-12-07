"""Real H100 joint inference from workstation recordings with an independent no-motor consumer."""

import argparse
import contextlib
import csv
import hashlib
import io
import json
import queue
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import av
import grpc
import numpy as np
import pyarrow.parquet as pq

from lerobot.datasets.sensor_window import SensorStreamReader

ROOT = Path(__file__).resolve().parents[2]
REMOTE = "work/force-vla/runs/b601-system-stage4/network"
PERIOD = 20_000_000
CLOCK = time.perf_counter_ns
HELD = ("7816e7b8", "9d6d8602")


def dump(path, item):
    path.write_text(json.dumps(item, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as out:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        writer.writerows(rows)


def read_video(path, count):
    with av.open(str(path)) as stream:
        video = stream.streams.video[0]
        assert video.frames == count and float(video.average_rate) == 50
        images = np.empty((count, video.height, video.width, 3), np.uint8)
        for i, frame in enumerate(stream.decode(video)):
            assert abs(float(frame.time) - i / 50) < 1e-5
            images[i] = frame.to_ndarray(format="rgb24")
        assert i + 1 == count
    return images


class RecordedObservations:
    def __init__(self, entry, corpus):
        root = corpus / Path(entry["root"]).relative_to("outputs")
        self.entry = entry
        self.uid = entry["run_uid"]
        uid = entry["episode_uid"]
        self.stamps = pq.read_table(root / f"raw/sync/{uid}.parquet", columns=["frame_anchor_ns"])[
            "frame_anchor_ns"
        ].to_numpy()
        assert (np.diff(self.stamps) > 0).all()
        table = pq.read_table(
            next((root / "data").rglob("*.parquet")), columns=["observation.state", "observation.tactile"]
        )
        self.state, self.force = [
            np.asarray(table[key].to_pylist(), dtype=np.float32) for key in table.column_names
        ]
        self.stream = SensorStreamReader(root, instance="gripper_force", episode_uid=uid)
        raw = pq.read_table(
            root / f"raw/sensors/gripper_force/{uid}.parquet", columns=["sequence", "arrival_timestamp_ns"]
        )
        self.sequences = raw["sequence"].to_numpy()
        self.arrivals = raw["arrival_timestamp_ns"].to_numpy()
        assert np.all(np.diff(self.sequences) > 0)
        self.images = {
            name: read_video(
                next((root / f"videos/observation.images.{name}").rglob("*.mp4")), len(self.stamps)
            )
            for name in ("front", "wrist")
        }

    def payload(self, meta):
        frame = meta["frame"]
        stamp, offset = int(self.stamps[frame]), meta["clock_offset_ns"]
        window = self.stream.get_window(stamp, 1500, target_hz=None)
        order = np.lexsort((window.sequence, window.source_timestamp_ns))
        data = {k: v[order].copy() for k, v in window.as_dict().items()}
        ids = np.searchsorted(self.sequences, data["sequence"])
        np.testing.assert_array_equal(self.sequences[ids], data["sequence"])
        arrival = self.arrivals[ids]
        assert np.all(arrival <= stamp) and np.all(data["source_timestamp_ns"] <= stamp)
        data["arrival_timestamp_ns"] = arrival + offset
        for key in ("target_timestamp_ns", "source_timestamp_ns"):
            data[key] += offset
        assert int(self.stamps[frame]) + offset == meta["source_ns"]
        packed = io.BytesIO()
        np.savez(
            packed,
            meta=np.array(json.dumps(meta)),
            instruction=self.entry["task"],
            front=self.images["front"][frame],
            wrist=self.images["wrist"][frame],
            state=self.state[frame],
            tactile=self.force[frame],
            **data,
        )
        return packed.getvalue()


@contextlib.contextmanager
def open_channel(job):
    raw = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "cluster-login", f"cat {REMOTE}/ready-{job}.json"], timeout=30
    )
    service = json.loads(raw)
    assert service["job"] == job and "H100" in service["gpu"]
    node = service["node"]
    assert node.isalnum()
    alg, key, *_ = service["node_public_key"].split()
    assert alg == "ssh-ed25519"
    with tempfile.TemporaryDirectory() as temp:
        hosts = Path(temp) / "known_hosts"
        hosts.write_text(f"{node} {alg} {key}\n", encoding="ascii")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        tunnel = subprocess.Popen(
            [
                "ssh",
                "-NT",
                "-o",
                "BatchMode=yes",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "ConnectTimeout=10",
                "-L",
                f"127.0.0.1:{port}:127.0.0.1:{service['port']}",
                "-J",
                "cluster-login",
                "-o",
                f"UserKnownHostsFile={hosts.as_posix()}",
                "-o",
                "HostKeyAlgorithms=ssh-ed25519",
                "-o",
                "StrictHostKeyChecking=yes",
                "CLUSTER_USER@" + node,
            ],
            stdin=subprocess.DEVNULL,
        )
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        try:
            grpc.channel_ready_future(channel).result(timeout=24)
            yield (
                channel,
                (("b601-auth", service["token"]),),
                {
                    k: service[k]
                    for k in (
                        "job",
                        "gpu",
                        "node",
                        "model_load_ns",
                        "arm_sha",
                        "history_sha",
                        "partition",
                        "cuda_visible_memory_bytes",
                        "permission_file_sha",
                        "numeric_file_sha",
                        "server_file_sha",
                        "joint_imports",
                    )
                },
            )
        finally:
            channel.close()
            tunnel.terminate()
            tunnel.wait(timeout=8)


def run_episode(data, channel, auth, service, args):
    output = args.output / args.mode / args.condition / data.uid[:8]
    output.mkdir(parents=True, exist_ok=False)
    attempt = {
        "task": data.entry["task"],
        "revision": 1,
        "grasp": data.uid + "-1",
        "owner_epoch": 0,
        "object_id": data.entry["object_id"],
    }
    source_files = [
        "examples/force_teacher/b601_system.py",
        "examples/force_teacher/b601_replay_owner.py",
        "src/lerobot/force_control/local_arm_plan.py",
        "src/lerobot/force_control/async_plan.py",
        "examples/force_teacher/run_b601_network_replay.py",
        "examples/force_teacher/b601_joint_rpc.py",
        "examples/force_teacher/b601_joint_brain.py",
        "examples/force_teacher/load_b601_arm_candidate.py",
        "src/lerobot/policies/pi0/task_permissions.py",
    ]
    fingerprints = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_files}
    rpc = channel.unary_unary("/b601.Joint/Predict")
    work, returned = queue.Queue(maxsize=1), queue.Queue()
    snapshots, requests, ticks = [], [], []
    busy = False
    injected = False

    def network():
        while (meta := work.get()) is not None:
            payload = None
            try:
                pack_start = CLOCK()
                payload = data.payload(meta)
                send = CLOCK()
                future = rpc.future(payload, metadata=auth, timeout=20)
                accepted = dict(future.initial_metadata())
                ack = CLOCK()
                reply_bytes = future.result()
                receipt = CLOCK()
                reply = json.loads(reply_bytes)
                assert accepted.get("b601-accepted") == "1"
                assert all(reply[k] == meta[k] for k in ("source_ns", "frame", "attempt", "sequence"))
                assert np.asarray(reply["delta_arm_deg"]).shape == (50, 6)
                np.testing.assert_array_equal(reply["source_joints_deg"], data.state[meta["frame"], :6])
                assert reply["payload_sha256"] == hashlib.sha256(payload).hexdigest()
                reply["returned_ns"] = receipt
                reply["decoded_ns"] = CLOCK()
                returned.put(reply)
                seq = meta["sequence"]
                payload_name, reply_name = f"obs-{seq:04d}.npz", f"reply-{seq:04d}.json"
                snapshots.append((payload_name, payload, reply_name, reply_bytes))
                requests.append(
                    {
                        **meta,
                        "send_ns": send,
                        "pack_start_ns": pack_start,
                        "ack_ns": ack,
                        "returned_ns": receipt,
                        "decoded_ns": reply["decoded_ns"],
                        "server_call": reply["server_call"],
                        "server_inference_ns": reply["server_inference_ns"],
                        "server_unpack_ns": reply["server_unpack_ns"],
                        "server_block_ns": reply["server_block_ns"],
                        "input_bytes": len(payload),
                        "output_bytes": len(reply_bytes),
                        "payload_sha256": reply["payload_sha256"],
                        "reply_sha256": hashlib.sha256(reply_bytes).hexdigest(),
                        "payload_file": payload_name,
                        "reply_file": reply_name,
                        "history_available": reply["history_available"],
                        "valid_history_samples": reply["valid_history_samples"],
                    }
                )
            except Exception as exc:
                failure = {**meta, "error": repr(exc), "failed_ns": CLOCK()}
                if payload is not None:
                    name = f"failed-obs-{meta['sequence']:04d}.npz"
                    (output / name).write_bytes(payload)
                    failure.update(payload_file=name, payload_sha256=hashlib.sha256(payload).hexdigest())
                returned.put(failure)

    consumer = None
    start = CLOCK() + int(args.lead_seconds * 1e9)
    runs_dir = getattr(args, "runs_dir", None)
    if runs_dir is None:
        runs_dir = args.corpus.parent.parent / "runs"
    if args.mode == "unified":
        from b601_system import make_live_consumer

        consumer = make_live_consumer(
            data.uid,
            attempt,
            start,
            output / "runtime",
            runs_dir=runs_dir,
            tracker=getattr(args, "tracker", "local"),
        )
    if args.mode == "oracle":
        import torch
        from b601_system import SystemConsumer, Trial

        from lerobot.force_control.async_plan import Attempt

        torch.set_num_threads(1)
        consumer = SystemConsumer(
            Trial(runs_dir, data.uid), Attempt(**attempt), output / "runtime", live=True, mode="human_oracle"
        )
        consumer.replay_start_ns = int(start)
    if CLOCK() >= start:
        raise RuntimeError("Consumer initialization exceeded scheduled startup lead")
    offset = start - int(data.stamps[0])
    schedule = data.stamps + offset
    worker = threading.Thread(target=network, daemon=True)
    worker.start()
    index = 0
    sequence = 0
    consumed = {}
    try:
        while index < len(schedule):
            wait = (int(schedule[index]) - CLOCK()) / 1e9
            if wait > 0:
                time.sleep(wait)
            now = CLOCK()
            if now < int(schedule[index]):
                continue
            frame = int(np.searchsorted(schedule, now, side="right") - 1)
            skipped = frame - index
            cap = int(schedule[frame])
            reply = None
            failure = None
            if not returned.empty():
                reply = returned.get_nowait()
                if "error" in reply:
                    failure, reply = reply, None
                    if consumer is not None:
                        consumer.local_event("link_disconnected", CLOCK())
                busy = False
            sent = None
            if not busy and failure is None:
                block = args.condition == "server_block" and not injected and frame >= 520
                injected |= block
                meta = {
                    "attempt": attempt,
                    "sequence": sequence,
                    "run_uid": data.uid,
                    "frame": frame,
                    "source_ns": cap,
                    "episode_start_ns": start,
                    "clock_offset_ns": offset,
                    "recorded_source_ns": int(data.stamps[frame]),
                    "inject_server_block_ms": 800 if block else 0,
                }
                sent = {**meta, "source_joints_deg": data.state[frame, :6].tolist()}
                work.put_nowait(meta)
                sequence += 1
                busy = True
            enter = CLOCK()
            if reply is not None:
                consumed[reply["sequence"]] = enter
            if consumer is not None:
                if args.mode == "oracle":
                    consumer.on_tick(frame, cap, enter)
                else:
                    consumer.on_tick(frame, cap, enter, sent, reply)
            end = CLOCK()
            ticks.append(
                {
                    "frame": frame,
                    "capture_ns": cap,
                    "now_ns": enter,
                    "done_ns": end,
                    "skipped_capture_frames": skipped,
                    "sent_sequence": None if sent is None else sent["sequence"],
                    "reply_sequence": None if reply is None else reply["sequence"],
                    "reply_age_ms": None if reply is None else (enter - reply["source_ns"]) / 1e6,
                    "callback_ms": (end - enter) / 1e6,
                    "network_error_sequence": None if failure is None else failure["sequence"],
                }
            )
            if failure is not None:
                dump(output / "network_failure.json", failure)
                raise RuntimeError(f"Joint network worker failed: {failure['error']}")
            index = frame + 1
    finally:
        if consumer is not None:
            consumer.close()
        work.put(None)
        worker.join(timeout=24)
        if worker.is_alive():
            raise RuntimeError("Remote worker did not terminate")
        while not returned.empty():
            tail = returned.get_nowait()
            if "error" in tail:
                dump(output / "tail_error.json", tail)
        for payload_name, payload, reply_name, reply_bytes in snapshots:
            (output / payload_name).write_bytes(payload)
            (output / reply_name).write_bytes(reply_bytes)
        for request in requests:
            request["consumer_ns"] = consumed.get(request["sequence"])
        dump(output / "requests.json", requests)
        write_csv(output / "ticks.csv", ticks)
        dump(
            output / "trial.json",
            {
                **service,
                "source_sha256_at_initialization": fingerprints,
                "attempt": attempt,
                "mode": args.mode,
                "condition": args.condition,
                "tracker": getattr(args, "tracker", "local"),
                "start_ns": start,
                "clock_offset_ns": offset,
                "recorded_frames": len(schedule),
                "local_ticks": len(ticks),
                "replies": len(requests),
                "consumed": len(consumed),
                "injected_server_block": injected,
                "callback": type(consumer).__name__ if consumer is not None else None,
            },
        )
    print(
        "trial",
        data.uid[:8],
        args.mode,
        args.condition,
        "ticks",
        len(ticks),
        "replies",
        len(requests),
        flush=True,
    )


def main(args):
    index = json.loads(
        (ROOT / "outputs/model_development_20261126/teacher_pilot_index.json").read_text(encoding="utf-8-sig")
    )
    with open_channel(args.job) as (channel, auth, service):
        if args.finish:
            channel.unary_unary("/b601.Joint/Finish")(b"end", metadata=auth, timeout=5)
            return
        for short in args.runs:
            entry = next(row for row in index["episodes"] if row["run_uid"].startswith(short))
            data = RecordedObservations(entry, args.corpus)
            run_episode(data, channel, auth, service, args)
            del data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job")
    cli.add_argument("--mode", choices=["shadow", "unified", "oracle"], default="unified")
    cli.add_argument("--condition", choices=["normal", "server_block"], default="normal")
    cli.add_argument("--tracker", choices=["local", "local_boundary"], default="local")
    cli.add_argument("--runs", nargs="+", choices=HELD, default=HELD)
    cli.add_argument("--output", type=Path, default=ROOT / "outputs/b601_system_stage4/network")
    cli.add_argument("--corpus", type=Path, default=Path.home() / "work/force-vla/data/b601_demos")
    cli.add_argument("--runs-dir", type=Path)
    cli.add_argument("--lead-seconds", type=float, default=5)
    cli.add_argument("--finish", action="store_true")
    main(cli.parse_args())
