"""Measure a running A6 service from the workstation using two recorded cameras. No device access."""

import argparse
import contextlib
import hashlib
import json
import re
import socket
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import grpc
import numpy as np
import pyarrow.parquet as pq

from lerobot.force_control.async_plan import PERIOD_NS, Attempt, Observation

from .brain_service import CAMERAS, CLOCK, FINISH, METHOD, OPTIONS, VERSION
from .transport import Request, query

ROOT = Path(__file__).resolve().parents[3]
CORPUS = Path.home() / "work/force-vla/data/b601_demos"
REMOTE = "work/force-vla/runs/b601-stage7-engineering-deployment"


def percentiles(values):
    data = np.asarray(values, dtype=float)
    if not len(data):
        return {"n": 0}
    result = np.percentile(data, [50, 95, 99])
    return {
        "n": len(data),
        "p50": float(result[0]),
        "p95": float(result[1]),
        "p99": float(result[2]),
        "max": float(data.max()),
    }


def recordings(corpus, frames=(0, 50, 100)):
    index = json.loads((ROOT / "outputs/model_development_20261126/teacher_pilot_index.json").read_bytes())
    pair = ROOT / "outputs/b601_stage5_paired500"
    frozen = json.loads((pair / "protocol.json").read_bytes())
    clips = []
    for entry in index["episodes"]:
        uid = entry["run_uid"]
        if uid not in frozen["held_out_run_uids"]:
            continue
        folder = corpus / Path(entry["root"]).relative_to("outputs")
        state = pq.read_table(next((folder / "data").rglob("*.parquet")), columns=["observation.state"])[0]
        images = {f: {} for f in frames}
        for key in CAMERAS:
            with av.open(str(folder / entry["videos"][key][0])) as container:
                video = container.streams.video[0]
                for idx, frame in enumerate(container.decode(video)):
                    if idx in images:
                        if abs(float(frame.time) - idx / 50) > 1e-5:
                            raise ValueError("Recorded camera frame is off the 50 Hz grid")
                        arr = frame.to_ndarray(format="rgb24")
                        arr.flags.writeable = False
                        images[idx][key] = arr
                    if idx >= max(frames):
                        break
        with np.load(pair / f"predictions/A6/step_000500/dev_{uid}.npz", allow_pickle=False) as ref:
            for frame in frames:
                (i,) = np.flatnonzero(ref["frame"] == frame)
                q = tuple(state[frame].as_py())
                np.testing.assert_array_equal(q, ref["anchor"][i])
                clips.append((entry, frame, q, images[frame], ref["pred_10"][i].copy()))
    if len(clips) != len(frames) * 2:
        raise ValueError("Missing held-out recordings")
    return clips


@contextlib.contextmanager
def school_channel(job, login="cluster-login", *, remote=REMOTE):
    if not re.fullmatch(r"[0-9]+", job) or not re.fullmatch(r"[a-zA-Z0-9.-]+", login):
        raise ValueError("Invalid job or login host")
    if not re.fullmatch(r"[a-zA-Z0-9_/.-]+", remote) or ".." in remote.split("/"):
        raise ValueError("Invalid service directory")
    args = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=7", login]
    response = subprocess.check_output([*args, f"cat {remote}/ready-{job}.json"], timeout=12)
    spec = json.loads(response)
    if spec["job"] != job or spec["protocol"] != VERSION or "H100" not in spec.get("gpu", ""):
        raise ValueError("Unexpected server identity")
    expected = hashlib.sha256((Path(__file__).with_name("brain_service.py")).read_bytes()).hexdigest()
    if expected != spec["service_sha256"]:
        raise ValueError("Server code differs from workstation code")
    if (
        not re.fullmatch(r"[a-zA-Z0-9-]+", spec["node"])
        or type(spec["port"]) is not int
        or not 0 < spec["port"] < 65536
    ):
        raise ValueError("Invalid endpoint in service receipt")
    alg, key, *_ = spec["host_key"].split()
    if alg != "ssh-ed25519":
        raise ValueError("Unexpected compute node key")
    user = subprocess.check_output([*args, "id -un"], text=True, timeout=12).strip()
    with tempfile.TemporaryDirectory() as folder:
        hosts = Path(folder) / "known_hosts"
        hosts.write_text(f"{spec['node']} {alg} {key}\n", encoding="ascii")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        tunnel = subprocess.Popen(
            [
                "ssh",
                "-NT",
                "-J",
                login,
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=7",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                f"UserKnownHostsFile={hosts.as_posix()}",
                "-o",
                "HostKeyAlgorithms=ssh-ed25519",
                "-L",
                f"127.0.0.1:{port}:127.0.0.1:{spec['port']}",
                f"{user}@{spec['node']}",
            ],
            stdin=subprocess.DEVNULL,
        )
        channel = grpc.insecure_channel(f"127.0.0.1:{port}", options=OPTIONS)
        try:
            grpc.channel_ready_future(channel).result(timeout=15)
            yield (
                channel,
                (("b601-auth", spec["token"]),),
                {k: v for k, v in spec.items() if k not in {"token", "host_key"}},
            )
        finally:
            channel.close()
            tunnel.terminate()
            tunnel.wait(timeout=10)


def wait_ready(job, *, remote=REMOTE):
    if not re.fullmatch(r"[0-9]+", job):
        raise ValueError("Invalid job number")
    if not re.fullmatch(r"[a-zA-Z0-9_/.-]+", remote) or ".." in remote.split("/"):
        raise ValueError("Invalid service directory")
    command = (
        f"if test -s {remote}/ready-{job}.json; then echo READY; else sacct -X -n -P -j {job} -o State; fi"
    )
    while True:
        result = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "cluster-login", command],
            capture_output=True,
            text=True,
            timeout=15,
        )
        state = result.stdout.strip()
        if state == "READY":
            return
        if any(
            word in state
            for word in ("COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL")
        ):
            raise RuntimeError(f"School allocation ended before connection: {state}")
        time.sleep(4)


def run(job, corpus, output, repeats=4, wait=False):
    clips = recordings(corpus, frames=(0, 500, 650))
    digest = json.loads(
        (ROOT / "outputs/b601_stage5_paired500/predictions/A6/step_000500/receipt.json").read_bytes()
    )
    records, predictions = [], []
    if wait:
        wait_ready(job)
    with school_channel(job) as (channel, auth, info):
        try:
            if (
                info["model_sha256"] != digest["identity"]["checkpoint_files"]["model.safetensors"]
                or info["denoising_steps"] != 10
            ):
                raise ValueError("School service loaded a different checkpoint or evaluation setting")
            rpc = channel.unary_unary(METHOD)
            began = CLOCK()
            with ThreadPoolExecutor(max_workers=1) as worker:
                for seq in range(1 + repeats * len(clips)):
                    entry, frame, q, images, expected = clips[max(0, seq - 1) % len(clips)]
                    uid = entry["run_uid"]
                    scope = Attempt(uid, 1, uid + "-replay", 1, entry["object_id"])
                    source = Observation(scope, seq, CLOCK(), q[:6])
                    future = worker.submit(
                        query, rpc, auth, Request(source, q[6], images, entry["task"]), 8, "native_a6"
                    )
                    # The shadow consumer reads completions only at its actual next local 50 Hz opportunity.
                    while True:
                        deadline = began + ((CLOCK() - began) // PERIOD_NS + 1) * PERIOD_NS
                        time.sleep(max(0, (deadline - CLOCK()) / 1e9))
                        if future.done():
                            break
                    consumed = CLOCK()
                    delivery = future.result()
                    actual = np.array(delivery.response["arm_deg"], dtype=np.float32)
                    predictions.append(actual)
                    age_ms = (consumed - source.captured_ns) / 1e6
                    records.append(
                        dict(
                            sequence=seq,
                            uid=uid,
                            frame=frame,
                            cold=seq == 0,
                            **delivery.timing,
                            consumed_ns=consumed,
                            source_to_poll_ms=age_ms,
                            within_direct_ttl=age_ms <= 200,
                            remaining_plan_slot=0 <= age_ms < 1000,
                            max_saved_difference_deg=float(np.abs(actual - expected).max()),
                        )
                    )
        finally:
            channel.unary_unary(FINISH)(b"", metadata=auth, timeout=3)
    warm = records[1:]
    summary = {
        key: percentiles([r[key] for r in warm])
        for key in ("pack_ms", "infer_ms", "rpc_ms", "rpc_residual_ms", "source_to_poll_ms")
    }
    summary.update(
        direct_ttl_pass=sum(r["within_direct_ttl"] for r in warm),
        covered_by_chunk=sum(r["remaining_plan_slot"] for r in warm),
        max_saved_difference_deg=max(r["max_saved_difference_deg"] for r in records),
        requests_per_run=dict(Counter(r["uid"] for r in warm)),
    )
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "school_a6_predictions.npz", absolute_arm_deg=np.stack(predictions))
    (output / "school_a6.json").write_text(
        json.dumps({"service": info, "warm": summary, "samples": records}, indent=2, allow_nan=False),
        encoding="utf8",
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", required=True)
    p.add_argument(
        "--wait", action="store_true", help="Attach when this authorized Slurm service becomes ready"
    )
    p.add_argument("--corpus", type=Path, default=CORPUS)
    p.add_argument("--output", type=Path, default=ROOT / "outputs/b601_stage7_engineering/deployment")
    print(json.dumps(run(**vars(p.parse_args())), indent=2))
