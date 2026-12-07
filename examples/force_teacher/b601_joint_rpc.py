"""Serve the frozen B601 joint model on an allocated H100 over an authenticated SSH loopback."""

import fcntl
import hashlib
import io
import json
import os
import secrets
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grpc
import numpy as np
import torch
from b601_joint_brain import B601JointBrain
from comparison import PROCESSORS
from safetensors.torch import load_file

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.sensor_window import SensorWindow
from lerobot.policies.factory import make_pre_post_processors


def main():
    began = time.perf_counter_ns()
    gpu = torch.cuda.get_device_name(0)
    if "H100" not in gpu:
        raise RuntimeError(f"Joint RPC requires H100; allocated {gpu}")
    runs = Path.home() / "work/force-vla/runs"
    cfg = PreTrainedConfig.from_pretrained(PROCESSORS, cli_overrides=["--device=cuda"])
    processor, _ = make_pre_post_processors(cfg, pretrained_path=PROCESSORS)
    stats = load_file(PROCESSORS / "policy_preprocessor_step_6_normalizer_processor.safetensors")
    tactile = {key: stats["observation.tactile." + key] for key in ("mean", "std")}
    model = B601JointBrain(
        runs / "b601-algorithm-stage3-arm/all_history_rel",
        runs / "b601-intent-heads-20261201",
        cfg,
        {"observation.tactile": tactile},
    )
    model_load_ns = time.perf_counter_ns() - began
    noise = torch.randn(1, 50, 32, generator=torch.Generator().manual_seed(417)).cuda()
    token = secrets.token_hex(32)
    stop = threading.Event()
    calls = 0
    job = os.environ["SLURM_JOB_ID"]

    def authenticate(context):
        if not secrets.compare_digest(dict(context.invocation_metadata()).get("b601-auth", ""), token):
            context.abort(grpc.StatusCode.PERMISSION_DENIED, "authentication required")

    def predict(payload, context):
        nonlocal calls
        authenticate(context)
        context.send_initial_metadata((("b601-accepted", "1"),))
        begin = time.perf_counter_ns()
        with np.load(io.BytesIO(payload), allow_pickle=False) as item:
            meta = json.loads(str(item["meta"]))
            raw = {
                "task": [str(item["instruction"])],
                "observation.state": torch.from_numpy(item["state"].copy()).reshape(1, 7),
                "observation.tactile": torch.from_numpy(item["tactile"].copy()).reshape(1, 2),
            }
            for camera in ("front", "wrist"):
                pixels = item[camera]
                if pixels.shape != (480, 640, 3) or pixels.dtype != np.uint8:
                    context.abort(grpc.StatusCode.INVALID_ARGUMENT, "unexpected image geometry")
                raw["observation.images." + camera] = (
                    torch.from_numpy(pixels.copy()).permute(2, 0, 1).contiguous()[None]
                )
            window_keys = (
                "values",
                "valid_mask",
                "sequence",
                "target_timestamp_ns",
                "source_timestamp_ns",
                "age_ns",
            )
            window = SensorWindow(**{key: item[key] for key in window_keys})
            if (item["arrival_timestamp_ns"] > meta["source_ns"]).any():
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, "tactile sample arrived after the source")
        unpacked = time.perf_counter_ns()
        delay = int(meta.get("inject_server_block_ms", 0))
        if delay not in (0, 800):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "unexpected replay delay")
        if delay:
            time.sleep(delay / 1000)
        inference_start = time.perf_counter_ns()
        prediction = model.predict(
            raw,
            processor,
            meta["source_ns"],
            native_window=window,
            episode_start_ns=meta["episode_start_ns"],
            num_steps=2,
            noise=noise.clone(),
        )
        torch.cuda.synchronize()
        inference_end = time.perf_counter_ns()
        semantic = {k: float(v.item()) for k, v in vars(prediction["current"]).items()}
        arm = {k: (v.tolist() if isinstance(v, torch.Tensor) else v) for k, v in prediction["arm"].items()}
        assert arm["source_ns"] == meta["source_ns"]
        reply = {
            **meta,
            **arm,
            **semantic,
            "server_inference_ns": inference_end - inference_start,
            "server_unpack_ns": unpacked - begin,
            "server_block_ns": inference_start - unpacked,
            "server_call": calls,
            "model_load_ns": model_load_ns,
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
            "history_available": prediction["history_available"],
            "valid_history_samples": prediction["valid_history_samples"],
        }
        calls += 1
        return json.dumps(reply, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()

    def finish(request, context):
        authenticate(context)
        stop.set()
        return b"ok"

    server = grpc.server(
        ThreadPoolExecutor(max_workers=1), options=[("grpc.max_receive_message_length", 3_000_000)]
    )
    handlers = {
        name: grpc.unary_unary_rpc_method_handler(fn)
        for name, fn in {"Predict": predict, "Finish": finish}.items()
    }
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler("b601.Joint", handlers),))
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    ready = {
        "job": job,
        "gpu": gpu,
        "partition": os.environ["SLURM_JOB_PARTITION"],
        "cuda_visible_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "model_load_ns": model_load_ns,
        "node": socket.gethostname().split(".")[0],
        "port": port,
        "token": token,
        "node_public_key": Path("/etc/ssh/ssh_host_ed25519_key.pub").read_text().strip(),
        "arm_sha": model.arm.receipt["weights_sha256"],
        "history_sha": model.arm.receipt["history_encoder_sha"],
        "permission_file_sha": hashlib.sha256(
            (runs / "b601-intent-heads-20261201/task_order/history_permissions.safetensors").read_bytes()
        ).hexdigest(),
        "numeric_file_sha": hashlib.sha256(
            (runs / "b601-intent-heads-20261201/numeric_force.safetensors").read_bytes()
        ).hexdigest(),
        "server_file_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "joint_imports": {
            module: {
                "source": str(Path(sys.modules[module].__file__).resolve()),
                "sha256": hashlib.sha256(Path(sys.modules[module].__file__).read_bytes()).hexdigest(),
            }
            for module in (
                "b601_joint_brain",
                "load_b601_arm_candidate",
                "lerobot.policies.pi0.task_permissions",
            )
        },
    }
    temp = Path(f"ready-{job}.tmp")
    temp.write_text(json.dumps(ready))
    temp.replace(Path(f"ready-{job}.json"))
    print("Ready for recorded observations", job, gpu, flush=True)
    ended = stop.wait(22 * 60)
    server.stop(3).wait(4)
    print("RPC calls", calls, "client finished", ended, flush=True)
    Path(f"service-{job}.json").write_text(
        json.dumps(
            {
                "job": job,
                "gpu": gpu,
                "calls": calls,
                "finished_by_client": ended,
                "model_load_ns": model_load_ns,
                "arm_sha": ready["arm_sha"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    # Alternative H100 allocations share the authenticated service directory.
    with Path("stage4-service.lock").open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another allocation already serves this measurement", flush=True)
        else:
            main()
