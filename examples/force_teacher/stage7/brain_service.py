"""Versioned loopback gRPC service for six-axis policy chunks. There is no actuator on this host."""

import argparse
import hashlib
import io
import json
import os
import secrets
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grpc
import numpy as np

VERSION = "b601-stage7-rpc/1"
METHOD = "/b601.Stage7/Predict"
FINISH = "/b601.Stage7/Finish"
MAX_BYTES = 3_500_000
OPTIONS = (("grpc.max_receive_message_length", MAX_BYTES), ("grpc.max_send_message_length", MAX_BYTES))
CAMERAS = ("front", "wrist")
CLOCK = time.perf_counter_ns


def encode_observation(scope, sequence, captured_ns, state, images, instruction, *, mock_phase=None):
    meta = {
        "protocol": VERSION,
        "attempt": scope,
        "sequence": sequence,
        "source_ns": captured_ns,
        "instruction": instruction,
    }
    if mock_phase is not None:
        meta["mock_phase"] = mock_phase
    stream = io.BytesIO()
    np.savez(
        stream, meta=json.dumps(meta, allow_nan=False), state=np.asarray(state, dtype=np.float32), **images
    )
    return stream.getvalue()


def unpack(payload):
    with np.load(io.BytesIO(payload), allow_pickle=False) as obs:
        if set(obs.files) != {"meta", "state", *CAMERAS}:
            raise ValueError("Expected state and two named RGB images")
        meta = json.loads(str(obs["meta"]))
        state = obs["state"]
        images = {k: obs[k] for k in CAMERAS}
    if (
        meta["protocol"] != VERSION
        or not isinstance(meta["instruction"], str)
        or not meta["instruction"].strip()
    ):
        raise ValueError("Invalid protocol or instruction")
    scope = meta["attempt"]
    for key in ("task", "grasp", "object_id"):
        if not isinstance(scope[key], str) or not scope[key].strip():
            raise ValueError("Invalid attempt identity")
    for value in (scope["revision"], scope["owner_epoch"], meta["source_ns"], meta["sequence"]):
        if type(value) is not int or value < 0:
            raise ValueError("Invalid attempt revision or source clock")
    if state.shape != (7,) or state.dtype != np.float32 or not np.all(np.isfinite(state)):
        raise ValueError("Expected seven finite measured joint angles")
    if any(img.shape != (480, 640, 3) or img.dtype != np.uint8 for img in images.values()):
        raise ValueError("Expected two 640 by 480 uint8 RGB images")
    return meta, state, images


class ScriptedBrain:
    """Explicit simulated task authorizations for transport and arbitration tests."""

    identity = {"backend": "scripted"}

    def predict(self, meta, state, images):
        phase = meta.get("mock_phase", "arm_only")
        if phase == "arm_only":
            return {"arm_deg": [state[:6].tolist()] * 50}
        if phase not in {"position", "feedback", "release"}:
            raise ValueError("Unknown simulated mode")
        from lerobot.force_control.async_plan import Attempt
        from lerobot.force_student.task_condition import TaskIntent

        intent = TaskIntent(
            attempt=Attempt(**meta["attempt"]),
            sequence=meta["sequence"],
            source_ns=meta["source_ns"],
            producer="stage7_scripted_v1",
            condition=None,
            mode="force_feedback" if phase == "feedback" else "position_follow",
            grasp_probability=None if phase == "release" else 1.0,
            release_probability=1.0 if phase == "release" else None,
        )
        gripper = float(state[6]) - (1.0 if phase == "release" else 0.0)
        return {
            "arm_deg": [state[:6].tolist()] * 50,
            "gripper_deg": [gripper] * 50,
            "intent": intent.to_payload(),
        }


class NativeA6:
    """Use the frozen evaluation loader, camera preprocessing, relative/absolute pair and fixed noise."""

    def __init__(self, checkpoint, protocol, steps, *, device="cuda"):
        import torch
        from export_predictions import (
            PreTrainedConfig,
            _digest,
            _load_policy,
            _preprocess_dataset_batch,
            load_paired_noise,
            make_pre_post_processors,
        )

        self.torch = torch
        config = PreTrainedConfig.from_pretrained(
            checkpoint, local_files_only=True, cli_overrides=[f"--device={device}"]
        )
        if tuple(config.output_features["action"].shape) != (6,) or not config.use_relative_actions:
            raise ValueError("The native backend requires an A6 relative-action checkpoint")
        self.rename = json.loads((checkpoint / "train_config.json").read_bytes())["rename_map"]
        self.policy = _load_policy(checkpoint, config)
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=str(checkpoint),
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.process = _preprocess_dataset_batch
        noise, noise_sha = load_paired_noise(protocol)
        self.noise = noise.to(config.device)
        self.steps = steps
        self.identity = {
            "backend": "native_a6",
            "checkpoint": str(checkpoint.resolve()),
            "denoising_steps": steps,
            "model_sha256": _digest(checkpoint / "model.safetensors"),
            "noise_sha256": noise_sha,
            "device": device,
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "output": "absolute_degrees_50x6",
        }

    def predict(self, meta, state, images):
        if "mock_phase" in meta:
            raise ValueError("Simulator phase is not a policy input")
        torch = self.torch
        with torch.inference_mode():
            raw = {"task": [meta["instruction"]], "observation.state": torch.from_numpy(state)[None]}
            for name, image in images.items():
                raw["observation.images." + name] = (
                    torch.from_numpy(image).permute(2, 0, 1).contiguous()[None]
                )
            obs = self.process(raw, list(self.rename), self.rename, self.pre)
            chunk = self.policy.predict_action_chunk(obs, noise=self.noise.clone(), num_steps=self.steps)
            deg = self.post(chunk).detach().float().cpu().numpy()
        if deg.shape != (1, 50, 6) or not np.isfinite(deg).all():
            raise ValueError("Invalid native A6 result")
        return {"arm_deg": deg[0].tolist()}


class BrainService:
    """One model worker serializes stateful preprocessing and its matching postprocessor."""

    def __init__(self, brain, token, port=0):
        self.brain = brain
        self.token = token
        self.finished = threading.Event()
        self.calls = 0
        self.server = grpc.server(ThreadPoolExecutor(max_workers=1), options=OPTIONS)
        methods = {"Predict": self._predict, "Finish": self._finish}
        handlers = {key: grpc.unary_unary_rpc_method_handler(value) for key, value in methods.items()}
        self.server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler("b601.Stage7", handlers),))
        self.port = self.server.add_insecure_port(f"127.0.0.1:{port}")
        if not self.port:
            raise RuntimeError("Could not bind loopback service")

    def _authenticate(self, ctx):
        if not secrets.compare_digest(dict(ctx.invocation_metadata()).get("b601-auth", ""), self.token):
            ctx.abort(grpc.StatusCode.PERMISSION_DENIED, "Authentication required")

    def _predict(self, payload, ctx):
        self._authenticate(ctx)
        start = CLOCK()
        try:
            meta, state, images = unpack(payload)
            began = CLOCK()
            output = self.brain.predict(meta, state, images)
            ended = CLOCK()
        except (ValueError, KeyError, TypeError) as exc:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        self.calls += 1
        reply = {k: meta[k] for k in ("protocol", "attempt", "sequence", "source_ns")}
        reply.update(
            output,
            backend=self.brain.identity["backend"],
            representation="absolute",
            source_arm_deg=state[:6].tolist(),
            payload_sha256=hashlib.sha256(payload).hexdigest(),
            server_inference_ns=ended - began,
            server_unpack_ns=began - start,
        )
        return json.dumps(reply, allow_nan=False, separators=(",", ":")).encode()

    def _finish(self, payload, ctx):
        self._authenticate(ctx)
        self.finished.set()
        return b"ok"

    def __enter__(self):
        self.server.start()
        return self

    def __exit__(self, *args):
        self.server.stop(1).wait(4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("native_a6", "scripted"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--steps", type=int, choices=(2, 10), default=10)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=300)
    args = parser.parse_args()
    if args.backend == "native_a6" and (not args.checkpoint or not args.protocol):
        parser.error("native_a6 requires a checkpoint and paired protocol")
    began = CLOCK()
    brain = (
        NativeA6(args.checkpoint, args.protocol, args.steps, device=args.device)
        if args.backend == "native_a6"
        else ScriptedBrain()
    )
    identity = dict(
        brain.identity,
        model_load_ms=(CLOCK() - began) / 1e6,
        protocol=VERSION,
        job=os.environ.get("SLURM_JOB_ID"),
        node=socket.gethostname().split(".")[0],
        service_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    token = secrets.token_hex(32)
    with BrainService(brain, token) as service:
        ready = dict(identity, port=service.port, token=token)
        hostkey = Path("/etc/ssh/ssh_host_ed25519_key.pub")
        if hostkey.is_file():
            ready["host_key"] = hostkey.read_text().strip()
        temp = args.ready.with_suffix(".tmp")
        fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w") as stream:
            json.dump(ready, stream)
        temp.replace(args.ready)
        try:
            clean = service.finished.wait(args.max_seconds)
        finally:
            args.ready.unlink(missing_ok=True)
    print(json.dumps(dict(identity, calls=service.calls, finished_by_client=clean)), flush=True)


if __name__ == "__main__":
    main()
