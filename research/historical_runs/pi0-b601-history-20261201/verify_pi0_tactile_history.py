"""Verify a frozen B601 π0 checkpoint with native-rate history and time paired requests on one V100."""

import argparse
import csv
import inspect
import json
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_train_eval_datasets
from lerobot.datasets.sensor_window import SensorStreamReader, SensorWindow
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi0.modeling_pi0 import PI0Policy, PI0Pytorch
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from lerobot.utils.collate import lerobot_collate_fn

PILOT = "pi0-b601-tactile-20261127-7a21"
RUNS = {
    "7816e7b8-4bfe-4650-ac69-aa9c9383cb0c": ("bottle", 522, 656),
    "9d6d8602-f8c4-4377-bbde-326fb7bc955a": ("plush", 567, 682),
}
CAMERAS = {
    "observation.images.front": "observation.images.base_0_rgb",
    "observation.images.wrist": "observation.images.left_wrist_0_rgb",
}
STREAM = "gripper_force"
TACTILE = "observation.tactile"
KEEP_RECENT = 20
ENCODER_SEED = 1201
NOISE_SEED = 417
ORDER_SEED = 20261201


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


@dataclass
class Frame:
    key: str
    inputs: dict
    history: SensorWindow
    anchor_ns: int
    evidence: dict


def load_frames(project, cfg):
    index_path = project / "code/examples/force_teacher/teacher_pilot_index.json"
    entries = {e["run_uid"]: e for e in json.loads(index_path.read_text(encoding="utf-8-sig"))["episodes"]}
    dc = DatasetConfig(
        "local/b601_demos",
        root=str(project / "data/b601_demos"),
        teacher_pilot_index=str(index_path),
        held_out_run_uids=list(RUNS),
        video_backend="pyav",
        use_imagenet_stats=False,
    )
    train, held = make_train_eval_datasets(
        TrainPipelineConfig(policy=cfg, dataset=dc, rename_map=CAMERAS, num_workers=0)
    )
    assert len(train) == 11450 and len(held) == 2667 and set(train.run_uids).isdisjoint(RUNS)
    assert held.meta.fps == 50
    frames = {}
    for uid, (name, steady, exit_frame) in RUNS.items():
        part = held.run_uids.index(uid)
        entry = entries[uid]
        root = held.parts[part].root
        eid = entry["episode_index"]
        reader = SensorStreamReader(root, instance=STREAM, episode_uid=entry["episode_uid"])
        channels = [f["name"] for f in reader.manifest["streams"][STREAM]["semantic_features"]]
        assert channels == ["left.normal_force", "right.normal_force"], channels
        raw_rows = {r["sequence"]: r for r in reader.read_raw()}
        for number in (0, 25, steady, exit_frame):
            raw = lerobot_collate_fn([held[(held.ends[part - 1] if part else 0) + number]])
            assert int(raw["frame_index"][0]) == number and raw["task"] == [entry["task"]]
            anchor = int(reader.frame_anchor(eid, number))
            tic = time.perf_counter()
            window = reader.get_window(anchor, 1500, target_hz=None)
            read_ms = (time.perf_counter() - tic) * 1000
            order = np.lexsort((window.sequence, window.source_timestamp_ns))
            window = SensorWindow(**{k: v[order] for k, v in window.as_dict().items()})
            selected_raw = [raw_rows[int(seq)] for seq in window.sequence]
            times = window.source_timestamp_ns
            arrivals = np.array([r["arrival_timestamp_ns"] for r in selected_raw], dtype=np.int64)
            np.testing.assert_array_equal(times, [r["timestamp_ns"] for r in selected_raw])
            assert (
                np.all(times > anchor - 1_500_000_000)
                and np.all(times <= anchor)
                and np.all(arrivals <= anchor)
            )
            valid_ids = np.flatnonzero(window.valid_mask)
            assert len(valid_ids) and all(selected_raw[j]["is_valid"] for j in valid_ids)
            physical = raw[TACTILE].numpy()[0]
            np.testing.assert_allclose(window.values[valid_ids[-1]], physical, rtol=0, atol=1e-6)
            inputs = {k: raw[k] for k in (*CAMERAS, "task", "observation.state", TACTILE)}
            for cam in CAMERAS:
                if inputs[cam].dtype != torch.uint8:
                    inputs[cam] = (inputs[cam] * 255).round().clamp(0, 255).to(torch.uint8)
            key = f"{name}_{number}"
            frames[key] = Frame(
                key,
                inputs,
                window,
                anchor,
                {
                    "run_uid": uid,
                    "episode_uid": entry["episode_uid"],
                    "frame": number,
                    "teacher_hold": bool(raw["gripper_hold"][0, 0]),
                    "task": raw["task"][0],
                    "anchor_ns": anchor,
                    "valid_samples": len(valid_ids),
                    "total_rows": len(times),
                    "span_ms": float((times[valid_ids[-1]] - times[valid_ids[0]]) / 1e6),
                    "latest_measurement_before_anchor_ms": float((anchor - times[valid_ids[-1]]) / 1e6),
                    "latest_arrival_before_anchor_ms": float((anchor - arrivals.max()) / 1e6),
                    "max_sample_gap_ms": float(np.diff(times).max(initial=0) / 1e6),
                    "sequence_gaps": int(np.count_nonzero(np.diff(window.sequence) != 1)),
                    "current_force_N": physical.tolist(),
                    "read_window_ms": read_ms,
                },
            )
            if number in (steady, exit_frame):
                assert len(times) == len(valid_ids) == 600
                assert frames[key].evidence["sequence_gaps"] == 0 and np.diff(times).max() <= 5_000_000
                assert frames[key].evidence["teacher_hold"] == (number == steady)
    return frames, train.meta.stats[TACTILE], list(held.meta.features["action"]["names"])


def primary_frames(frames):
    return [frames[f"{name}_{n}"] for name, steady, exit_frame in RUNS.values() for n in (steady, exit_frame)]


class Requests:
    def __init__(self, cfg, ckpt, encoder):
        self.policy = (
            PI0Policy.from_pretrained(ckpt, config=cfg, local_files_only=True).eval().requires_grad_(False)
        )
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=ckpt)
        self.encoder = encoder
        self.noise = torch.randn(
            1, cfg.chunk_size, cfg.max_action_dim, generator=torch.Generator().manual_seed(NOISE_SEED)
        ).cuda()
        self.gpu_start, self.gpu_end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        assert self.policy.model.state_proj.weight.dtype == torch.float32
        assert self.policy.model.state_proj.out_features == 1024
        assert not any(p.requires_grad for p in self.policy.parameters())

    def predict(self, frame, history=None, enabled=False, steps=10, capture_logits=False, timed=False):
        logits = []
        hook = None
        if capture_logits:
            hook = self.policy.model.mode_head.register_forward_hook(
                lambda _m, _args, out: logits.append(out)
            )
        try:
            torch.cuda.synchronize()
            tic = time.perf_counter()
            batch = _preprocess_dataset_batch(dict(frame.inputs), list(CAMERAS), CAMERAS, self.pre)
            args = {"num_steps": steps, "noise": self.noise.clone()}
            token = self.encoder(history, frame.anchor_ns) if enabled else None
            if token is not None:
                args["tactile_history_token"] = token
            if timed:
                self.gpu_start.record()
            actions, modes = self.policy.predict_action_and_mode_chunk(batch, **args)
            if timed:
                self.gpu_end.record()
            actions = self.post(actions).cpu()
            modes = modes.cpu()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - tic) * 1000
        finally:
            if hook is not None:
                hook.remove()
        assert actions.shape == (1, 50, 7) and modes.shape == (1, 50)
        assert torch.isfinite(actions).all() and torch.isfinite(modes).all()
        result = {"action": actions[0].numpy(), "prob": modes[0].numpy()}
        if capture_logits:
            assert len(logits) == 1
            result["logit"] = logits[0][0].cpu().numpy()
        latency = (elapsed, self.gpu_start.elapsed_time(self.gpu_end) if timed else 0.0)
        return result, token is not None, latency


def difference(original, changed):
    da = changed["action"] - original["action"]
    dp = changed["prob"] - original["prob"]
    dz = changed["logit"] - original["logit"]
    return {
        "first_action_delta_deg": da[0].tolist(),
        "max_abs_action_delta_deg": np.abs(da).max(axis=0).tolist(),
        "first_hold_probability_delta": float(dp[0]),
        "max_abs_hold_probability_delta": float(np.abs(dp).max()),
        "first_logit_delta": float(dz[0]),
        "max_abs_logit_delta": float(np.abs(dz).max()),
    }


def readout(req, frame, history=None, enabled=False, steps=10):
    return req.predict(frame, history, enabled, steps=steps, capture_logits=True)[:2]


def original_outputs(req, frames, old, out):
    archive, previous = {}, {}
    for frame in frames.values():
        values, _ = readout(req, frame)
        archive.update({f"{frame.key}__{k}": v for k, v in values.items()})
    for frame, record in zip(primary_frames(frames), old["predictions"], strict=True):
        assert record["run_uid"] == frame.evidence["run_uid"] and record["frame"] == frame.evidence["frame"]
        values, _ = readout(req, frame, steps=2)
        np.testing.assert_allclose(values["action"][0], record["first_action"], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(values["prob"][0], record["first_hold_probability"], atol=1e-6, rtol=0)
        previous[frame.key] = {
            "first_action_max_abs_deg": float(np.max(np.abs(values["action"][0] - record["first_action"]))),
            "first_probability_abs": abs(float(values["prob"][0]) - record["first_hold_probability"]),
        }
    np.savez_compressed(out / "original_outputs.npz", **archive)
    save_json(out / "checkpoint_reproduction.json", previous)
    print("Original checkpoint and four archived predictions verified.", flush=True)


def check_wiring(req, frames, axis_names, out):
    reference = np.load(out / "original_outputs.npz")
    details, arrays = {}, {}
    for frame in frames.values():
        a, _ = readout(req, frame)
        ref = {k: reference[f"{frame.key}__{k}"] for k in a}
        for k, v in a.items():
            np.testing.assert_allclose(v, ref[k], atol=1e-6, rtol=1e-6)
        b, used = readout(req, frame, frame.history, True)
        rec = {
            "window": frame.evidence,
            "uses_history_token": used,
            "baseline_reproduction": difference(ref, a),
        }
        details[frame.key] = rec
        for label, result in (("A", a), ("original_history", b)):
            arrays.update({f"{frame.key}__{label}__{k}": v for k, v in result.items()})
        if frame.evidence["frame"] in (0, 25):
            assert used == (frame.evidence["frame"] == 25)
            rec["history_vs_current"] = difference(a, b)
            if not used:
                for k in a:
                    np.testing.assert_array_equal(a[k], b[k])
            continue

        assert used
        name, steady, exit_frame = RUNS[frame.evidence["run_uid"]]
        other = frames[f"{name}_{exit_frame if frame.evidence['frame'] == steady else steady}"]
        native = frame.history
        exchanged = native.values.copy()
        exchanged[:-KEEP_RECENT] = other.history.values[:-KEEP_RECENT]
        reversed_values = native.values.copy()
        reversed_values[:-KEEP_RECENT] = native.values[:-KEEP_RECENT][::-1]
        rec["latest_20_span_ms"] = float(
            (native.source_timestamp_ns[-1] - native.source_timestamp_ns[-KEEP_RECENT]) / 1e6
        )
        rec["comparisons"] = {}
        for condition, samples, enable in (
            ("repeat", native.values, True),
            ("exchange", exchanged, True),
            ("reverse", reversed_values, True),
            ("exchange_repeat", exchanged, True),
            ("disabled_exchange", exchanged, False),
        ):
            np.testing.assert_array_equal(samples[-KEEP_RECENT:], native.values[-KEEP_RECENT:])
            if condition in {"exchange", "reverse"}:
                assert not np.array_equal(samples, native.values)
            result, active = readout(req, frame, replace(native, values=samples), enable)
            assert active == enable
            rec["comparisons"][condition] = difference(b if enable else a, result)
            arrays.update({f"{frame.key}__{condition}__{k}": v for k, v in result.items()})
            if condition == "disabled_exchange":
                for k in result:
                    np.testing.assert_array_equal(result[k], a[k])
        print("Wiring checked", frame.key, flush=True)
    np.savez_compressed(out / "probe_outputs.npz", **arrays)
    save_json(out / "wiring.json", {"axis_names": axis_names, "frames": details})


def measure(req, frames, out):
    selection = primary_frames(frames)
    for i in range(8):
        frame = selection[i % len(selection)]
        for enabled in (False, True):
            req.predict(frame, frame.history, enabled, timed=True)
    rng = np.random.default_rng(ORDER_SEED)
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(
            [
                "pair",
                "block",
                "frame",
                "order",
                "A_ms",
                "B_ms",
                "B_minus_A_ms",
                "A_pi0_cuda_ms",
                "B_pi0_cuda_ms",
            ]
        )
        for block in range(25):
            order = [(frame, first) for frame in selection for first in ("A", "B")]
            rng.shuffle(order)
            for position, (frame, first) in enumerate(order):
                durations = {}
                for variant in ("A", "B") if first == "A" else ("B", "A"):
                    _, used, durations[variant] = req.predict(
                        frame, frame.history, variant == "B", timed=True
                    )
                    assert used == (variant == "B")
                a, b = durations["A"], durations["B"]
                writer.writerow(
                    [
                        block * 8 + position + 1,
                        block + 1,
                        frame.key,
                        first + ("B" if first == "A" else "A"),
                        a[0],
                        b[0],
                        b[0] - a[0],
                        a[1],
                        b[1],
                    ]
                )
            target.flush()
            if (block + 1) % 5 == 0:
                print("Timed pairs", (block + 1) * 8, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.home() / "work/force-vla")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--original", action="store_true", help="Run against the unmodified pilot source tree."
    )
    args = parser.parse_args()
    supports_history = "tactile_history_token" in inspect.signature(PI0Pytorch.embed_suffix).parameters
    assert supports_history == (not args.original), inspect.getfile(PI0Pytorch)
    prior = args.project / "runs" / PILOT
    ckpt = prior / "training-v2/checkpoints/000016/pretrained_model"
    cfg = PreTrainedConfig.from_pretrained(ckpt, cli_overrides=["--device=cuda"])
    assert (
        cfg.b601_tactile_mode
        and cfg.dtype == "float32"
        and cfg.chunk_size == 50
        and cfg.num_inference_steps == 10
    )
    assert "V100" in torch.cuda.get_device_name()
    torch.manual_seed(NOISE_SEED)
    frames, train_stats, names = load_frames(args.project, cfg)
    encoder = None
    if not args.original:
        from lerobot.policies.pi0.tactile_history import NativeForceHistoryEncoder

        steps = json.loads((ckpt / "policy_preprocessor.json").read_text())["steps"]
        normalizer = next(s for s in steps if s["registry_name"] == "normalizer_processor")
        state = load_file(ckpt / normalizer["state_file"])
        mean, std = [state[f"{TACTILE}.{key}"] for key in ("mean", "std")]
        for k, value in (("mean", mean), ("std", std)):
            torch.testing.assert_close(
                value.float(), torch.as_tensor(train_stats[k]).float(), atol=1e-6, rtol=1e-6
            )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(ENCODER_SEED)
            encoder = NativeForceHistoryEncoder(mean, std, normalizer["config"]["eps"], 1024)
        save_file(encoder.state_dict(), args.out / "history_encoder.safetensors")
        encoder = encoder.cuda().eval().requires_grad_(False)
    print("Loading frozen policy on", torch.cuda.get_device_name(), flush=True)
    req = Requests(cfg, ckpt, encoder)
    if args.original:
        original_outputs(req, frames, json.loads((prior / "step16-verify2.json").read_text()), args.out)
        return
    # Verify the last raw pair reaches one identical normalization through both input paths.
    for frame in frames.values():
        batch = _preprocess_dataset_batch(dict(frame.inputs), list(CAMERAS), CAMERAS, req.pre)
        last = torch.as_tensor(
            frame.history.values[np.flatnonzero(frame.history.valid_mask)[-1]], device="cuda"
        )
        torch.testing.assert_close(
            (last - encoder.mean) / encoder.denominator, batch[TACTILE], atol=1e-6, rtol=1e-6
        )
    check_wiring(req, frames, names, args.out)
    measure(req, frames, args.out)
    save_json(
        args.out / "execution.json",
        {
            "node": os.uname().nodename,
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "gpu": torch.cuda.get_device_name(),
            "gpu_bytes": torch.cuda.get_device_properties(0).total_memory,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "checkpoint": str(ckpt),
            "dtype": cfg.dtype,
            "batch": 1,
            "denoising_steps": 10,
            "chunk": 50,
            "encoder_seed": ENCODER_SEED,
            "noise_seed": NOISE_SEED,
            "order_seed": ORDER_SEED,
            "tactile_mean_N": mean.tolist(),
            "tactile_std_N": std.tolist(),
            "normalizer_eps": normalizer["config"]["eps"],
            "warmups_per_variant": 8,
            "pairs": 200,
            "frames": [f.key for f in primary_frames(frames)],
            "frozen_encoder_parameters": sum(p.numel() for p in encoder.parameters()),
            "axes": names,
            "train_frames": 11450,
            "held_out_frames": 2667,
        },
    )


if __name__ == "__main__":
    main()
