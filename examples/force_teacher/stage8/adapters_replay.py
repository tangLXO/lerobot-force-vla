"""Compare live adapters on identical stored camera pixels, original language and seven measured joints."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.force_control.async_plan import Attempt, Observation

from .adapters import AdapterObservation, MockDeltaAdapter, NativeVLAAdapter
from .adapters_local import ROOT, LocalNativeBackend

DEFAULT_OUT = ROOT / "outputs/b601_stage8_engineering/portability"
RECORDING = ROOT / "outputs/teacher_bottle_transfer_20261119"
FRAMES = (0, 456, 457, 922)


def array_hash(array):
    """Hash canonical contiguous array payload bytes."""
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def recorded(frames=FRAMES):
    """Read four matched observations, including both sides of actual first contact."""
    manifest = json.loads(next((RECORDING / "meta/teacher_episodes").glob("*.json")).read_bytes())
    reference = json.loads((ROOT / "outputs/pi05_offline_bottle_20261120/receipt.json").read_bytes())
    previous = {r["frame"]: r for r in reference["frames"]}
    episode = LeRobotDataset(
        manifest["config"]["repo_id"], root=RECORDING, episodes=[0], video_backend="pyav"
    )
    evidence = RECORDING / manifest["files"]["frames"]["path"]
    with evidence.open(encoding="utf-8") as stream:
        anchors = {i: json.loads(line) for i, line in enumerate(stream) if i in frames}
    attempt = Attempt("stage8:bottle", 1, manifest["episode_uid"], 1, "bottle")
    for i in frames:
        sample = episode[i]
        q = tuple(sample["observation.state"].numpy().astype(float))
        rgb = {}
        for name in ("front", "wrist"):
            key = "observation.images." + name
            image = sample[key].numpy()
            if i in previous:
                assert array_hash(image) == previous[i]["image_rgb01_float32_sha256"][key]
            rgb[name] = np.rint(np.moveaxis(image, 0, -1) * 255).astype(np.uint8)
            np.testing.assert_array_equal(np.moveaxis(rgb[name], -1, 0).astype(np.float32) / 255, image)
        if i in previous:
            assert sample["task"] == previous[i]["task"] and list(q) == previous[i]["state_deg"]
        assert int(sample["frame_index"]) == i
        source = Observation(attempt, i, anchors[i]["decision_anchor_ns"], q[:6])
        yield AdapterObservation(source, q[6], rgb, sample["task"])


def run(adapter, identity, out, *, backend=None):
    """Exercise the prediction and Owner conversion methods and preserve all source and output bytes."""
    out.mkdir(parents=True, exist_ok=True)
    if (out / "receipt.json").exists() or any(out.glob("frame_*.npz")):
        raise FileExistsError(f"Use a new --out directory to preserve the existing inference at {out}")
    samples = []
    for obs in recorded():
        chunk = adapter.predict(obs)
        exported = chunk.to_brain_chunk()
        frame = obs.source.sequence
        path = out / f"frame_{frame:04d}.npz"
        gripper = np.asarray([] if chunk.gripper_deg is None else chunk.gripper_deg)
        np.savez_compressed(
            path,
            raw=chunk.raw,
            arm_deg=chunk.arm_deg,
            gripper_deg=gripper,
            owner_arm_deg=exported.arm.arm_deg,
            measured_state_deg=obs.state,
        )
        audit = {} if backend is None else backend.last_audit
        data = dict(
            frame=frame,
            source_ns=obs.source.captured_ns,
            language=obs.instruction,
            camera_rgb8_sha256={k: array_hash(v) for k, v in obs.images.items()},
            measured_state_hash=array_hash(obs.state),
            raw_shape=list(chunk.raw.shape),
            raw_sha256=array_hash(chunk.raw),
            output_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            period_ns=chunk.period_ns,
            effective_owner_slots=len(exported.arm.arm_deg),
            first_arm_deg=chunk.arm_deg[0],
            first_gripper_deg=None if not gripper.size else float(gripper[0]),
            model_intent=None if chunk.model_intent is None else chunk.model_intent.to_payload(),
            **audit,
        )
        if chunk.model_id == "V1-pi05-base" and frame != 457:
            profile = "cuda_bf16" if identity["device"] == "cuda" else "cpu_check"
            old = ROOT / f"outputs/pi05_rtx5070_20261120/{profile}"
            old_raw = np.load(old / f"frame_{frame:04d}_raw.npy").reshape(50, 32)
            old_deg = np.load(old / f"frame_{frame:04d}_degrees.npy").reshape(50, 7)
            decoded = np.column_stack([chunk.arm_deg, gripper])
            data["historical_same_profile_max_raw"] = float(np.max(np.abs(chunk.raw - old_raw)))
            data["historical_same_profile_max_degrees"] = float(np.max(np.abs(decoded - old_deg)))
        samples.append(data)
    receipt = {
        "identity": identity,
        "samples": samples,
        "source_run_uid": "59db3149-aa21-4f5c-bcf7-ed3586188990",
        "source_episode_uid": obs.source.attempt.grasp,
        "hardware_actions": 0,
        "optimizer_updates": 0,
    }
    (out / "receipt.json").write_text(json.dumps(receipt, allow_nan=False, indent=2) + "\n", encoding="utf8")
    print(identity["model_id"], [(r["frame"], r["raw_shape"]) for r in samples], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("V0", "V1", "V2"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.model == "V2":
        mock = MockDeltaAdapter()
        run(mock, {"model_id": mock.model_id, "version": "mock/1"}, args.out / "V2")
    else:
        with LocalNativeBackend(args.model, device=args.device) as worker:
            run(NativeVLAAdapter(worker), worker.identity, args.out / args.model, backend=worker)
