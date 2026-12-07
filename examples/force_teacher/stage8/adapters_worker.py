"""Run a single native checkpoint using its original local source, tokenizer and action decoder."""

import hashlib
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
from adapters_io import read_packet, write_packet

ROOT = Path(__file__).resolve().parents[3]
PAIR = ROOT / "outputs/b601_stage5_paired500"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def runtime_identity(policy, pre):
    return {
        "torch": torch.__version__,
        "device": policy.config.device,
        "model_source_sha256": sha(sys.modules[type(policy).__module__].__file__),
        "processor_types": [type(x).__name__ for x in pre.steps],
    }


def load_a6(device):
    sys.path.insert(0, str(PAIR / "inference"))
    import export_predictions as native
    from safetensors.numpy import load_file

    folder = ROOT / "outputs/b601_stage6/training/extend/checkpoints/001000/pretrained_model"
    expected = "a02d240e60b7087deef5480a297209c5df3613f2cf75016c8a34c4a0d9529134"
    if sha(folder / "model.safetensors") != expected:
        raise ValueError("The frozen A6-U1000 weight hash differs")
    cfg = native.PreTrainedConfig.from_pretrained(folder, local_files_only=True)
    cfg.device = device
    policy = native._load_policy(folder, cfg)
    pre, post = native.make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=str(folder),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    rel = next(x for x in pre.steps if isinstance(x, native.RelativeActionsProcessorStep))
    abs_step = next(x for x in post.steps if isinstance(x, native.AbsoluteActionsProcessorStep))
    assert rel.enabled and abs_step.relative_step is rel and rel._build_mask(6) == [True] * 6
    noise, noise_sha = native.load_paired_noise(PAIR / "protocol.json")
    noise = noise.to(device)
    stats_file = next(folder.glob("*unnormalizer*safetensors"))
    stats = load_file(stats_file)
    rename = json.loads((folder / "train_config.json").read_bytes())["rename_map"]
    identity = dict(
        model_id="V0-pi0-A6",
        version="A6-uniform-001000",
        weight_sha256=expected,
        path=str(folder),
        noise_sha256=noise_sha,
        mapped_names=cfg.action_feature_names,
        mean=stats["action.mean"].tolist(),
        std=stats["action.std"].tolist(),
        encoding="50 x 6 normalized source-relative joint deltas; mean/std then add source degrees",
        calibration_sha256=sha(stats_file),
        tokenizer_sha256=sha(folder / "tokenizer/tokenizer.json"),
        native_loader_sha256=sha(native.__file__),
        **runtime_identity(policy, pre),
    )

    def forward(images, state, task):
        raw = {"task": [task], "observation.state": torch.from_numpy(state)[None]}
        for name, image in images.items():
            raw["observation.images." + name] = torch.from_numpy(image).permute(2, 0, 1).contiguous()[None]
        batch = native._preprocess_dataset_batch(raw, list(rename), rename, pre)
        with torch.inference_mode():
            pred = policy.predict_action_chunk(batch, noise=noise.clone(), num_steps=10)
            physical = post(pred)
        return pred, physical, batch

    return identity, forward


def load_pi05(device):
    sys.path.insert(0, str(ROOT / "outputs/pi05_rtx5070_20261120"))
    import benchmark as previous

    base = previous.base
    policy, checkpoint = base.load_policy()
    if device == "cuda":
        previous.place_policy(policy, "cuda-bf16")
    manifest = base.read(next((base.RECORDING / "meta/teacher_episodes").glob("*.json")))
    names = [k + ".pos" for k in manifest["joint_names"]]
    pre, post, mapping = base.processors(policy.config, names)
    generator = torch.Generator(device="cpu").manual_seed(base.SEED)
    noise = torch.randn((1, 50, 32), generator=generator, dtype=torch.float32)
    noise_sha = hashlib.sha256(noise.numpy().tobytes()).hexdigest()
    assert noise_sha == "6e7b44727a9f5850871930f9694f4e21217b07a17fd1c4108144ef50342f07f9"
    stats = mapping["quantiles"]["action"]
    identity = dict(
        model_id="V1-pi05-base",
        version=base.REV,
        weight_sha256=checkpoint["sha256"],
        path=checkpoint["path"],
        noise_sha256=noise_sha,
        mapped_names=names,
        **stats,
        encoding="50 x 32 normalized policy slots; first 7 mapped to absolute B601 degrees using T01 quantiles (engineering assumption)",
        calibration_sha256=mapping["stats_sha256"],
        tokenizer_sha256=mapping["tokenizer_sha256"],
        native_loader_sha256=sha(base.__file__),
        **runtime_identity(policy, pre),
    )
    noise = noise.to(device)

    def forward(images, state, task):
        inputs = {base.OBS_STATE: torch.from_numpy(state), "task": task}
        for name, image in images.items():
            inputs[base.VIEWS["observation.images." + name]] = (
                torch.from_numpy(image).permute(2, 0, 1).contiguous().float() / 255
            )
        batch = pre(inputs)
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
        with torch.inference_mode(), amp:
            pred = policy.predict_action_chunk(batch, noise=noise.clone())
        physical = post(pred[:, :, :7])
        return pred, physical, batch

    return identity, forward


def main():
    """Reserve stdout for binary packets, including when third-party model loading prints messages."""
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    model, device = sys.argv[1:]
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    identity, forward = (load_a6 if model == "V0" else load_pi05)(device)
    write_packet(output, identity=json.dumps(identity))
    while True:
        try:
            item = read_packet(sys.stdin.buffer)
        except EOFError:
            return
        pred, phys, batch = forward(
            {s: item[s] for s in ("front", "wrist")}, item["state"], item["instruction"].item()
        )
        mask = batch["observation.language.attention_mask"].bool()
        audit = {
            "tokens": batch["observation.language.tokens"][mask].cpu().tolist(),
            "normalized_state": batch["observation.state"].detach().float().cpu().flatten().tolist(),
        }
        write_packet(
            output,
            raw=pred[0].detach().float().cpu().numpy(),
            decoded=phys[0].detach().float().cpu().numpy(),
            seq=item["seq"],
            ns=item["ns"],
            audit=json.dumps(audit),
        )


if __name__ == "__main__":
    main()
