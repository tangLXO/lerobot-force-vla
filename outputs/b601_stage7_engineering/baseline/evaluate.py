"""Evaluate the two real A6-1000 weights on the original recordings and frozen noise bank."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import probe
import torch

HERE = Path(__file__).resolve().parent
OLD = Path(os.environ["STAGE6_RUN"])
SEEDS = (417, *probe.SEEDS)
DENOISING = (2, 10)


@torch.inference_mode()
def run(arm):
    """Reuse the historical 417 packet for uniform and obtain each missing draw."""
    probe.ROOT = OLD
    uniform = OLD / "training/extend"
    training = uniform if arm == "uniform" else HERE / "balanced"
    checkpoint = training / "checkpoints/001000"
    folder = checkpoint / "pretrained_model"
    state = json.loads((checkpoint / "training_state/teacher_budget.json").read_text())
    assert state == {"micro_batch_steps": 1000, "optimizer_updates": 1000, "samples_seen": 2000}
    cfg = probe.TrainPipelineConfig.from_pretrained(folder / "train_config.json", cli_args=[])
    policy_cfg = probe.PreTrainedConfig.from_pretrained(folder, local_files_only=True)
    _, dev = probe.make_train_eval_datasets(cfg)
    archive = json.loads((OLD / "train/paired_protocol.json").read_text())
    assert set(dev.run_uids) == set(archive["held_out_run_uids"])
    device = torch.cuda.get_device_name()
    assert "H100" in device
    weight_sha = probe._digest(folder / "model.safetensors")
    if arm == "uniform":
        old_files = json.loads((HERE / "frozen/extend_checkpoints.json").read_text())
        assert (
            weight_sha
            == old_files["files_relative_to_checkpoint"]["pretrained_model/model.safetensors"]["sha256"]
        )
    bank = probe.noise_bank(False)
    policy = probe._load_policy(folder, policy_cfg)
    pre, post = probe.make_pre_post_processors(policy_cfg=policy_cfg, pretrained_path=str(folder))
    out = HERE / "predictions" / arm
    out.mkdir(parents=True, exist_ok=True)
    receipt = {
        "optimizer_updates": 0,
        "checkpoint_sha": weight_sha,
        "device": device,
        "job": os.environ["SLURM_JOB_ID"],
        "noise_bank_sha256": probe._digest(OLD / "multinoise/noise_bank.npz"),
        "runs": {},
        "denoising_steps": list(DENOISING),
        "seeds": list(SEEDS),
    }
    for j, uid in enumerate(dev.run_uids):
        name = f"dev_{uid}.npz"
        with np.load(uniform / "diagnostics/step_001000" / name, allow_pickle=False) as z:
            frames, target, anchor = z["frame"], z["target"], z["anchor"]
            reference = {n: z[f"pred_{n}"] for n in DENOISING}
        np.testing.assert_array_equal(frames, archive["starts_by_run"][uid])
        indices = (dev.ends[j - 1] if j else 0) + np.searchsorted(dev.starts[j], frames)
        result = {n: {s: [] for s in SEEDS} for n in DENOISING}
        rematch = 0.0
        for i in range(0, len(frames), 4):
            ids = indices[i : i + 4]
            raw = probe.lerobot_collate_fn([dev[int(k)] for k in ids])
            np.testing.assert_array_equal(raw.pop("action").cpu().numpy(), target[i : i + len(ids)])
            np.testing.assert_array_equal(raw["observation.state"].cpu().numpy(), anchor[i : i + len(ids)])
            obs = probe._preprocess_dataset_batch(raw, dev.meta.camera_keys, cfg.rename_map, pre)
            for n, draws in result.items():
                for seed, chunks in draws.items():
                    if arm == "uniform" and seed == 417 and i:
                        values = reference[n][i : i + len(ids)]
                    else:
                        z = bank[seed].expand(len(ids), -1, -1).contiguous().clone()
                        values = (
                            post(policy.predict_action_chunk(obs, noise=z, num_steps=n)).float().cpu().numpy()
                        )
                        if arm == "uniform" and seed == 417:
                            rematch = max(rematch, float(np.abs(values - reference[n][: len(ids)]).max()))
                            assert rematch <= 1e-3, rematch
                            values = reference[n][: len(ids)]
                    chunks.append(values)
        preds = {
            f"pred_{n}": np.stack([np.concatenate(v) for v in draws.values()]) for n, draws in result.items()
        }
        assert all(
            a.shape == (4, 26, 50, 6) and a.dtype == np.float32 and np.isfinite(a).all()
            for a in preds.values()
        )
        tmp = out / ("partial_" + name)
        np.savez_compressed(tmp, frame=frames, target=target, anchor=anchor, seeds=SEEDS, **preds)
        tmp.replace(out / name)
        receipt["runs"][uid] = {
            "windows": len(frames),
            "sha256": probe._digest(out / name),
            "uniform_417_reference": arm == "uniform",
            "uniform_417_first_batch_reload_max_deg": rematch if arm == "uniform" else None,
        }
    path = out / "receipt.json"
    path.with_suffix(".tmp").write_text(json.dumps(receipt, indent=2) + "\n")
    path.with_suffix(".tmp").replace(path)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("uniform", "balanced"))
    run(parser.parse_args().arm)
