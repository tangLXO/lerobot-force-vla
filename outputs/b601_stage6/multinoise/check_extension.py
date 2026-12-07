"""Evaluate the stopped native A6 checkpoint on the original four draws; no optimizer."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from probe import (ROOT, SEEDS, PreTrainedConfig, TrainPipelineConfig, _digest, _load_policy,
                   _preprocess_dataset_batch, lerobot_collate_fn, make_pre_post_processors,
                   make_train_eval_datasets, noise_bank)


@torch.inference_mode()
def main():
    run = ROOT / "training/extend"
    score = json.loads((run / "diagnostics/final.json").read_text())
    assert score["actual_updates"] == 1000 and score["prespecified_mae_down_amp_down"]
    folder = run / "checkpoints/001000/pretrained_model"
    out = ROOT / "multinoise/extension_1000"
    out.mkdir(exist_ok=False)
    cfg = TrainPipelineConfig.from_pretrained(folder / "train_config.json", cli_args=[])
    policy_cfg = PreTrainedConfig.from_pretrained(folder, local_files_only=True)
    _, dev = make_train_eval_datasets(cfg)
    policy = _load_policy(folder, policy_cfg)
    pre, post = make_pre_post_processors(policy_cfg=policy_cfg, pretrained_path=str(folder))
    bank = noise_bank(False)
    device = torch.cuda.get_device_name()
    assert "H100" in device and len(dev.run_uids) == 2
    receipt = dict(optimizer_updates=0, device=device, job=os.environ["SLURM_JOB_ID"],
                   checkpoint_sha=_digest(folder / "model.safetensors"), runs={},
                   noise_bank_sha256=_digest(ROOT / "multinoise/noise_bank.npz"))
    protocol = json.loads((ROOT / "train/paired_protocol.json").read_text())
    for j, uid in enumerate(dev.run_uids):
        name = f"dev_{uid}.npz"
        with np.load(run / "diagnostics/step_001000" / name) as archive:
            frames = archive["frame"]
            truth = archive["target"]
            anchors = archive["anchor"]
            reference = {n: archive[f"pred_{n}"] for n in (2, 10)}
        np.testing.assert_array_equal(frames, protocol["starts_by_run"][uid])
        ids = (dev.ends[j - 1] if j else 0) + np.searchsorted(dev.starts[j], frames)
        predictions = {n: {seed: [] for seed in (417, *SEEDS)} for n in (2, 10)}
        for i in range(0, len(ids), 4):
            raw = lerobot_collate_fn([dev[int(k)] for k in ids[i:i+4]])
            np.testing.assert_array_equal(raw.pop("action").cpu().numpy(), truth[i:i+4])
            np.testing.assert_array_equal(raw["observation.state"].cpu().numpy(), anchors[i:i+4])
            obs = _preprocess_dataset_batch(raw, dev.meta.camera_keys, cfg.rename_map, pre)
            for n, seeds in predictions.items():
                for seed, chunks in seeds.items():
                    noise = bank[seed].expand(len(truth[i:i+4]), -1, -1).contiguous().clone()
                    values = post(policy.predict_action_chunk(obs, noise=noise, num_steps=n))
                    chunks.append(values.float().cpu().numpy())
        arrays = {n: np.stack([np.concatenate(chunks) for chunks in draws.values()])
                  for n, draws in predictions.items()}
        assert all(np.isfinite(a).all() and a.shape == (4, len(frames), 50, 6) for a in arrays.values())
        delta = max(float(abs(arrays[n][0] - reference[n]).max()) for n in arrays)
        assert delta <= 1e-3, delta
        np.savez_compressed(out / name, frame=frames, target=truth, anchor=anchors, seeds=[417,*SEEDS],
                            pred_2=arrays[2], pred_10=arrays[10])
        receipt["runs"][uid] = dict(reloaded_417_max_deg=delta, windows=len(frames), sha256=_digest(out / name))
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
