"""One real PI05 optimizer step on two targeted windows from the pinned Teacher recording."""

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from accelerate import Accelerator
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.factory import make_train_eval_datasets, selected_episode_stats
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor.rename_processor import rename_stats
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch, update_policy
from lerobot.utils.collate import lerobot_collate_fn
from lerobot.utils.logging_utils import AverageMeter, MetricsTracker

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "outputs/pi05_offline_bottle_20261120"))
import replay as pinned  # noqa: E402  # Only reuse the hash-checked loader from the earlier offline run.


def read_jsonl(path):
    """Read the archived Teacher records in their saved order."""
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def tensor_digest(value):
    """Hash the exact decoded tensor supplied by the loader."""
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    """Train the private output head once and audit the batch's actual loss contributions."""
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    root = pinned.RECORDING
    manifest = pinned.read(next((root / "meta/teacher_episodes").glob("*.json")))
    for entry in manifest["files"].values():
        assert pinned.digest(root / entry["path"]) == entry["sha256"]
    frames = read_jsonl(root / manifest["files"]["frames"]["path"])
    control = read_jsonl(root / manifest["files"]["control"]["path"])
    by_tick = {row["tick_id"]: row for row in control}
    joint_keys = [f"{joint}.pos" for joint in manifest["joint_names"]]
    sent = []
    for i, frame in enumerate(frames):
        tick = by_tick[frame["control_tick_id"]]
        assert frame["frame_index"] == i and frame["decision_anchor_ns"] == tick["decision_anchor_ns"]
        assert frame["action_valid"] and tick["action_label_valid"] and tick["send_status"] == "submitted"
        assert [j["status"] for j in tick["per_joint_results"]] == ["success"] * 7
        action = [tick["submitted_action"][key] for key in joint_keys]
        assert action == frame["action_deg"]
        sent.append(action)
    sent = torch.tensor(sent, dtype=torch.float32)
    print("Loading pinned PI05 base on CPU", flush=True)
    policy, weights = pinned.load_policy()
    print("Weights verified", flush=True)
    policy.config.input_features["observation.state"] = PolicyFeature(FeatureType.STATE, (7,))
    policy.config.output_features["action"] = PolicyFeature(FeatureType.ACTION, (7,))
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            root=root,
            repo_id=manifest["config"]["repo_id"],
            episodes=[0],
            video_backend="pyav",
            use_imagenet_stats=False,
        ),
        policy=policy.config,
        rename_map=pinned.VIEWS,
        num_workers=0,
        batch_size=2,
    )
    train, evaluation = make_train_eval_datasets(cfg)
    assert evaluation is None and len(train) == len(frames) == 1392
    raw = next(iter(DataLoader(train, batch_size=2, sampler=[922, 1391], collate_fn=lerobot_collate_fn)))
    ix = raw["frame_index"]
    torch.testing.assert_close(ix, torch.tensor([922, 1391]))
    assert raw["task"] == [manifest["config"]["task"]] * 2
    absolute_rows = ix[:, None] + torch.arange(50)
    mask = raw["action_is_pad"]
    assert torch.equal(mask, absolute_rows >= len(train))
    assert torch.equal(raw["action"], sent[absolute_rows.clamp_max(len(train) - 1)])
    assert torch.equal(raw["observation.tactile"], torch.tensor([frames[i]["tactile_N"] for i in ix]))
    assert by_tick[frames[922]["control_tick_id"]]["hybrid_transition"] == "FORCE_TRACK->FOLLOW_WAIT_CLEAR"
    stats = rename_stats(train.meta.stats, cfg.rename_map)
    independent = selected_episode_stats(root, [0])
    for key in ("action", "observation.state"):
        for stat in ("count", "mean", "q01", "q99"):
            np.testing.assert_allclose(stats[key][stat], independent[key][stat], atol=1e-5, rtol=1e-6)

    features = {**policy.config.input_features, **policy.config.output_features}
    norm_map = policy.config.normalization_mapping
    norm = {"features": features, "norm_map": norm_map, "stats": stats}
    tok_path = snapshot_download(
        pinned.TOKENIZER,
        revision=pinned.TOK_REV,
        local_files_only=True,
        allow_patterns=[
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "added_tokens.json",
            "special_tokens_map.json",
        ],
    )
    # Same non-resume overrides as lerobot_train; pinned local tokenizer avoids network access.
    pre, _ = make_pre_post_processors(
        policy.config,
        pretrained_path=str(Path(weights["path"]).parent),
        dataset_stats=stats,
        preprocessor_overrides={
            "normalizer_processor": norm,
            "rename_observations_processor": {"rename_map": cfg.rename_map},
            "device_processor": {"device": "cpu"},
            "tokenizer_processor": {"tokenizer_name": tok_path},
        },
        postprocessor_overrides={
            "unnormalizer_processor": {**norm, "features": policy.config.output_features}
        },
    )
    batch = _preprocess_dataset_batch(raw.copy(), train.meta.camera_keys, cfg.rename_map, pre)
    assert torch.equal(mask, batch["action_is_pad"])
    errors = {}
    for key in ("observation.state", "action"):
        lo = torch.tensor(independent[key]["q01"], dtype=torch.float32)
        hi = torch.tensor(independent[key]["q99"], dtype=torch.float32)
        assert (hi > lo).all()
        expected = 2 * (raw[key] - lo) / (hi - lo) - 1
        errors[key] = float((batch[key] - expected).abs().max())
        torch.testing.assert_close(batch[key], expected, atol=2e-6, rtol=2e-6)
    # Private clone so the in-memory optimizer has no writable reference to mapped base weights.
    policy.requires_grad_(False)
    head = policy.model.action_out_proj
    head.weight = torch.nn.Parameter(head.weight.detach().clone())
    head.bias = torch.nn.Parameter(head.bias.detach().clone())
    learnable = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    initial = {name: p.detach().clone() for name, p in learnable.items()}
    outputs = {}
    head_handle = head.register_forward_hook(lambda _mod, _inputs, result: outputs.update(logits=result))
    optimizer = torch.optim.AdamW(
        learnable.values(),
        lr=policy.config.optimizer_lr,
        betas=policy.config.optimizer_betas,
        eps=policy.config.optimizer_eps,
        weight_decay=0,
    )
    accelerator = Accelerator(cpu=True)
    policy, optimizer = accelerator.prepare(policy, optimizer)
    tracker = MetricsTracker(
        2, len(train), 1, {k: AverageMeter(k) for k in ("loss", "lr", "grad_norm", "update_s")}
    )
    # Capture the exact sampled noise and output gradient without altering either.
    original_noise = policy.model.sample_noise

    def capture_noise(*args):
        noise = original_noise(*args)
        outputs["noise"] = noise.detach()
        return noise

    policy.model.sample_noise = capture_noise

    def retain(_module, _args, result):
        result.retain_grad()

    grad_handle = head.register_forward_hook(retain)
    torch.manual_seed(42)
    tracker, details = update_policy(
        tracker, policy, batch, optimizer, policy.config.optimizer_grad_clip_norm, accelerator
    )
    head_handle.remove()
    grad_handle.remove()
    grad = outputs["logits"].grad.detach()
    squared = (outputs["logits"].detach()[..., :7] - (outputs["noise"][..., :7] - batch["action"])) ** 2
    assert torch.isfinite(grad).all() and torch.isfinite(squared).all()
    np.testing.assert_allclose(details["loss"], float(squared.mean()), rtol=1e-6)
    assert grad[mask][:, :7].abs().sum() > 0 and torch.all(grad[..., 7:] == 0)
    deltas = {k: float((p.detach() - initial[k]).abs().max()) for k, p in learnable.items()}
    assert all(change > 0 for change in deltas.values())
    source_hashes = {
        str(path.relative_to(ROOT)): pinned.digest(path)
        for path in [
            ROOT / "src/lerobot/scripts/lerobot_train.py",
            ROOT / "src/lerobot/policies/pi05/modeling_pi05.py",
            ROOT / "src/lerobot/datasets/factory.py",
            ROOT / "outputs/pi05_offline_bottle_20261120/replay.py",
        ]
    }
    assert pinned.digest(Path(weights["path"])) == weights["sha256"]
    result = {
        "data_root": str(root.relative_to(ROOT)),
        "episode_uid": manifest["episode_uid"],
        "run_uid": by_tick[frames[0]["control_tick_id"]]["run_uid"],
        "source_hashes": source_hashes,
        "files": manifest["files"],
        "records_verified": len(sent),
        "seven_joint_submissions": 7 * len(sent),
        "indices": ix.tolist(),
        "control_ticks": [frames[i]["control_tick_id"] for i in ix],
        "fps": train.fps,
        "task": raw["task"][0],
        "weight_sha256_before_after": weights["sha256"],
        "revision": weights["revision"],
        "tokenizer_revision": pinned.TOK_REV,
        "torch": torch.__version__,
        "seed": 42,
        "stats_file_sha256": pinned.digest(root / "meta/stats.json"),
        "normalized_max_abs_diff": errors,
        "stats_counts": {k: np.asarray(stats[k]["count"]).tolist() for k in errors},
        "action_shape": list(batch["action"].shape),
        "effective_input_images": {k: list(batch[k].shape) for k in pinned.VIEWS.values()},
        "image_sha256": {k: tensor_digest(batch[k]) for k in pinned.VIEWS.values()},
        "padded_per_sample": mask.sum(1).tolist(),
        "valid_per_sample": (~mask).sum(1).tolist(),
        "release_transition": by_tick[frames[922]["control_tick_id"]]["hybrid_transition"],
        "release_gripper_deg": sent[922, 6].item(),
        "release_ends_gripper_deg": sent[971, 6].item(),
        "loss": details["loss"],
        "loss_only_valid": float(squared[~mask].mean()),
        "loss_only_pad": float(squared[mask].mean()),
        "pad_share_of_loss": float(squared[mask].sum() / squared.sum()),
        "padded_steps_with_nonzero_loss_gradient": int((grad[mask][:, :7].abs().sum(-1) > 0).sum()),
        "grad_norm": float(tracker.grad_norm.val),
        "optimizer_steps": 1,
        "trainable_parameters": sum(x.numel() for x in learnable.values()),
        "max_abs_head_update": deltas,
        "weight_decay": 0,
        "lr": optimizer.param_groups[0]["lr"],
    }
    (HERE / "real_batch.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print("Verified optimizer step", result["loss"], result["grad_norm"], flush=True)


if __name__ == "__main__":
    main()
