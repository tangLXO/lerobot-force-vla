"""Read back a genuine paired-training checkpoint on CPU ahead of its first scheduled GPU export."""

import contextlib
import json
import sys
from pathlib import Path

import torch


def check(folder):
    """Verify registered native tensors and the saved, reconnected preprocessing pair."""
    root = folder.parents[4]
    sys.path[:0] = [str(root / "source/src"), str(root / "inference")]
    from export_predictions import _load_policy
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_train_eval_datasets
    from lerobot.policies import make_pre_post_processors
    from lerobot.processor.relative_action_processor import AbsoluteActionsProcessorStep, RelativeActionsProcessorStep
    from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
    from lerobot.utils.collate import lerobot_collate_fn

    with contextlib.redirect_stdout(sys.stderr), torch.inference_mode():
        cfg = PreTrainedConfig.from_pretrained(folder, local_files_only=True)
        cfg.device = "cpu"
        policy = _load_policy(folder, cfg)
        assert not policy.training and not any(p.is_meta for p in policy.parameters())
        training = TrainPipelineConfig.from_pretrained(folder / "train_config.json", cli_args=[])
        pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=str(folder),
                         preprocessor_overrides={"device_processor": {"device": "cpu"}})
        rel = next(s for s in pre.steps if isinstance(s, RelativeActionsProcessorStep))
        ab = next(s for s in post.steps if isinstance(s, AbsoluteActionsProcessorStep))
        width = cfg.output_features["action"].shape[0]
        expected = [True]*6 + ([False] if width == 7 else [])
        assert rel.enabled and ab.enabled and ab.relative_step is rel and rel._build_mask(width) == expected
        _, dev = make_train_eval_datasets(training)
        source_ids = [0, dev.ends[0], len(dev) - 1]
        raw = lerobot_collate_fn([dev[i] for i in source_ids])
        encoded = _preprocess_dataset_batch(dict(raw), dev.meta.camera_keys, training.rename_map, pre)
        assert encoded["action"].shape == (3, 50, width)
        max_roundtrip = float((post(encoded["action"]).cpu() - raw["action"]).abs().max())
        assert max_roundtrip <= 1e-4
    return {"arm": f"A{width}", "update": int(folder.parent.name), "strict_full_cpu_restore": True,
            "registered_parameter_tensors": len(list(policy.parameters())), "relative_mask": expected,
            "native_processors_loaded": True, "processor_device_override_for_cpu_check": True,
            "train_config_view": training.dataset.teacher_action_view, "checkpoint": str(folder),
            "dataset_windows_checked": [dev.window_id(i) for i in source_ids], "max_roundtrip_deg": max_roundtrip,
            "scope":"CPU verification; no model predictions or updates"}


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]).expanduser().resolve(strict=True)), indent=2))
