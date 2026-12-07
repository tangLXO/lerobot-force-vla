"""Recheck the PI05 normalization fix on an existing real three-episode Teacher root."""

import json

import numpy as np
import pyarrow.parquet as pq
import torch
from real_batch import HERE, ROOT, pinned
from torch.utils.data import DataLoader

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.factory import make_train_eval_datasets
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.processor.rename_processor import rename_stats
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from lerobot.utils.collate import lerobot_collate_fn
from lerobot.utils.constants import IMAGENET_STATS


def main():
    """Exercise episode selection in the normal training factory against real per-episode metadata."""
    root = ROOT / "outputs/teacher_bottle_grasp_3n_home_20261103"
    train_keys = ("observation.state", "action")
    episodes = {}
    for path in (root / "meta/teacher_episodes").glob("*.json"):
        m = pinned.read(path)
        with (root / m["files"]["control"]["path"]).open(encoding="utf-8") as stream:
            run = json.loads(next(stream))["run_uid"]
        episodes[m["episode_index"]] = {"uid": m["episode_uid"], "run": run, "frames": m["frame_count"]}
    assert len({s["run"] for s in episodes.values()}) == 1
    columns = [
        "episode_index",
        *(f"stats/{k}/{s}" for k in train_keys for s in ("count", "q01", "q99", "mean")),
    ]
    meta_files = list((root / "meta/episodes").rglob("*.parquet"))
    hashes_before = {
        str(p.relative_to(root)): pinned.digest(p) for p in [*meta_files, root / "meta/stats.json"]
    }
    rows = {r["episode_index"]: r for p in meta_files for r in pq.read_table(p, columns=columns).to_pylist()}

    def bounds(key, stat):
        values = np.asarray([rows[i][f"stats/{key}/{stat}"] for i in [0, 1]])
        if stat == "count":
            return np.sum(values, axis=0)
        if stat == "mean":
            return np.average(values, axis=0, weights=[episodes[i]["frames"] for i in [0, 1]])
        return values.min(0) if stat == "q01" else values.max(0)

    policy = PI05Config(
        device="cpu",
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (7,)),
            **{v: PolicyFeature(FeatureType.VISUAL, (3, 224, 224)) for v in pinned.VIEWS.values()},
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
    )
    cfg = TrainPipelineConfig(
        policy=policy,
        dataset=DatasetConfig(
            root=root,
            repo_id="local/force_teacher_demo",
            video_backend="pyav",
            use_imagenet_stats=True,
            eval_split=0.25,
        ),
        rename_map=pinned.VIEWS,
    )
    train, ev = make_train_eval_datasets(cfg)
    assert train.episodes == [0, 1] and ev.episodes == [2] and len(ev) == 1534 and len(train) == 3441
    root_stats = pinned.read(root / "meta/stats.json")
    for ds in (train, ev):
        for key in train_keys:
            for stat in ("count", "mean", "q01", "q99"):
                np.testing.assert_allclose(ds.meta.stats[key][stat], bounds(key, stat), rtol=1e-6, atol=1e-5)
        for cam in ds.meta.camera_keys:
            for s, ref in IMAGENET_STATS.items():
                torch.testing.assert_close(ds.meta.stats[cam][s], torch.tensor(ref, dtype=torch.float32))
    summary = {
        "root": str(root.relative_to(ROOT)),
        "episodes": episodes,
        "train": train.episodes,
        "evaluation": ev.episodes,
        "root_action_count": int(root_stats["action"]["count"][0]),
        "train_action_count": int(train.meta.stats["action"]["count"][0]),
        "eval_normalizer_count": int(ev.meta.stats["action"]["count"][0]),
        "excluded_count": len(ev),
        "root_wrist_flex_action_q01_deg": root_stats["action"]["q01"][3],
        "training_wrist_flex_action_q01_deg": float(bounds("action", "q01")[3]),
        "checked_image_stats": list(IMAGENET_STATS),
        "checksum_files": hashes_before,
    }
    # Exercise the pretrained (non-resume) normalizer on a held-out observation, without optimizing.
    stats = rename_stats(train.meta.stats, cfg.rename_map)
    features = {**policy.input_features, **policy.output_features}
    snapshot = pinned.snapshot_download(
        pinned.MODEL,
        revision=pinned.REV,
        local_files_only=True,
        allow_patterns=["policy_preprocessor.json", "policy_postprocessor.json"],
    )
    token = pinned.snapshot_download(
        pinned.TOKENIZER, revision=pinned.TOK_REV, local_files_only=True, allow_patterns=["tokenizer.json"]
    )
    normalizer = {"features": features, "norm_map": policy.normalization_mapping, "stats": stats}
    pre, _ = make_pre_post_processors(
        policy,
        pretrained_path=snapshot,
        dataset_stats=stats,
        preprocessor_overrides={
            "normalizer_processor": normalizer,
            "device_processor": {"device": "cpu"},
            "rename_observations_processor": {"rename_map": cfg.rename_map},
            "tokenizer_processor": {"tokenizer_name": token},
        },
        postprocessor_overrides={
            "unnormalizer_processor": {**normalizer, "features": policy.output_features}
        },
    )
    raw = next(iter(DataLoader(ev, batch_size=1, sampler=[0], collate_fn=lerobot_collate_fn)))
    batch = _preprocess_dataset_batch(raw.copy(), ev.meta.camera_keys, cfg.rename_map, pre)
    errors = {}
    for key in train_keys:
        lo, hi = (torch.tensor(bounds(key, s), dtype=torch.float32) for s in ("q01", "q99"))
        denom = torch.where(hi == lo, 1e-8, hi - lo)
        expected = 2 * (raw[key] - lo) / denom - 1
        torch.testing.assert_close(batch[key], expected, atol=2e-6, rtol=2e-6)
        errors[key] = float((batch[key] - expected).abs().max())
    summary["eval_frame_first_normalized_diff_vs_train_only"] = errors
    for selected, excluded in [([1, 0], None), (None, [2])]:
        cfg.dataset.eval_split = 0.0
        cfg.dataset.episodes, cfg.dataset.exclude_episodes = selected, excluded
        explicit, none = make_train_eval_datasets(cfg)
        assert none is None and set(explicit.episodes) == {0, 1}
        for key in train_keys:
            for stat in ("count", "mean", "q01", "q99"):
                np.testing.assert_allclose(
                    explicit.meta.stats[key][stat], bounds(key, stat), rtol=1e-6, atol=1e-5
                )
    cfg.dataset.episodes, cfg.dataset.exclude_episodes = [0, 1, 2], None
    full, _ = make_train_eval_datasets(cfg)
    np.testing.assert_array_equal(full.meta.stats["action"]["q01"], root_stats["action"]["q01"])
    assert hashes_before == {p: pinned.digest(root / p) for p in hashes_before}
    older = ROOT / "outputs/teacher_cached_hardware_20261029_02"
    cfg.dataset.root, cfg.dataset.repo_id = older, "local/teacher_cached_hardware_20261029_02"
    cfg.dataset.episodes = [0]
    old_selected, _ = make_train_eval_datasets(cfg)
    assert "teacher.action_pre_safety" not in old_selected.meta.features
    assert (older / "meta/teacher_capture.json").is_file()
    old_count = int(old_selected.meta.stats["action"]["count"][0])
    old_root_count = pinned.read(older / "meta/stats.json")["action"]["count"][0]
    assert old_root_count == 4659 and old_count == len(old_selected) == 2021
    summary["older_teacher_without_pre_safety_column"] = {
        "root": str(older.relative_to(ROOT)),
        "root_count": old_root_count,
        "actual_train_count": old_count,
        "train_episodes": old_selected.episodes,
    }
    summary["covered"] = [
        "automatic split",
        "explicit selection",
        "exclusion",
        "full selection",
        "pretrained normalizer on evaluation frame",
        "ImageNet RGB override",
    ]
    (HERE / "split_stats.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(
        "counts",
        summary["root_action_count"],
        summary["train_action_count"],
        summary["eval_normalizer_count"],
    )


if __name__ == "__main__":
    main()
