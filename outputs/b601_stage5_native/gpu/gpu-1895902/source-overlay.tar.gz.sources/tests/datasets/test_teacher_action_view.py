"""Regression tests for the B601 native π0 data and processor contracts."""

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from datasets import Dataset

from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.teacher_action_view import JOINT_NAMES, RAW_CONDITIONS, make_teacher_action_views
from lerobot.policies.pi0.configuration_pi0 import PI0Config
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

ROOT = Path(__file__).resolve().parents[2]


def configuration(width):
    cfg = TrainPipelineConfig.from_pretrained(ROOT / f"A{width}_STANDARD_PI0_CONFIG.json", cli_args=[])
    assert isinstance(cfg.policy, PI0Config)
    cfg.policy.device = "cpu"
    return cfg


def indexed_source(uid, base_value):
    features = {
        k: {"names": ["height", "width", "channels"], "shape": (480, 640, 3), "dtype": "video"}
        for k in RAW_CONDITIONS[:2]
    }
    for key in (ACTION, OBS_STATE):
        features[key] = {"names": list(JOINT_NAMES), "shape": (7,), "dtype": "float32"}
    metadata = LeRobotDatasetMetadata.__new__(LeRobotDatasetMetadata)
    metadata.info = SimpleNamespace(features=features, fps=50)
    metadata.episodes = Dataset.from_list([{"run_uid": uid, "episode_uid": uid, "episode_index": 0}])
    metadata.stats = {k: {} for k in features}
    table = (np.arange(65 * 7).reshape(65, 7) + base_value).astype(np.float32)

    class Part:
        root = Path(uid)
        meta = metadata
        hf_dataset = Dataset.from_dict({ACTION: table, OBS_STATE: table * 0.25})

        def __len__(self):
            return len(table)

        def __getitem__(self, index):
            return {
                ACTION: torch.tensor(table[index : index + 50]),
                "action_is_pad": torch.zeros(50, dtype=torch.bool),
                OBS_STATE: torch.tensor(table[index] * 0.25),
                **{key: torch.zeros(3, 2, 2) for key in RAW_CONDITIONS[:2]},
                "task": "Grasp at 5 N.",
                "observation.force_target": torch.tensor([5]),
                "gripper_hold": torch.ones(50),
            }

    return SimpleNamespace(
        parts=[Part()], run_uids=[uid], meta=metadata, num_episodes=1, episodes=[0], task_indices=[0]
    )


def test_view_uses_same_verified_windows_labels_and_train_statistics(tmp_path):
    manifest = tmp_path / "windows.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "episode_uid", "run_uid", "frame_index", "frame_stop_exclusive"])
        writer.writerows([("train", "t", "t", 0, 50), ("train", "t", "t", 9, 59), ("dev", "d", "d", 1, 51)])
    train, dev = indexed_source("t", 0), indexed_source("d", 2e5)
    for width in (6, 7):
        cfg = configuration(width)
        cfg.dataset.teacher_window_manifest = str(manifest)
        view, held = make_teacher_action_views(cfg, train, dev)
        assert [view.window_id(i) for i in range(len(view))] == [("t", 0), ("t", 9)]
        assert (len(held), held.window_id(0)) == (1, ("d", 1))
        assert held.meta.stats is view.meta.stats
        assert view.meta.features[ACTION]["names"] == list(JOINT_NAMES[:width])
        assert set(view[0]) == {*RAW_CONDITIONS, ACTION}
        assert view[1][ACTION].shape == (50, width)
        torch.testing.assert_close(view[1][ACTION], train.parts[0][9][ACTION][:, :width])
        arr = []
        for i in (0, 9):
            raw = train.parts[0][i]
            actions = raw[ACTION].clone()
            actions[:, :6] -= raw[OBS_STATE][:6]
            arr.append(actions[:, :width])
        expected = torch.cat(arr).numpy()
        np.testing.assert_allclose(view.meta.stats[ACTION]["mean"], expected.mean(0), rtol=1e-6)
        np.testing.assert_allclose(view.meta.stats[ACTION]["std"], expected.std(0), rtol=1e-6)
        if width == 6:
            six_stats = view.meta.stats[ACTION]
        else:
            for key in ("mean", "std", "min", "max"):
                np.testing.assert_array_equal(view.meta.stats[ACTION][key][:6], six_stats[key])
    train.meta.features[ACTION]["names"] = []
    with pytest.raises(ValueError, match="joint metadata"):
        make_teacher_action_views(cfg, train, dev)


def test_strict_processor_saved_and_reopened(tmp_path):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.processor import AbsoluteActionsProcessorStep, RelativeActionsProcessorStep

    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({"[UNK]": 0, "[PAD]": 1, "5": 2, "N": 3}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    local = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]"
    )
    token_dir = tmp_path / "tokenizer"
    local.save_pretrained(token_dir)
    cfg = configuration(7).policy
    cfg.text_tokenizer_name = str(token_dir)
    cfg.action_feature_names = list(JOINT_NAMES)
    stats = {key: {"mean": torch.zeros(7), "std": torch.ones(7)} for key in (ACTION, OBS_STATE)}
    fresh = make_pre_post_processors(cfg, dataset_stats=stats)
    location = tmp_path / "checkpoint"
    for processor in fresh:
        processor.save_pretrained(location)
    restored = make_pre_post_processors(cfg, pretrained_path=str(location))
    for pre, post in (fresh, restored):
        rel = next(step for step in pre.steps if isinstance(step, RelativeActionsProcessorStep))
        absolute = next(step for step in post.steps if isinstance(step, AbsoluteActionsProcessorStep))
        assert absolute.relative_step is rel and rel._build_mask(7) == [True] * 6 + [False]
        raw = {k: torch.zeros(1, 3, 2, 2) for k in cfg.image_features}
        state = torch.arange(7, dtype=torch.float32)[None]
        target = torch.arange(350, dtype=torch.float32).view(1, 50, 7)
        raw.update({OBS_STATE: state, "task": ["Grasp at 5 N."], ACTION: target})
        extras = {
            "observation.tactile": torch.tensor([999.0]),
            "observation.force_target": 9,
            "gripper_hold": 1,
            "sensor_windows": {"a": 5},
        }
        batch = pre(raw)
        poisoned = pre({**raw, **extras})
        assert (
            set(batch)
            == set(poisoned)
            == {*cfg.input_features, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK, ACTION}
        )
        for k in batch:
            torch.testing.assert_close(batch[k], poisoned[k], atol=0, rtol=0)
        torch.testing.assert_close(
            batch[ACTION][..., :6], target[..., :6] - state[:, :6, None].transpose(1, 2)
        )
        torch.testing.assert_close(batch[ACTION][..., 6], target[..., 6])
        torch.testing.assert_close(post(batch[ACTION]), target)
        assert ACTION not in pre({k: v for k, v in raw.items() if k != ACTION})
