#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
import math
from pathlib import Path
from pprint import pformat

import numpy as np
import pyarrow.parquet as pq
import torch

from lerobot.configs import PreTrainedConfig
from lerobot.configs.rewards import RewardModelConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.transforms import ImageTransforms
from lerobot.utils.constants import (
    ACTION,
    IMAGENET_STATS,
    OBS_IMAGE,
    OBS_PREFIX,
    OBS_STATE,
    OBS_TACTILE,
    REWARD,
)
from lerobot.utils.feature_utils import validate_sensor_feature_rename_map
from lerobot.utils.utils import unflatten_dict

from .compute_stats import aggregate_stats
from .dataset_metadata import LeRobotDatasetMetadata
from .lerobot_dataset import LeRobotDataset
from .multi_dataset import MultiLeRobotDataset
from .sensor_window import SensorWindowDataset
from .storage import DEFAULT_STORAGE_FORMAT, load_dataset_metadata
from .streaming_dataset import StreamingLeRobotDataset
from .utils import resolve_episode_indices


def selected_episode_stats(root: Path, episodes: list[int]) -> dict:
    """Aggregate existing v3 episode statistics without changing dataset files.

    Dataset readers select rows, but metadata stats describe the whole root. Force
    A/B training needs the selected training sessions' statistics instead.
    """
    selected = set(episodes)
    found = set()
    stats = []
    for path in sorted((Path(root) / "meta" / "episodes").rglob("*.parquet")):
        columns = [
            name
            for name in pq.read_schema(path).names
            if name == "episode_index" or name.startswith("stats/")
        ]
        for row in pq.read_table(path, columns=columns).to_pylist():
            index = row["episode_index"]
            if index not in selected:
                continue
            values = {
                key.removeprefix("stats/"): np.asarray(value)
                for key, value in row.items()
                if key.startswith("stats/") and value is not None
            }
            if not values or index in found:
                raise ValueError(f"Missing or duplicate episode statistics: {index}")
            found.add(index)
            stats.append(unflatten_dict(values))
    if not selected or found != selected:
        raise ValueError("Selected episode statistics are incomplete")
    return aggregate_stats(stats)


def _use_selected_force_stats(cfg, dataset, episodes) -> bool:
    """Install train-only statistics for force conditioning and PI05 Teacher data."""
    if episodes is None:
        return False
    policy = cfg.trainable_config
    if getattr(policy, "force_conditioning", "none") != "none":
        dataset.meta.stats = selected_episode_stats(dataset.root, episodes)
        return True
    if (
        getattr(policy, "type", None) == "pi05"
        and dataset.meta.storage_format == DEFAULT_STORAGE_FORMAT
        and len(set(episodes)) < dataset.meta.total_episodes
        and (
            "teacher.action_pre_safety" in dataset.meta.features
            or (dataset.meta.root / "meta" / "teacher_capture.json").is_file()
        )
    ):
        dataset.meta.stats = selected_episode_stats(dataset.meta.root, episodes)
        return True
    return False


def resolve_delta_timestamps(
    cfg: PreTrainedConfig | RewardModelConfig,
    ds_meta: LeRobotDatasetMetadata,
    rename_map: dict[str, str] | None = None,
) -> dict[str, list] | None:
    """Resolves delta_timestamps by reading from the 'delta_indices' properties of the config.

    Args:
        cfg (PreTrainedConfig | RewardModelConfig): The config to read delta_indices from. Both
            ``PreTrainedConfig`` and concrete ``RewardModelConfig`` subclasses expose the
            ``{observation,action,reward}_delta_indices`` properties used below.
        ds_meta (LeRobotDatasetMetadata): The dataset from which features and fps are used to build
            delta_timestamps against.

    Returns:
        dict[str, list] | None: A dictionary of delta_timestamps, e.g.:
            {
                "observation.state": [-0.04, -0.02, 0]
                "observation.action": [-0.02, 0, 0.02]
            }
            returns `None` if the resulting dict is empty.
    """
    validate_sensor_feature_rename_map(rename_map)

    # Only policies that opt into modality-specific history (currently Pi05 with MEM)
    # define these; everything else falls back to the shared observation indices.
    explicit_image_indices = getattr(cfg, "image_observation_delta_indices", None)
    image_indices = (
        explicit_image_indices if explicit_image_indices is not None else cfg.observation_delta_indices
    )
    explicit_state_indices = getattr(cfg, "state_observation_delta_indices", None)
    state_indices = (
        explicit_state_indices if explicit_state_indices is not None else cfg.observation_delta_indices
    )

    delta_timestamps = {}
    matched_image_keys = []
    for key in ds_meta.features:
        # Tactile is a current-frame-only view. High-frequency and causal
        # history stays in SensorWindowDataset rather than generic frame deltas.
        if key == OBS_TACTILE:
            continue
        policy_key = (rename_map or {}).get(key, key)
        if policy_key == REWARD and cfg.reward_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.reward_delta_indices]
        if policy_key == ACTION and cfg.action_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.action_delta_indices]
        # `OBS_IMAGE` matches both the `observation.image` and `observation.images.<cam>`
        # conventions; matching `OBS_IMAGES` alone would silently give singular-key
        # datasets no image history at all.
        if policy_key.startswith(OBS_IMAGE):
            indices = image_indices
            matched_image_keys.append(key)
        elif policy_key == OBS_STATE:
            indices = state_indices
        else:
            indices = cfg.observation_delta_indices if policy_key.startswith(OBS_PREFIX) else None
        if indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in indices]

    # A policy asking for an image history that no dataset key can supply would train
    # on single frames without any error, so fail instead of degrading silently.
    if explicit_image_indices is not None and len(explicit_image_indices) > 1 and not matched_image_keys:
        raise ValueError(
            f"{type(cfg).__name__} requests {len(explicit_image_indices)} history frames per camera, but no "
            f"dataset feature maps to an image key. Dataset features: {sorted(ds_meta.features)}. "
            "Image keys must be named `observation.image*` after applying `--rename_map`."
        )

    if len(delta_timestamps) == 0:
        delta_timestamps = None

    return delta_timestamps


def _validate_sensor_window_support(cfg):
    if not cfg.dataset.sensor_windows:
        return
    if not getattr(cfg.trainable_config, "supports_sensor_windows", False):
        raise ValueError(
            f"Policy {cfg.trainable_config.type!r} does not declare temporal sensor-window support. "
            "Phase one keeps ACT, pi0, and SmolVLA on observation.state."
        )
    if cfg.dataset.streaming:
        raise ValueError("Sensor windows require a local map-style Dataset; streaming is unsupported.")


def _validate_sensor_window_storage(cfg, metadata):
    if cfg.dataset.sensor_windows and metadata.storage_format != DEFAULT_STORAGE_FORMAT:
        raise ValueError("Sensor windows require the default local Parquet storage format.")


def make_dataset(cfg: TrainPipelineConfig) -> LeRobotDataset | MultiLeRobotDataset:
    """Handles the logic of setting up delta timestamps and image transforms before creating a dataset.

    Args:
        cfg (TrainPipelineConfig): A TrainPipelineConfig config which contains a DatasetConfig and a PreTrainedConfig.

    Raises:
        NotImplementedError: The MultiLeRobotDataset is currently deactivated.

    Returns:
        LeRobotDataset | MultiLeRobotDataset
    """
    _validate_sensor_window_support(cfg)

    image_transforms = (
        ImageTransforms(cfg.dataset.image_transforms) if cfg.dataset.image_transforms.enable else None
    )

    if isinstance(cfg.dataset.repo_id, str):
        # Storage-aware loader: same as LeRobotDatasetMetadata(...), plus support
        # for datasets whose root is an object-store URI (e.g. ``hf://``).
        ds_meta = load_dataset_metadata(
            cfg.dataset.repo_id,
            root=cfg.dataset.root,
            revision=cfg.dataset.revision,
            repo_type=cfg.dataset.repo_type,
        )
        _validate_sensor_window_storage(cfg, ds_meta)
        delta_timestamps = resolve_delta_timestamps(cfg.trainable_config, ds_meta, cfg.rename_map)
        episodes = resolve_episode_indices(
            cfg.dataset.episodes, ds_meta.total_episodes, cfg.dataset.exclude_episodes
        )
        if cfg.dataset.streaming and ds_meta.storage_format != DEFAULT_STORAGE_FORMAT:
            raise ValueError(
                f"dataset.streaming=True is not supported for storage_format="
                f"{ds_meta.storage_format!r}: StreamingLeRobotDataset only reads the default "
                f"{DEFAULT_STORAGE_FORMAT!r} layout. Note that some formats (e.g. 'lance') "
                "support remote map-style access without streaming mode."
            )
        if not cfg.dataset.streaming:
            if cfg.dataset.repo_type == "bucket" and ds_meta.storage_format == DEFAULT_STORAGE_FORMAT:
                raise ValueError(
                    f"repo_type='bucket' is streaming-only for the default {DEFAULT_STORAGE_FORMAT!r} "
                    "storage format: set dataset.streaming=true to train from an HF Storage Bucket."
                )
            dataset = LeRobotDataset(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                episodes=episodes,
                delta_timestamps=delta_timestamps,
                image_transforms=image_transforms,
                revision=cfg.dataset.revision,
                video_backend=cfg.dataset.video_backend,
                return_uint8=True,
                depth_output_unit=cfg.dataset.depth_output_unit,
                tolerance_s=cfg.tolerance_s,
                repo_type=cfg.dataset.repo_type,
            )
        else:
            dataset = StreamingLeRobotDataset(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                episodes=episodes,
                delta_timestamps=delta_timestamps,
                image_transforms=image_transforms,
                revision=cfg.dataset.revision,
                max_num_shards=cfg.num_workers,
                tolerance_s=cfg.tolerance_s,
                return_uint8=True,
                repo_type=cfg.dataset.repo_type,
            )
    else:
        raise NotImplementedError("The MultiLeRobotDataset isn't supported for now.")
        dataset = MultiLeRobotDataset(
            cfg.dataset.repo_id,
            # TODO(aliberts): add proper support for multi dataset
            # delta_timestamps=delta_timestamps,
            image_transforms=image_transforms,
            video_backend=cfg.dataset.video_backend,
        )
        logging.info(
            "Multiple datasets were provided. Applied the following index mapping to the provided datasets: "
            f"{pformat(dataset.repo_id_to_index, indent=2)}"
        )

    _use_selected_force_stats(cfg, dataset, episodes)
    if cfg.dataset.use_imagenet_stats:
        for key in dataset.meta.camera_keys:
            if key in dataset.meta.depth_keys:
                continue  # Exclude depth keys from ImageNet stats
            dataset.meta.stats.setdefault(key, {})
            for stats_type, stats in IMAGENET_STATS.items():
                dataset.meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)

    if cfg.dataset.sensor_windows:
        dataset = SensorWindowDataset(
            dataset, cfg.dataset.sensor_windows, cache_mb=cfg.dataset.sensor_window_cache_mb
        )
    return dataset


def make_train_eval_datasets(
    cfg: TrainPipelineConfig,
) -> tuple[LeRobotDataset | MultiLeRobotDataset, LeRobotDataset | None]:
    """Create train and optional eval datasets by splitting episodes based on eval_split.

    The last ceil(n_episodes * eval_split) episodes per task are held out for evaluation.
    If eval_split == 0.0, returns (full_dataset, None).
    """
    if cfg.dataset.eval_split == 0.0:
        return make_dataset(cfg), None

    _validate_sensor_window_support(cfg)
    if not isinstance(cfg.dataset.repo_id, str):
        raise NotImplementedError("The MultiLeRobotDataset isn't supported for now.")
    metadata = load_dataset_metadata(
        cfg.dataset.repo_id,
        root=cfg.dataset.root,
        revision=cfg.dataset.revision,
        repo_type=cfg.dataset.repo_type,
    )
    _validate_sensor_window_storage(cfg, metadata)
    if cfg.dataset.repo_type == "bucket" and metadata.storage_format == DEFAULT_STORAGE_FORMAT:
        raise ValueError("repo_type='bucket' is streaming-only for the default storage format.")
    selected = resolve_episode_indices(
        cfg.dataset.episodes, metadata.total_episodes, cfg.dataset.exclude_episodes
    )
    base_episodes = selected if selected is not None else list(range(metadata.total_episodes))

    episode_tasks = metadata.episodes["tasks"]
    task_to_episodes: dict[str, list[int]] = {}
    for ep_idx in base_episodes:
        task_key = episode_tasks[ep_idx][0] if episode_tasks[ep_idx] else ""
        task_to_episodes.setdefault(task_key, []).append(ep_idx)

    train_episodes, eval_episodes = [], []
    for eps in task_to_episodes.values():
        n_eval = math.ceil(len(eps) * cfg.dataset.eval_split)
        train_episodes.extend(eps[: len(eps) - n_eval])
        eval_episodes.extend(eps[len(eps) - n_eval :])

    if not train_episodes:
        raise ValueError(
            f"eval_split={cfg.dataset.eval_split} leaves 0 training episodes from {len(base_episodes)} total."
        )

    logging.info(
        f"Train/eval split: {len(train_episodes)} train, {len(eval_episodes)} eval "
        f"(eval_split={cfg.dataset.eval_split}, {len(task_to_episodes)} tasks)"
    )

    delta_timestamps = resolve_delta_timestamps(cfg.trainable_config, metadata, cfg.rename_map)

    train_image_transforms = (
        ImageTransforms(cfg.dataset.image_transforms) if cfg.dataset.image_transforms.enable else None
    )

    train_dataset = LeRobotDataset(
        cfg.dataset.repo_id,
        root=cfg.dataset.root,
        episodes=train_episodes,
        delta_timestamps=delta_timestamps,
        image_transforms=train_image_transforms,
        depth_output_unit=cfg.dataset.depth_output_unit,
        revision=cfg.dataset.revision,
        video_backend=cfg.dataset.video_backend,
        return_uint8=True,
        tolerance_s=cfg.tolerance_s,
        repo_type=cfg.dataset.repo_type,
    )

    eval_dataset = LeRobotDataset(
        cfg.dataset.repo_id,
        root=cfg.dataset.root,
        episodes=eval_episodes,
        delta_timestamps=delta_timestamps,
        image_transforms=None,
        depth_output_unit=cfg.dataset.depth_output_unit,
        revision=cfg.dataset.revision,
        video_backend=cfg.dataset.video_backend,
        return_uint8=True,
        tolerance_s=cfg.tolerance_s,
        repo_type=cfg.dataset.repo_type,
    )

    if _use_selected_force_stats(cfg, train_dataset, train_episodes):
        eval_dataset.meta.stats = train_dataset.meta.stats

    if cfg.dataset.sensor_windows:
        train_dataset = SensorWindowDataset(
            train_dataset, cfg.dataset.sensor_windows, cache_mb=cfg.dataset.sensor_window_cache_mb
        )
        eval_dataset = SensorWindowDataset(
            eval_dataset, cfg.dataset.sensor_windows, cache_mb=cfg.dataset.sensor_window_cache_mb
        )

    if cfg.dataset.use_imagenet_stats:
        for ds in (train_dataset, eval_dataset):
            for key in ds.meta.camera_keys:
                if key in ds.meta.depth_keys:
                    continue
                ds.meta.stats.setdefault(key, {})
                for stats_type, stats in IMAGENET_STATS.items():
                    ds.meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)

    return train_dataset, eval_dataset
