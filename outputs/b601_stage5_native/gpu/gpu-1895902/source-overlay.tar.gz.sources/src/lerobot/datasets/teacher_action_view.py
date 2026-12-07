"""Read-only six/seven-axis views of audited B601 Teacher windows for native π0."""

import bisect
import copy
import csv
from pathlib import Path

import numpy as np
from datasets import Dataset
from torch.utils.data import Dataset as TorchDataset

from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.feature_utils import dataset_to_policy_features

from .compute_stats import RunningQuantileStats, _compute_relative_chunk_batch

JOINT_NAMES = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_yaw.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
RAW_CONDITIONS = ("observation.images.front", "observation.images.wrist", OBS_STATE, "task")


def _window_starts(path, train, evaluation):
    runs = {}
    for split, dataset in (("train", train), ("dev", evaluation)):
        if dataset is not None:
            for episode, part in zip(dataset.meta.episodes, dataset.parts, strict=True):
                uid = episode["run_uid"]
                if uid in runs:
                    raise ValueError(f"Repeated Teacher run {uid}")
                runs[uid] = (split, episode["episode_uid"], len(part))
    starts = {uid: [] for uid in runs}
    with Path(path).expanduser().open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            uid = row["run_uid"]
            split, episode, length = runs[uid]
            start, stop = int(row["frame_index"]), int(row["frame_stop_exclusive"])
            if (
                split != row["split"]
                or episode != row["episode_uid"]
                or not 0 <= start < stop <= length
                or stop - start != 50
                or (starts[uid] and start <= starts[uid][-1])
            ):
                raise ValueError(f"Invalid or duplicated {split} window: {uid}, {start}")
            starts[uid].append(start)
    if any(not rows for rows in starts.values()):
        raise ValueError("Window manifest omits one or more indexed recordings")
    return starts


class TeacherActionView(TorchDataset):
    def __init__(self, cfg, source, starts, width):
        self.parts = source.parts
        self.run_uids = source.run_uids
        self.starts = [np.array(starts[uid], dtype=np.int64) for uid in self.run_uids]
        self.ends = np.cumsum([len(indices) for indices in self.starts]).tolist()
        self.num_episodes = source.num_episodes
        self.num_frames = self.ends[-1]
        self.episodes = source.episodes
        self.absolute_to_relative_idx = None
        self.task_indices = source.task_indices
        self.width = width
        self.meta = copy.copy(source.meta)
        self.meta.info = copy.copy(source.meta.info)
        for part in self.parts:
            for key in (ACTION, OBS_STATE):
                feature = part.meta.features[key]
                if tuple(feature.get("names") or ()) != JOINT_NAMES or tuple(feature["shape"]) != (7,):
                    raise ValueError(
                        f"Missing, duplicate or misordered B601 joint metadata in {key}: {part.root}"
                    )
            if part.meta.fps != 50 or set(part.meta.camera_keys) != set(RAW_CONDITIONS[:2]):
                raise ValueError("Expected 50 Hz B601 data with front and wrist cameras")
        raw_features = self.parts[0].meta.features
        action_feature = raw_features[ACTION]
        self.meta.info.features = {
            **{key: raw_features[key] for key in RAW_CONDITIONS if key != "task"},
            ACTION: {**action_feature, "names": list(action_feature["names"][:width]), "shape": (width,)},
        }
        policy_features = dataset_to_policy_features(self.meta.features)
        expected = {cfg.rename_map.get(k, k): v for k, v in policy_features.items() if k != ACTION}
        if cfg.policy.input_features != expected:
            raise ValueError(
                "Declare exactly the two camera features and seven-axis robot state in π0 input_features"
            )
        self.meta.info.total_frames = self.num_frames
        rows = []
        for i, episode in enumerate(source.meta.episodes):
            rows.append(
                {
                    **episode,
                    "dataset_from_index": self.ends[i] - len(self.starts[i]),
                    "dataset_to_index": self.ends[i],
                    "length": len(self.starts[i]),
                }
            )
        self.meta.episodes = Dataset.from_list(rows)

    def __len__(self):
        return self.num_frames

    def _locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        part = bisect.bisect_right(self.ends, index)
        offset = index - (self.ends[part - 1] if part else 0)
        return part, int(self.starts[part][offset])

    def window_id(self, index):
        part, frame = self._locate(index)
        return self.run_uids[part], frame

    def project_sample(self, sample):
        # Drop experimental channels, independent labels and all diagnostic metadata.
        raw = {key: sample[key] for key in RAW_CONDITIONS}
        if ACTION in sample:
            if sample[ACTION].shape != (50, 7) or sample["action_is_pad"].any():
                raise ValueError("Teacher action window is padded or has wrong dimensions")
            raw[ACTION] = sample[ACTION][..., : self.width]
        return raw

    def __getitem__(self, index):
        part, frame = self._locate(index)
        return self.project_sample(self.parts[part][frame])

    def frame_task_indices(self):
        return np.repeat(self.task_indices, [len(indices) for indices in self.starts])

    def action_stats(self):
        # Compute seven columns in both views so the first six have identical arithmetic.
        accumulator = RunningQuantileStats()
        relative_mask = np.array([1, 1, 1, 1, 1, 1, 0], dtype=np.float32)
        for part, indices in zip(self.parts, self.starts, strict=True):
            rows = part.hf_dataset.select_columns([ACTION, OBS_STATE]).with_format("numpy")[:]
            values = _compute_relative_chunk_batch(indices, rows[ACTION], rows[OBS_STATE], 50, relative_mask)
            accumulator.update(values.astype(np.float64))
        stats = {
            k: v[: self.width].astype(np.float32)
            for k, v in accumulator.get_statistics().items()
            if k != "count"
        }
        stats["count"] = np.asarray([len(self) * 50], dtype=np.int64)
        return stats


def make_teacher_action_views(cfg, train, evaluation):
    width = {"arm6": 6, "arm7": 7}[cfg.dataset.teacher_action_view]
    policy = cfg.policy
    if (
        policy is None
        or policy.type != "pi0"
        or not policy.strict_input_features
        or not policy.use_relative_actions
        or policy.chunk_size != 50
        or policy.max_action_dim != 32
        or policy.relative_exclude_joints != ([] if width == 6 else ["gripper"])
    ):
        raise ValueError(
            "Teacher action views require the matching native π0 coordinates, horizon and input whitelist"
        )
    starts = _window_starts(cfg.dataset.teacher_window_manifest, train, evaluation)
    result = TeacherActionView(cfg, train, starts, width)
    stats = {k: train.meta.stats[k] for k in RAW_CONDITIONS if k != "task"}
    result.meta.stats = {**stats, ACTION: result.action_stats()}
    held = None
    if evaluation is not None:
        held = TeacherActionView(cfg, evaluation, starts, width)
        held.meta.stats = result.meta.stats
    return result, held
