"""Read indexed B601 recordings in place, with whole-run splits and per-step mode labels."""

import bisect
import copy
import json
from dataclasses import replace
from pathlib import Path

import torch
from datasets import Dataset
from torch.utils.data import Dataset as TorchDataset

from .compute_stats import aggregate_stats
from .factory import make_dataset


class TeacherPilotDataset(TorchDataset):
    def __init__(self, cfg, entries):
        self.parts = []
        self.ends = []
        self.hold = []
        self.run_uids = []
        episode_rows = []
        task_names = []
        self.task_indices = []
        self.chunk = cfg.policy.chunk_size
        parent = Path(cfg.dataset.root).resolve(strict=True)
        for entry in entries:
            root = (parent / entry["root"]).resolve(strict=True)
            if not root.is_relative_to(parent):
                raise ValueError(f"Recording outside data root: {root}")
            manifest = json.loads((root / entry["manifest"]).read_text(encoding="utf-8"))
            if (
                not manifest["complete"]
                or manifest["episode_uid"] != entry["episode_uid"]
                or manifest["config"]["task"] != entry["task"]
            ):
                raise ValueError(f"Teacher manifest disagrees with index: {root}")
            data_cfg = replace(
                cfg.dataset,
                root=str(root),
                repo_id=manifest["config"]["repo_id"],
                episodes=[entry["episode_index"]],
                teacher_pilot_index=None,
                held_out_run_uids=[],
                use_imagenet_stats=False,
            )
            ds = make_dataset(replace(cfg, dataset=data_cfg))
            if len(ds) != entry["frames"] or not len(ds):
                raise ValueError(f"Frame count mismatch: {root}")
            if self.parts and (
                ds.meta.features != self.parts[0].meta.features or ds.meta.fps != self.parts[0].meta.fps
            ):
                raise ValueError(f"Inconsistent Teacher schema: {root}")
            order = ds.meta.features["observation.tactile"]["names"]
            if order != ["sensor.gripper_force.left.normal_force", "sensor.gripper_force.right.normal_force"]:
                raise ValueError(f"Unexpected tactile channels: {order}")
            # A successful contact reset already enters FORCE_TRACK. Its first feedback action is next.
            labels = torch.empty(len(ds), dtype=torch.bool)
            stop = 0
            for span in entry["gripper_stage_ranges"]:
                if span["start"] != stop or not stop < span["stop"] <= len(ds):
                    raise ValueError(f"Invalid mode ranges: {root}")
                stop = span["stop"]
                labels[span["start"] : stop] = span["gripper_source"] in {"transition", "teacher"}
            if stop != len(ds):
                raise ValueError(f"Incomplete mode ranges: {root}")
            start = self.ends[-1] if self.ends else 0
            self.parts.append(ds)
            self.hold.append(labels)
            self.run_uids.append(entry["run_uid"])
            self.ends.append(start + len(ds))
            if entry["task"] not in task_names:
                task_names.append(entry["task"])
            self.task_indices.append(task_names.index(entry["task"]))
            episode_rows.append(
                {
                    "episode_index": len(self.parts) - 1,
                    "dataset_from_index": start,
                    "dataset_to_index": self.ends[-1],
                    "tasks": [entry["task"]],
                }
            )
        self.num_episodes = len(self.parts)
        self.num_frames = self.ends[-1]
        self.episodes = list(range(self.num_episodes))
        self.absolute_to_relative_idx = None
        self.meta = copy.copy(self.parts[0].meta)
        self.meta.info = copy.copy(self.meta.info)
        self.meta.info.total_frames = self.num_frames
        self.meta.info.total_episodes = self.num_episodes
        self.meta.info.total_tasks = len(task_names)
        self.meta.episodes = Dataset.from_list(episode_rows)

    def __len__(self):
        return self.num_frames

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        part = bisect.bisect_right(self.ends, index)
        local_index = index - (self.ends[part - 1] if part else 0)
        sample = self.parts[part][local_index]
        # The child reader pads within its own episode. Use the same coordinates for the mode target.
        labels = self.hold[part]
        steps = (local_index + torch.arange(self.chunk)).clamp_max(len(labels) - 1)
        sample["gripper_hold"] = labels[steps]
        sample["index"] = torch.tensor(index)
        sample["episode_index"] = torch.tensor(part)
        sample["task_index"] = torch.tensor(self.task_indices[part])
        # The verbatim instruction already contains the requested force.
        sample.pop("observation.force_target", None)
        return sample


def make_teacher_pilot_split(cfg):
    data = cfg.dataset
    if (
        not data.root
        or data.streaming
        or data.episodes is not None
        or data.exclude_episodes
        or data.eval_split
    ):
        raise ValueError("Use a local Teacher data root and held_out_run_uids for the indexed split")
    if not getattr(cfg.policy, "b601_tactile_mode", False):
        raise ValueError("Enable the B601 tactile/mode policy for this indexed dataset")
    entries = json.loads(Path(data.teacher_pilot_index).read_text(encoding="utf-8-sig"))["episodes"]
    runs = {e["run_uid"] for e in entries}
    held = set(data.held_out_run_uids)
    if not held <= runs or runs == held or len({e["episode_uid"] for e in entries}) != len(entries):
        raise ValueError("Invalid Teacher episode identities or run split")
    train = TeacherPilotDataset(cfg, [e for e in entries if e["run_uid"] not in held])
    train.meta.stats = aggregate_stats([p.meta.stats for p in train.parts])
    evaluation = TeacherPilotDataset(cfg, [e for e in entries if e["run_uid"] in held]) if held else None
    if evaluation is not None:
        evaluation.meta.stats = train.meta.stats
    return train, evaluation
