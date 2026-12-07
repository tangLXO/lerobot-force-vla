"""Shared dataset, checkpoint and scoring contract for the release sampling comparison."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import torch
from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_train_eval_datasets
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi0.modeling_pi0 import PI0Policy
from safetensors.torch import load_file

OUT = Path(__file__).resolve().parent
PROJECT = Path.home() / "work/force-vla"
PRIOR = PROJECT / "runs/pi0-b601-tactile-20261127-7a21"
PROCESSORS = PRIOR / "training-v2/checkpoints/000016/pretrained_model"
BASE = PROJECT / "pretrained/pi0_base"
INDEX = PROJECT / "code/examples/force_teacher/teacher_pilot_index.json"
CORPUS = PROJECT / "data/b601_demos"
HELD = ("7816e7b8-4bfe-4650-ac69-aa9c9383cb0c", "9d6d8602-f8c4-4377-bbde-326fb7bc955a")
RENAME = {
    "observation.images.front": "observation.images.base_0_rgb",
    "observation.images.wrist": "observation.images.left_wrist_0_rgb",
}
STEPS = 512
SEED = 42
HORIZON = 50
ARMS = ("old", "new")
LAYER_NAMES = ("state_proj", "action_out_proj", "mode_head")


def save_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def save_csv(path, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def sample_table(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))["episodes"]


def boundaries(entry):
    spans = entry["gripper_stage_ranges"]
    start = next(s["start"] for s in spans if s["gripper_source"] == "transition")
    (exit_frame,) = entry["exit_force_track_frame_indices"]
    expected = [
        s["gripper_source"] in ("transition", "teacher")
        for s in spans
        for _ in range(s["start"], s["stop"])
    ]
    assert expected == [start <= t < exit_frame for t in range(entry["frames"])]
    return start, exit_frame


def setup():
    cfg = PreTrainedConfig.from_pretrained(PROCESSORS, cli_overrides=["--device=cuda"])
    assert (
        cfg.b601_tactile_mode
        and cfg.b601_projection_only
        and cfg.dtype == "float32"
        and cfg.chunk_size == HORIZON
    )
    dc = DatasetConfig(
        "local/b601_demos",
        root=str(CORPUS),
        teacher_pilot_index=str(INDEX),
        held_out_run_uids=list(HELD),
        video_backend="pyav",
        use_imagenet_stats=False,
    )
    top = TrainPipelineConfig(
        policy=cfg,
        dataset=dc,
        rename_map=RENAME,
        batch_size=1,
        steps=STEPS,
        num_workers=0,
    )
    top.optimizer = cfg.get_optimizer_preset()
    top.scheduler = cfg.get_scheduler_preset()
    train, held = make_train_eval_datasets(top)
    assert len(train) == 11450 and len(held) == 2667 and set(held.run_uids) == set(HELD)
    assert set(train.run_uids).isdisjoint(held.run_uids)
    check = json.loads((PROCESSORS / "policy_preprocessor.json").read_text())
    norm = next(
        s for s in check["steps"] if s["registry_name"] == "normalizer_processor"
    )
    stats = load_file(PROCESSORS / norm["state_file"])
    for key in ("observation.state", "observation.tactile", "action"):
        for measure in ("mean", "std"):
            torch.testing.assert_close(
                stats[key + "." + measure].float(),
                torch.as_tensor(train.meta.stats[key][measure]).float(),
            )
    pre, _ = make_pre_post_processors(cfg, pretrained_path=PROCESSORS)
    return top, train, held, pre


def load_base(cfg):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = PI0Policy.from_pretrained(BASE, config=cfg, local_files_only=True)
    expected = {
        f"model.{layer}.{key}" for layer in LAYER_NAMES for key in ("weight", "bias")
    }
    assert {name for name, p in model.named_parameters() if p.requires_grad} == expected
    assert (
        not model.model.mode_head.weight.count_nonzero()
        and not model.model.mode_head.bias.count_nonzero()
    )
    return model


def learned_tensors(policy):
    return {
        name: p.detach().cpu().contiguous()
        for name, p in policy.named_parameters()
        if p.requires_grad
    }


def tensor_hash(tensors):
    h = hashlib.sha256()
    for name, value in sorted(tensors.items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def apply_tensors(policy, tensors):
    params = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    assert set(params) == set(tensors)
    for name, value in tensors.items():
        params[name].copy_(value)
