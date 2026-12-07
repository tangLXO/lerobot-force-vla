"""Replay the same four source/instruction pairs through joint PI0 alone and with the optional observer."""

import argparse
import csv
import os
from pathlib import Path

import torch
from b601_joint_brain import B601JointBrain
from b601_semantic_shadow import B601JointSemanticShadow
from comparison import INDEX, PROCESSORS, sample_table, save_json, setup
from history_tools import NativeWindows
from transformers import AutoTokenizer

from lerobot.utils.collate import lerobot_collate_fn


@torch.inference_mode()
def run(folder):
    top, train, held, pre = setup()
    joint = B601JointBrain(
        folder.parent / "b601-algorithm-stage3-arm/all_history_rel",
        folder.parent / "b601-intent-heads-20261201",
        top.policy,
        train.meta.stats,
    )
    tokenizer = AutoTokenizer.from_pretrained(PROCESSORS / "tokenizer", local_files_only=True)
    wrapper = B601JointSemanticShadow(joint, folder, tokenizer)
    entries = {e["run_uid"]: e for e in sample_table(INDEX)}
    windows = NativeWindows(held.run_uids)
    with (folder.parent / "pi0-b601-history-learning-20261201/annotations.csv").open(newline="") as stream:
        annotations = {r["run_uid"]: r for r in csv.DictReader(stream)}
    rows = []
    for j, uid in enumerate(held.run_uids):
        f = int(annotations[uid]["teacher_hold_on"]) - 10
        raw = lerobot_collate_fn([held[(held.ends[j - 1] if j else 0) + f]])
        w, stamp = windows.get(uid, f, raw["observation.tactile"][0].numpy())
        start = windows.readers[uid].frame_anchor(entries[uid]["episode_index"], 0)
        for bottle, plush in ((3, 5), (5, 3)):
            sentence = f"Use {bottle} N for the red cap bottle and {plush} N for the small plush toy. Carry the bottle first, then the toy."
            source = {**raw, "task": [sentence]}
            noise = torch.randn(1, 50, 32, generator=torch.Generator().manual_seed(417)).cuda()
            opts = {"native_window": w, "episode_start_ns": int(start), "num_steps": 2}
            before = joint.predict(source, pre, int(stamp), **opts, noise=noise.clone())
            after = wrapper.predict(source, pre, int(stamp), **opts, noise=noise.clone())
            for key in ("delta_arm_deg", "absolute_arm_deg", "source_joints_deg"):
                torch.testing.assert_close(after["arm"][key], before["arm"][key], rtol=0, atol=0)
            original = {}
            for key, v in vars(before["current"]).items():
                torch.testing.assert_close(getattr(after["current"], key), v, rtol=0, atol=0)
                original[key] = float(v.item())
            assert (
                after["source_observation_ns"]
                == after["semantic_shadow"]["source_observation_ns"]
                == int(stamp)
            )
            rows.append(
                {
                    "uid": uid,
                    "frame": f,
                    "source_ns": int(stamp),
                    "instruction": sentence,
                    "stage3_current": original,
                    "stage3_delta_deg": after["arm"]["delta_arm_deg"].tolist(),
                    "observer": after["semantic_shadow"],
                }
            )
    save_json(
        folder / "joint_shadow.json",
        {
            "job": os.environ.get("SLURM_JOB_ID"),
            "gpu": torch.cuda.get_device_name(),
            "checks": "Six absolute and relative axes, source joint anchor and all three current outputs bitwise identical to plain joint model for every case.",
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args().output)
