"""Paired frozen stage-3 and grounded readouts on the same real observations and alternative sentences."""

import argparse
import csv
import os
from pathlib import Path

import torch
from b601_semantic_sentences import make_sentences, program
from comparison import INDEX, PROCESSORS, apply_tensors, sample_table, save_json, setup
from concat_model import open_concat_model
from evaluate import observed_inputs
from history_tools import NativeWindows
from safetensors.torch import load_file
from transformers import AutoTokenizer

from lerobot.policies.pi0.grounded_task import OBJECTS, B601GroundedSemantics, number_candidates
from lerobot.policies.pi0.task_permissions import (
    NumericForceHead,
    ObservedForceHistory,
    TaskPermissionHeads,
    predict_task_now,
)
from lerobot.utils.collate import lerobot_collate_fn


@torch.inference_mode()
def run(output):
    runs = output.parent
    old = runs / "b601-intent-heads-20261201"
    entries = {e["run_uid"]: e for e in sample_table(INDEX)}
    top, train, held, pre = setup()
    policy, _ = open_concat_model(top.policy, train.meta.stats)
    apply_tensors(policy, load_file(runs / "pi0-b601-history-concat-20261201/b_heads.safetensors"))
    policy.requires_grad_(False).eval()
    policy.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(PROCESSORS / "tokenizer", local_files_only=True)
    new = B601GroundedSemantics.load(output, policy, tokenizer)
    state = load_file(old / "task_order/history_permissions.safetensors")
    old_events = TaskPermissionHeads(state["center"].numel()).cuda().eval()
    old_events.load_state_dict(state)
    state = load_file(old / "numeric_force.safetensors")
    old_force = NumericForceHead(state["attend.weight"].shape[1]).cuda().eval()
    old_force.load_state_dict(state)
    with (runs / "pi0-b601-history-learning-20261201/annotations.csv").open(newline="") as stream:
        annotations = {a["run_uid"]: a for a in csv.DictReader(stream)}
    _, dev = make_sentences([entries[uid] for uid in train.run_uids])
    for i, name in enumerate(("red cap bottle", "small plush toy")):
        r = ["absent", "absent"]
        r[i] = "cancel"
        dev.append(
            program(
                f"Cancel the 5 N grasp of the {name}. Do not pick it up.", r, [i], group="cancel_keep_number"
            )
        )
    out = []
    windows = NativeWindows(held.run_uids)
    for j, uid in enumerate(held.run_uids):
        a = annotations[uid]
        for f in (int(a["teacher_hold_on"]) - 10, int(a["stable_start"])):
            raw = lerobot_collate_fn([held[(held.ends[j - 1] if j else 0) + f]])
            w, stamp = windows.get(uid, f, raw["observation.tactile"][0].numpy())
            start = windows.readers[uid].frame_anchor(entries[uid]["episode_index"], 0)
            h = ObservedForceHistory.from_window(policy.history_encoder, w, int(stamp), int(start))
            for case in dev:
                sentence = case["text"]
                new_result = new.predict(
                    sentence,
                    raw["observation.images.front"],
                    raw["observation.images.wrist"],
                    raw["observation.state"],
                    raw["observation.tactile"],
                    h,
                    int(stamp),
                )
                batch = observed_inputs({**raw, "task": [sentence]}, pre)
                previous = predict_task_now(
                    policy, batch, [h], old_events, old_force, source_observation_ns=[stamp]
                )
                # Ground truth only in scoring, after the predictions have been made.
                referent = int(entries[uid]["object_id"] == "small_plush_toy")
                k = next((k for k, x in enumerate(case["binding"]) if x == referent), None)
                values = number_candidates(sentence)[1]
                out.append(
                    {
                        "run_uid": uid,
                        "frame_index": f,
                        "source_observation_ns": int(stamp),
                        "group": case["group"],
                        "instruction": sentence,
                        "object_label": OBJECTS[referent],
                        "expected_bound_N": values[k] if k is not None else None,
                        "expected_role": case["roles"][referent],
                        "physical_window": "approach" if f < int(a["teacher_hold_on"]) else "supported",
                        "old": {k: float(getattr(previous, k).item()) for k in vars(previous)},
                        "new": new_result,
                    }
                )
    save_json(
        output / "paired_commands.json",
        {"job": os.environ.get("SLURM_JOB_ID"), "gpu": torch.cuda.get_device_name(), "rows": out},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
