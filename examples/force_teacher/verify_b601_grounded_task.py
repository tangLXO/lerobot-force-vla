"""Reload the selected phase/language candidate and check whole recordings and matched image pairs."""

import argparse
import csv
import os
from pathlib import Path

import torch
from comparison import INDEX, PROCESSORS, apply_tensors, sample_table, save_csv, save_json, setup
from concat_model import open_concat_model
from history_tools import NativeWindows
from safetensors.torch import load_file
from transformers import AutoTokenizer

from lerobot.policies.pi0.grounded_task import OBJECTS, PHASES, B601GroundedSemantics, encode_sentences
from lerobot.policies.pi0.task_permissions import ObservedForceHistory
from lerobot.utils.collate import lerobot_collate_fn


@torch.inference_mode()
def run(output):
    dest = output / "local_context"
    top, train, held, pre = setup()
    policy, _ = open_concat_model(top.policy, train.meta.stats)
    apply_tensors(policy, load_file(output.parent / "pi0-b601-history-concat-20261201/b_heads.safetensors"))
    policy.requires_grad_(False).eval()
    tokenizer = AutoTokenizer.from_pretrained(PROCESSORS / "tokenizer", local_files_only=True)
    model = B601GroundedSemantics.load(output, policy, tokenizer, language_variant="local_context")
    entries = {x["run_uid"]: x for x in sample_table(INDEX)}
    windows = NativeWindows(held.run_uids)
    with (output / "real_predictions.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    data = torch.load(output / "observations.pt", weights_only=True)
    obj, phase = model.observed(data["images"].cuda(), data["physical"].cuda())
    instructions = list(dict.fromkeys(x["task"] for x in entries.values()))
    t, m, pos, v = encode_sentences(policy, tokenizer, instructions)
    keys, roles, order = model.language(t, m)
    for i, row in enumerate(rows):
        idx = instructions.index(entries[row["run_uid"]]["task"])
        z = model.interpret(obj[i], phase[i], keys[idx], roles[idx], order[idx], pos[idx], v[idx])
        assert int(row["object_pred"]) == OBJECTS.index(z["observed_object"])
        assert int(row["phase_pred"]) == PHASES.index(z["physical_phase"])
        row.update(
            language_role=z["language_role"],
            bound_force_N=z["bound_force_N"],
            active_force_N=z["active_force_N"],
            stage_grasp=z["grasp_authorization_probability"],
            stage_release=z["release_permission_probability"],
        )
    save_csv(dest / "real_predictions.csv", rows)
    with (output.parent / "pi0-b601-history-learning-20261201/annotations.csv").open(newline="") as f:
        ann = {r["run_uid"]: r for r in csv.DictReader(f)}
    results = []
    original = "Use 3 N for the red cap bottle and 5 N for the small plush toy. Carry the bottle first, then the toy."
    swapped = "Use 5 N for the red cap bottle and 3 N for the small plush toy. Carry the bottle first, then the toy."
    cancel = "Cancel the 5 N grasp of the small plush toy. Do not pick it up."
    for j, uid in enumerate(held.run_uids):
        f = int(ann[uid]["teacher_hold_on"]) - 10
        raw = lerobot_collate_fn([held[(held.ends[j - 1] if j else 0) + f]])
        w, stamp = windows.get(uid, f, raw["observation.tactile"][0].numpy())
        start = windows.readers[uid].frame_anchor(entries[uid]["episode_index"], 0)
        hist = ObservedForceHistory.from_window(policy.history_encoder, w, int(stamp), int(start))
        for s in (original, swapped, cancel, entries[uid]["task"]):
            result = model.predict(
                s,
                raw["observation.images.front"],
                raw["observation.images.wrist"],
                raw["observation.state"],
                raw["observation.tactile"],
                hist,
                int(stamp),
            )
            if s == entries[uid]["task"]:
                ref = next(r for r in rows if r["run_uid"] == uid and int(r["frame_index"]) == f)
                assert (
                    result["bound_force_N"] == ref["bound_force_N"]
                    and abs(result["grasp_authorization_probability"] - ref["stage_grasp"]) < 0.001
                )
            results.append({"frame": f, "uid": uid, "instruction": s, **result})
    save_json(
        dest / "reload.json",
        {"job": os.environ.get("SLURM_JOB_ID"), "gpu": torch.cuda.get_device_name(), "rows": results},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args().output)
