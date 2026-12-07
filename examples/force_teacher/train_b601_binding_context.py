"""Controlled, language-only follow-up on numeral location and object-name order."""

import argparse
import csv
import json
import os
from pathlib import Path

import torch
from b601_semantic_sentences import context_curriculum, make_sentences, program
from comparison import INDEX, PROCESSORS, load_base, sample_table, save_json, setup
from safetensors.torch import load_file, save_file
from train_b601_grounded_task import language_score, model_programs, sentence_features, train_language
from transformers import AutoTokenizer

from lerobot.policies.pi0.grounded_task import (
    B601GroundedSemantics,
    LanguageTaskHead,
    LocalLanguageTaskHead,
    ObservedTaskHead,
)


def run(output):
    out = output
    top, train, held, _ = setup()
    policy = load_base(top.policy).requires_grad_(False).eval()
    policy.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(PROCESSORS / "tokenizer", local_files_only=True)
    entries = {e["run_uid"]: e for e in sample_table(INDEX)}
    initial_train, initial_dev = make_sentences([entries[uid] for uid in train.run_uids])
    extra, fresh = context_curriculum()
    train_set = list({r["text"]: r for r in [*initial_train, *extra]}.values())
    for i, name in enumerate(("red cap bottle", "small plush toy")):
        r = ["absent", "absent"]
        r[i] = "cancel"
        initial_dev.append(
            program(
                f"Cancel the 5 N grasp of the {name}. Do not pick it up.", r, [i], group="cancel_keep_number"
            )
        )
    dev = initial_dev + fresh
    assert not {r["text"] for r in train_set}.intersection(r["text"] for r in fresh)
    bank = sentence_features(policy, tokenizer, train_set, dev)
    old_rows = json.loads((out / "paired_commands.json").read_text())["rows"]
    with (out / "real_sources.csv").open(newline="") as f:
        positions = {(r["run_uid"], int(r["frame_index"])): i for i, r in enumerate(csv.DictReader(f))}
    obs = ObservedTaskHead().eval()
    obs.load_state_dict(load_file(out / "observed.safetensors"))
    data = torch.load(out / "observations.pt", weights_only=True)
    with torch.no_grad():
        objects, phases = obs(data["images"], data["physical"])
    for variant, cls in (("expanded", LanguageTaskHead), ("local_context", LocalLanguageTaskHead)):
        model, unique = train_language(bank, train_set, architecture=cls)
        dest = out / variant
        dest.mkdir(exist_ok=True)
        save_file({k: v.cpu() for k, v in model.state_dict().items()}, dest / "language.safetensors")
        programs = model_programs(model, bank, dev)
        save_json(dest / "language_dev_scores.json", language_score(programs, dev))
        scores = []
        seen = set()
        for ref in old_rows:
            uid, frame = ref["run_uid"], ref["frame_index"]
            seen.add((uid, frame, ref["source_observation_ns"], ref["object_label"], ref["physical_window"]))
            i = positions[uid, frame]
            result = B601GroundedSemantics.interpret(objects[i], phases[i], *programs[ref["instruction"]])
            scores.append({**ref, "new": result})
        save_json(dest / "paired_commands.json", {"job": os.environ.get("SLURM_JOB_ID"), "rows": scores})
        novel = []
        for uid, frame, stamp, obj, physical_window in sorted(seen):
            i = positions[uid, frame]
            object_index = ("bottle", "plush").index(obj)
            for case in fresh:
                args = programs[case["text"]]
                pred = B601GroundedSemantics.interpret(objects[i], phases[i], *args)
                k = case["binding"].index(object_index)
                novel.append(
                    {
                        "run_uid": uid,
                        "frame": frame,
                        "source_ns": stamp,
                        "physical_window": physical_window,
                        "instruction": case["text"],
                        "group": case["group"],
                        "object_label": obj,
                        "expected_bound_N": args[-1][k],
                        "expected_role": case["roles"][object_index],
                        "prediction": pred,
                    }
                )
        save_json(dest / "fresh_commands.json", novel)
        save_json(
            dest / "receipt.json",
            {
                "job": os.environ.get("SLURM_JOB_ID"),
                "gpu": torch.cuda.get_device_name(),
                "train_strings": len(train_set),
                "unique_masked_inputs": unique,
                "updates": 240,
                "original_dev_strings": len(initial_dev),
                "fresh_strings": len(fresh),
                "architecture": cls.__name__,
            },
        )
    save_json(out / "expanded_curriculum.json", train_set)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
