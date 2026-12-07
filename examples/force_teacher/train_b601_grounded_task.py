"""Train visual activity, physical phase and sentence binding on the frozen B601 development split."""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import av
import torch
from b601_semantic_sentences import make_sentences
from comparison import CORPUS, INDEX, PROCESSORS, load_base, sample_table, save_csv, save_json, setup
from safetensors.torch import load_file, save_file
from torch.nn import functional
from transformers import AutoTokenizer

from lerobot.policies.pi0.grounded_task import (
    OBJECTS,
    PHASES,
    ROLES,
    B601GroundedSemantics,
    LanguageTaskHead,
    ObservedTaskHead,
    encode_sentences,
    image_grid,
    number_candidates,
)

RUNS = Path.home() / "work/force-vla/runs"
OLD = RUNS / "b601-intent-heads-20261201"
ANN = RUNS / "pi0-b601-history-learning-20261201/annotations.csv"
SEED = 417


def read_rows(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def physical_label(a, frame):
    on, off = int(a["teacher_hold_on"]), int(a["teacher_effective_open"])
    lo, hi = int(a["air_start"]), int(a["air_stop_exclusive"])
    if frame < on:
        return 0
    if frame < lo:
        return 1
    if frame < hi:
        return 2
    if frame >= off:
        return 4
    if a["stable_start"] and frame >= int(a["stable_start"]):
        return 3
    return -1


def vision_rows(root, a, frames):
    all_views = []
    selected = set(frames)
    for camera in ("front", "wrist"):
        (video,) = (root / f"videos/observation.images.{camera}").rglob("*.mp4")
        view, visited = [], []
        with av.open(str(video)) as reader:
            for i, f in enumerate(reader.decode(video=0)):
                if i in selected:
                    view.append(image_grid(f.to_ndarray(format="rgb24")))
                    visited.append(i)
            assert i + 1 == int(a["frames"]) and visited == frames
        all_views.append(torch.stack(view))
    return torch.cat(all_views, 1)


def real_observations(output, annotations, entries):
    snapshot = read_rows(OLD / "sources.csv")
    pictures, local, metadata = [], [], []
    for a in annotations:
        uid = a["run_uid"]
        side = [s for s in snapshot if s["run_uid"] == uid]
        wanted = [int(s["frame_index"]) for s in side]
        root = CORPUS / a["root"]
        trace = root / "teacher" / a["episode_uid"] / "frames.jsonl"
        with trace.open() as stream:
            frames = [json.loads(line) for line in stream]
        assert len(frames) == int(a["frames"])
        cache = torch.load(OLD / f"features_{uid[:8]}.pt", map_location="cpu", weights_only=True)
        history = cache["history"]
        assert history.shape == (len(wanted), 18)
        pictures.append(vision_rows(root, a, wanted))
        selected_local = []
        for j, (src, f) in enumerate(zip(side, wanted, strict=True)):
            assert int(src["source_observation_ns"]) == frames[f]["decision_anchor_ns"]
            if not int(src["history_available"]):
                assert int(src["native_samples"]) < 17 and not history[j].count_nonzero()
            pose = [*frames[f]["state_deg"], *frames[f]["tactile_N"]]
            selected_local.append(torch.cat([torch.tensor(pose), history[j]]))
            # Each demo contains one instructed target. Outside late approach/active grasp the object label is masked.
            object_id = int(entries[uid]["object_id"] == "small_plush_toy")
            active = int(a["teacher_hold_on"]) - 50 <= f < int(a["teacher_effective_open"])
            metadata.append(
                {
                    **src,
                    "object_label": object_id if active else -1,
                    "run_object": object_id,
                    "physical_phase_label": physical_label(a, f),
                }
            )
        local.append(torch.stack(selected_local))
    save_csv(output / "real_sources.csv", metadata)
    result = {"images": torch.cat(pictures).contiguous(), "physical": torch.cat(local).contiguous()}
    torch.save(result, output / "observations.pt")
    return metadata, result


def train_observed(data, rows):
    x, s = data["images"].cuda(), data["physical"].cuda()
    train = torch.tensor([r["split"] == "train" for r in rows], device="cuda")
    o = torch.tensor([int(r["object_label"]) for r in rows], device="cuda")
    p = torch.tensor([int(r["physical_phase_label"]) for r in rows], device="cuda")
    uid = [r["run_uid"] for r in rows]
    per_task = []
    for y in (o, p):
        counts = Counter(
            (u, int(t))
            for u, t, inside in zip(uid, y.tolist(), train.tolist(), strict=True)
            if inside and t >= 0
        )
        n_runs = Counter(label for _, label in counts)
        weights = [
            1 / counts[(u, t)] / n_runs[t] if inside and t >= 0 else 0
            for u, t, inside in zip(uid, y.tolist(), train.tolist(), strict=True)
        ]
        per_task.append(torch.tensor(weights, device="cuda")[train])
    torch.manual_seed(SEED)
    model = ObservedTaskHead().cuda()
    model.image_mean.copy_(x[train].mean(0))
    model.image_std.copy_(x[train].std(0).clamp_min(0.04))
    model.physical_mean.copy_(s[train].mean(0))
    model.physical_std.copy_(s[train].std(0).clamp_min(0.1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=0.02)
    for _ in range(240):
        obj, phase = model(x[train], s[train])
        loss = 0.0
        for logits, y, w in zip((obj, phase), (o[train], p[train]), per_task, strict=True):
            loss = (
                loss
                + (functional.cross_entropy(logits, y, ignore_index=-1, reduction="none") * w).sum() / w.sum()
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        objects, phases = model(x, s)
    return model.eval(), objects.cpu(), phases.cpu()


def sentence_features(policy, tokenizer, train_rows, dev_rows):
    # All spellings of the numerical candidates are masked before the neural text encoder.
    # Deduplicate identical model inputs so counts of changed numerical values do not overweight a template.
    bank = {}
    for row in train_rows + dev_rows:
        masked, values, _ = number_candidates(row["text"])
        assert len(values) == len(row["binding"])
        bank.setdefault(masked, row["text"])
    vectors = {}
    for start in range(0, len(bank), 8):
        keys = list(bank)[start : start + 8]
        feats, masks, positions, _ = encode_sentences(policy, tokenizer, [bank[k] for k in keys])
        for i, k in enumerate(keys):
            vectors[k] = (feats[i].cpu(), masks[i].cpu(), positions[i])
    return vectors


def train_language(bank, train, architecture=LanguageTaskHead):
    unique = {}
    for row in train:
        key = number_candidates(row["text"])[0]
        if key in unique:
            assert (unique[key]["roles"], unique[key]["binding"], unique[key]["first"]) == (
                row["roles"],
                row["binding"],
                row["first"],
            )
        unique[key] = row
    xs, masks, loc = zip(*(bank[k] for k in unique), strict=True)
    x, mask = torch.stack(xs).cuda(), torch.stack(masks).cuda()
    binding = torch.full(mask.shape, -1, device="cuda", dtype=torch.long)
    goals = list(unique.values())
    for i, (row, pos) in enumerate(zip(goals, loc, strict=True)):
        if pos:
            binding[i, pos] = torch.tensor(row["binding"], device="cuda")
    roles = torch.tensor([[ROLES.index(v) for v in row["roles"]] for row in goals], device="cuda")
    orders = torch.tensor([0 if row["first"] is None else row["first"] + 1 for row in goals], device="cuda")
    torch.manual_seed(SEED)
    model = architecture(x.shape[-1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=0.02)
    for _ in range(240):
        keys, r, order = model(x, mask)
        loss = (
            functional.cross_entropy(keys.flatten(0, 1), binding.flatten(), ignore_index=-1)
            + functional.cross_entropy(r.flatten(0, 1), roles.flatten())
            + functional.cross_entropy(order, orders)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(), len(unique)


def model_programs(model, bank, rows):
    result = {}
    with torch.no_grad():
        for row in rows:
            masked, numbers, _ = number_candidates(row["text"])
            v, m, pos = bank[masked]
            key, role, order = model(v[None].cuda(), m[None].cuda())
            result[row["text"]] = (key[0].cpu(), role[0].cpu(), order[0].cpu(), pos, numbers)
    return result


def language_score(programs, rows):
    scored = []
    for row in rows:
        key, role, order, pos, values = programs[row["text"]]
        pred_roles = [ROLES[i] for i in role.argmax(-1).tolist()]
        pred_first = int(order.argmax()) - 1
        assigned = key[pos].argmax(-1).tolist()
        scored.append(
            {
                "group": row["group"],
                "text": row["text"],
                "numbers": values,
                "true_binding": row["binding"],
                "learned_binding": assigned,
                "true_roles": row["roles"],
                "learned_roles": pred_roles,
                "true_first": row["first"],
                "learned_first": None if pred_first == -1 else pred_first,
                "bindings_correct": assigned == row["binding"],
                "roles_correct": pred_roles == row["roles"],
                "order_correct": pred_first == (-1 if row["first"] is None else row["first"]),
            }
        )
    return scored


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    entries = {r["run_uid"]: r for r in sample_table(INDEX)}
    annotations = read_rows(ANN)
    meta, inputs = real_observations(output, annotations, entries)
    observed, objects, phases = train_observed(inputs, meta)
    save_file({k: v.cpu() for k, v in observed.state_dict().items()}, output / "observed.safetensors")
    top, train, held, pre = setup()
    policy = load_base(top.policy).requires_grad_(False).eval()
    policy.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(PROCESSORS / "tokenizer", local_files_only=True)
    train_rows, dev = make_sentences([entries[uid] for uid in train.run_uids])
    bank = sentence_features(policy, tokenizer, train_rows, dev)
    text, n_inputs = train_language(bank, train_rows)
    save_file({k: v.cpu() for k, v in text.state_dict().items()}, output / "language.safetensors")
    programs = model_programs(text, bank, train_rows + dev)
    save_json(output / "language_curriculum.json", train_rows)
    save_json(output / "language_train_scores.json", language_score(programs, train_rows))
    save_json(output / "language_dev_scores.json", language_score(programs, dev))
    old = {
        (r["run_uid"], int(r["frame_index"])): r for r in read_rows(OLD / "task_order/held_predictions.csv")
    }
    rows, challenge = [], []
    for i, row in enumerate(meta):
        uid, f = row["run_uid"], int(row["frame_index"])
        req = entries[uid]["task"]
        z = B601GroundedSemantics.interpret(objects[i], phases[i], *programs[req])
        rec = {
            "run_uid": uid,
            "split": row["split"],
            "frame_index": f,
            "source_observation_ns": int(row["source_observation_ns"]),
            "object_label": int(row["object_label"]),
            "phase_label": int(row["physical_phase_label"]),
            "object_pred": OBJECTS.index(z["observed_object"]),
            "phase_pred": PHASES.index(z["physical_phase"]),
            "language_role": z["language_role"],
            "bound_force_N": z["bound_force_N"],
            "active_force_N": z["active_force_N"],
            "stage_grasp": z["grasp_authorization_probability"],
            "stage_release": z["release_permission_probability"],
        }
        if (uid, f) in old:
            ref = old[uid, f]
            assert rec["source_observation_ns"] == int(ref["source_observation_ns"])
            rec["independent_grasp"] = float(ref["grasp_authorization_probability"])
            rec["independent_release"] = float(ref["release_permission_probability"])
        else:
            rec.update(independent_grasp=None, independent_release=None)
        rows.append(rec)
        a = next(a for a in annotations if a["run_uid"] == uid)
        if uid in held.run_uids and f in (int(a["teacher_hold_on"]) - 10, int(a["stable_start"])):
            for case in dev:
                result = B601GroundedSemantics.interpret(objects[i], phases[i], *programs[case["text"]])
                observed_obj = int(row["run_object"])  # scoring only after all decisions
                expected_idx = next((k for k, id_ in enumerate(case["binding"]) if id_ == observed_obj), None)
                vals = number_candidates(case["text"])[1]
                challenge.append(
                    {
                        "uid": uid,
                        "frame": f,
                        "source_ns": rec["source_observation_ns"],
                        "group": case["group"],
                        "text": case["text"],
                        "scored_object": OBJECTS[observed_obj],
                        "expected_role": case["roles"][observed_obj],
                        "expected_bound_N": vals[expected_idx] if expected_idx is not None else None,
                        **result,
                    }
                )
    save_csv(output / "real_predictions.csv", rows)
    save_json(output / "fixed_scene_challenges.json", challenge)
    receipt = {
        "job": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name(),
        "seed": SEED,
        "updates_per_model": 240,
        "train_run_uids": train.run_uids,
        "dev_run_uids": held.run_uids,
        "train_sentence_strings": len(train_rows),
        "unique_masked_train_sentences": n_inputs,
        "dev_sentence_strings": len(dev),
        "annotations_sha256": hashlib.sha256(ANN.read_bytes()).hexdigest(),
        "frozen_history_input_manifest": hashlib.sha256((OLD / "sources.csv").read_bytes()).hexdigest(),
        "actual_real_source_count": len(rows),
    }
    save_json(output / "receipt.json", receipt)
    # Check public inference against training/replay outputs using actual decoded LeRobot samples.
    from comparison import apply_tensors
    from concat_model import open_concat_model
    from history_tools import NativeWindows

    from lerobot.policies.pi0.task_permissions import ObservedForceHistory
    from lerobot.utils.collate import lerobot_collate_fn

    del policy
    torch.cuda.empty_cache()
    policy, _ = open_concat_model(top.policy, train.meta.stats)
    apply_tensors(policy, load_file(RUNS / "pi0-b601-history-concat-20261201/b_heads.safetensors"))
    policy.requires_grad_(False).eval()
    candidate = B601GroundedSemantics.load(output, policy, tokenizer)
    windows = NativeWindows(held.run_uids)
    checks = []
    for j, uid in enumerate(held.run_uids):
        a = next(a for a in annotations if a["run_uid"] == uid)
        f = int(a["teacher_hold_on"]) - 10
        raw = lerobot_collate_fn([held[(held.ends[j - 1] if j else 0) + f]])
        w, stamp = windows.get(uid, f, raw["observation.tactile"][0].numpy())
        anchor = windows.readers[uid].frame_anchor(entries[uid]["episode_index"], 0)
        h = ObservedForceHistory.from_window(policy.history_encoder, w, int(stamp), int(anchor))
        ref = next(
            r
            for r in challenge
            if r["uid"] == uid and r["frame"] == f and r["group"] == "order_and_current_object"
        )
        result = candidate.predict(
            ref["text"],
            raw["observation.images.front"],
            raw["observation.images.wrist"],
            raw["observation.state"],
            raw["observation.tactile"],
            h,
            int(stamp),
        )
        for k in (
            "observed_object",
            "physical_phase",
            "roles_by_object",
            "selected_candidate_index",
            "bound_force_N",
        ):
            assert ref[k] == result[k], (k, ref[k], result[k])
        diff = max(
            abs(result["release_permission_probability"] - ref["release_permission_probability"]),
            abs(result["grasp_authorization_probability"] - ref["grasp_authorization_probability"]),
        )
        assert diff < 0.001, diff
        checks.append(
            {
                "uid": uid,
                "frame": f,
                "source_ns": int(stamp),
                "max_probability_difference": diff,
                "inference": result,
            }
        )
    save_json(output / "reload.json", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
