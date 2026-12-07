"""Fit independent B601 task readouts on the archived 8/2 split on the school cluster.

Run with run_task_permissions.sbatch. The frozen PI0, native Sidecar reader, trained
history encoder, annotations and processor are shared with the earlier experiments.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from comparison import BASE, INDEX, PROCESSORS, apply_tensors, sample_table, save_csv, save_json, setup
from concat_model import open_concat_model
from evaluate import observed_inputs
from history_tools import NativeWindows
from lerobot.utils.collate import lerobot_collate_fn
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from torch.utils.data import DataLoader

from task_permissions import NumericForceHead, TaskPermissionHeads, pool_prefix, predict_task_now, text_token_features

RUNS = Path.home() / "work/force-vla/runs"
HISTORY = RUNS / "pi0-b601-history-concat-20261201"
ANNOTATIONS = RUNS / "pi0-b601-history-learning-20261201/annotations.csv"
ORIGINAL = RUNS / "pi0-b601-release-sampling-20261201"
SEED = 20261201


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def labels_for_frame(row, t):
    """Return two independent labels. -1 excludes a frame from that objective."""
    contact = int(row["teacher_hold_on"])
    opened = int(row["teacher_effective_open"])
    air = int(row["air_start"]) <= t < int(row["air_stop_exclusive"])
    stable = bool(row["stable_start"]) and int(row["stable_start"]) <= t < int(row["stable_stop_exclusive"])
    # The 1 s late-approach proxy attaches only to the intended successful grasp.
    # Earlier approach has unknown readiness. Its first possible authorization can be earlier.
    auth = 1 if contact - 50 <= t < contact else (0 if t >= contact else -1)
    release = 1 if stable else (0 if air else -1)
    return auth, release


def training_origins(row):
    n, on, off = (int(row[k]) for k in ("frames", "teacher_hold_on", "teacher_effective_open"))
    # Share a fixed small count of sources between independent successful demos.
    # Keep each visually confirmed support interval intact.
    origins = set(range(on - 50, on, 2))
    for a, b in [(on, off), (off, n), (int(row["air_start"]), int(row["air_stop_exclusive"]))]:
        origins.update(np.linspace(a, b - 1, min(b - a, 32), dtype=int))
    if row["stable_start"]:
        origins.update(range(int(row["stable_start"]), int(row["stable_stop_exclusive"])))
    return sorted(int(i) for i in origins)


def challenge_prompts():
    rows = []
    for obj in ("red cap bottle", "small plush toy"):
        for force in (2, 3, 4, 5, 6):
            text = f"Grasp the {obj} at {force} N, carry it, set it down stably and then release it."
            rows.append((text, float(force), "fixed_scene_swap"))
    for first, second in ((3, 5), (5, 3)):
        for obj in ("bottle", "plush toy"):
            text = f"Use {first} N for the bottle and {second} N for the plush toy. Pick up the {obj} now."
            rows.append((text, float(first if obj == "bottle" else second), "binding_two_objects"))
    return rows


def extract(path, batch_size):
    top, train, held, pre = setup()
    policy, _ = open_concat_model(top.policy, train.meta.stats)
    apply_tensors(policy, load_file(HISTORY / "b_heads.safetensors"))
    policy.requires_grad_(False).eval()
    policy.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    with ANNOTATIONS.open(encoding="utf-8-sig", newline="") as stream:
        annotations = list(csv.DictReader(stream))
    entries = {r["run_uid"]: r for r in sample_table(INDEX)}
    windows = NativeWindows(entries)
    prompt_rows = []
    specs = [(e["task"], float(e["target_N"]), "recorded") for e in entries.values()] + challenge_prompts()
    features, masks = [], []
    # Fixed reference image/state/tactile batch reused verbatim for every language intervention.
    fixed_scene = lerobot_collate_fn([held[350]])
    for task, target, group in dict.fromkeys(specs):
        obs = observed_inputs({**fixed_scene, "task": [task]}, pre)
        ids, mask = obs[OBS_LANGUAGE_TOKENS], obs[OBS_LANGUAGE_ATTENTION_MASK].bool()
        features.append(text_token_features(policy, ids, mask)[0].cpu())
        masks.append(mask[0].cpu())
        prompt_rows.append({"task": task, "target_N": target, "group": group})
    save_csv(path / "sentences.csv", prompt_rows)
    torch.save({"tokens": torch.stack(features), "masks": torch.stack(masks)}, path / "text_features.pt")
    metadata = []
    for ann in annotations:
        uid = ann["run_uid"]
        ds = train if uid in train.run_uids else held
        assert (ds is train) == (ann["split"] == "train")
        entry = entries[uid]
        part = ds.run_uids.index(uid)
        offset = ds.ends[part - 1] if part else 0
        frame_numbers = training_origins(ann) if ds is train else list(range(int(ann["frames"])))
        loader = DataLoader(
            ds, batch_size=batch_size, sampler=[offset + t for t in frame_numbers],
            collate_fn=lerobot_collate_fn, num_workers=2, prefetch_factor=1,
        )
        rows, history_rows, refs = [], [], []
        for raw in loader:
            frames = raw["frame_index"].tolist()
            assert set(raw["task"]) == {entry["task"]} and all(i == part for i in raw["episode_index"])
            obs = observed_inputs(raw, pre)
            ids, mask = obs[OBS_LANGUAGE_TOKENS], obs[OBS_LANGUAGE_ATTENTION_MASK].bool()
            scene = pool_prefix(policy, obs, ids, mask)
            rows.append(torch.cat([scene, obs[OBS_STATE], obs["observation.tactile"]], dim=1).cpu())
            for i, frame in enumerate(frames):
                w, anchor = windows.get(uid, frame, raw["observation.tactile"][i].numpy())
                z = policy.history_encoder(w, anchor)
                history_rows.append(torch.zeros(18) if z is None else z.flatten().cpu())
                auth, release = labels_for_frame(ann, frame)
                refs.append({"run_uid": uid, "frame_index": frame, "source_observation_ns": int(anchor),
                             "split": ann["split"], "grasp_label": auth, "release_label": release,
                             "native_samples": int(w.valid_mask.sum()), "history_available": int(z is not None)})
        assert [r["frame_index"] for r in refs] == frame_numbers
        metadata.extend(refs)
        torch.save({"current": torch.cat(rows), "history": torch.stack(history_rows)}, path / f"features_{uid[:8]}.pt")
        print("extracted", uid, len(refs), flush=True)
    save_csv(path / "sources.csv", metadata)
    save_json(path / "provenance.json", {
        "slurm_job": os.environ.get("SLURM_JOB_ID"), "gpu": torch.cuda.get_device_name(), "base": str(BASE),
        "processors": str(PROCESSORS), "index_sha256": digest(INDEX), "annotations_sha256": digest(ANNOTATIONS),
        "frozen_B_history_sha256": digest(HISTORY / "b_heads.safetensors"), "fixed_language_scene": "held[350]",
        "train_runs": train.run_uids, "held_runs": held.run_uids, "batch_size": batch_size,
        "labels": "See labels_for_frame() and SHA-pinned annotations. grasp=weak scope, release=visual support proxy.",
        "scene_width": scene.shape[1], "state_width": obs[OBS_STATE].shape[1],
    })
    return policy, pre, fixed_scene, windows


def balanced_event_loss(logits, y, runs):
    # Each label and each real episode containing that label have equal weight.
    terms = []
    for task in range(2):
        for label in (0, 1):
            per_run = []
            for run in runs.unique():
                selected = (y[:, task] == label) & (runs == run)
                if selected.any():
                    per_run.append(F.binary_cross_entropy_with_logits(logits[selected, task], y[selected, task]))
            if not per_run:
                raise ValueError("Both event classes need real labeled observations")
            terms.append(torch.stack(per_run).mean())
    return torch.stack(terms).mean()


def fit(path):
    with ANNOTATIONS.open(encoding="utf-8-sig", newline="") as stream:
        annotations = list(csv.DictReader(stream))
    with (path / "sources.csv").open(newline="") as stream:
        refs = list(csv.DictReader(stream))
    with (path / "sentences.csv").open(newline="") as stream:
        sentences = list(csv.DictReader(stream))
    provenance = json.loads((path / "provenance.json").read_text())
    entries = {r["run_uid"]: r for r in sample_table(INDEX)}
    train_tasks = {entries[uid]["task"] for uid in provenance["train_runs"]}
    text = torch.load(path / "text_features.pt", weights_only=True)
    tokens, masks = text["tokens"].cuda(), text["masks"].cuda()
    train_prompts = [i for i, s in enumerate(sentences) if s["group"] == "recorded" and s["task"] in train_tasks]
    force_truth = torch.tensor([float(r["target_N"]) for r in sentences], device="cuda")
    torch.manual_seed(SEED)
    numeric = NumericForceHead(tokens.shape[-1]).cuda()
    optimizer = torch.optim.AdamW(numeric.parameters(), lr=0.0003)
    for _ in range(240):
        optimizer.zero_grad()
        error = F.mse_loss(numeric(tokens[train_prompts], masks[train_prompts]), force_truth[train_prompts])
        error.backward()
        optimizer.step()
    numeric.eval()
    with torch.no_grad():
        forces = numeric(tokens, masks).cpu().tolist()
    sentence_outputs = dict(zip([r["task"] for r in sentences], forces, strict=True))
    save_file({k: v.cpu() for k, v in numeric.state_dict().items()}, path / "numeric_force.safetensors")
    save_csv(path / "force_challenges.csv", [
        {**r, "text_seen_in_training": int(r["task"] in train_tasks), "model_force_N": f}
        for r, f in zip(sentences, forces, strict=True)
    ])
    all_features = [torch.load(path / f"features_{a['run']}.pt", weights_only=True) for a in annotations]
    current = torch.cat([x["current"] for x in all_features]).cuda()
    hist = torch.cat([x["history"] for x in all_features]).cuda()
    y = torch.tensor([[int(r["grasp_label"]), int(r["release_label"])] for r in refs], device="cuda").float()
    train = torch.tensor([r["split"] == "train" for r in refs], device="cuda")
    run_ids = [a["run_uid"] for a in annotations]
    runs = torch.tensor([run_ids.index(r["run_uid"]) for r in refs], device="cuda")
    held_rows = [{k: r[k] for k in ["run_uid", "frame_index", "source_observation_ns", "grasp_label", "release_label"]}
                 for r in refs if r["split"] == "held_out"]
    for r in held_rows:
        r["target_force_N"] = sentence_outputs[entries[r["run_uid"]]["task"]]
    metrics, trained = {}, {}
    for condition, x in (("current", current), ("history", torch.cat([current, hist], 1))):
        torch.manual_seed(SEED)
        model = TaskPermissionHeads(x.shape[-1]).cuda()
        model.grasp.weight.data.zero_()
        model.release.weight.data.zero_()
        model.grasp.bias.data.zero_()
        model.release.bias.data.zero_()
        xs, ys, us = x[train], y[train], runs[train]
        model.center.copy_(xs.mean(0))
        # Give each camera, the language context, joints and tactile a comparable scale.
        model.scale.copy_(xs.std(0).clamp_min(0.1))
        scene = provenance["scene_width"]
        model.scale[:scene] *= (scene // 3) ** 0.5
        state_end = scene + provenance["state_width"]
        model.scale[scene:state_end] *= provenance["state_width"] ** 0.5
        model.scale[state_end : state_end + 2] *= 2**0.5
        model.scale[state_end + 2 :] *= 18**0.5
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
        for _ in range(180):
            optimizer.zero_grad()
            loss = balanced_event_loss(model(xs), ys, us)
            loss.backward()
            optimizer.step()
        trained[condition] = model.eval()
        with torch.no_grad():
            scores = model(x).sigmoid().cpu().numpy()
        assert np.isfinite(scores).all()
        summary = []
        for i, a in enumerate(annotations):
            rows = [r for r in refs if r["run_uid"] == a["run_uid"]]
            frames = np.array([int(r["frame_index"]) for r in rows])
            starts = scores[runs.cpu().numpy() == i]
            before = frames < int(a["teacher_hold_on"])
            after = frames >= int(a["teacher_effective_open"])
            strict = np.zeros(len(rows), dtype=bool)
            if a["stable_start"]:
                strict = (frames >= int(a["stable_start"])) & (frames < int(a["leader_final_open_stroke"]))
            air = (frames >= int(a["air_start"])) & (frames < int(a["air_stop_exclusive"]))
            eligible = (frames > int(a["teacher_hold_on"])) & ~after
            yes = starts >= 0.5
            by_region = {}
            for name, valid, col in [
                ("last_50_before_contact", before & (frames >= int(a["teacher_hold_on"]) - 50), 0),
                ("after_release_authorized", after, 0),
                ("air_release", air, 1), ("stable_before_master_release", strict, 1),
                ("stable_before_teacher_release", np.array([int(r["release_label"]) == 1 for r in rows]), 1),
            ]:
                by_region[name] = [int(yes[valid, col].sum()), int(valid.sum())]
            first_auth = frames[before & yes[:, 0]]
            first_release = frames[eligible & yes[:, 1]]
            summary.append({
                "run_uid": a["run_uid"], "split": a["split"], **by_region,
                "first_grasp_before_contact": int(first_auth[0]) if len(first_auth) else None,
                "first_release_while_teacher_holds": int(first_release[0]) if len(first_release) else None,
                "teacher_contact": int(a["teacher_hold_on"]), "teacher_open": int(a["teacher_effective_open"]),
                "visual_stable": int(a["stable_start"]) if a["stable_start"] else None,
            })
        metrics[condition] = summary
        for r, (p, q) in zip(held_rows, scores[~train.cpu().numpy()], strict=True):
            r[f"{condition}_grasp_authorization_probability"] = float(p)
            r[f"{condition}_release_permission_probability"] = float(q)
        save_file({k: v.cpu() for k, v in model.state_dict().items()}, path / f"{condition}_permissions.safetensors")
    for row in held_rows:
        row["grasp_authorization_probability"] = row["history_grasp_authorization_probability"]
        row["release_permission_probability"] = row["history_release_permission_probability"]
    save_csv(path / "held_predictions.csv", held_rows)
    save_json(path / "metrics.json", metrics)
    return trained, numeric, held_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--fit-cache", action="store_true")
    args = parser.parse_args()
    path = args.output.resolve()
    path.mkdir(parents=True, exist_ok=True)
    if not args.fit_cache:
        with torch.inference_mode():
            policy, pre, fixed_scene, wins = extract(path, args.batch_size)
    trained, numeric, held_rows = fit(path)
    if not args.fit_cache:
        with torch.inference_mode():
            item = next(r for r in held_rows if int(r["frame_index"]) == 350)
            uid = item["run_uid"]
            window, anchor = wins.get(uid, 350, fixed_scene["observation.tactile"][0].numpy())
            z = policy.history_encoder(window, anchor)
            result = predict_task_now(policy, observed_inputs(fixed_scene, pre), z, trained["history"], numeric)
            reread = {k: float(getattr(result, k).item()) for k in vars(result)}
            for k, v in reread.items():
                np.testing.assert_allclose(v, float(item[k]), atol=0.0002, rtol=0.0002)
            save_json(path / "direct_inference.json", {"uid": uid, "frame": 350, "source_observation_ns": anchor,
                                                       "online_method_outputs": reread})
