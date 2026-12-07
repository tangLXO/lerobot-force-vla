"""Compare what current and historical tactile sensing contribute to the slow task-intent readout."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from stage7_semantic_experiment.assets import ANN, read_csv
from stage7_semantic_experiment.training import control_intent_labels, labels
from torch.nn import functional

from lerobot.force_student.multiscale_feedback import ordered_force_history
from lerobot.force_student.pilot_data import causal_inputs, load_pilot_data
from lerobot.policies.pi0.stage7_semantics import ObservationIntentHead

ROOT = Path(__file__).resolve().parents[2]
STAGE7 = ROOT / "outputs/b601_algorithm_stage7/semantics"
OUT = ROOT / "outputs/b601_stage8_algorithm/fusion"
TASKS = ("meter_contact", "pregrant", "feedback_intent", "support_release", "airborne_vs_supported")
END = {"H0": 71, "H1": 73, "H2": 78, "H3": 102}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def materialize(ep, visual, text):
    """Build all four nested inputs from the same causal source without using a gripper command or Teacher mode."""
    t = ep.ticks
    anchor = t.decision_anchor_ns.to_numpy(dtype=np.int64)
    hist = causal_inputs(ep, 200, boundary="observation")
    f = hist["force"]
    measured, arrived, valid = hist["force_time_ns"], hist["force_arrival_ns"], hist["force_mask"]
    current = t[["force_left_N", "force_right_N"]].to_numpy(np.float32)
    short = (
        valid
        & (measured > anchor[:, None] - 100_000_000)
        & (measured <= anchor[:, None])
        & (arrived <= anchor[:, None])
    )
    n = short.sum(1)
    mean = np.where(short[..., None], f, 0).sum(1) / n.clip(min=1)[:, None]
    first = f[np.arange(len(f)), short.argmax(1)]
    stats = np.column_stack([mean, np.where((n > 1)[:, None], current - first, 0), n > 1])
    physical = ordered_force_history(f, measured, arrived, valid, anchor, current)
    q = t[[*(f"arm_{j}_deg" for j in range(6)), "q_measured_deg"]].to_numpy(np.float32)
    age = anchor[:, None] - t[[f"arm_{j}_rx_ns" for j in range(6)]].to_numpy()
    avail = t.current_force_valid.to_numpy() & t.current_position_valid.to_numpy() & (n > 0)
    avail &= np.isfinite(q).all(1) & (
        (age >= 0) & (age <= t.joint_feedback_max_age_ms.to_numpy()[:, None] * 1e6)
    ).all(1)
    features = np.column_stack(
        [visual, np.broadcast_to(text, (len(t), len(text))), q, current, stats, physical]
    ).astype(np.float32)
    if features.shape[1] != END["H3"] or not np.isfinite(features[avail]).all():
        raise ValueError("Unexpected frozen feature size or invalid observation")
    return features, avail


def source_rows():
    eps = load_pilot_data(ROOT)
    vis = torch.load(STAGE7 / "visual.pt", map_location="cpu", weights_only=True)["visual"]
    bank = torch.load(STAGE7 / "unmasked_tokens.pt", map_location="cpu", weights_only=True)
    ann = {r["run_uid"]: r for r in read_csv(ANN)}
    frames, inputs, targets, checks = [], [], [], {}
    for ep in eps:
        t, uid, a = ep.ticks, ep.run_uid, ann[ep.run_uid]
        index = bank["sentences"].index(ep.task)
        tokens = bank["tokens"][index].float()[bank["mask"][index]]
        # Deterministic projection of the actual utterance. Both weights and pooling are common to H0-H3.
        sentence = tokens.mean(0).reshape(16, 16).mean(1).numpy()
        x, ok = materialize(ep, vis[uid].numpy(), sentence)
        frame = t.frame_index.to_numpy()
        on, off = int(a["teacher_hold_on"]), int(a["teacher_effective_open"])
        airborne = (frame >= int(a["air_start"])) & (frame < int(a["air_stop_exclusive"]))
        supported = np.zeros(len(frame), bool)
        if a["stable_start"]:
            supported = (frame >= int(a["stable_start"])) & (frame < int(a["stable_stop_exclusive"]))
        permission = labels(a, len(frame))
        meter = t.force_mean_N.to_numpy() >= t.contact_force_threshold_N.to_numpy()
        observed_phase = np.where(airborne, 1, np.where(supported, 0, -1))
        targets.append(
            np.column_stack(
                [
                    meter,
                    permission[:, 0],
                    control_intent_labels(a, len(frame))[:, 0],
                    permission[:, 1],
                    observed_phase,
                ]
            ).astype(np.int8)
        )
        inputs.append(x)
        frames.append(
            pd.DataFrame(
                {
                    "run_uid": uid,
                    "object_id": t.object_id,
                    "split": ep.split,
                    "frame_index": frame,
                    "source_ns": t.decision_anchor_ns,
                    "eligible": ok,
                    "airborne": airborne,
                    "supported": supported,
                    "contact_frame": on,
                    "teacher_exit": off,
                }
            )
        )
        if ep.split == "dev":
            cut = int(a["air_start"])
            corrupted = ep.native.copy()
            corrupted.loc[
                corrupted.arrival_timestamp_ns > t.decision_anchor_ns.iat[cut],
                ["force_left_N", "force_right_N"],
            ] = 123.0
            ticks = t.assign(
                force_target_effective_N=-100.0, target_N=-100.0, feedback_stage="hidden", q_sent_deg=777.0
            )
            y, _ = materialize(replace(ep, ticks=ticks, native=corrupted), vis[uid].numpy(), sentence)
            np.testing.assert_array_equal(x[: cut + 1], y[: cut + 1])
            checks[uid] = {
                "prefix_rows": cut + 1,
                "future_force_rows_changed": int(
                    (ep.native.arrival_timestamp_ns > t.decision_anchor_ns.iat[cut]).sum()
                ),
                "feature_difference_on_prefix": 0.0,
            }
    return pd.concat(frames, ignore_index=True), np.concatenate(inputs), np.concatenate(targets), checks


def batches(y, rows, seed, steps):
    rng = np.random.default_rng(seed)
    train = (rows.split.eq("train") & rows.eligible).to_numpy()
    run = rows.run_uid.to_numpy()
    pools = {}
    for task in range(y.shape[1]):
        for label in (0, 1):
            selection = train & (y[:, task] == label)
            pools[task, label] = [
                np.flatnonzero(selection & (run == uid)) for uid in np.unique(run[selection])
            ]
            if not pools[task, label]:
                raise ValueError(f"No supervised train examples in {TASKS[task]}/{label}")
    all_ix, all_tasks = [], []
    for _ in range(steps):
        ix, heads = [], []
        for (task, _label), groups in pools.items():
            chosen = rng.integers(0, len(groups), 16)
            ix.extend(groups[j][rng.integers(len(groups[j]))] for j in chosen)
            heads.extend([task] * len(chosen))
        all_ix.append(ix)
        all_tasks.append(heads)
    return torch.tensor(np.asarray(all_ix)), torch.tensor(np.asarray(all_tasks))


def class_scores(y, p):
    use = y >= 0
    truth, score = y[use], p[use]
    pos, neg = truth == 1, truth == 0
    tp, tn = int((score[pos] >= 0.5).sum()), int((score[neg] < 0.5).sum())
    return {
        "n_known": int(use.sum()),
        "positive": int(pos.sum()),
        "negative": int(neg.sum()),
        "true_positive": tp,
        "true_negative": tn,
        "recall": tp / pos.sum() if pos.any() else np.nan,
        "specificity": tn / neg.sum() if neg.any() else np.nan,
        "balanced_accuracy": 0.5 * (tp / pos.sum() + tn / neg.sum()) if pos.any() and neg.any() else np.nan,
        "brier": float(np.mean((truth - score) ** 2)) if use.any() else np.nan,
    }


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    protocol = json.loads((OUT / "protocol.json").read_bytes())
    if out.resolve() != OUT.resolve():
        (out / "protocol.json").write_bytes((OUT / "protocol.json").read_bytes())
    weights = out / "weights"
    weights.mkdir(exist_ok=True)
    rows, x, y, checks = source_rows()
    train = (rows.split.eq("train") & rows.eligible).to_numpy()
    if set(rows.loc[train, "run_uid"]) & set(rows.loc[rows.split.eq("dev"), "run_uid"]):
        raise ValueError("Train and development episodes overlap")
    all_records, events, curves, identities = [], [], [], {}
    predictions = rows.copy()
    for head, name in enumerate(TASKS):
        predictions["label_" + name] = y[:, head]
    yt = torch.tensor(y, dtype=torch.float32)
    for seed in protocol["seeds"]:
        schedule, tasks = batches(y, rows, seed, protocol["updates"])
        for variant, end in END.items():
            data = torch.tensor(x)
            data[:, end:] = 0
            torch.manual_seed(seed)
            model = ObservationIntentHead(x.shape[1], len(TASKS))
            model.center.copy_(data[train].mean(0))
            model.scale.copy_(data[train].std(0).clamp_min(0.1))
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
            for step, (ix, heads) in enumerate(zip(schedule, tasks, strict=True), start=1):
                logits = model(data[ix])[torch.arange(len(ix)), heads]
                score = functional.binary_cross_entropy_with_logits(logits, yt[ix, heads])
                optimizer.zero_grad(set_to_none=True)
                score.backward()
                optimizer.step()
                if step == 1 or step % 15 == 0:
                    curves.append(
                        {"variant": variant, "seed": seed, "step": step, "loss": float(score.detach())}
                    )
            path = weights / f"{variant}_{seed}.safetensors"
            save_file(model.state_dict(), str(path))
            loaded = ObservationIntentHead(x.shape[1], len(TASKS))
            loaded.load_state_dict(load_file(str(path)))
            with torch.inference_mode():
                p = loaded(data).sigmoid().numpy()
                np.testing.assert_array_equal(p, model(data).sigmoid().numpy())
            name = f"{variant}_{seed}"
            identities[name] = sha(path)
            for head, task in enumerate(TASKS):
                predictions[name + "_" + task] = p[:, head]
            for uid, g in rows.groupby("run_uid", sort=False):
                idx = g.index[g.eligible].to_numpy()
                for head, task in enumerate(TASKS):
                    all_records.append(
                        {
                            "variant": variant,
                            "seed": seed,
                            "task": task,
                            "split": g.split.iat[0],
                            "run_uid": uid,
                            "object_id": g.object_id.iat[0],
                            **class_scores(y[idx, head], p[idx, head]),
                        }
                    )
                support_idx = g.index[g.supported & g.eligible]
                air_idx = g.index[g.airborne & g.eligible]
                on = int(g.contact_frame.iat[0])
                supported_frame = int(rows.frame_index[support_idx[0]]) if len(support_idx) else None
                after = idx[(rows.frame_index.to_numpy()[idx] >= on) & (p[idx, 3] >= 0.5)]
                pre = idx[(rows.frame_index.to_numpy()[idx] < on) & (p[idx, 1] >= 0.5)]
                events.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "run_uid": uid,
                        "split": g.split.iat[0],
                        "object_id": g.object_id.iat[0],
                        "air_n": len(air_idx),
                        "air_false_release": int((p[air_idx, 3] >= 0.5).sum()),
                        "support_n": len(support_idx),
                        "support_correct_release": int((p[support_idx, 3] >= 0.5).sum()),
                        "earliest_release_after_contact_frame": int(rows.frame_index[after[0]])
                        if len(after)
                        else None,
                        "first_release_minus_support_s": (
                            rows.source_ns[after[0]] - rows.source_ns[support_idx[0]]
                        )
                        / 1e9
                        if len(support_idx) and len(after)
                        else None,
                        "first_supported_frame": supported_frame,
                        "first_grant_lead_s": (g.source_ns.iat[on] - rows.source_ns[pre[0]]) / 1e9
                        if len(pre)
                        else None,
                    }
                )
    predictions.to_parquet(out / "predictions.parquet", index=False)
    pd.DataFrame(all_records).to_csv(out / "per_recording.csv", index=False)
    pd.DataFrame(events).to_csv(out / "events.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "curves.csv", index=False)
    original = json.loads(
        (ROOT / "outputs/b601_stage7_engineering/collection/legacy_audit.json").read_bytes()
    )["summary"]
    receipt = {
        "weights": identities,
        "feature_width": int(x.shape[1]),
        "head_parameters": sum(p.numel() for p in model.parameters()),
        "train_eligible": int(train.sum()),
        "dev_eligible": int((rows.split.eq("dev") & rows.eligible).sum()),
        "source_sha256": {
            str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): sha(path)
            for path in (STAGE7 / "visual.pt", STAGE7 / "unmasked_tokens.pt", ANN, OUT / "protocol.json")
        },
        "per_source_causality": checks,
        "engineering_audit": original,
        "hardware_trials": 0,
        "torch": str(torch.__version__),
    }
    (out / "verification.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"Evaluated {len(rows)} source frames, {len(identities)} reloaded heads, {len(all_records)} run/task rows."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.out)
