"""Independently verify the saved D flow convergence experiment."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .contact_ablation import datasets
from .sweep_teleop import shorten
from .teleop_flow_evaluation import audit_prediction, event_mask, load_source_rows, read_verified_predictions
from .teleop_flow_experiment import flow_prediction, write_json
from .teleop_flow_model import load_flow_checkpoint
from .train_teleop import sha

SEEDS = (43, 44)
ENDPOINTS = (60, 120, 180)
BRANCH_EPOCHS = {
    "shared": range(1, 61),
    "constant": range(61, 181),
    "reduced": range(61, 181),
}
STREAMS = ("sample_order_sha256", "noise_sha256", "flow_time_sha256")
STAGES = ("approach", "contact", "hold", "opening")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _folds(episodes):
    by_run = {}
    for uid, episode in episodes.items():
        (run,) = set(episode["columns"]["run_uid"])
        by_run.setdefault(run, []).append(uid)
    _require(
        len(by_run) == 2 and all(len(uids) == 3 for uids in by_run.values()),
        "Expected two raw runs of three episodes",
    )
    runs = [sorted(by_run[run]) for run in sorted(by_run)]
    return {f"episode_fold{i}": [run[i] for run in runs] for i in range(3)}


def _check_paths(root, record):
    for field in ("weights", "predictions", "recovery"):
        path = record[field]
        if field == "recovery":
            _require(
                bool(path) == (record["epoch"] % 10 == 0),
                f"Recovery cadence mismatch: {record['weights']}",
            )
            if not path:
                continue
        _require(sha(root / path) == record[f"{field}_sha256"], f"Digest mismatch: {path}")


def _rows(root, record, part, row_cache, episodes, uids):
    field = f"{part}_rows"
    path = root / record[field]
    key = (path, record[f"{field}_sha256"], tuple(sorted(uids)))
    if key not in row_cache:
        raw = read_verified_predictions(path, record[f"{field}_sha256"])
        split = {"held": uids, "training_episodes": sorted(set(episodes) - set(uids))}
        row_cache[key] = audit_prediction(raw, split, episodes)
    return row_cache[key]


def _check_score(rows, pred, saved):
    # Compute directions and angle errors from the source-bound reference, not the trainer's scores.
    _require(
        pred.dtype == np.float64 and pred.shape == rows["label"].shape and np.isfinite(pred).all(),
        "Prediction shape, precision or finiteness mismatch",
    )
    err = np.abs(pred - rows["label"])
    delta = pred - rows["lead_deg"]
    label_delta = rows["label_delta_deg"]
    stage = rows["groups"]
    masks = {
        "all": np.ones(pred.size, dtype=bool),
        **{name: stage == i for i, name in enumerate(STAGES)},
        "precontact": rows["precontact"],
        "alignment": rows["alignment"],
        "hold_small": (stage == 2) & (np.abs(label_delta) <= 0.05),
        "opening_moving": (stage == 3) & (label_delta < 0),
        "opening_stopped": (stage == 3) & (label_delta == 0),
    }
    for name, mask in masks.items():
        e = err[mask]
        wrong = mask & (delta > 0) & (label_delta < 0)
        ids = [
            [str(uid), int(i)]
            for uid, i in zip(rows["episode_uid"][wrong], rows["row_index"][wrong], strict=True)
        ]
        actual = saved["stages"][name]
        _require(
            actual["n"] == e.size
            and actual["wrong_close"] == int(wrong.sum())
            and actual["wrong_ids"] == ids,
            f"Population or direction count differs in {name}",
        )
        for metric, value in (
            ("mae_deg", float(e.mean()) if e.size else None),
            ("p95_deg", float(np.percentile(e, 95)) if e.size else None),
            ("max_deg", float(e.max()) if e.size else None),
        ):
            _require(
                actual[metric] is None
                if value is None
                else math.isclose(actual[metric], value, rel_tol=0.0, abs_tol=1e-12),
                f"Source-derived {name} {metric} differs from the recorded value",
            )
    event = saved["event"]
    indices = np.flatnonzero(event_mask(rows))
    _require((indices.size != 0) == (event is not None), "Missing or unexpected first-contact event")
    if event is not None:
        _require(indices.size == 1, "Unexpected event in replay")
        i = int(indices[0])
        expected = {
            "prediction": pred[i],
            "delta_deg": delta[i],
            "error_deg": err[i],
            "label": rows["label"][i],
            "lead_deg": rows["lead_deg"][i],
            "label_delta_deg": label_delta[i],
            "candidate_deg": rows["measured_deg"][i] + rows["close_sign"][i] * pred[i],
            "withdrawal_deg": max(0.0, -delta[i]),
            "remaining_closing_lead_deg": max(0.0, pred[i]),
        }
        _require(
            all(math.isclose(event[k], v, rel_tol=0.0, abs_tol=1e-12) for k, v in expected.items()),
            "First-contact event differs from the source-derived result",
        )


def _verify_sample_stream(seed, rows, blocks, archived):
    # Rebuild from the raw row ordering and the frozen sampling rule without the trainer's sampler.
    groups = rows["groups"]
    pools = [np.flatnonzero(groups == i) for i in range(4)]
    exact = np.flatnonzero((groups == 1) & rows["alignment"])
    secondary = np.flatnonzero((groups == 1) & ~rows["alignment"])
    stream = np.random.default_rng(seed + 1000)
    contact = np.random.default_rng(seed + 9000)
    all_shared = hashlib.sha256()
    batch_count = (groups.size + 127) // 128
    for epoch in range(1, 181):
        digest = hashlib.sha256()
        for _ in range(batch_count):
            batch = np.concatenate([stream.choice(pool, 32, replace=True) for pool in pools])
            stream.shuffle(batch)
            slots = np.flatnonzero(groups[batch] == 1)
            replacement = np.concatenate((contact.choice(exact, 8), contact.choice(secondary, 24)))
            contact.shuffle(replacement)
            batch[slots] = replacement
            payload = batch.astype("<i8", copy=False).tobytes()
            digest.update(payload)
            if epoch <= 60:
                all_shared.update(payload)
        branch = "shared" if epoch <= 60 else "constant"
        record = blocks[branch, epoch]
        _require(record["batches_per_epoch"] == batch_count, f"Wrong batch count at epoch {epoch}")
        _require(
            record["sample_order_sha256"] == digest.hexdigest(),
            f"Raw-derived sample order differs at {epoch}",
        )
    _require(
        archived["sample_order_sha256"] == all_shared.hexdigest(), "Original 60-epoch sample order differs"
    )


def _archived_comparison(root, archived, record, model, checkpoint, held):
    prior_weights = root / archived["checkpoint"]
    _require(sha(prior_weights) == archived["sha256"], "Original flow weights digest changed")
    prior = read_verified_predictions(root / archived["predictions"], archived["prediction_sha256"])
    _, old = load_flow_checkpoint(prior_weights, arm="D")
    _require(
        checkpoint["normalization"] == old["normalization"]
        and np.array_equal(prior["prediction"], held)
        and all(torch.equal(v, old["state_dict"][k]) for k, v in model.state_dict().items()),
        f"Common 60-epoch replay did not exactly reproduce archived flow for {record['split']}",
    )


def _check_recovery(root, record, model):
    state = torch.load(root / record["recovery"], map_location="cpu", weights_only=True)
    optimizer = state["optimizer_state_dict"]
    groups = optimizer["param_groups"]
    steps = record["epoch"] * record["batches_per_epoch"]
    _require(
        state["version"] == 1
        and state["epoch"] == record["epoch"]
        and state["seed"] == record["seed"]
        and len(groups) == 1
        and groups[0]["lr"] == record["lr"]
        and groups[0]["weight_decay"] == 1e-4
        and len(optimizer["state"]) == len(list(model.parameters()))
        and all(item["step"].item() == steps for item in optimizer["state"].values())
        and all(torch.equal(v, state["model_state_dict"][k]) for k, v in model.state_dict().items()),
        f"Recovery state does not match its epoch weights, optimizer steps, or learning rate: {record['weights']}",
    )
    rngs = {}
    for key in ("batch_rng_state", "contact_rng_state"):
        generator = np.random.default_rng()
        generator.bit_generator.state = state[key]
        rngs[key] = state[key]
    for key in ("noise_rng_state", "flow_time_rng_state", "torch_rng_state", "cuda_rng_state"):
        rng = state[key]
        _require(rng.dtype == torch.uint8 and rng.ndim == 1 and rng.numel() > 0, f"Invalid {key}")
        if key in ("noise_rng_state", "flow_time_rng_state"):
            rngs[key] = hashlib.sha256(rng.numpy()).hexdigest()
    return rngs


def audit_run(root, records, archive_root, raw_sources, prepared=None):
    """Verify all stored epochs, paired random streams, and raw-reference action metrics."""
    root, archive_root = Path(root), Path(archive_root)
    episodes = load_source_rows(raw_sources)
    folds = _folds(episodes)
    report = json.loads((archive_root / "report.json").read_text(encoding="utf-8"))
    archived = {
        (r["seed"], r["split"]): r
        for r in report["records"]
        if r["arm"] == "D" and r["method"] == "flow" and r["seed"] in SEEDS
    }
    record_by_key = {(r["seed"], r["split"], r["branch"], r["epoch"]): r for r in records}
    expected = {
        (seed, split, branch, epoch)
        for seed in SEEDS
        for split in folds
        for branch, epochs in BRANCH_EPOCHS.items()
        for epoch in epochs
    }
    _require(set(record_by_key) == expected and len(records) == len(expected), "Epoch matrix incomplete")
    _require(
        set(archived) == {(seed, split) for seed in SEEDS for split in folds},
        "Archived comparison matrix incomplete",
    )
    for field in ("weights", "predictions", "recovery"):
        paths = [r[field] for r in records if r[field]]
        _require(len(paths) == len(set(paths)), f"Duplicate {field} path")
    data = datasets(Path(prepared))[0] if prepared is not None else None
    row_cache = {}
    unique_counts = {"weights": 0, "predictions": 0, "recovery": 0}
    milestone_checks, prior_replays, stream_pairs, recovery_checks = 0, 0, 0, 0
    for seed, split in sorted(archived):
        held_uids = folds[split]
        train_uids = sorted(set(episodes) - set(held_uids))
        blocks = {
            (branch, epoch): record_by_key[seed, split, branch, epoch]
            for branch, epochs in BRANCH_EPOCHS.items()
            for epoch in epochs
        }
        for epoch in range(61, 181):
            first, second = (blocks[b, epoch] for b in ("constant", "reduced"))
            _require(
                all(first[k] == second[k] and len(first[k]) == 64 for k in STREAMS)
                and first["batches_per_epoch"] == second["batches_per_epoch"],
                f"Random streams diverged for seed {seed}, {split}, epoch {epoch}",
            )
            stream_pairs += 1
        shared_end = blocks["shared", 60]
        train_rows = _rows(root, shared_end, "train", row_cache, episodes, train_uids)
        _verify_sample_stream(seed, train_rows, blocks, archived[seed, split])
        if data is not None:
            train = shorten([e for e in data[True] if e["uid"] in train_uids], 5)
            held = shorten([e for e in data[True] if e["uid"] in held_uids], 5)
        paired_recovery = {}
        for (branch, epoch), record in blocks.items():
            _require(
                record["arm"] == "D" and record["lr"] == (0.0003 if branch == "reduced" else 0.001),
                "Recorded epoch violates experiment arm or learning rate",
            )
            _require(
                all(
                    math.isfinite(record[name]) and record[name] >= 0 for name in ("train_loss", "fixed_loss")
                ),
                "Missing, invalid or nonfinite loss",
            )
            _check_paths(root, record)
            for field in unique_counts:
                unique_counts[field] += bool(record[field])
            with np.load(root / record["predictions"], allow_pickle=False) as z:
                pred = {part: z[part] for part in ("train", "held")}
            rows = {
                "train": _rows(root, record, "train", row_cache, episodes, train_uids),
                "held": _rows(root, record, "held", row_cache, episodes, held_uids),
            }
            for part, raw in rows.items():
                _check_score(raw, pred[part], record[part])
            if not record["recovery"]:
                continue
            model, checkpoint = load_flow_checkpoint(root / record["weights"], arm="D")
            _require(
                checkpoint["epoch"] == epoch
                and checkpoint["branch"] == branch
                and checkpoint["learning_rate"] == record["lr"]
                and checkpoint["job"]["seed"] == seed
                and checkpoint["job"]["split"] == split
                and set(checkpoint["job"]["held"]) == set(held_uids),
                "Recovery epoch checkpoint metadata mismatch",
            )
            recovery_rngs = _check_recovery(root, record, model)
            recovery_checks += 1
            if branch == "constant":
                paired_recovery[epoch] = recovery_rngs
            elif branch == "reduced":
                _require(
                    recovery_rngs == paired_recovery[epoch],
                    f"Recovery random streams diverged between branches at epoch {epoch}",
                )
            if data is not None and epoch in ENDPOINTS:
                for part, examples in (("train", train), ("held", held)):
                    replay = flow_prediction(model, examples, checkpoint["normalization"], 8)
                    _require(
                        np.array_equal(replay, pred[part]),
                        f"Checkpoint CPU replay changed: {record['weights']}",
                    )
                milestone_checks += 1
            if epoch == 60:
                _archived_comparison(
                    archive_root, archived[seed, split], record, model, checkpoint, pred["held"]
                )
                prior_replays += 1
    summary = {
        "complete": True,
        "recorded_epochs": len(records),
        "source_recomputed_epoch_splits": 2 * len(records),
        "hashes_verified": unique_counts,
        "complete_recovery_states_verified": recovery_checks,
        "paired_random_stream_epochs": stream_pairs,
        "independent_sample_epochs": 6 * 180,
        "exact_archived_epoch_60_reproductions": prior_replays,
        "exact_cpu_milestone_replays": milestone_checks,
    }
    write_json(root / "final_audit.json", summary)
    return summary
