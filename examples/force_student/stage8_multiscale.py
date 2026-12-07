"""Train missing dual-timescale ablations and compare frozen feedback policies on the pilot."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch

from lerobot.force_student.multiscale_feedback import (
    FeedbackBatch,
    checkpoint_path,
    encode_feedback,
    load_real_policy,
)
from lerobot.force_student.pilot_data import causal_inputs, load_pilot_data
from lerobot.force_student.pilot_experiment import fit_action_mlp, load_action_mlp, score_actions

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "outputs/b601_algorithm_stage7"
OUT = ROOT / "outputs/b601_stage8_algorithm/multiscale"
VARIANTS = ("S0", "S1", "S2", "S3", "SLOW", "S4", "S5")
SEEDS = (42, 43, 44)
PRIMARY = ("loading", "stable_hold")
LEGACY = ROOT.parents[1] / "work/force-vla/runs/b601-algorithm-round3-20261201/gru"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def real_batch(episode):
    """Read actual sensor/receipt times through the frozen B601 reader; the encoder itself is portable."""
    ticks = episode.ticks
    pick = ticks.valid_feedback_label.to_numpy(bool)
    t = ticks.loc[pick]
    h = {k: arr[pick] for k, arr in causal_inputs(episode, 200, boundary="grasp").items()}
    sign = t.close_sign.to_numpy()
    anchors = ticks.decision_anchor_ns.to_numpy()
    force_now = t[["force_left_N", "force_right_N"]].to_numpy().copy()
    force_now[~t.current_force_valid.to_numpy()] = np.nan
    measured = (t.q_measured_deg * sign).where(t.current_position_valid).to_numpy()
    return FeedbackBatch(
        anchor_ns=t.decision_anchor_ns.to_numpy(),
        dt_s=t.dt_control_s.to_numpy(),
        target_n=t.force_target_effective_N.to_numpy(),
        mode_feedback=np.ones(len(t)),
        measured_close_deg=measured,
        prev_command_close_deg=t.q_prev_sent_deg.to_numpy() * sign,
        prev_feedback_delta_deg=t.prev_delta_close_deg.to_numpy(),
        force_now=force_now,
        force=h["force"],
        force_time_ns=h["force_time_ns"],
        force_arrival_ns=h["force_arrival_ns"],
        force_mask=h["force_mask"],
        position=h["position"] * sign[:, None],
        position_time_ns=h["position_time_ns"],
        position_mask=h["position_mask"],
        command=h["command"] * sign[:, None],
        command_delta=h["command_delta"],
        command_time_ns=h["command_time_ns"],
        command_mask=h["command_mask"],
        command_delta_mask=h["command_mask"],
        previous_anchor_ns=np.r_[anchors[0], anchors[:-1]][pick],
    ), t


def build_inputs():
    episodes = load_pilot_data(ROOT)
    groups = [real_batch(ep) for ep in episodes]
    tensors = {v: np.concatenate([encode_feedback(b, v) for b, _ in groups]) for v in VARIANTS}
    frame = pd.concat([f for _, f in groups], ignore_index=True)
    if not np.array_equal(tensors["S4"][:, :68], tensors["SLOW"][:, :68], equal_nan=True):
        raise ValueError("Slow and dual branch receive different slow context")
    np.testing.assert_array_equal(tensors["S4"][:, 68:71], tensors["S2"][:, 12:15])
    return frame, tensors, groups


def previous_predictions(frame):
    pred = pd.read_parquet(OLD / "contact/predictions.parquet")
    sens = pd.read_parquet(OLD / "contact/sensitivity/predictions.parquet")
    brain = pd.read_parquet(OLD / "small_brain/predictions.parquet")
    for other in (pred, sens, brain):
        np.testing.assert_array_equal(
            frame[["run_uid", "tick_id"]].to_numpy(), other[["run_uid", "tick_id"]].to_numpy()
        )
    return pred, sens, brain


def train_missing(frame, tensors):
    y = frame.delta_close_deg.to_numpy()
    train = frame.split.eq("train").to_numpy()
    pred, sens, brain = previous_predictions(frame)
    existing = {
        "S1": (pred, "current"),
        "S2": (pred, "short_trend"),
        "S3": (sens, "force_200ms"),
        "SLOW": (pred, "slope_window_base"),
        "S5": (brain, "B2"),
    }
    metadata, curves, outputs = [], [], {}
    provenance_path = OUT / "weights/training_inputs.json"
    provenance = {
        "data_contract_sha256": sha(OLD / "DATA_CONTRACT.json"),
        "experiment_protocol_sha256": sha(OUT / "protocol.json"),
        "train_uids": sorted(frame.loc[train, "run_uid"].unique()),
        "training_target_sha256": hashlib.sha256(np.asarray(y[train], dtype="f8").tobytes()).hexdigest(),
        "training_design_sha256": {
            name: hashlib.sha256(tensors[name][train].tobytes()).hexdigest() for name in ("S0", "S4")
        },
    }
    if provenance_path.exists() and read_json(provenance_path) != provenance:
        raise ValueError("Existing stage-eight weights belong to a different training protocol or data split")
    archived = pd.read_csv(OUT / "weight_sources.csv") if (OUT / "weight_sources.csv").exists() else None
    for variant in VARIANTS:
        inputs = tensors[variant]
        for seed in SEEDS:
            path = checkpoint_path(ROOT, variant, seed)
            if variant in ("S4", "S0"):
                if not path.exists():
                    model = fit_action_mlp(inputs, y, train, seed=seed, steps=500, batch_size=128, lr=3e-4)
                    model.save(path)
                elif archived is not None:
                    prior = archived.loc[(archived.model == variant) & (archived.seed == seed)]
                    if (
                        len(prior) != 1
                        or prior.sha256.iat[0] != sha(path)
                        or prior.inputs_sha256.iat[0] != hashlib.sha256(inputs.tobytes()).hexdigest()
                    ):
                        raise ValueError(f"Cannot resume mismatched frozen candidate {variant}/{seed}")
            model = load_real_policy(ROOT, variant, seed)
            action = model.predict(inputs)
            err = None
            if variant in existing:
                archive, name = existing[variant]
                key = f"{name}_s{seed}"
                if key not in archive:
                    raise KeyError(f"Archived action {key} not found: {list(archive.columns)}")
                err = float(np.max(np.abs(action - archive[key].to_numpy())))
                if err > 1e-5:
                    raise ValueError(f"Frozen real-data parity failed for {variant}/{seed}: {err}")
            label = f"{variant}_s{seed}"
            outputs[label] = action
            curves.extend({"model": variant, "seed": seed, **row} for row in model.curve)
            metadata.append(
                {
                    "model": variant,
                    "seed": seed,
                    "checkpoint": str(path.relative_to(ROOT)),
                    "sha256": sha(path),
                    "inputs_sha256": hashlib.sha256(inputs.tobytes()).hexdigest(),
                    "width": inputs.shape[1],
                    "trainable_parameters": sum(p.numel() for p in model.model.parameters()),
                    "reused_stage7": variant in existing,
                    "archived_prediction_max_diff": err,
                }
            )
    # Retain the original narrow B0 as a diagnostic for the sole new capacity-matched baseline.
    for seed in SEEDS:
        path = OLD / "small_brain/weights" / f"B0_s{seed}.pt"
        old = load_action_mlp(path).predict(tensors["S0"][:, :23])
        np.testing.assert_allclose(old, brain[f"B0_s{seed}"].to_numpy(), atol=1e-5, rtol=0)
        outputs[f"B0_old_s{seed}"] = old
    pd.DataFrame(metadata).to_csv(OUT / "weight_sources.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "learning_curves.csv", index=False)
    write_json(provenance_path, provenance)
    return outputs


def historical_gru(frame, legacy_dir):
    """Reopen original recurrent normalizations and histories; compare every replay to its archived output."""
    from lerobot.force_student.causal import (
        CONTRACT,
        FEATURES,
        CausalRegressionInference,
        ObservationHistory,
        OwnerObservationContext,
        observation_packet,
        window_digest,
    )

    config = read_json(ROOT / "b601_student_default.json")
    models = {
        "GRU_20261117_s42": (CausalRegressionInference(ROOT / config["checkpoint"]), "frozen"),
        "GRU_multicontact_s42": (CausalRegressionInference(legacy_dir / "total_s42.pt"), "total_s42"),
        "GRU_multicontact_s43": (CausalRegressionInference(legacy_dir / "total_s43.pt"), "total_s43"),
    }
    norm = models["GRU_20261117_s42"][0].normalization
    if any(model.normalization != norm for model, _ in models.values()):
        raise ValueError("Archived GRUs require different normalization")
    old = pd.read_csv(legacy_dir / "windows.csv")
    old_index = pd.MultiIndex.from_frame(old[["run", "tick"]])
    anchors = pd.MultiIndex.from_frame(frame[["run_uid", "tick_id"]])
    old_rows = old_index.get_indexer(anchors)
    if min(old_rows) < 0:
        raise ValueError("Archive is missing a stage-seven action")
    original = old.iloc[old_rows].reset_index(drop=True)
    np.testing.assert_allclose(original.truth, frame.delta_close_deg, atol=1e-6, rtol=0)
    snapshots = {}
    for ep in read_json(ROOT / "outputs/model_development_20261126/teacher_pilot_index.json")["episodes"]:
        uid = ep["run_uid"]
        base = ROOT / ep["root"]
        manifest = read_json(base / ep["manifest"])
        source = base / manifest["files"]["control"]["path"]
        if sha(source) != ep["control_sha256"]:
            raise ValueError(f"Original GRU control log changed: {uid}")
        observer = ObservationHistory(norm)
        ctx = OwnerObservationContext(uid, "recorded_coordinate", 60_000_000)
        with source.open("rb") as stream:
            for row in map(json.loads, stream):
                key = (uid, row["tick_id"])
                if row.get("gripper_action_source") is not None:
                    window, _ = observer.observe(observation_packet(row, ctx, "recorded_policy"))
                    if (
                        row.get("gripper_action_source") == "teacher"
                        and row.get("label_valid")
                        and row.get("teacher_active")
                    ):
                        snapshots[key] = window
                observer.finish(row)
    windows = np.stack([snapshots[key] for key in anchors])
    np.testing.assert_array_equal([window_digest(w) for w in windows], original.window_sha256)
    result, records = {}, {}
    with np.load(legacy_dir / "predictions.npz", allow_pickle=False) as archive, torch.inference_mode():
        for name, (model, entry) in models.items():
            rates = torch.cat(
                [model.model(torch.from_numpy(block)) for block in np.array_split(windows, 8)]
            ).numpy()
            action = (
                rates * norm["action_scale_deg_s"] + norm["action_mean_deg_s"]
            ) * frame.dt_control_s.to_numpy()
            delta = float(np.max(np.abs(action - archive[entry][old_rows])))
            if delta > 2e-4:
                raise ValueError(f"Historical GRU replay differs: {name}/{delta}")
            result[name] = action
            records[name] = {
                "checkpoint": model.identity["path"],
                "sha256": model.identity["sha256"],
                "archived_delta_max_deg": delta,
            }
    write_json(
        OUT / "gru_sources.json",
        {
            "original_history_contract": CONTRACT,
            "real_observation_rows": 20,
            "feature_order": list(FEATURES),
            "normalization": norm,
            "unit": "normalized native rate decoded to deg/s then multiplied by actual dt_control_s",
            "window_hashes_equal": len(windows),
            "archived_runs": str(legacy_dir),
            "models": records,
        },
    )
    return result, windows, models


def score_outputs(frame, outputs):
    rows, phases, events, gains, pairs = [], [], [], [], []
    truth = frame.delta_close_deg.to_numpy()
    lookup = pd.MultiIndex.from_frame(frame[["run_uid", "tick_id"]])
    cf = (
        pd.read_csv(OLD / "small_brain/gain_counterfactuals.csv")
        .set_index(["run_uid", "tick_id"])
        .loc[lookup]
        .reset_index()
    )
    np.testing.assert_allclose(truth, cf.truth, atol=1e-6, rtol=0)
    gain_pairs = pd.read_csv(OLD / "small_brain/gain_matched_observations.csv")
    m1 = lookup.get_indexer(pd.MultiIndex.from_frame(gain_pairs[["run_uid", "tick_id"]]))
    m2 = lookup.get_indexer(pd.MultiIndex.from_frame(gain_pairs[["other_run", "other_tick"]]))
    if min(m1) < 0 or min(m2) < 0:
        raise ValueError("A frozen opposite-gain matched pair is missing")
    def signed(values):
        return np.where(np.abs(values) > 0.02, np.sign(values), 0)
    for key, pred in outputs.items():
        name, seed = key.rsplit("_s", 1)
        for uid, data in frame.groupby("run_uid", sort=False):
            ix = data.index.to_numpy()
            ident = {
                "model": name,
                "seed": int(seed),
                "run_uid": uid,
                "split": data.split.iat[0],
                "object": data.object_id.iat[0],
                "gain": data.gain_id.iat[0],
            }
            whole = score_actions(truth[ix], pred[ix])
            per_stage = {}
            for stage, g in data.groupby("stage"):
                indices = g.index.to_numpy()
                metrics = score_actions(truth[indices], pred[indices])
                phases.append({**ident, "stage": stage, **metrics})
                per_stage[stage] = metrics
            rows.append(
                {
                    **ident,
                    **whole,
                    "equal_phase_mae_deg": float(np.mean([per_stage[s]["mae_deg"] for s in PRIMARY])),
                    "equal_phase_direction": float(
                        np.mean([per_stage[s]["direction_accuracy"] for s in PRIMARY])
                    ),
                }
            )
            for eid, g in data.groupby("event_id"):
                indices = g.index.to_numpy()
                events.append(
                    {
                        **ident,
                        "event_id": eid,
                        "stage": g.stage.iat[0],
                        "supported": bool(g.event_supported.iat[0]),
                        "teacher_returned": bool(g.event_returned_to_band.iat[0]),
                        "first_tick": int(g.tick_id.min()),
                        "last_tick": int(g.tick_id.max()),
                        **score_actions(truth[indices], pred[indices]),
                    }
                )
            for tag, sub in (
                ("all", ix),
                ("opposite_teacher_actions", ix[cf.counterfactual_directions_conflict.to_numpy()[ix]]),
            ):
                if not len(sub):
                    continue
                aa, bb = cf.A.to_numpy()[sub], cf.B.to_numpy()[sub]
                p = pred[sub]
                gains.append(
                    {
                        **ident,
                        "group": tag,
                        "n": len(sub),
                        "actual_mae_deg": float(np.abs(p - truth[sub]).mean()),
                        "A_mae_deg": float(np.abs(p - aa).mean()),
                        "B_mae_deg": float(np.abs(p - bb).mean()),
                        "matches_A_direction": int((signed(p) == signed(aa)).sum()),
                        "matches_B_direction": int((signed(p) == signed(bb)).sum()),
                        "matches_both": int(((signed(p) == signed(aa)) & (signed(p) == signed(bb))).sum()),
                        "forward_passes_per_observation": 1,
                    }
                )
        for uid, g in gain_pairs.groupby("run_uid"):
            ii = g.index.to_numpy()
            a, b = m1[ii], m2[ii]
            pairs.append(
                {
                    "model": name,
                    "seed": int(seed),
                    "run_uid": uid,
                    "n": len(ii),
                    "other_runs": int(g.other_run.nunique()),
                    "teacher_pair_abs_difference_deg": float(np.abs(truth[a] - truth[b]).mean()),
                    "model_pair_abs_difference_deg": float(np.abs(pred[a] - pred[b]).mean()),
                    "paired_difference_mae_deg": float(
                        np.abs((pred[a] - pred[b]) - (truth[a] - truth[b])).mean()
                    ),
                }
            )
    for filename, table in (
        ("run_scores", rows),
        ("phase_scores", phases),
        ("event_scores", events),
        ("gain_interventions", gains),
        ("gain_pairs", pairs),
    ):
        pd.DataFrame(table).to_csv(OUT / f"{filename}.csv", index=False)
    dev = pd.DataFrame(rows).query("split == 'dev'")
    summary = dev.groupby(["model", "object"])[
        [
            "mae_deg",
            "direction_accuracy",
            "active_direction_accuracy",
            "opposite_active",
            "equal_phase_mae_deg",
            "equal_phase_direction",
        ]
    ].mean()
    summary.to_csv(OUT / "development_summary.csv")
    current = dev.loc[dev.model.eq("S4")].set_index(["seed", "run_uid"]).sort_index()
    comparisons = []
    for name in ("S2", "S3", "SLOW", "S5"):
        other = dev.loc[dev.model.eq(name)].set_index(["seed", "run_uid"]).loc[current.index]
        for i, (seed, uid) in enumerate(current.index):
            own, ref = current.iloc[i], other.iloc[i]
            comparisons.append(
                {
                    "seed": int(seed),
                    "run_uid": uid,
                    "against": name,
                    "equal_phase_mae_difference_deg": own.equal_phase_mae_deg - ref.equal_phase_mae_deg,
                    "equal_phase_direction_difference": own.equal_phase_direction - ref.equal_phase_direction,
                    "all_tick_mae_ratio": own.mae_deg / ref.mae_deg,
                    "opposite_count_difference": int(own.opposite_active - ref.opposite_active),
                    "pass": bool(
                        own.equal_phase_mae_deg < ref.equal_phase_mae_deg
                        and own.equal_phase_direction >= ref.equal_phase_direction
                        and own.mae_deg <= 1.05 * ref.mae_deg
                    ),
                }
            )
    cmp = pd.DataFrame(comparisons)
    cmp.to_csv(OUT / "dual_scale_pairs.csv", index=False)
    joint = cmp[cmp.against.isin(["S2", "S3", "SLOW"])].groupby("seed")["pass"].all()
    return {
        "passing_same_seeds": [int(s) for s in joint.index[joint]],
        "promotion": bool(joint.sum() >= 2),
        "distinct_development_trials": int(dev.run_uid.nunique()),
    }


def time_candidates(groups, legacy_models, windows):
    """Measure batch-one calculator and frozen model over previously materialized source histories."""
    sources = [(b, meta) for b, meta in groups if meta.split.iat[0] == "dev"]
    ticks = [
        b.take(slice(i, i + 1)) for b, meta in sources for i in np.linspace(0, len(meta) - 1, 128, dtype=int)
    ]
    rows = []
    for variant in VARIANTS:
        model = load_real_policy(ROOT, variant, 42)
        for b in ticks[:16]:
            model.predict(encode_feedback(b, variant))
        for i, b in enumerate(ticks):
            start = perf_counter_ns()
            features = encode_feedback(b, variant)
            mid = perf_counter_ns()
            model.predict(features)
            end = perf_counter_ns()
            rows.append(
                {
                    "model": variant,
                    "trial": i,
                    "encode_ms": (mid - start) / 1e6,
                    "model_ms": (end - mid) / 1e6,
                    "combined_ms": (end - start) / 1e6,
                }
            )
    with torch.inference_mode():
        for label, (model, _) in legacy_models.items():
            for w in windows[:16]:
                model._forward(w)
            for i, j in enumerate(np.linspace(0, len(windows) - 1, len(ticks), dtype=int)):
                start = perf_counter_ns()
                model._forward(windows[j])
                end = perf_counter_ns()
                rows.append(
                    {
                        "model": label,
                        "trial": i,
                        "encode_ms": None,
                        "model_ms": (end - start) / 1e6,
                        "combined_ms": None,
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "latency_calls.csv", index=False)
    df.groupby("model")[["encode_ms", "model_ms", "combined_ms"]].quantile([0.5, 0.95, 0.99]).to_csv(
        OUT / "latency_quantiles.csv"
    )


def verify_results(frame, tensors):
    """Recheck real feature provenance and reconstruct per-recording errors from individual predictions."""
    raw = pd.read_parquet(OUT / "predictions.parquet")
    np.testing.assert_array_equal(
        raw[["run_uid", "tick_id"]].to_numpy(), frame[["run_uid", "tick_id"]].to_numpy()
    )
    truth = (frame.close_sign * (frame.q_sent_deg - frame.q_prev_sent_deg)).to_numpy()
    np.testing.assert_array_equal(truth, raw.delta_close_deg.to_numpy())
    caps = read_json(OLD / "contact/feature_receipts.json")
    original = {}
    for key, label in (("S1", "current"), ("S2", "short_trend"), ("SLOW", "slope_window_base")):
        digest = hashlib.sha256(tensors[key].tobytes()).hexdigest()
        if digest != caps[label]["feature_sha256"]:
            raise ValueError(f"Original feature receipt disagrees: {key}")
        original[key] = digest
    scores = pd.read_csv(OUT / "run_scores.csv")
    maximum = 0.0
    for row in scores.itertuples():
        take = raw.run_uid.eq(row.run_uid).to_numpy()
        y = truth[take]
        candidate = raw[f"{row.model}_s{row.seed}"].to_numpy()[take].astype(float)
        err = np.abs(candidate - y)
        cls = np.zeros(len(y))
        cls[y > 0.02] = 1
        cls[y < -0.02] = -1
        predicted = np.zeros(len(y))
        predicted[candidate > 0.02] = 1
        predicted[candidate < -0.02] = -1
        phase = raw.stage.to_numpy()[take]
        measured = [
            err.mean(),
            (predicted == cls).mean(),
            np.count_nonzero(predicted * cls < 0),
            np.mean([err[phase == s].mean() for s in PRIMARY]),
            np.mean([(predicted[phase == s] == cls[phase == s]).mean() for s in PRIMARY]),
        ]
        expected = [
            row.mae_deg,
            row.direction_accuracy,
            row.opposite_active,
            row.equal_phase_mae_deg,
            row.equal_phase_direction,
        ]
        maximum = max(maximum, float(np.max(np.abs(np.asarray(measured) - expected))))
    if maximum > 1e-10:
        raise ValueError("Archived model scores disagree with per-tick replay")
    folds = read_json(OLD / "DATA_CONTRACT.json")
    identities = read_json(OUT / "weights/training_inputs.json")["train_uids"]
    if set(identities) != {row["run_uid"] for row in folds["episodes"] if row["split"] == "train"}:
        raise ValueError("A training or development recording was reassigned")
    report = {
        "matched_stage7_feature_banks": original,
        "raw_compatible_inputs": len(raw),
        "reconstructed_recording_scores": len(scores),
        "max_score_difference": maximum,
        "all_frozen_action_proposals_sha256": sha(OUT / "predictions.parquet"),
        "runtime_source_sha256": sha(ROOT / "src/lerobot/force_student/multiscale_feedback.py"),
        "stage7_contract_sha256": sha(OLD / "DATA_CONTRACT.json"),
        "model_prediction_max_old_difference_deg": float(
            pd.read_csv(OUT / "weight_sources.csv").archived_prediction_max_diff.max()
        ),
        "slow_and_dual_slow_blocks_identical": bool(
            np.array_equal(tensors["SLOW"][:, :68], tensors["S4"][:, :68], equal_nan=True)
        ),
        "fast_and_dual_fast_blocks_identical": bool(
            np.array_equal(tensors["S2"][:, 12:15], tensors["S4"][:, 68:71], equal_nan=True)
        ),
    }
    write_json(OUT / "verification.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--legacy-gru", type=Path, default=LEGACY)
    args = parser.parse_args()
    torch.set_num_threads(1)
    frame, tensors, groups = build_inputs()
    if args.verify_only:
        verify_results(frame, tensors)
        return
    outputs = train_missing(frame, tensors)
    raw = frame[
        [
            "run_uid",
            "episode_uid",
            "tick_id",
            "frame_index",
            "split",
            "object_id",
            "target_N",
            "gain_id",
            "stage",
            "event_id",
            "event_supported",
            "event_returned_to_band",
            "delta_close_deg",
        ]
    ].copy()
    for label, values in outputs.items():
        raw[label] = values
    print("All paired weights and archived predictions ready", flush=True)
    if args.weights_only:
        return
    historical, windows, legacy_models = historical_gru(frame, args.legacy_gru)
    outputs.update(historical)
    outputs["zero_s0"] = np.zeros(len(frame))
    outputs["previous_s0"] = frame.prev_delta_close_deg.to_numpy()
    for label in (*historical, "zero_s0", "previous_s0"):
        raw[label] = outputs[label]
    raw.to_parquet(OUT / "predictions.parquet", index=False)
    decision = score_outputs(frame, outputs)
    time_candidates(groups, legacy_models, windows)
    write_json(OUT / "decision.json", decision)
    verify_results(frame, tensors)
    print(json.dumps(decision), flush=True)


if __name__ == "__main__":
    main()
