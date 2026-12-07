"""Train the paired stage-seven action baselines and score complete, frozen pilot recordings."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lerobot.force_student.causal import (
    CausalRegressionInference,
    ObservationHistory,
    OwnerObservationContext,
    observation_packet,
    window_digest,
)
from lerobot.force_student.pilot_data import load_pilot_data, sha256_file
from lerobot.force_student.pilot_experiment import (
    POSITION_HISTORY,
    action_table,
    feature_columns,
    fit_action_mlp,
    fixed_input,
    load_action_mlp,
    score_actions,
)

SEEDS = (42, 43, 44)
STAGES = ("loading", "stable_hold", "underforce_recovery", "overforce_correction")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def grouped_scores(table, predictions):
    rows = []
    for level, keys in {
        "split": ["split"],
        "phase": ["split", "stage"],
        "recording": ["split", "run_uid"],
        "recording_phase": ["split", "run_uid", "stage"],
        "event": ["split", "run_uid", "stage", "event_id"],
    }.items():
        for _, g in table.groupby(keys, sort=False):
            index = g.index.to_numpy()
            metadata = {k: g.iloc[0][k] for k in keys}
            if "run_uid" in keys:
                metadata.update(
                    object_id=g.object_id.iat[0], gain_id=g.gain_id.iat[0], target_N=g.target_N.iat[0]
                )
            if level == "event":
                metadata.update(
                    first_frame=g.frame_index.min(),
                    last_frame=g.frame_index.max(),
                    evidence_supported=g.event_supported.iat[0],
                    returned_to_band=g.event_returned_to_band.iat[0],
                )
            for name, pred in predictions.items():
                record = score_actions(g.delta_close_deg, pred[index])
                errors = pd.Series(abs(g.delta_close_deg.to_numpy() - pred[index]), index=g.index)
                rows.append(
                    {
                        "level": level,
                        "model": name,
                        **metadata,
                        "n_events": g.event_id.nunique(),
                        "n_grasps": g.run_uid.nunique(),
                        "macro_run_mae_deg": errors.groupby(g.run_uid).mean().mean(),
                        "macro_event_mae_deg": errors.groupby(g.event_id).mean().mean(),
                        **record,
                    }
                )
    return pd.DataFrame(rows)


def compare_teacher_gains(table, root, out):
    """Join the already checked same-input A/B counterfactuals and score actual cross-gain neighbours."""
    old = pd.read_csv(root / "b601-algorithm-round2-20261201/gru/windows.csv")
    table = table.assign(run=table.run_uid.str[:8], tick=table.tick_id)
    joined = table.merge(
        old[["run", "tick", "A", "B", "truth", "trend"]],
        on=["run", "tick"],
        how="left",
        validate="one_to_one",
    )
    if not np.allclose(joined.truth, joined.delta_close_deg, rtol=0, atol=1e-7):
        raise ValueError("The frozen action audit and current label differ")
    opposite = (joined.A * joined.B < 0) & (abs(joined.A) > 0.02) & (abs(joined.B) > 0.02)
    oracle = np.where(joined.gain_id.eq("A"), joined.A, joined.B)
    joined["counterfactual_directions_conflict"] = opposite
    joined["gain_oracle_label_residual_deg"] = oracle - joined.truth
    joined[
        [
            "run_uid",
            "tick_id",
            "stage",
            "gain_id",
            "truth",
            "A",
            "B",
            "counterfactual_directions_conflict",
            "gain_oracle_label_residual_deg",
        ]
    ].to_csv(out / "gain_counterfactuals.csv", index=False)
    # All query and match covariates precede the two actions. Descriptive matching can reuse a neighbour.
    matches = []
    scale = np.array([0.25, 5.0, 2.0, 0.15, 0.005])
    for (obj, stage), g in joined[joined.target_N.eq(5)].groupby(["object_id", "stage"]):
        features = (
            g[["force_mean_N", "q_measured_deg", "lead_close", "trend", "control_dt"]].to_numpy() / scale
        )
        gains = g.gain_id.to_numpy()
        for i, row in enumerate(g.itertuples(index=False)):
            distances = np.abs(features - features[i])
            ok = np.flatnonzero((gains != row.gain_id) & (distances.max(axis=1) <= 1))
            if not len(ok):
                continue
            nearest = g.iloc[ok[distances[ok].sum(axis=1).argmin()]]
            active = min(abs(row.truth), abs(nearest.truth)) > 0.02
            matches.append(
                {
                    "object_id": obj,
                    "stage": stage,
                    "run_uid": row.run_uid,
                    "tick_id": row.tick_id,
                    "other_run": nearest.run_uid,
                    "other_tick": nearest.tick_id,
                    "gain_id": row.gain_id,
                    "truth_deg": row.truth,
                    "other_truth_deg": nearest.truth,
                    "both_active": active,
                    "opposite": active and row.truth * nearest.truth < 0,
                    "abs_difference_deg": abs(row.truth - nearest.truth),
                }
            )
    pd.DataFrame(matches).to_csv(out / "gain_matched_observations.csv", index=False)
    return {
        "n": len(joined),
        "opposite_A_B": int(opposite.sum()),
        "oracle_max_abs_deg": float(abs(oracle - joined.truth).max()),
        "matched_5N_queries": len(matches),
        "total_5N_queries": int(joined.target_N.eq(5).sum()),
        "matched_opposite": sum(int(r["opposite"]) for r in matches),
        "matched_both_active": sum(int(r["both_active"]) for r in matches),
        "calipers_force_N_position_deg_lead_deg_force_change_N_dt_s": scale.tolist(),
    }


def historic_grus(table, repo, runs):
    """Rebuild the legacy checkpoint's own 20-row input and verify it against archived window digests."""
    folder = runs / "b601-algorithm-round3-20261201/gru"
    default = json.loads((repo / "b601_student_default.json").read_bytes())
    paths = {
        "frozen": repo / default["checkpoint"],
        **{n: folder / f"{n}.pt" for n in ("total_s42", "total_s43", "no_force_s42", "no_force_s43")},
    }
    baseline = CausalRegressionInference(paths["frozen"])
    if baseline.identity["sha256"] != default["sha256"]:
        raise ValueError("Original default checkpoint hash differs")
    ledger = pd.read_csv(folder / "windows.csv").reset_index(names="archive_index")
    lookup = table[["run_uid", "tick_id"]].merge(
        ledger, left_on=["run_uid", "tick_id"], right_on=["run", "tick"], how="left", validate="one_to_one"
    )
    if lookup.window_sha256.isna().any():
        raise ValueError("A pilot correction is missing from the archived GRU ledger")
    indices = {(r.run_uid, r.tick_id): i for i, r in enumerate(lookup.itertuples())}
    windows = [None] * len(table)
    episodes = json.loads(
        (repo / "outputs/model_development_20261126/teacher_pilot_index.json").read_bytes()
    )["episodes"]
    for ep in episodes:
        root = repo / ep["root"]
        meta = json.loads((root / ep["manifest"]).read_bytes())
        stream = root / meta["files"]["control"]["path"]
        if sha256_file(stream) != ep["control_sha256"]:
            raise ValueError("Legacy source checksum differs")
        observer = ObservationHistory(baseline.normalization)
        ctx = OwnerObservationContext(ep["run_uid"], "recorded_coordinate", 60_000_000)
        with stream.open("rb") as f:
            for row in map(json.loads, f):
                ix = indices.get((ep["run_uid"], row["tick_id"]))
                if row.get("gripper_action_source") is not None:
                    window, _ = observer.observe(observation_packet(row, ctx, "recorded_policy"))
                    if ix is not None:
                        if window_digest(window) != lookup.window_sha256.iat[ix]:
                            raise ValueError("Legacy decision history does not match the frozen archive")
                        windows[ix] = window.copy()
                observer.finish(row)
    tensor = torch.from_numpy(np.stack(windows))
    results, receipts = {}, {}
    with np.load(folder / "predictions.npz", allow_pickle=False) as archive, torch.inference_mode():
        for name, path in paths.items():
            inf = CausalRegressionInference(path)
            if inf.normalization != baseline.normalization:
                raise ValueError("This checkpoint requires different input normalization")
            norm = inf.normalization
            rate = torch.cat([inf.model(b) for b in tensor.split(256)]).numpy()
            pred = (rate * norm["action_scale_deg_s"] + norm["action_mean_deg_s"]) * lookup.dt.to_numpy()
            diff = float(np.max(abs(pred - archive[name][lookup.archive_index.to_numpy()])))
            if diff > 2e-4:
                raise ValueError(f"Reloaded legacy prediction differs for {name}: {diff}")
            results["legacy_" + name] = pred
            receipts[name] = {
                "path": str(path),
                "sha256": inf.identity["sha256"],
                "n_replayed": len(lookup),
                "max_difference_from_archived_deg": diff,
            }
    return results, receipts


def run(repo, runs, out):
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    (out / "weights").mkdir(exist_ok=True)
    episodes = load_pilot_data(repo)
    frame = action_table(episodes)
    frame["gain_B"] = frame.gain_id.eq("B").astype(float)
    y = frame.delta_close_deg.to_numpy()
    train = frame.split.eq("train").to_numpy()
    slots = feature_columns("B2") + ["gain_B"]
    variants = {k: feature_columns(k) for k in ("B0", "B1", "B2")}
    variants["B1_pos"] = feature_columns("B1") + list(POSITION_HISTORY)
    variants["B2_gain_oracle"] = slots
    protocol = {
        "contract_sha256": sha256_file(repo / "outputs/b601_algorithm_stage7/DATA_CONTRACT.json"),
        "seeds": SEEDS,
        "steps": 500,
        "batch_size": 128,
        "learning_rate": 0.0003,
        "optimizer": "AdamW, default weight_decay=0.01",
        "sampling": "uniform over the 2237 training corrections with replacement, identical order by seed",
        "loss": "SmoothL1 on training-standardized submitted delta, beta=1",
        "input_slots": slots,
        "visible": variants,
        "window_ms": 100,
        "action_deadband_deg": 0.02,
        "device": "cpu",
        "torch": str(torch.__version__),
        "train_run_uids": [ep.run_uid for ep in episodes if ep.split == "train"],
        "dev_run_uids": [ep.run_uid for ep in episodes if ep.split == "dev"],
        "selection": "all three final checkpoints retained; no selection on development videos",
    }
    write_json(out / "protocol.json", protocol)
    predictions = {"zero": np.zeros(len(y)), "persist_previous_delta": frame.prev_delta_close_deg.to_numpy()}
    curves, reload_stats = [], []
    for variant, visible in variants.items():
        x = fixed_input(frame, slots, visible)
        for seed in SEEDS:
            name = f"{variant}_s{seed}"
            fit = fit_action_mlp(x, y, train, seed=seed)
            pred = fit.predict(x)
            path = out / "weights" / f"{name}.pt"
            fit.save(path)
            reloaded = load_action_mlp(path).predict(x)
            np.testing.assert_array_equal(pred, reloaded)
            predictions[name] = reloaded
            curves.extend({"model": name, **point} for point in fit.curve)
            reload_stats.append(
                {
                    "model": name,
                    "sha256": sha256_file(path),
                    "parameters": sum(p.numel() for p in fit.model.parameters()),
                    "max_reload_difference_deg": 0.0,
                }
            )
    gain = compare_teacher_gains(frame, runs, out)
    legacy, receipt = historic_grus(frame, repo, runs)
    predictions.update(legacy)
    base_cols = [
        "run_uid",
        "episode_uid",
        "frame_index",
        "tick_id",
        "decision_anchor_ns",
        "split",
        "object_id",
        "gain_id",
        "target_N",
        "stage",
        "event_id",
        "event_supported",
        "event_returned_to_band",
        "force_mean_N",
        "q_measured_deg",
        "q_prev_sent_deg",
        "q_sent_deg",
        "close_sign",
        "delta_close_deg",
    ]
    frame[base_cols].assign(**predictions).to_parquet(out / "predictions.parquet", index=False)
    pd.DataFrame(curves).to_csv(out / "training_curves.csv", index=False)
    grouped_scores(frame, predictions).to_csv(out / "scores.csv", index=False)
    write_json(
        out / "verification.json",
        {
            "models": reload_stats,
            "legacy": receipt,
            "gain": gain,
            "n_train": int(train.sum()),
            "n_dev": int((~train).sum()),
            "absolute_recovery_max_deg": float(
                abs(frame.q_prev_sent_deg + frame.close_sign * y - frame.q_sent_deg).max()
            ),
            "elapsed_s": time.perf_counter() - start,
        },
    )
    print(
        "Scored", len(predictions), "predictors on", len(frame), "actual submitted corrections.", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--runs", type=Path, default=Path.home() / "work/force-vla/runs")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.repo, args.runs, args.out or args.repo / "outputs/b601_algorithm_stage7/small_brain")
