"""Recompute Stage 7 offline scores directly from original gripper receipts and archived predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from freeze_pilot import DATA, OUT, ROOT, read_json, sha256_file

KEY = ["run_uid", "frame_index"]
LEVELS = {
    "split": ["split"],
    "phase": ["split", "stage"],
    "recording": ["split", "run_uid"],
    "recording_phase": ["split", "run_uid", "stage"],
    "event": ["split", "run_uid", "stage", "event_id"],
}
SEEDS = (42, 43, 44)
DEADBAND = 0.02


def raw_truth(contract):
    segments = pd.read_csv(ROOT / contract["reader_inputs"]["segments"]["path"])
    details = []
    for meta in contract["episodes"]:
        uid = meta["run_uid"]
        source = meta["files"]
        frame_file = ROOT / source["frames"]["path"]
        control_file = ROOT / source["control"]["path"]
        if (
            sha256_file(control_file) != source["control"]["sha256"]
            or sha256_file(frame_file) != source["frames"]["sha256"]
        ):
            raise ValueError(f"Source hash mismatch at {uid}")
        with frame_file.open("rb") as f:
            frames = {r["control_tick_id"]: r["frame_index"] for r in map(json.loads, f)}
        events = segments[segments.run_uid == uid].sort_values("first_tick")
        event_ticks = events.first_tick.to_numpy()
        previous_feedback, previous_command = 0.0, None
        with control_file.open("rb") as f:
            for row in map(json.loads, f):
                tick = row["tick_id"]
                if tick not in frames:
                    continue
                frame = frames[tick]
                result = next(p for p in row["per_joint_results"] if p["name"] == "gripper")
                write = row["device_io_evidence"]["command_feedback_group"]["commands"]["gripper"]
                submitted = (
                    row["send_status"] == "submitted"
                    and result["status"] == "success"
                    and write["submission"] == "complete"
                )
                feedback = (
                    submitted
                    and row["label_valid"]
                    and row["action_label_valid"]
                    and row["teacher_active"]
                    and row["gripper_action_source"] == "teacher"
                    and row["feedback_stage"] == "force_feedback"
                    and not row["safety_override"]
                )
                delta = (
                    row["close_sign"] * (result["submitted_deg"] - row["q_prev_sent_deg"])
                    if submitted
                    else None
                )
                segment = events.iloc[int(event_ticks.searchsorted(tick, side="right") - 1)]
                assert segment.first_tick <= tick <= segment.last_tick
                details.append(
                    {
                        "run_uid": uid,
                        "frame_index": frame,
                        "tick_id": tick,
                        "split": meta["split"],
                        "object_id": meta["object_id"],
                        "stage": segment.stage,
                        "event_id": f"{uid}/{segment.first_tick}",
                        "returned_to_band": bool(segment.qualified_closed_loop_return),
                        "source_ns": row["decision_anchor_ns"],
                        "feedback": feedback,
                        "actual": delta,
                        "prior_feedback": previous_feedback,
                        "prior_physical": previous_command[1] if previous_command is not None else np.nan,
                        "force_N": row["force_mean_N"],
                        "target_N": meta["target_N"],
                    }
                )
                if row["feedback_stage"] != "force_feedback":
                    previous_feedback = 0.0
                elif feedback:
                    previous_feedback = delta
                if submitted:
                    previous_command = write["write_completed_ns"], delta
    return pd.DataFrame(details)


def direction(values):
    return (values > DEADBAND).astype(np.int8) - (values < -DEADBAND).astype(np.int8)


def measured(group, model):
    y = group.actual.to_numpy(dtype=np.float64)
    p = group[model].to_numpy(dtype=np.float64)
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError(f"Non-finite prediction for {model}")
    a, b = direction(y), direction(p)
    active = a != 0
    error = p - y
    abs_error = pd.Series(abs(error), index=group.index)
    return {
        "n": len(y),
        "n_active": int(active.sum()),
        "n_events": group.event_id.nunique(),
        "n_grasps": group.run_uid.nunique(),
        "mae_deg": float(abs_error.mean()),
        "bias_deg": float(error.mean()),
        "net_error_deg": float(error.sum()),
        "direction_accuracy": float(np.mean(a == b)),
        "active_direction_accuracy": float(np.mean(a[active] == b[active])) if active.any() else None,
        "opposite_active": int(np.count_nonzero(a * b < 0)),
        "false_active": int(np.count_nonzero((a == 0) & (b != 0))),
        "macro_run_mae_deg": float(abs_error.groupby(group.run_uid).mean().mean()),
        "macro_event_mae_deg": float(abs_error.groupby(group.event_id).mean().mean()),
    }


def verify_csv(frame, models, filename, gate=None, store_events=False):
    expected = pd.read_csv(filename)
    expected = expected[(expected.split == "dev") & expected.model.isin(models)]
    if gate is not None:
        expected = expected[expected.gate == gate]
    columns = ["level", "run_uid", "stage", "event_id", "model"]
    expected = expected.set_index([expected[c].fillna("") for c in columns], verify_integrity=True)
    records, event_rows, table_error, checked = [], [], {}, set()
    for level, keys in LEVELS.items():
        for _, group in frame.groupby(keys, sort=False):
            named = dict(zip(keys, group[keys].iloc[0], strict=True))
            for model in models:
                key = (
                    level,
                    named.get("run_uid", ""),
                    named.get("stage", ""),
                    named.get("event_id", ""),
                    model,
                )
                row = expected.loc[key]
                scores = measured(group, model)
                for metric, actual in scores.items():
                    if actual is None:
                        assert pd.isna(row[metric]), (key, metric, row[metric])
                        continue
                    difference = abs(actual - row[metric])
                    table_error[metric] = max(table_error.get(metric, 0.0), float(difference))
                    if not np.isclose(actual, row[metric], rtol=1e-9, atol=1e-8):
                        raise ValueError(
                            f"Score mismatch: {filename.name}, {key}, {metric}, raw {actual}, published {row[metric]}"
                        )
                checked.add(key)
                minimal = {
                    "run_uid": key[1],
                    "stage": key[2],
                    "model": model,
                    **{
                        k: scores[k]
                        for k in (
                            "n",
                            "n_active",
                            "mae_deg",
                            "direction_accuracy",
                            "active_direction_accuracy",
                            "opposite_active",
                        )
                    },
                }
                if level == "recording" or (level == "recording_phase" and store_events):
                    records.append(minimal)
                if (
                    level == "event"
                    and store_events
                    and (
                        model in ("zero", "persist_previous_delta")
                        or model.split("_s")[0] in ("B0", "B1", "B2")
                    )
                ):
                    event_rows.append(
                        {
                            **minimal,
                            "event_id": key[3],
                            "first_frame": int(group.frame_index.min()),
                            "last_frame": int(group.frame_index.max()),
                            "teacher_returned_to_band": bool(group.returned_to_band.iat[0]),
                        }
                    )
    if len(checked) != len(expected):
        raise ValueError(f"Extra or missing rows: {filename.name}, checked {len(checked)} of {len(expected)}")
    return {
        "csv": filename.name,
        "gate": gate or "all_teacher_feedback",
        "verified_group_model_rows": len(checked),
        "max_abs_difference_by_metric": table_error,
        "recording_scores": records,
        "event_scores": event_rows,
    }


def checked_predictions(frame, path, models, persistence):
    table = pd.read_parquet(path)
    joined = frame.loc[frame.feedback].merge(
        table[[*KEY, "delta_close_deg", *models]], on=KEY, validate="one_to_one", how="left"
    )
    assert len(table) == len(joined)
    np.testing.assert_array_equal(joined.actual, joined.delta_close_deg)
    np.testing.assert_array_equal(joined.zero, np.zeros(len(joined)))
    np.testing.assert_array_equal(joined.persist_previous_delta, joined[persistence])
    return joined


def coverage(raw):
    cd = OUT / "condition_actions"
    conditions = pd.read_parquet(OUT / "semantics/conditions.parquet")
    full = raw.merge(conditions, on=KEY, validate="one_to_one", suffixes=("", "_semantic"))
    np.testing.assert_array_equal(full.source_ns, full.source_ns_semantic)
    # Reconstruct source-mode requests from archived learned outputs, and the recorded-input
    # permission coverage from independent reset/release event boundaries.
    full["requested_feedback"] = full.mode_valid & full.requested_mode.eq("force_feedback")
    events = pd.read_csv(cd / "permission_events.csv").set_index("run_uid")
    reset = full.run_uid.map(events.reset_frame)
    release = full.run_uid.map(events.release_frame).fillna(np.inf)
    full["permission_hold"] = (full.frame_index > reset) & (full.frame_index < release)
    archived = (
        pd.read_parquet(cd / "mode_coverage.parquet").set_index(KEY).loc[pd.MultiIndex.from_frame(full[KEY])]
    )
    for produced, logged in (
        ("feedback", "valid_feedback_label"),
        ("permission_hold", "permission_hold"),
        ("requested_feedback", "requested_feedback"),
    ):
        np.testing.assert_array_equal(full[produced], archived[logged])
    csv = pd.read_csv(cd / "coverage_by_run.csv").set_index(["run_uid", "gate"])
    by_run = []
    for uid, group in full.groupby("run_uid", sort=False):
        labelled = group.feedback
        task = {
            "C0_oracle": int(labelled.sum()),
            "C1_finite_explicit_on_feedback": int(
                (labelled & group.condition_valid & np.isfinite(group.c1_force_N)).sum()
            ),
            "C2_finite_eight_latents_on_feedback": int(
                (
                    labelled
                    & group.condition_valid
                    & np.isfinite(group[[f"z{i}" for i in range(8)]]).all(axis=1)
                ).sum()
            ),
        }
        for name in ("permission_hold", "requested_feedback"):
            active = group[name]
            counts = {
                "true_feedback": int(labelled.sum()),
                "offered_on_feedback": int((active & labelled).sum()),
                "missed_feedback": int((~active & labelled).sum()),
                "offered_outside_teacher_feedback": int((active & ~labelled).sum()),
                "total_frames": len(group),
            }
            assert all(value == csv.loc[(uid, name), key] for key, value in counts.items())
            task[name] = counts
        by_run.append({"run_uid": uid, "split": group.split.iat[0], **task})
    return full[[*KEY, "permission_hold", "requested_feedback"]], by_run


def verify_legacy(models, full, contract, runs_dir):
    import torch
    from lerobot.force_student.causal import (
        CausalRegressionInference,
        ObservationHistory,
        OwnerObservationContext,
        observation_packet,
        window_digest,
    )

    torch.set_num_threads(1)
    folder = runs_dir / "b601-algorithm-round3-20261201/gru"
    index = pd.read_csv(folder / "windows.csv").reset_index(names="stored_row")
    joined = full.merge(
        index[["run", "tick", "dt", "window_sha256", "stored_row"]],
        left_on=["run_uid", "tick_id"],
        right_on=["run", "tick"],
        validate="one_to_one",
        how="left",
    )
    if joined.window_sha256.isna().any():
        raise ValueError("Missing archived GRU observation")
    uid_key = dict(zip(zip(joined.run_uid, joined.tick_id, strict=True), joined.index, strict=True))
    default = read_json(ROOT / "b601_student_default.json")
    inference = CausalRegressionInference(ROOT / default["checkpoint"])
    windows = [None] * len(joined)
    for meta in contract["episodes"]:
        if meta["split"] != "dev":
            continue
        uid = meta["run_uid"]
        history = ObservationHistory(inference.normalization)
        context = OwnerObservationContext(uid, "recorded_coordinate", 60_000_000)
        with (ROOT / meta["files"]["control"]["path"]).open("rb") as stream:
            for row in map(json.loads, stream):
                if row.get("gripper_action_source") is not None:
                    obs = observation_packet(row, context, "recorded_policy")
                    history_input, _ = history.observe(obs)
                    ix = uid_key.get((uid, row["tick_id"]))
                    if ix is not None:
                        if window_digest(history_input) != joined.window_sha256.iat[ix]:
                            raise ValueError("Archived observation hash mismatch on the raw decision history")
                        windows[ix] = history_input
                history.finish(row)
    packed = torch.tensor(np.stack(windows))
    verified = {}
    with np.load(folder / "predictions.npz", allow_pickle=False) as stored, torch.inference_mode():
        for name in models:
            stem = name.removeprefix("legacy_")
            path = ROOT / default["checkpoint"] if stem == "frozen" else folder / f"{stem}.pt"
            net = CausalRegressionInference(path)
            norm = net.normalization
            network_rate = torch.cat([net.model(b) for b in packed.split(64)]).cpu().numpy()
            pred = (
                network_rate * norm["action_scale_deg_s"] + norm["action_mean_deg_s"]
            ) * joined.dt.to_numpy()
            new = joined[name].to_numpy()
            recorded = stored[stem][joined.stored_row.to_numpy()]
            direct_d = float(abs(pred - new).max())
            archive_d = float(abs(new - recorded).max())
            assert max(direct_d, archive_d) < 2e-4
            verified[name] = {
                "weights_sha256": sha256_file(path),
                "validated_observation_sha256_count": len(pred),
                "independent_reload_max_delta_deg": direct_d,
                "archived_prediction_max_delta_deg": archive_d,
            }
    return verified


def main(runs_dir):
    contract = read_json(OUT / "DATA_CONTRACT.json")
    raw = raw_truth(contract)
    small_dir, cd = OUT / "small_brain", OUT / "condition_actions"
    baselines = ["zero", "persist_previous_delta"]
    legacy = [
        "legacy_frozen",
        "legacy_total_s42",
        "legacy_total_s43",
        "legacy_no_force_s42",
        "legacy_no_force_s43",
    ]
    small_models = [
        *baselines,
        *(f"{b}_s{s}" for b in ("B0", "B1", "B2", "B1_pos", "B2_gain_oracle") for s in SEEDS),
        *legacy,
    ]
    condition_models = [
        *baselines,
        *(f"{c}_s{s}" for c in ("C0", "C1_on_C0_head", "C1", "C2") for s in SEEDS),
    ]
    small = checked_predictions(raw, small_dir / "predictions.parquet", small_models, "prior_feedback")
    conditions = checked_predictions(raw, cd / "predictions.parquet", condition_models, "prior_physical")
    small = small.loc[small.split.eq("dev")].reset_index(drop=True)
    masks, run_coverage = coverage(raw)
    conditions = conditions.loc[conditions.split.eq("dev")].merge(masks, on=KEY, validate="one_to_one")
    tables = [
        verify_csv(small, small_models, small_dir / "scores.csv", store_events=True),
        verify_csv(conditions, condition_models, cd / "all_oracle_mode_scores.csv"),
    ]
    for gate in ("requested_feedback", "permission_hold"):
        tables.append(
            verify_csv(
                conditions.loc[conditions[gate]],
                condition_models,
                cd / "predicted_mode_action_scores.csv",
                gate,
            )
        )
    wrong_signs = []
    for model in [f"B2_s{s}" for s in SEEDS]:
        for uid, group in small.groupby("run_uid", sort=False):
            bad = group.loc[
                direction(group.actual.to_numpy()) * direction(group[model].to_numpy()) < 0
            ].copy()
            if not bad.empty:
                row = bad.loc[bad.actual.abs().idxmax()]
                wrong_signs.append(
                    {
                        "model": model,
                        "run_uid": uid,
                        "n_opposite_active": len(bad),
                        "tick_id": int(row.tick_id),
                        "frame_index": int(row.frame_index),
                        "stage": row.stage,
                        "largest_opposed_teacher_delta_deg": float(row.actual),
                        "prediction_deg": float(row[model]),
                        "force_N": float(row.force_N),
                    }
                )
    source_paths = [
        small_dir / "predictions.parquet",
        small_dir / "scores.csv",
        cd / "predictions.parquet",
        cd / "all_oracle_mode_scores.csv",
        cd / "predicted_mode_action_scores.csv",
        cd / "permission_events.csv",
        cd / "coverage_by_run.csv",
        OUT / "semantics/conditions.parquet",
    ]
    result = {
        "contract_version": contract["version"],
        "contract_sha256": sha256_file(OUT / "DATA_CONTRACT.json"),
        "basis": "Control receipt and frame identity read anew from 10 original runs; numerical predictions are saved model outputs. No training-score helper imported. Owner coverage independently derived from archived replay reset/release boundaries, without resimulating devices.",
        "per_seed": list(SEEDS),
        "direction_deadband_deg": DEADBAND,
        "saved_frames": len(raw),
        "development_feedback_labels": len(small),
        "sources_sha256": {p.relative_to(OUT).as_posix(): sha256_file(p) for p in source_paths},
        "coverage": run_coverage,
        "scores": tables,
        "largest_opposed_label_by_seed_and_recording": wrong_signs,
        "frozen_gru_reloads": verify_legacy(legacy, small, contract, runs_dir),
    }
    (DATA / "independent_scores.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "verified_group_model_rows": sum(t["verified_group_model_rows"] for t in tables),
                "checked_metrics_max_difference": max(
                    max(t["max_abs_difference_by_metric"].values()) for t in tables
                ),
                "wrong_signs": wrong_signs,
                "legacy_max": max(
                    item["independent_reload_max_delta_deg"] for item in result["frozen_gru_reloads"].values()
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-runs", type=Path, default=Path("C:/Users/BEAR/work/force-vla/runs"))
    main(parser.parse_args().historical_runs)
