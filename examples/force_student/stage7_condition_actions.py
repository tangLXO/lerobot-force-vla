"""Compare oracle, explicit and latent task conditions with a matched local action head."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stage7_small_brain import SEEDS, grouped_scores, write_json

from lerobot.force_control.async_plan import AsyncExecution, Attempt, Decision, Observation
from lerobot.force_student.pilot_data import causal_inputs, load_pilot_data, sha256_file
from lerobot.force_student.pilot_experiment import (
    CONDITION_LOCAL_COLUMNS,
    action_table,
    conditional_input,
    fit_action_mlp,
    load_action_mlp,
    local_feedback_features,
    predict_feedback_action,
)
from lerobot.force_student.task_condition import TASK_LATENT_WIDTH, TaskCondition, TaskIntent

Z = [f"z{i}" for i in range(TASK_LATENT_WIDTH)]
LOCAL = list(CONDITION_LOCAL_COLUMNS)
KEYS = ["run_uid", "frame_index"]


def design(rows, kind):
    if kind == "C2":
        return conditional_input(rows, latent=rows[Z].to_numpy())
    target = {"C0": "task_force", "C1": "c1_force_N"}[kind]
    return conditional_input(rows, target_N=rows[target].to_numpy())


def permission_coverage(ep, predictions):
    """Consume the existing permission state machine with zero transport delay and fixed measured inputs."""
    d = ep.ticks.merge(predictions, on=KEYS, how="left", validate="one_to_one", suffixes=("", "_pred"))
    if not np.array_equal(d.source_ns, d.decision_anchor_ns):
        raise ValueError("Causal semantic source differs from the recorded control observation")
    attempt = Attempt("pilot:" + ep.run_uid, 1, ep.episode_uid, 0, ep.ticks.object_id.iat[0])
    owner = AsyncExecution(attempt, grant_age_ns=200_000_000, release_age_ns=200_000_000)
    phases, contact_seen, reset_frame, release_frame = [], False, None, None
    for row in d.itertuples(index=False):
        frame, now = int(row.frame_index), int(row.source_ns)
        arm = tuple(getattr(row, f"arm_{j}_deg") for j in range(6))
        if owner.phase != "closed":
            owner.observe(Observation(attempt, frame, now, arm), now)
            if row.mode_valid:
                if row.p_grasp >= 0.5:
                    owner.offer_decision(Decision(attempt, frame, "grasp", True), now)
                owner.offer_decision(Decision(attempt, frame, "release", bool(row.p_release >= 0.5)), now)
            if (
                not contact_seen
                and row.current_force_valid
                and row.force_mean_N >= row.contact_force_threshold_N
            ):
                contact_seen = True
                if owner.contact(now, edge_ns=int(row.force_timestamp_ns)):
                    reset_frame = frame
                    # Assumption confined to the recorded-input software check, with no command sent.
                    owner.reset_result(submitted=True)
                    phases.append("reset")
                    continue
            if owner.take_release(now):
                release_frame = frame
        phases.append(owner.phase)
    frame_meta = d[["run_uid", "frame_index", "split", "object_id", "valid_feedback_label"]].copy()
    frame_meta["permission_phase"] = phases
    frame_meta["permission_hold"] = frame_meta.permission_phase.eq("hold")
    if "requested_mode" in d:
        frame_meta["requested_mode"] = d.requested_mode
        frame_meta["requested_feedback"] = d.requested_mode.eq("force_feedback") & d.mode_valid
    return frame_meta, {
        "run_uid": ep.run_uid,
        "split": ep.split,
        "object": d.object_id.iat[0],
        "reset_frame": reset_frame,
        "release_frame": release_frame,
    }


def run(repo, out, *, reuse=False):
    out.mkdir(exist_ok=True, parents=True)
    weights = out / "weights"
    weights.mkdir(exist_ok=True)
    sem = out.parent / "semantics"
    conditions = pd.read_parquet(sem / "conditions.parquet")
    episodes = load_pilot_data(repo)
    table = action_table(episodes, boundary="observation")
    df = table.merge(
        conditions[[*KEYS, "source_ns", "condition_valid", "c1_force_N", *Z]],
        on=KEYS,
        how="left",
        validate="one_to_one",
    )
    if not np.array_equal(df.source_ns, df.decision_anchor_ns) or not df.condition_valid.all():
        raise ValueError(
            "A matched action comparison needs a valid common observation in all three conditions"
        )
    all_phases, traces = zip(
        *(permission_coverage(ep, conditions.loc[conditions.run_uid.eq(ep.run_uid)]) for ep in episodes),
        strict=True,
    )
    full = pd.concat(all_phases, ignore_index=True)
    full.to_parquet(out / "mode_coverage.parquet", index=False)
    df = df.merge(
        full.drop(columns=["split", "object_id", "valid_feedback_label"]), on=KEYS, validate="one_to_one"
    )
    y = df.delta_close_deg.to_numpy()
    train = df.split.eq("train").to_numpy()
    no_oracle = df.drop(
        columns=[
            "task_force",
            "force_target_effective_N",
            "force_target_requested_N",
            "target_N",
            "mode_feedback",
            "teacher_active",
            "feedback_stage",
            "phase_after",
            "stage",
            "object_id",
            "delta_close_deg",
        ]
    )
    for kind in ("C1", "C2"):
        np.testing.assert_array_equal(design(df, kind), design(no_oracle, kind))
    probe_file = sem / "action_probes.parquet"
    probes = (
        pd.read_parquet(probe_file).merge(table[[*KEYS, *LOCAL]], on=KEYS, validate="many_to_one")
        if probe_file.exists()
        else None
    )
    curves, reloads = [], []
    predictions = {"zero": np.zeros(len(df)), "persist_previous_delta": df.prev_delta_close.to_numpy()}
    for kind in ("C0", "C1", "C2"):
        x = design(df, kind)
        for seed in SEEDS:
            name = f"{kind}_s{seed}"
            path = weights / (name + ".pt")
            if reuse:
                fit = load_action_mlp(path)
            else:
                fit = fit_action_mlp(x, y, train, seed=seed)
                fit.save(path)
            reloaded = load_action_mlp(path)
            pred = reloaded.predict(x)
            np.testing.assert_array_equal(fit.predict(x), pred)
            predictions[name] = pred
            if kind == "C0":
                predictions[f"C1_on_C0_head_s{seed}"] = reloaded.predict(design(df, "C1"))
                if probes is not None:
                    probes[name + "_delta_deg"] = reloaded.predict(
                        design(probes.assign(task_force=probes.probe_target_N), "C0")
                    )
                    probes[f"C1_on_C0_head_s{seed}_delta_deg"] = reloaded.predict(design(probes, "C1"))
            elif probes is not None:
                probes[name + "_delta_deg"] = reloaded.predict(design(probes, kind))
            curves.extend({"model": name, **pt} for pt in fit.curve)
            reloads.append(
                {
                    "model": name,
                    "sha256": sha256_file(path),
                    "reload_max_deg": 0.0,
                    "parameters": sum(p.numel() for p in fit.model.parameters()),
                }
            )
    if probes is not None:
        probes.drop(columns=LOCAL).to_csv(out / "counterfactual_actions.csv", index=False)
    stage_scores = grouped_scores(df, predictions)
    stage_scores.to_csv(out / "all_oracle_mode_scores.csv", index=False)
    coverage, paired = [], []
    for uid, rows in full.groupby("run_uid", sort=False):
        feedback = rows.valid_feedback_label
        modes = ["permission_hold"] + (["requested_feedback"] if "requested_feedback" in full else [])
        for field in modes:
            selected = rows[field]
            coverage.append(
                {
                    "run_uid": uid,
                    "object_id": rows.object_id.iat[0],
                    "split": rows.split.iat[0],
                    "gate": field,
                    "true_feedback": int(feedback.sum()),
                    "offered_on_feedback": int((selected & feedback).sum()),
                    "missed_feedback": int((~selected & feedback).sum()),
                    "offered_outside_teacher_feedback": int((selected & ~feedback).sum()),
                    "total_frames": len(rows),
                }
            )
    for field in ["permission_hold", "requested_feedback"]:
        if field not in df:
            continue
        picked = df[field].to_numpy()
        if picked.any():
            sub = df.loc[picked].reset_index(drop=True)
            scores = grouped_scores(sub, {k: v[picked] for k, v in predictions.items()})
            paired.append(scores.assign(gate=field))
    if paired:
        pd.concat(paired, ignore_index=True).to_csv(out / "predicted_mode_action_scores.csv", index=False)
    pd.DataFrame(coverage).to_csv(out / "coverage_by_run.csv", index=False)
    pd.DataFrame(list(traces)).to_csv(out / "permission_events.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "training_curves.csv", index=False)
    df[
        [
            *KEYS,
            "source_ns",
            "split",
            "object_id",
            "stage",
            "event_id",
            "delta_close_deg",
            "permission_hold",
            *(["requested_feedback"] if "requested_feedback" in df else []),
        ]
    ].assign(**predictions).to_parquet(out / "predictions.parquet", index=False)
    actual_examples = []
    for _, subset in df[df.split.eq("dev")].groupby("run_uid"):
        row = subset.iloc[9]
        ep = next(ep for ep in episodes if ep.run_uid == row.run_uid)
        frame = int(row.frame_index)
        hist = causal_inputs(ep, 100, boundary="observation")
        sensor_columns = [
            "close_sign",
            "force_left_N",
            "force_right_N",
            "current_force_valid",
            "q_measured_deg",
            "current_position_valid",
            "q_prev_sent_deg",
            "dt_control_s",
        ]
        local = local_feedback_features(
            ep.ticks.iloc[[frame]][sensor_columns],
            [ep.ticks.decision_anchor_ns.iat[frame - 1]],
            {key: value[frame : frame + 1] for key, value in hist.items()},
        )
        np.testing.assert_array_equal(local[LOCAL].to_numpy(), subset.loc[[row.name], LOCAL].to_numpy())
        source = conditions.loc[
            conditions.run_uid.eq(row.run_uid) & conditions.frame_index.eq(row.frame_index)
        ].iloc[0]
        attempt = Attempt("pilot:" + row.run_uid, 1, row.episode_uid, 0, row.object_id)
        for kind in ("C1", "C2"):
            task = (
                TaskCondition("C1", float(source.c1_force_N))
                if kind == "C1"
                else TaskCondition("C2", latent=tuple(source[Z].astype(float)))
            )
            mode = source.get("requested_mode", None)
            intent = TaskIntent(
                attempt,
                int(row.frame_index),
                int(row.source_ns),
                source.producer,
                task,
                mode,
                float(source.p_grasp),
                float(source.p_release),
            )
            payload = intent.to_payload()
            assert TaskIntent.from_payload(json.loads(json.dumps(payload))) == intent
            action = predict_feedback_action(
                load_action_mlp(weights / f"{kind}_s42.pt"), local, intent.condition
            )
            if abs(action.delta_close_deg - predictions[kind + "_s42"][row.name]) > 2e-6:
                raise ValueError("Single-decision inference differs from the batch evaluation")
            actual_examples.append(
                {
                    "intent": payload,
                    "local_model": f"{kind}_s42",
                    "run_uid": row.run_uid,
                    "current_measured_deg": row.q_measured_deg,
                    "previous_submitted_deg": row.q_prev_sent_deg,
                    "close_sign": int(row.close_sign),
                    "predicted_delta_close_deg": action.delta_close_deg,
                    "predicted_candidate_deg": action.absolute_target(row.q_prev_sent_deg, row.close_sign),
                }
            )
    write_json(out / "interface_examples.json", actual_examples)
    write_json(
        out / "protocol.json",
        {
            "local_columns": LOCAL,
            "task_slots": TASK_LATENT_WIDTH,
            "seeds": SEEDS,
            "normalization": "train only",
            "contract_sha256": sha256_file(out.parent / "DATA_CONTRACT.json"),
            "conditions_sha256": sha256_file(sem / "conditions.parquet"),
            "budget_per_head": "500 AdamW steps, batch 128, lr 3e-4",
            "history": "100 ms, observation clock boundary only; previous movement from past receipts without Teacher mode",
            "mode_readout": "activity of predicted source mode and existing two-permission AsyncExecution scored separately",
            "permission_assumptions": "recorded local force crossing, immediate delivery, 200 ms TTL, hypothetical successful reset",
            "C0": "true numerical scalar; condition-only score on all Teacher corrections",
            "C1": "same predicted explicit scalar in training and inference",
            "C2": "only raw eight-vector; no numerical oracle",
            "truth_removal_check": "C1 and C2 model input arrays identical with 11 oracle/label columns deleted",
            "artifacts": reloads,
            "n_train": int(train.sum()),
            "n_dev": int((~train).sum()),
        },
    )
    print("Matched conditions", len(df), "recorded actions,", len(full), "permission decisions.", flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args.add_argument("--out", type=Path)
    args.add_argument("--reuse-weights", action="store_true")
    options = args.parse_args()
    torch.set_num_threads(1)
    run(
        options.repo,
        options.out or options.repo / "outputs/b601_algorithm_stage7/condition_actions",
        reuse=options.reuse_weights,
    )
