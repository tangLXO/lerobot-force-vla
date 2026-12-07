"""Per-recording and paired-language diagnostics on the two repeatedly used development runs."""

import json
import re
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from stage7_semantic_experiment.assets import INDEX, OLD, STAGE4, TOP, programs, read_json, save_json
from stage7_semantic_experiment.training import control_intent_labels, labels, source_features, target_for

from lerobot.policies.pi0.grounded_task import OBJECTS, ROLES
from lerobot.policies.pi0.stage7_semantics import parse_bound_force


def count_events(indicator):
    indicator = np.asarray(indicator, dtype=bool)
    return int(np.count_nonzero(indicator & ~np.r_[False, indicator[:-1]]))


def source_clock_offset(tb, frame, anchor):
    if frame is None or anchor is None:
        return None
    return float((tb[frame] - tb[anchor]) / 1e6)


def event_scores(ep, a, predictions):
    t = ep.ticks
    frame = t.frame_index.to_numpy()
    anchor = t.decision_anchor_ns.to_numpy()
    on, off = int(a["teacher_hold_on"]), int(a["teacher_effective_open"])
    air_from, air_to = int(a["air_start"]), int(a["air_stop_exclusive"])
    support = int(a["stable_start"]) if a["stable_start"] else None
    stop = int(a["stable_stop_exclusive"]) if support is not None else None
    grant = predictions.p_grasp.to_numpy() >= 0.5
    release = predictions.p_release.to_numpy() >= 0.5
    mode = predictions.p_feedback_intent.to_numpy() >= 0.5
    valid = predictions.mode_valid.to_numpy()
    pre = (frame >= on - 50) & (frame < on) & valid
    air = (frame >= air_from) & (frame < air_to) & valid
    onsets = frame[(frame < on) & grant & valid]
    release_hits = frame[(frame > on) & release & valid]
    rel = int(release_hits[0]) if len(release_hits) else None
    y = control_intent_labels(a, len(frame))[:, 0]
    out = {
        "run_uid": ep.run_uid,
        "split": ep.split,
        "frames": len(frame),
        "source_valid": int(valid.sum()),
        "late_pre_grants": int((grant & pre).sum()),
        "late_pre_frames": int(pre.sum()),
        "first_any_grant_frame": int(onsets[0]) if len(onsets) else None,
        "first_any_grant_lead_ms": source_clock_offset(anchor, on, int(onsets[0])) if len(onsets) else None,
        "grant_before_weak_window_ungraded": int((grant & valid & (frame < on - 50)).sum()),
        "post_release_grant_events": count_events(grant & valid & (frame >= off)),
        "post_release_grant_frames": int((grant & valid & (frame >= off)).sum()),
        "air_false_release_events": count_events(release & air),
        "air_false_release_frames": int((release & air).sum()),
        "air_frames": int(air.sum()),
        "first_release_after_contact": rel,
        "released_since_contact": rel is not None,
        "support_start": support,
        "first_release_minus_support_ms": source_clock_offset(anchor, rel, support),
        "first_release_minus_teacher_exit_ms": source_clock_offset(anchor, rel, off),
        "teacher_exit_frame": off,
        "weak_grasp_teacher_contact_frame": on,
        "mode_feedback_true_positive": int((valid & (y == 1) & mode).sum()),
        "mode_feedback_label_frames": int((valid & (y == 1)).sum()),
        "mode_follow_true_negative": int((valid & (y == 0) & ~mode).sum()),
        "mode_follow_label_frames": int((valid & (y == 0)).sum()),
        "mode_unexpected_follow_events_air": count_events(air & ~mode),
        "mode_unexpected_follow_frames_air": int((air & ~mode).sum()),
    }
    strict = int(a["leader_final_open_stroke"])
    for key, end in (("support_before_teacher_exit", stop), ("support_before_hand_open", strict)):
        eligible = (
            (frame >= support) & (frame < end) & valid
            if support is not None
            else np.zeros(len(frame), dtype=bool)
        )
        out[f"{key}_frames"] = int(eligible.sum())
        out[f"{key}_release_frames"] = int((eligible & release).sum())
    return out


def language_bank(language, bank):
    parts = [
        language(tokens.float(), mask)
        for tokens, mask in zip(bank["tokens"].split(32), bank["mask"].split(32), strict=True)
    ]
    force, z, roles = (torch.cat(items).numpy() for items in zip(*parts, strict=True))
    roles = torch.from_numpy(roles).softmax(-1).numpy()
    return {task: (force[i], z[i], roles[i]) for i, task in enumerate(bank["sentences"])}


def action_probes(out, sources, predictions, index):
    records = []
    for ep, _, _, _, obj_prob in sources:
        if ep.split != "dev":
            continue
        frame = int(np.flatnonzero(ep.ticks.valid_feedback_label.to_numpy())[9])
        obj = int(obj_prob[frame].argmax())
        expected_object = int(index[ep.run_uid]["object_id"] == "small_plush_toy")
        if len(re.findall(r"\b5(?=\s*N\b)", ep.task)) != 1:
            raise ValueError("Expected one recorded 5 N development instruction")
        for requested in (3, 4, 5, 6):
            text = re.sub(r"\b5(?=\s*N\b)", str(requested), ep.task)
            force, z, roles = predictions[text]
            records.append(
                {
                    "run_uid": ep.run_uid,
                    "frame_index": frame,
                    "source_ns": int(ep.ticks.decision_anchor_ns.iloc[frame]),
                    "probe_target_N": requested,
                    "instruction": text,
                    "template": "recorded_sentence_change_only_number",
                    "predicted_object": OBJECTS[obj],
                    "same_object": obj == expected_object,
                    "predicted_role": ROLES[int(roles[obj].argmax())],
                    "condition_valid": np.isfinite(force[obj]) and force[obj] >= 0,
                    "c1_force_N": float(force[obj]),
                    **{f"z{i}": float(v) for i, v in enumerate(z[obj])},
                }
            )
    pd.DataFrame(records).to_parquet(out / "action_probes.parquet", index=False)


def counterfactuals(sources, predictions, mode, index):
    train, dev = programs()
    fitted_texts = {p["text"] for p in train}
    rows = []
    for ep, ann, features, valid, obj_prob in sources:
        if ep.split != "dev":
            continue
        obj_truth = int(index[ep.run_uid]["object_id"] == "small_plush_toy")
        scenes = (
            ("approach", int(ann["teacher_hold_on"]) - 10),
            ("air", (int(ann["air_start"]) + int(ann["air_stop_exclusive"])) // 2),
            ("supported", int(ann["stable_start"])),
        )
        for phase, f in scenes:
            if not valid[f]:
                raise ValueError("A counterfactual source is unavailable")
            obj = int(obj_prob[f].argmax())
            p_obs = mode(features[[f]]).sigmoid().flatten().tolist()
            for p in dev:
                sentence = p["text"]
                true_force = target_for(p)[obj_truth]
                raw, z, roles = predictions[sentence]
                probabilities = roles[obj]
                chosen = ROLES[int(probabilities.argmax())]
                active = chosen in {"transfer", "hold"}
                rule = parse_bound_force(sentence, obj)
                rows.append(
                    {
                        "run_uid": ep.run_uid,
                        "frame_index": f,
                        "true_object_for_scoring": OBJECTS[obj_truth],
                        "observed_object": OBJECTS[obj],
                        "phase": phase,
                        "group": p["group"],
                        "instruction": sentence,
                        "same_string_in_training": sentence in fitted_texts,
                        "expected_N": true_force,
                        "expected_role": p["roles"][obj_truth],
                        "predicted_role": chosen,
                        "rule_N": rule,
                        "predicted_N": float(raw[obj]),
                        "active_N": float(raw[obj]) if active else None,
                        "p_grasp": p_obs[0]
                        * (probabilities[ROLES.index("transfer")] + probabilities[ROLES.index("hold")]),
                        "p_release": p_obs[1] * probabilities[ROLES.index("transfer")],
                        **{f"z{i}": v for i, v in enumerate(z[obj])},
                    }
                )
    return pd.DataFrame(rows)


def curves(out):
    from matplotlib import pyplot as plt

    table = pd.read_csv(out / "curves.csv")
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.7), constrained_layout=True)
    for ax, (name, title) in zip(
        axes,
        (
            ("language", "Task readout"),
            ("permissions", "Pre-grasp and release"),
            ("control_mode", "Follow and feedback"),
        ),
        strict=True,
    ):
        a = table[table.model == name]
        ax.plot(a.step, a.loss, lw=1, color="#274d72")
        ax.set(title=title, xlabel="Optimizer update", ylabel="Training loss")
        ax.grid(alpha=0.2)
    fig.savefig(out / "training_curves.png", dpi=150)
    plt.close(fig)


def verify_causality(sources, index):
    camera_count = 0
    arrival_margin = []
    changed_after = {}
    for ep, ann, features, valid, _ in sources:
        info = index[ep.run_uid]
        stream = TOP / info["root"] / "teacher" / ep.episode_uid / "frames.jsonl"
        anchors = ep.ticks.decision_anchor_ns.to_numpy()
        with stream.open(encoding="utf-8") as rows:
            for anchor, line in zip(anchors, rows, strict=True):
                row = json.loads(line)
                if row["decision_anchor_ns"] != anchor or set(row["cameras"]) != {"front", "wrist"}:
                    raise ValueError("Camera references do not belong to their source observation")
                for camera in row["cameras"].values():
                    margin = min(anchor - camera["timestamp_ns"], anchor - camera["arrival_timestamp_ns"])
                    if margin < 0:
                        raise ValueError("Camera measurement or publication was in the future")
                    arrival_margin.append(int(margin))
                    camera_count += 1
        if ep.split != "dev":
            continue
        nuisance = ep.ticks.assign(
            target_N=900.0,
            teacher_active=False,
            feedback_stage="intervened",
            q_sent_deg=444.0,
            q_prev_sent_deg=-333.0,
            delta_close_deg=99.0,
            gain_id="swapped",
        )
        changed, ok = source_features(replace(ep, ticks=nuisance), features[:, :48])
        torch.testing.assert_close(changed, features, rtol=0, atol=0)
        np.testing.assert_array_equal(ok, valid)
        f = int(ann["teacher_hold_on"]) - 10
        raw = ep.native.copy()
        future = (raw.arrival_timestamp_ns > anchors[f]) | (raw.timestamp_ns > anchors[f])
        raw.loc[future, ["force_left_N", "force_right_N"]] += 34.0
        future_ticks = ep.ticks.copy()
        future_ticks.loc[
            future_ticks.frame_index > f, ["q_measured_deg", "force_left_N", "force_right_N"]
        ] += 27.0
        changed, changed_valid = source_features(
            replace(ep, native=raw, ticks=future_ticks), features[:, :48]
        )
        torch.testing.assert_close(changed[: f + 1], features[: f + 1], rtol=0, atol=0)
        np.testing.assert_array_equal(changed_valid[: f + 1], valid[: f + 1])
        n = int((changed[f + 1 :] != features[f + 1 :]).any(1).sum())
        if n == 0:
            raise AssertionError("Future perturbation made no change in its own future period")
        changed_after[ep.run_uid] = {
            "last_invariant_frame": f,
            "changed_subsequent_frames": n,
            "teacher_label_intervention_exact_all_frames": len(anchors),
        }
    return {
        "causal_camera_pairs_checked": camera_count,
        "minimum_camera_measurement_and_arrival_margin_ns": min(arrival_margin),
        "future_and_teacher_label_interventions": changed_after,
    }


def run_scores(out, sources, bank, language, mode, conditions):
    index = {i["run_uid"]: i for i in read_json(INDEX)["episodes"]}
    by_sentence = language_bank(language, bank)
    action_probes(out, sources, by_sentence, index)
    rows, stages = [], []
    for ep, a, _, _, _ in sources:
        c = conditions[conditions.run_uid == ep.run_uid]
        events = event_scores(ep, a, c)
        events["recorded_force_N"] = index[ep.run_uid]["target_N"]
        events["all_frame_force_MAE_N"] = float((c.c1_force_N - events["recorded_force_N"]).abs().mean())
        active = (c.frame_index >= int(a["teacher_hold_on"]) - 50) & (
            c.frame_index < int(a["teacher_effective_open"])
        )
        truth_object = OBJECTS[int(index[ep.run_uid]["object_id"] == "small_plush_toy")]
        events["active_visual_object_correct_frames"] = int(
            (active & (c.predicted_object == truth_object)).sum()
        )
        events["active_frames"] = int(active.sum())
        events["active_force_MAE_N"] = float(
            (c.loc[active, "c1_force_N"] - events["recorded_force_N"]).abs().mean()
        )
        y = labels(a, len(c))
        for j, name in enumerate(("grasp", "release")):
            for true_label in (-1, 0, 1):
                span = (y[:, j] == true_label) & c.mode_valid.to_numpy()
                stages.append(
                    {
                        "run_uid": ep.run_uid,
                        "split": ep.split,
                        "channel": name,
                        "label": true_label,
                        "frames": int(span.sum()),
                        "frames_above_threshold": int(np.sum(span & (c[f"p_{name}"].to_numpy() >= 0.5))),
                    }
                )
        rows.append(events)
    pd.DataFrame(rows).to_csv(out / "per_recording.csv", index=False)
    pd.DataFrame(stages).to_csv(out / "permission_confusion.csv", index=False)
    challenges = counterfactuals(sources, by_sentence, mode, index)
    challenges.to_parquet(out / "counterfactuals.parquet", index=False)
    grouped = []
    for group, r in challenges.loc[challenges.phase.eq("approach")].groupby("group", sort=False):
        known = r.loc[r.expected_N.notna()]
        with_rule = known.loc[known.rule_N.notna()]
        grouped.append(
            {
                "group": group,
                "whole_instructions": r.instruction.nunique(),
                "eligible_object_sentence_pairs": len(known),
                "role_correct_all_pairs": int((r.predicted_role == r.expected_role).sum()),
                "role_pairs": len(r),
                "bound_force_MAE_N": float((known.predicted_N - known.expected_N).abs().mean())
                if len(known)
                else None,
                "within_0_5_N": int(((known.predicted_N - known.expected_N).abs() <= 0.5).sum()),
                "rule_exact": int(((with_rule.rule_N - with_rule.expected_N).abs() < 1e-6).sum()),
                "rule_covered": len(with_rule),
            }
        )
    pd.DataFrame(grouped).to_csv(out / "language_groups.csv", index=False)
    paired = []
    for (group, prompt), rows in challenges[challenges.phase.eq("approach")].groupby(
        ["group", "instruction"]
    ):
        if len(rows) != 2 or rows.expected_N.isna().any():
            continue
        truth = rows.expected_N.to_numpy()
        pred = rows.predicted_N.to_numpy()
        paired.append(
            {
                "group": group,
                "instruction": prompt,
                "both_within_0_5_N": bool((abs(truth - pred) <= 0.5).all()),
                "both_rule_exact": bool((truth == rows.rule_N.to_numpy()).all()),
                "correct_between_object_direction": bool((truth[1] - truth[0]) * (pred[1] - pred[0]) > 0),
            }
        )
    pd.DataFrame(paired).to_csv(out / "paired_binding.csv", index=False)
    save_json(out / "causality.json", verify_causality(sources, index))
    # Run-level observations, repeated prompts and two legacy heads remain distinct denominators.
    legacy3 = pd.read_csv(OLD / "force_challenges.csv")
    legacy4 = read_json(STAGE4 / "local_context/fresh_commands.json")
    src = read_json(STAGE4 / "local_context/paired_commands.json")["rows"]

    def count_bound(items, key):
        labeled = [v for v in items if v["expected_bound_N"] is not None]
        return {
            "correct": sum(v[key]["bound_force_N"] == v["expected_bound_N"] for v in labeled),
            "labeled": len(labeled),
        }

    save_json(
        out / "verify.json",
        {
            "weight_reload_exact_all_source_rows": len(conditions),
            "train_source_frames": int(conditions.split.eq("train").sum()),
            "development_source_frames": int(conditions.split.eq("dev").sum()),
            "valid_conditions": int(conditions.condition_valid.sum()),
            "valid_mode": int(conditions.mode_valid.sum()),
            "threshold": 0.5,
            "old_direct_numeric_rows": len(legacy3),
            "old_stage4_fresh": count_bound(legacy4, "prediction"),
            "old_stage4_original": count_bound(src, "new"),
            "counterfactual_rows": len(challenges),
            "mode_control": "weak operation-intent labels exclude pure reset and uncertain set-down; positive pre-authorization and local contact are distinct",
        },
    )
    curves(out)
