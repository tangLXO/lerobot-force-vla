"""Compare observation-time readouts to archived PI0 predictions on the same held runs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def crossing(mask, frames):
    hit = np.flatnonzero(mask)
    return int(frames[hit[0]]) if len(hit) else None


def score(path):
    runs = path.parent if (path / "provenance.json").is_file() else path.parents[1]
    annotations = read_rows(runs / "pi0-b601-history-learning-20261201/annotations.csv")
    predictions = read_rows(path / "held_predictions.csv")
    intervention = json.loads((runs / "b601-role-validation-20261201/history_intervention.json").read_text())
    matches = [
        (r["source"], r["donor"])
        for r in intervention["rows"]
        if r["arm"] == "B" and r["source_phase"] == "air"
    ]
    result = {}
    for a in annotations:
        if a["split"] != "held_out":
            continue
        rows = [r for r in predictions if r["run_uid"] == a["run_uid"]]
        frames = np.array([int(r["frame_index"]) for r in rows])
        np.testing.assert_array_equal(frames, np.arange(int(a["frames"])))
        ns = np.array([int(r["source_observation_ns"]) for r in rows], dtype=np.int64)
        assert (np.diff(ns) > 0).all()
        source = runs.parent / "data/b601_demos" / a["root"] / "teacher" / a["episode_uid"] / "frames.jsonl"
        with source.open(encoding="utf-8") as stream:
            teacher_anchors = [json.loads(line)["decision_anchor_ns"] for line in stream]
        np.testing.assert_array_equal(ns, teacher_anchors)
        on, off, air_lo, air_hi, stable, master = (
            int(a[k])
            for k in (
                "teacher_hold_on",
                "teacher_effective_open",
                "air_start",
                "air_stop_exclusive",
                "stable_start",
                "leader_final_open_stroke",
            )
        )
        with np.load(runs / f"pi0-b601-release-sampling-20261201/mode_{a['run']}.npz") as old:
            old_p = old["probabilities"][1]
        conditions = {
            "original_current_mode": (old_p[:, 0], 1 - old_p[:, 0]),
            **{
                k: (
                    np.array([float(r[f"{k}_grasp_authorization_probability"]) for r in rows]),
                    np.array([float(r[f"{k}_release_permission_probability"]) for r in rows]),
                )
                for k in ("current", "history")
            },
        }
        out = {}
        for key, (grasp, release) in conditions.items():
            strict = (frames >= stable) & (frames < master)
            air = (frames >= air_lo) & (frames < air_hi)
            first_grasp = crossing(grasp[:on] >= 0.5, frames[:on])
            last_grasp = np.flatnonzero(grasp[:on] >= 0.5)
            last_grasp = int(last_grasp[-1]) if len(last_grasp) else None
            if key == "original_current_mode":
                # Old mode can only exit after it has itself entered HOLD.
                entered = crossing(grasp >= 0.5, frames)
                eligible = frames > entered if entered is not None else np.zeros(len(rows), bool)
            else:
                eligible = frames > on  # positive control: teacher's actual contact reset
            first_release = crossing(
                eligible & (release > 0.5 if key == "original_current_mode" else release >= 0.5), frames
            )
            out[key] = {
                "grasp_first_frame": first_grasp,
                "grasp_last_frame_before_contact": last_grasp,
                "last_grasp_lead_ms": None if last_grasp is None else float((ns[on] - ns[last_grasp]) / 1e6),
                "grasp_after_demonstrated_release": int((grasp[off:] >= 0.5).sum()),
                "both_permissions_high": int(((grasp >= 0.5) & (release >= 0.5)).sum()),
                "source_side_release_fraction_counts": [
                    int((release[on + 1 : air_lo] >= 0.5).sum()),
                    air_lo - on - 1,
                ],
                "air_release_fraction_counts": [int((release[air] >= 0.5).sum()), int(air.sum())],
                "strict_support_release_fraction_counts": [
                    int((release[strict] >= 0.5).sum()),
                    int(strict.sum()),
                ],
                "support_release_fraction_counts": [int((release[stable:off] >= 0.5).sum()), off - stable],
                "first_release_frame": first_release,
                "first_release_relative_to_stable_ms": None
                if first_release is None
                else float((ns[first_release] - ns[stable]) / 1e6),
                "first_release_relative_to_teacher_ms": None
                if first_release is None
                else float((ns[first_release] - ns[off]) / 1e6),
            }
            if a["run_uid"] == intervention["run_uid"]:
                out[key]["force_matched_pairs"] = [
                    {
                        "air": f,
                        "stable": s,
                        "p_release_air": float(release[f]),
                        "p_release_stable": float(release[s]),
                    }
                    for f, s in matches
                ]
        result[a["run"]] = out
        if a["run_uid"] == intervention["run_uid"]:
            feature_dir = path if (path / "provenance.json").is_file() else path.parent
            tensors = torch.load(feature_dir / f"features_{a['run']}.pt", weights_only=True)
            head = load_file(path / "history_permissions.safetensors")
            history = tensors["history"]
            obs = torch.cat([tensors["current"], history], dim=1)
            scaled = (obs - head["center"]) / head["scale"]
            logits = (scaled @ head["release.weight"].T + head["release.bias"]).flatten()
            np.testing.assert_allclose(logits.sigmoid().numpy(), conditions["history"][1], atol=1e-5)
            pairs = out["history"]["force_matched_pairs"]
            for pair in pairs:
                for src, donor in [("air", "stable"), ("stable", "air")]:
                    i, j = pair[src], pair[donor]
                    delta = (history[j] - history[i]) / head["scale"][-history.shape[1] :]
                    changed = logits[i] + (delta * head["release.weight"][0, -history.shape[1] :]).sum()
                    pair[f"p_{src}_release_full_history_from_{donor}"] = float(changed.sigmoid())
    for prompts in (path / "force_challenges.csv", path / "numeric_attention/force_challenges.csv"):
        if not prompts.is_file():
            continue
        rows = read_rows(prompts)
        training = [r for r in rows if r["group"] == "recorded" and int(r["text_seen_in_training"])]
        force_levels = {float(r["target_N"]) for r in training}
        constant = float(np.mean([float(r["target_N"]) for r in training]))
        groups = {
            "unique_recorded_train_prompts": training,
            "new_object_known_number": [
                r
                for r in rows
                if r["group"] == "fixed_scene_swap"
                and not int(r["text_seen_in_training"])
                and float(r["target_N"]) in force_levels
            ],
            "novel_number": [
                r
                for r in rows
                if r["group"] == "fixed_scene_swap" and float(r["target_N"]) not in force_levels
            ],
            "two_object_binding": [r for r in rows if r["group"] == "binding_two_objects"],
        }
        stats = {"train_mean_N": constant, "groups": {}}
        for name, cases in groups.items():
            label = np.array([float(r["target_N"]) for r in cases])
            output = np.array([float(r["model_force_N"]) for r in cases])
            stats["groups"][name] = {
                "utterances": len(cases),
                "mae_N": float(np.mean(abs(output - label))),
                "constant_mae_N": float(np.mean(abs(constant - label))),
                "max_error_N": float(max(abs(output - label))),
            }
        (prompts.parent / "force_comparison.json").write_text(
            json.dumps(stats, indent=2) + "\n", encoding="utf-8"
        )
    dest = path / "comparison.json"
    dest.write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    score(parser.parse_args().run_dir)
