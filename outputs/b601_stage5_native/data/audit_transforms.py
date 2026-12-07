"""Replay legacy/native encodings against recorded joint coordinates and saved model predictions."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from audit_windows import (
    AXES,
    CORPUS,
    HELD,
    HORIZON,
    INDEX,
    OFFSETS,
    OUTPUT,
    digest,
    read_json,
    read_table,
    write_json,
)

PROJECT = OUTPUT.parents[2]
NATIVE = INDEX.parents[2]
LEGACY = ("all_expert_abs", "all_expert_rel", "all_history_rel", "all_history_rel_shape")


def write_csv(path, rows):
    """Publish all records from one analysis with their original field order."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pooled_metadata(rows):
    """Recompute the prior version's pooled absolute-action mean and standard deviation."""
    counts = np.array([row["stats/action/count"] for row in rows])
    mu = np.array([row["stats/action/mean"] for row in rows])
    sd = np.array([row["stats/action/std"] for row in rows])
    center = (mu * counts).sum(0) / counts.sum()
    variance = ((sd**2 + (mu - center) ** 2) * counts).sum(0) / counts.sum()
    return center.astype(np.float32), np.sqrt(variance).astype(np.float32)


def score(path, action, state, clock, old_scale, name):
    """Check a saved prediction against raw physical coordinates and score within-chunk movements."""
    rows = []
    with np.load(path, allow_pickle=False) as data:
        origins = data["frame"]
        uid = str(data["uid"])
        ids = origins[:, None] + OFFSETS
        idx = ids.clip(max=len(action) - 1)
        np.testing.assert_array_equal(data["valid"], ids < len(action))
        np.testing.assert_array_equal(data["timestamp_ns"], clock[origins])
        np.testing.assert_array_equal(data["anchor"], state[origins])
        np.testing.assert_array_equal(data["target"], action[idx])
        expected = action[idx, :6]
        grid = origins % HORIZON == 0
        complete = data["valid"].all(1)
        assert data["valid"][grid].sum() == len(action)
        true_shape = expected - expected[:, :1]
        high = np.quantile(np.abs(true_shape[:, :, :3]), 0.9, axis=1).max(axis=1) >= 3
        max_decode_error = None
        for steps in (2, 10):
            pred = data[f"pred_{steps}"][:, :, :6]
            if f"delta_{steps}" in data:
                saved_delta = data[f"delta_{steps}"]
                restored = saved_delta + state[origins, None, :6]
                np.testing.assert_array_equal(pred, restored)
                max_decode_error = 0.0
            pred_shape = pred - pred[:, :1]
            for subset, take in (
                ("original_grid", grid),
                ("complete_grid", grid & complete),
                ("high_motion_grid", grid & complete & high),
            ):
                mask = data["valid"][take]
                teacher = (true_shape[take, :, :3] / old_scale[:3])[mask]
                predicted = (pred_shape[take, :, :3] / old_scale[:3])[mask]
                denom = np.abs(teacher).sum()
                direction_mask = np.abs(true_shape[take][mask]) > 0.5
                signed = np.sign(true_shape[take][mask]) == np.sign(pred_shape[take][mask])
                rows.append(
                    {
                        "model": name,
                        "run_uid": uid,
                        "steps": steps,
                        "subset": subset,
                        "origins": int(take.sum()),
                        "physical_slots": int(mask.sum()),
                        "mae_six_deg": float(
                            np.abs(pred[take][mask] - expected[take][mask]).mean(dtype=np.float64)
                        ),
                        "proximal_amplitude_ratio": float(np.abs(predicted).sum() / denom),
                        "proximal_shape_error_vs_static": float(np.abs(predicted - teacher).sum() / denom),
                        "active_direction_correct_all_six": float(signed[direction_mask].mean()),
                        "active_axis_slots_all_six": int(direction_mask.sum()),
                    }
                )
    return rows, {
        "run_uid": uid,
        "archive": path.name,
        "sha256": digest(path),
        "source_count": len(origins),
        "stored_target_and_anchor_equal_raw": True,
        "raw_prediction_delta_plus_source_max_abs_deg": max_decode_error,
    }


def main(args):
    """Round-trip legacy and native actions, then evaluate archived outputs without running inference."""
    # Select the actual source trees so the numerical test goes through their own functions.
    sys.path.insert(0, str(args.native / "src"))
    sys.path.insert(0, str(PROJECT / "examples/force_teacher"))
    from arm_plan_encoding import decode_plan, encode_plan

    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.lerobot_types import TransitionKey
    from lerobot.processor.normalize_processor import NormalizerProcessorStep, UnnormalizerProcessorStep
    from lerobot.processor.relative_action_processor import (
        AbsoluteActionsProcessorStep,
        RelativeActionsProcessorStep,
    )

    torch.set_num_threads(2)
    entries = read_json(args.index)["episodes"]
    starts = read_json(args.output / "window_manifest.json")["starts_by_run"]
    statistics = read_json(args.output / "action_stats.json")
    stage3 = args.stage3
    policy_receipt = read_json(stage3 / "all_history_rel/receipt.json")
    old_mean = torch.tensor(policy_receipt["center_deg"], dtype=torch.float32)
    old_std = torch.tensor(policy_receipt["scale_deg"], dtype=torch.float32)
    train_uids = set(policy_receipt["train_runs"])
    assert train_uids == set(statistics["training_uids"])
    assert set(policy_receipt["held_runs"]) == set(HELD)
    representations = {}
    for arm_count in (6, 7):
        feature = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(arm_count,))}
        stats = {
            "action": {
                k: torch.tensor(v[:arm_count], dtype=torch.float32)
                for k, v in statistics["action"].items()
                if k != "count"
            }
        }
        norm_map = {FeatureType.ACTION: NormalizationMode.MEAN_STD}
        rel = RelativeActionsProcessorStep(
            enabled=True, action_names=list(AXES[:arm_count]), exclude_joints=["gripper"]
        )
        pair = (
            rel,
            NormalizerProcessorStep(features=feature, norm_map=norm_map, stats=stats),
            UnnormalizerProcessorStep(features=feature, norm_map=norm_map, stats=stats),
            AbsoluteActionsProcessorStep(enabled=True, relative_step=rel),
        )
        representations[arm_count] = pair
    recs, groups, old_recs, axis_examples, statistics_rows = [], [], [], [], []
    for entry in entries:
        root = args.corpus / entry["root"]
        uid = entry["run_uid"]
        table = read_table(root, "data", ["observation.state", "action"])
        q = torch.tensor(np.asarray(table["observation.state"].to_pylist(), np.float32))
        a = torch.tensor(np.asarray(table["action"].to_pylist(), np.float32))
        ix = torch.tensor(starts[uid], dtype=torch.long)
        targets = a[ix[:, None] + torch.arange(HORIZON)]
        anchors = q[ix]
        old_results = {}
        for relative in (False, True):
            z = encode_plan(targets, anchors, old_mean, old_std, relative=relative)
            recovered = decode_plan(z, anchors, old_mean, old_std, relative=relative)
            error = float((recovered - targets).abs().max())
            assert error < 4e-5
            old_results["relative" if relative else "absolute"] = error
        new_results = {}
        first_six = None
        for n, (rel, norm, inv, absolute) in representations.items():
            transition = {
                TransitionKey.OBSERVATION: {"observation.state": anchors},
                TransitionKey.ACTION: targets[:, :, :n],
            }
            physical = rel(transition)
            ref = targets[:, :, :n].clone()
            ref[:, :, :6] -= anchors[:, None, :6]
            torch.testing.assert_close(physical[TransitionKey.ACTION], ref, atol=0, rtol=0)
            encoded = norm(physical)
            actual_z = encoded[TransitionKey.ACTION]
            if first_six is None:
                first_six = actual_z
            else:
                torch.testing.assert_close(actual_z[:, :, :6], first_six, atol=0, rtol=0)
            decoded = absolute(inv(encoded))[TransitionKey.ACTION]
            error = float((decoded - targets[:, :, :n]).abs().max())
            assert error < 4e-5
            new_results[f"A{n}"] = error
        if uid in train_uids:
            meta = read_table(
                root, "meta/episodes", [f"stats/action/{key}" for key in ("count", "mean", "std")]
            ).to_pylist()
            assert len(meta) == 1
            statistics_rows.extend(meta)
        offsets = (a - q).numpy()
        for axis, vals in zip(AXES, offsets.T, strict=True):
            axis_examples.append(
                {
                    "run_uid": uid,
                    "split": "dev" if uid in HELD else "train",
                    "axis": axis,
                    "source_first_slot_bias_deg": float(np.mean(vals, dtype=np.float64)),
                    "source_first_slot_median_deg": float(np.median(vals)),
                    "source_first_slot_abs_p95_deg": float(np.quantile(np.abs(vals), 0.95)),
                    "source_first_slot_abs_max_deg": float(np.max(np.abs(vals))),
                }
            )
        recs.append(
            {
                "run_uid": uid,
                "frames": len(q),
                "complete_windows": len(ix),
                "max_old_roundtrip_deg": old_results,
                "max_native_roundtrip_deg": new_results,
                "A6_A7_normalized_first_six_equal": True,
            }
        )
        if uid in HELD:
            clock = read_table(root, "raw/sync", ["frame_anchor_ns"])["frame_anchor_ns"].to_numpy()
            for name in LEGACY:
                candidate = read_json(stage3 / name / "receipt.json")
                assert set(candidate["train_runs"]) == train_uids and set(candidate["held_runs"]) == set(HELD)
                np.testing.assert_array_equal(np.array(candidate["scale_deg"], np.float32), old_std)
                rows, rec = score(
                    stage3 / name / f"held_{uid[:8]}.npz", a.numpy(), q.numpy(), clock, old_std.numpy(), name
                )
                groups.extend(rows)
                old_recs.append({"model": name, **rec})
    mu, sigma = pooled_metadata(statistics_rows)
    np.testing.assert_allclose(mu, old_mean.numpy(), rtol=0, atol=3e-5)
    np.testing.assert_allclose(sigma, old_std.numpy(), rtol=0, atol=3e-5)
    with np.load(stage3 / "all_history_rel/held_7816e7b8.npz", allow_pickle=False) as archive:
        row = archive["frame"].tolist().index(450)
        shoulder = AXES.index("shoulder_lift.pos")
        slots = [0, 25, 49]
        example = {
            "run_uid": str(archive["uid"]),
            "source_frame": 450,
            "axis": AXES[shoulder],
            "slots": slots,
            "denoising_steps": 2,
            "measured_source_deg": float(archive["anchor"][row, shoulder]),
            "teacher_targets_deg": archive["target"][row, slots, shoulder].tolist(),
            "model_source_relative_deg": archive["delta_2"][row, slots, shoulder].tolist(),
            "model_absolute_deg": archive["pred_2"][row, slots, shoulder].tolist(),
        }
    write_csv(args.output / "within_chunk_metrics.csv", groups)
    write_csv(args.output / "source_command_offsets.csv", axis_examples)
    write_json(
        args.output / "transform_audit.json",
        {
            "legacy_encoder": "Relative six axes divide source-relative targets by training absolute-action std, without subtracting an absolute mean. The gripper uses absolute train mean/std.",
            "stage3_receipt_sha256": digest(stage3 / "all_history_rel/receipt.json"),
            "stage3_encoder_sha256": digest(PROJECT / "examples/force_teacher/arm_plan_encoding.py"),
            "native_source": "force-vla at 3f1330c8",
            "native_source_sha256": {
                k: digest(args.native / "src/lerobot/processor" / k)
                for k in ("relative_action_processor.py", "normalize_processor.py")
            },
            "native": "Apply source-relative six joints (absolute gripper), then fit and apply train-window mean/std on those model coordinates.",
            "old_mean_deg": old_mean.tolist(),
            "old_std_deg": old_std.tolist(),
            "metadata_recomputed_mean_deg": mu.tolist(),
            "metadata_recomputed_std_deg": sigma.tolist(),
            "old_std_over_native_std": (old_std.numpy() / np.array(statistics["action"]["std"])).tolist(),
            "all_runs": recs,
            "archive_checks": old_recs,
            "worked_example": example,
            "old_score_weight_std_deg": old_std.tolist(),
            "old_score_reference": "Subtract each block's own first slot from both predicted and target commands. Pool absolute normalized displacements over the proximal three axes using the archived training absolute-action std as fixed evaluation weights.",
        },
    )
    print(
        f"Verified {len(recs)} trajectories, {len(old_recs)} archived predictions and {len(groups)} metric rows."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--native", type=Path, default=NATIVE)
    parser.add_argument("--stage3", type=Path, default=PROJECT / "outputs/b601_algorithm_stage3/arm")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    main(parser.parse_args())
