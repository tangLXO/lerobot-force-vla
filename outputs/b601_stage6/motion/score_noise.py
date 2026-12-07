"""Evaluate each actual recorded flow-noise draw before summarizing variability across seeds."""

import csv
import hashlib
import json

import numpy as np
from analyze_motion import CORPUS, HERE, PAIR, SLOTS, stage5

EXTRA = (101, 729, 2027)
SOURCE = HERE.parent / "multinoise"


def extra_preds(arm, update, uid, starts, raw, receipt):
    """Validate all three new noise draws in the exact physical windows used for seed 417."""
    split = raw["meta"]["split"]
    path = SOURCE / arm / f"step_{update:06d}" / f"{split}_{uid}.npz"
    width = int(arm[1])
    with np.load(path, allow_pickle=False) as data:
        assert np.asarray(data["seeds"]).tolist() == list(EXTRA)
        assert stage5.np_scalar(data["uid"]) == uid and stage5.np_scalar(data["split"]) == split
        np.testing.assert_array_equal(data["frame"], starts)
        np.testing.assert_array_equal(data["anchor"], raw["state"][starts])
        np.testing.assert_array_equal(data["target"], raw["action"][starts[:, None] + SLOTS, :width])
        assert data["valid"].shape == (len(starts), 50) and data["valid"].all()
        forecasts = {}
        for step in (2, 10):
            all_vals = data[f"pred_{step}"]
            assert (
                all_vals.shape == (3, len(starts), 50, width)
                and all_vals.dtype == np.float32
                and np.isfinite(all_vals).all()
            )
            for j, seed in enumerate(EXTRA):
                forecasts[seed, step] = all_vals[j, :, :, :6].astype(np.float64)
        metadata = {
            k: np.asarray(data[k]).tolist() for k in data.files if any(s in k for s in ("sha", "digest"))
        }
    entry = {
        "path": path.relative_to(SOURCE).as_posix(),
        "sha256": stage5.digest(path),
        "uid": uid,
        "arm": arm,
        "update": update,
        "package_metadata": metadata,
    }
    assert receipt["passed"] and entry["sha256"] == receipt["packages"][path.name]
    return forecasts, entry


def measure_stack(stack, truth, fk_distance, fk_orientation, subset, scale):
    """Score each draw independently and quantify empirical error across the four fixed noises."""
    real = truth[subset]
    pred = stack[:, subset, :]
    shape_truth = (truth - truth[:, :1])[subset]
    shape_pred = (stack - stack[:, :, :1])[:, subset, :]
    denom = np.abs(shape_truth[:, :3] / scale).sum()
    active = np.abs(shape_truth) > 0.5
    records = []
    for j, seed in enumerate((417, *EXTRA)):
        physical_error = pred[j] - real
        shape = shape_pred[j]
        difference = shape - shape_truth
        correct = (np.sign(shape) == np.sign(shape_truth)) & active
        signed_gain = stage5.ratio(
            np.sum((shape[:, :3] / scale) * (shape_truth[:, :3] / scale)),
            np.sum((shape_truth[:, :3] / scale) ** 2),
        )
        records.append(
            {
                "seed": seed,
                "six_mae_deg": float(np.abs(physical_error).mean()),
                "fk_mm": float(fk_distance[j][subset].mean()),
                "orientation_deg": float(fk_orientation[j][subset].mean()),
                "first_aligned_shape_mae_deg": float(np.abs(difference).mean()),
                "proximal_amplitude": stage5.ratio(np.abs(shape[:, :3] / scale).sum(), denom),
                "proximal_shape_error_vs_static": stage5.ratio(
                    np.abs(difference[:, :3] / scale).sum(), denom
                ),
                "proximal_signed_gain": signed_gain,
                "within_direction_accuracy": stage5.ratio(correct.sum(), active.sum()),
                "active_axis_slots": int(active.sum()),
            }
        )
    me = pred.mean(axis=0)
    slo = shape_pred[:, :, :3] / scale
    true = shape_truth[:, :3] / scale
    variance = np.var(pred, axis=0).mean()
    squared = np.square(pred - real).mean()
    bias = np.square(me - real).mean()
    assert abs(squared - bias - variance) < 1e-8 * max(1, squared)
    shape_var = np.var(slo, axis=0).mean()
    shape_mse = np.square(slo - true).mean()
    shape_bias = np.square(slo.mean(0) - true).mean()
    assert abs(shape_mse - shape_var - shape_bias) < 1e-8 * max(1, shape_mse)
    return records, {
        "physical_mse_deg2": float(squared),
        "squared_average_error_deg2": float(bias),
        "across_noise_variance_deg2": float(variance),
        "normalized_shape_mse": float(shape_mse),
        "squared_average_shape_error": float(shape_bias),
        "normalized_across_noise_shape_variance": float(shape_var),
        "normalized_shape_variance_fraction": stage5.ratio(shape_var, shape_mse),
    }


def main():
    """Use seed-specific physical angles, report ranges, and verify the earlier 417 scores."""
    protocol = json.loads((PAIR / "protocol.json").read_text(encoding="utf-8"))
    scales = np.asarray(protocol["fixed_axis_scales_deg"][:3])
    chain = stage5.load_end_chain(stage5.LEGACY / "B601-DM.urdf")
    bank_path = SOURCE / "noise_bank.npz"
    bank_hash = stage5.digest(bank_path)
    noise_hashes = json.loads((SOURCE / "noise_bank.json").read_text(encoding="utf-8"))
    with np.load(bank_path, allow_pickle=False) as bank:
        assert set(bank.files) == set(map(str, (417, *EXTRA)))
        for seed in bank.files:
            v = bank[seed]
            assert v.shape == (1, 50, 32) and v.dtype == np.float32
            assert hashlib.sha256(v.tobytes()).hexdigest() == noise_hashes[seed]
    assert noise_hashes["417"] == protocol["noise_float32_cpu_bytes_sha256"]
    with (PAIR / "score/results/arm_metrics.csv").open(encoding="utf-8") as f:
        old = {
            (r["condition"], int(r["updates"]), int(r["denoise"]), r["uid"], r["subset"]): r
            for r in csv.DictReader(f)
        }
    entries, individual, summaries, variance = [], [], [], []
    verified = 0
    for uid, origins in protocol["starts_by_run"].items():
        meta = protocol["runs"][uid]
        raw = stage5.read_raw(CORPUS, uid, meta)
        starts = np.asarray(origins)
        ids = starts[:, None] + SLOTS
        truth = raw["action"][ids, :6].astype(np.float64)
        true_xyz, true_rot = stage5.fk(truth, chain)
        masks = stage5.masks_for(starts, ids, meta)
        for arm in ("A6", "A7"):
            for up in (300, 500):
                prior, previous_receipt = stage5.check_native(
                    PAIR / "predictions", arm, up, uid, starts, raw, protocol
                )
                receipt_path = SOURCE / arm / f"step_{up:06d}" / "receipt.json"
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                assert (
                    receipt["bank_sha256"] == bank_hash
                    and receipt["weight_sha256"] == previous_receipt["checkpoint_weight_sha256"]
                )
                extra, rec = extra_preds(arm, up, uid, starts, raw, receipt)
                rec["anchor_check_417_max_deg"] = receipt["anchor_checks_deg"][uid]
                rec["weight_sha256"] = receipt["weight_sha256"]
                assert 0 <= rec["anchor_check_417_max_deg"] <= 1e-3
                entries.append(rec)
                for step in (2, 10):
                    st = np.stack([prior[step][:, :, :6], *(extra[s, step] for s in EXTRA)])
                    pred_xyz, pred_rot = stage5.fk(st, chain)
                    distance = np.linalg.norm(pred_xyz - true_xyz[None], axis=-1) * 1000.0
                    orientation = stage5.orientation_error_deg(pred_rot, true_rot[None])
                    for name, mask in masks.items():
                        if not mask.any():
                            continue
                        label = {
                            "arm": arm,
                            "updates": up,
                            "denoise": step,
                            "split": meta["split"],
                            "uid": uid,
                            "subset": name,
                            "windows": int(mask.any(axis=1).sum()),
                            "slots": int(mask.sum()),
                        }
                        scored, var = measure_stack(st, truth, distance, orientation, mask, scales)
                        prev = old[arm, up, step, uid, name]
                        for key, oldkey in (
                            ("six_mae_deg", "six_mae_deg"),
                            ("proximal_amplitude", "proximal_amplitude_ratio"),
                            ("proximal_shape_error_vs_static", "proximal_shape_error_vs_static"),
                            ("within_direction_accuracy", "within_direction_accuracy"),
                            ("fk_mm", "fk_mean_mm"),
                        ):
                            if scored[0][key] is not None:
                                np.testing.assert_allclose(
                                    scored[0][key], float(prev[oldkey]), rtol=1e-8, atol=1e-8
                                )
                        verified += 1
                        individual.extend({**label, **row} for row in scored)
                        variance.append({**label, **var})
                        out = {**label, "noise_draws": len(scored)}
                        for metric in (
                            "six_mae_deg",
                            "fk_mm",
                            "orientation_deg",
                            "first_aligned_shape_mae_deg",
                            "proximal_amplitude",
                            "proximal_shape_error_vs_static",
                            "proximal_signed_gain",
                            "within_direction_accuracy",
                        ):
                            valid = np.array([r[metric] for r in scored if r[metric] is not None])
                            for op, func in (("min", np.min), ("median", np.median), ("max", np.max)):
                                out[f"{metric}_{op}"] = float(func(valid)) if len(valid) else None
                        out["draws_proximal_amplitude_below_one"] = sum(
                            r["proximal_amplitude"] is not None and r["proximal_amplitude"] < 1
                            for r in scored
                        )
                        out["draws_shape_better_than_static"] = sum(
                            r["proximal_shape_error_vs_static"] is not None
                            and r["proximal_shape_error_vs_static"] < 1
                            for r in scored
                        )
                        summaries.append(out)
    stage5.write_csv(HERE / "seed_metrics.csv", individual)
    stage5.write_csv(HERE / "seed_ranges.csv", summaries)
    stage5.write_csv(HERE / "seed_variance.csv", variance)
    (HERE / "seed_receipt.json").write_text(
        json.dumps(
            {
                "source_protocol_sha256": stage5.FROZEN_SHA,
                "seeds": [417, *EXTRA],
                "bank_file_sha256": bank_hash,
                "noise_raw_sha256": noise_hashes,
                "seed417_reference_groups_verified": verified,
                "new_packets": entries,
                "interpretation": "Four fixed paired noise draws per source; within-recording spread is not independent task repetitions.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(len(entries), verified, len(individual))


if __name__ == "__main__":
    main()
