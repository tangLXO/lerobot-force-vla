"""Apply the original physical six-axis score and its four registered gates to actual forecasts."""

import argparse
import csv
import json
import sys

import numpy as np
from prepare import HERE, S6, audit, read_json

sys.path.insert(0, str(S6 / "motion"))
sys.path.insert(0, str(S6 / "motion/exposure"))
from analyze_motion import CORPUS, PAIR, SLOTS, measure, stage5  # noqa: E402
from score_extension import get_new, protocol_sources  # noqa: E402
from score_noise import EXTRA, SOURCE, extra_preds  # noqa: E402

SEEDS = (417, *EXTRA)
FIELDS = (
    "subset",
    "prefix_slots",
    "sources",
    "slots",
    "mae_deg",
    "aligned_shape_mae_deg",
    "proximal_shape_relative_to_static",
    "proximal_amplitude",
    "proximal_signed_projection_gain",
    "direction_accuracy",
    "fk_mm",
)


def check_new_training():
    """Require exactly 500 observed, matched-window AdamW updates and the original RNG stream."""
    initial = read_json(HERE / "balanced/diagnostics/initial.json")
    end = read_json(HERE / "balanced/diagnostics/final.json")
    protocol = read_json(S6 / "sampling/protocol.json")
    assert initial["parameter_sha256"] == protocol["parent"]["parameter_sha256"]
    assert initial["adam_sha256"] == protocol["parent"]["adam_sha256"]
    assert initial["rng_per_field_sha256"] == protocol["parent"]["rng_per_field_sha256"]
    assert initial["schedule_sha256"] == protocol["frozen_schedules_sha256"]["balanced"]
    assert end["actual_optimizer_updates"] == end["scheduler_position"] == 1000
    assert (
        end["additional_updates"] == 500 and end["total_samples"] == 2000 and end["matches_uniform_final_rng"]
    )
    new = read_json(HERE / "checkpoint.json")
    uniform = read_json(S6 / "job/extend_checkpoints.json")["files_relative_to_checkpoint"]
    assert new["rng_sha256"] == uniform["training_state/rng_state.safetensors"]["sha256"]
    assert new["optimizer_sha256"] != uniform["training_state/optimizer_state.safetensors"]["sha256"]
    assert new["weight_sha256"] != uniform["pretrained_model/model.safetensors"]["sha256"]
    assert new["adamw_parameters_at_step_1000"] == 173
    trace = list(
        map(json.loads, (HERE / "balanced/diagnostics/training_from_500.jsonl").read_text().splitlines())
    )
    with (S6 / "sampling/balanced.csv").open(encoding="utf-8", newline="") as stream:
        expected = [[r["run_uid"], int(r["frame"])] for r in csv.DictReader(stream)]
    assert [r["step"] for r in trace] == list(range(501, 1001))
    assert [item for r in trace for item in r["windows"]] == expected
    assert all(r["lr"] == 2.5e-6 for r in trace)
    return initial["job"]


def registered_gates(rows, uid, seed=417, denoise=10):
    """Apply the frozen inequalities separately to each recording and noise draw."""

    def get(arm, subset):
        return next(
            r
            for r in rows
            if r["arm"] == arm
            and r["uid"] == uid
            and r["subset"] == subset
            and r["prefix_slots"] == 50
            and (r["seed"], r["denoise"]) == (seed, denoise)
        )

    u, b = get("uniform", "all"), get("balanced", "all")
    uh, bh = get("uniform", "high_motion"), get("balanced", "high_motion")
    hold = next(
        r
        for r in rows
        if r["arm"] == "source_hold" and r["uid"] == uid and r["subset"] == "all" and r["prefix_slots"] == 50
    )
    return {
        "shape_below_one_and_uniform": b["proximal_shape_relative_to_static"]
        < min(1, u["proximal_shape_relative_to_static"]),
        "high_amplitude_closer_to_one": abs(bh["proximal_amplitude"] - 1) < abs(uh["proximal_amplitude"] - 1),
        "mae_no_worse_and_below_source_hold": b["mae_deg"] <= u["mae_deg"] and b["mae_deg"] < hold["mae_deg"],
        "fk_no_worse": b["fk_mm"] <= u["fk_mm"],
    }


def run(existing_only=False):
    """Check forecast packets against original recordings and measure each split in degrees."""
    base = audit()
    protocol = protocol_sources()
    noise_sha = stage5.digest(SOURCE / "noise_bank.npz")
    chain = stage5.load_end_chain(S6 / "train/B601-DM.urdf")
    scales = np.array(protocol["fixed_axis_scales_deg"][:3])
    parent_old = read_json(SOURCE / "A6/step_000500/receipt.json")
    uniform_origin = S6 / "training/extend/diagnostics/step_001000"
    output = HERE / ("existing" if existing_only else "results")
    output.mkdir(exist_ok=True)
    proofs = {
        "frozen_protocol_sha256": base["protocol_sha256"],
        "noise_bank_sha256": noise_sha,
        "predictions": {},
        "uniform_weight_sha256": base["uniform_weight_sha256"],
    }
    if not existing_only:
        proofs["balanced_training_job"] = check_new_training()
    rows, axes = [], []
    archived_parent = "parent" if existing_only else "parent_archive"
    for uid in protocol["held_out_run_uids"]:
        starts = np.array(protocol["starts_by_run"][uid])
        raw = stage5.read_raw(CORPUS, uid, protocol["runs"][uid])
        ids = starts[:, None] + SLOTS
        target, state = raw["action"][ids].astype(np.float64), raw["state"][starts].astype(np.float64)
        masks = stage5.masks_for(starts, ids, protocol["runs"][uid])
        assert len(starts) == 26 and masks["high_motion"].any(axis=1).sum() == 17
        old, old_receipt = stage5.check_native(PAIR / "predictions", "A6", 500, uid, starts, raw, protocol)
        extras, extra_receipt = extra_preds("A6", 500, uid, starts, raw, parent_old)
        uniform_417, reference = get_new(uniform_origin, uid, "dev", starts, raw)
        proofs["predictions"][uid] = {
            "parent_417": old_receipt["sha256"],
            "parent_extra": extra_receipt["sha256"],
            "uniform_original_417": reference["sha256"],
        }
        preds = {("source_hold", 0, 0): np.broadcast_to(state[:, None, :6], target[:, :, :6].shape)}
        for n in (2, 10):
            preds[archived_parent, 417, n] = old[n]
            preds["uniform", 417, n] = uniform_417[n]
            for s in EXTRA:
                preds[archived_parent, s, n] = extras[s, n]
        if not existing_only:
            identities = {
                "parent": old_receipt["checkpoint_weight_sha256"],
                "uniform": base["uniform_weight_sha256"],
                "balanced": read_json(HERE / "checkpoint.json")["weight_sha256"],
            }
            for arm, expected_identity in identities.items():
                root = HERE / "predictions_matched" / arm
                record = read_json(root / "receipt.json")
                assert record["profile"] == "stage6_native_trainer_and_observer"
                assert record["allow_tf32"] and record["cudnn_benchmark"]
                filename = root / f"dev_{uid}.npz"
                assert record["optimizer_updates"] == 0 and record["noise_bank_sha256"] == noise_sha
                assert record["runs"][uid]["sha256"] == stage5.digest(filename)
                assert record["seeds"] == list(SEEDS) and record["denoising_steps"] == [2, 10]
                assert record["checkpoint_sha"] == expected_identity
                proofs["predictions"][uid][arm + "_four_seeds"] = record["runs"][uid]["sha256"]
                with np.load(filename, allow_pickle=False) as pack:
                    np.testing.assert_array_equal(pack["frame"], starts)
                    np.testing.assert_array_equal(pack["target"], target[:, :, :6])
                    np.testing.assert_array_equal(pack["anchor"], state)
                    np.testing.assert_array_equal(pack["seeds"], SEEDS)
                    for n in (2, 10):
                        values = pack[f"pred_{n}"]
                        assert (
                            values.shape == (4, 26, 50, 6)
                            and values.dtype == np.float32
                            and np.isfinite(values).all()
                        )
                        if arm == "uniform":
                            np.testing.assert_array_equal(values[0], uniform_417[n])
                        for i, seed in enumerate(SEEDS):
                            preds[arm, seed, n] = values[i].astype(np.float64)
        for (arm, seed, denoise), pred in preds.items():
            key = {"arm": arm, "uid": uid, "seed": seed, "denoise": denoise}
            data, per_axis = measure(pred, target, state, masks, scales, chain, key)
            rows.extend(
                {**key, **{field: r[field] for field in FIELDS}}
                for r in data
                if r["prefix_slots"] == 50 or (seed == 417 and denoise == 10 and r["subset"] == "high_motion")
            )
            if seed == 417 and denoise == 10:
                axes.extend(
                    {**r, "axis": protocol["arms"][r["axis_index"]]}
                    for r in per_axis
                    if r["prefix_slots"] == 50 and r["subset"] == "all"
                )
    for arm, update in ((archived_parent, 500), ("uniform", 1000)):
        with (S6 / f"motion/extension/u{update:04d}_run_horizons.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            recorded = {
                (r["uid"], r["subset"]): r
                for r in csv.DictReader(stream)
                if r["split"] == "dev" and (r["denoise"], r["prefix_slots"]) == ("10", "50")
            }
        for r in rows:
            if r["arm"] == arm and (r["denoise"], r["seed"], r["prefix_slots"]) == (10, 417, 50):
                baseline = recorded[r["uid"], r["subset"]]
                for field in (
                    "mae_deg",
                    "aligned_shape_mae_deg",
                    "proximal_amplitude",
                    "proximal_shape_relative_to_static",
                    "fk_mm",
                ):
                    np.testing.assert_allclose(r[field], float(baseline[field]), rtol=1e-10, atol=1e-10)
    if not existing_only:
        rows = [r for r in rows if r["arm"] != archived_parent]
        axes = [r for r in axes if r["arm"] != archived_parent]
        proofs["primary"] = {uid: registered_gates(rows, uid) for uid in protocol["held_out_run_uids"]}
        proofs["passed"] = all(all(v.values()) for v in proofs["primary"].values())
        proofs["secondary_by_seed_10step"] = {
            str(s): {uid: registered_gates(rows, uid, s) for uid in protocol["held_out_run_uids"]}
            for s in SEEDS
        }
    stage5.write_csv(output / "metrics.csv", rows)
    stage5.write_csv(output / "axes.csv", axes)
    (output / "receipt.json").write_text(json.dumps(proofs, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} measured cells, {len(axes)} primary per-axis cells; {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-only", action="store_true")
    run(parser.parse_args().existing_only)
