"""Optional CPU scorer for paired four-noise A6-1000 sensitivity. The additional GPU run was cancelled.

The 1000-update extension has scored outputs for the original seed 417 only.
Use --check-old-only to validate the four available A6-500 noise draws.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from analyze_motion import CORPUS, HERE, PAIR, SLOTS, stage5
from score_extension import protocol_sources, publish, publish_csv
from score_noise import EXTRA, SOURCE, extra_preds, measure_stack

SEEDS = (417, *EXTRA)
FIELDS = (
    "six_mae_deg",
    "proximal_amplitude",
    "proximal_shape_error_vs_static",
    "within_direction_accuracy",
    "proximal_signed_gain",
    "fk_mm",
)


def read_scores(file):
    """Parse a previously published local table."""
    with file.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main(args):
    """Use archive and checkpoint hashes, raw targets and the matched seed index for every comparison."""
    out = HERE / "extension"
    prot = protocol_sources()
    frozen = json.loads((out / "u1000_receipt.json").read_text(encoding="utf-8"))
    assert frozen["actual_optimizer_updates"] == 1000 and frozen["primary_joint_gate"]
    bank = SOURCE / "noise_bank.npz"
    bank_sha = stage5.digest(bank)
    bank_raw = json.loads((SOURCE / "noise_bank.json").read_text(encoding="utf-8"))
    with np.load(bank, allow_pickle=False) as arrays:
        assert set(arrays.files) == set(map(str, SEEDS))
        for s in SEEDS:
            arr = arrays[str(s)]
            assert (
                arr.shape == (1, 50, 32)
                and arr.dtype == np.float32
                and hashlib.sha256(arr.tobytes()).hexdigest() == bank_raw[str(s)]
            )
    assert bank_raw["417"] == frozen["noise_payload_sha256"]
    ref500 = read_scores(HERE / "seed_metrics.csv")
    ref500 = {
        (r["uid"], int(r["denoise"]), r["subset"], int(r["seed"])): r
        for r in ref500
        if r["arm"] == "A6" and r["updates"] == "500" and r["split"] == "dev"
    }
    ref1000 = read_scores(out / "u1000_run_horizons.csv")
    ref1000 = {
        (r["uid"], int(r["denoise"]), r["subset"]): r
        for r in ref1000
        if r["split"] == "dev" and r["prefix_slots"] == "50"
    }
    assert len(ref1000) == 28
    extra_receipt = json.loads((SOURCE / "A6/step_000500/receipt.json").read_text(encoding="utf-8"))
    assert extra_receipt["bank_sha256"] == bank_sha
    sensitivity_receipt = None
    checkpoint_sha = None
    if not args.check_old_only:
        if not (args.packages / "receipt.json").is_file():
            raise FileNotFoundError(
                "Additional A6-1000 noise outputs are unavailable. The optional GPU job was cancelled before allocation. See extension/OPTIONAL_NOISE_STATUS.md for the recorded scope."
            )
        sensitivity_receipt = json.loads((args.packages / "receipt.json").read_text(encoding="utf-8"))
        assert (
            sensitivity_receipt["optimizer_updates"] == 0
            and sensitivity_receipt["noise_bank_sha256"] == bank_sha
        )
        checkpoint_sha = stage5.digest(args.weights)
        assert checkpoint_sha == sensitivity_receipt["checkpoint_sha"]
        catalogue = json.loads((HERE.parent / "job/extend_checkpoints.json").read_text(encoding="utf-8"))
        expected_weight = catalogue["files_relative_to_checkpoint"]["pretrained_model/model.safetensors"]
        assert (
            checkpoint_sha == expected_weight["sha256"]
            and args.weights.stat().st_size == expected_weight["size"]
        )
        assert set(sensitivity_receipt["runs"]) == set(prot["held_out_run_uids"])
    chain = stage5.load_end_chain(stage5.LEGACY / "B601-DM.urdf")
    scale = np.array(prot["fixed_axis_scales_deg"][:3])
    rows = []
    checks = []
    input_hashes = {}
    for uid in prot["held_out_run_uids"]:
        starts = np.array(prot["starts_by_run"][uid])
        assert starts.tolist() == list(range(0, 1300, 50))
        raw = stage5.read_raw(CORPUS, uid, prot["runs"][uid])
        truth = raw["action"][starts[:, None] + SLOTS, :6].astype(np.float64)
        old417, old_meta = stage5.check_native(PAIR / "predictions", "A6", 500, uid, starts, raw, prot)
        extra, extra_meta = extra_preds("A6", 500, uid, starts, raw, extra_receipt)
        assert old_meta["checkpoint_weight_sha256"] == extra_receipt["weight_sha256"]
        preds_by_num = {500: {n: np.stack([old417[n], *(extra[s, n] for s in EXTRA)]) for n in (2, 10)}}
        raw_meta = {"500_417": old_meta["sha256"], "500_extra": extra_meta["sha256"]}
        if sensitivity_receipt:
            new = args.packages / f"dev_{uid}.npz"
            original = args.diagnostics / "step_001000" / new.name
            with np.load(new, allow_pickle=False) as d, np.load(original, allow_pickle=False) as base:
                np.testing.assert_array_equal(d["frame"], starts)
                np.testing.assert_array_equal(d["target"], truth)
                np.testing.assert_array_equal(d["anchor"], raw["state"][starts])
                assert d["seeds"].tolist() == list(SEEDS)
                preds_by_num[1000] = {}
                rematch = 0.0
                for n in (2, 10):
                    a = d[f"pred_{n}"]
                    assert a.shape == (4, 26, 50, 6) and a.dtype == np.float32 and np.isfinite(a).all()
                    rematch = max(rematch, float(np.abs(base[f"pred_{n}"] - a[0]).max()))
                    preds_by_num[1000][n] = a.astype(np.float64)
            new_receipt = sensitivity_receipt["runs"][uid]
            assert (
                stage5.digest(new) == new_receipt["sha256"]
                and rematch == new_receipt["reloaded_417_max_deg"]
                and rematch <= 1e-3
            )
            raw_meta.update(
                {
                    "1000_new": new_receipt["sha256"],
                    "1000_original417": stage5.digest(original),
                    "1000_417_rematch_max_deg": rematch,
                }
            )
        input_hashes[uid] = raw_meta
        actual_xyz, actual_rot = stage5.fk(truth, chain)
        masks = stage5.masks_for(starts, starts[:, None] + SLOTS, prot["runs"][uid])
        for n in (2, 10):
            for name in ("all", "high_motion"):
                res = {}
                mask = masks[name]
                assert int(mask.sum()) == (1300 if name == "all" else 850)
                for up, params in preds_by_num.items():
                    st = params[n]
                    xyz, rot = stage5.fk(st, chain)
                    distance = np.linalg.norm(xyz - actual_xyz[None], axis=-1) * 1000.0
                    orientation = stage5.orientation_error_deg(rot, actual_rot[None])
                    values, _ = measure_stack(st, truth, distance, orientation, mask, scale)
                    res[up] = {r["seed"]: r for r in values}
                for seed in SEEDS:
                    k = (uid, n, name, seed)
                    for field in FIELDS:
                        np.testing.assert_allclose(
                            res[500][seed][field], float(ref500[k][field]), rtol=1e-10, atol=1e-10
                        )
                    if args.check_old_only:
                        continue
                    old, cur = res[500][seed], res[1000][seed]
                    row = {
                        "uid": uid,
                        "denoise": n,
                        "seed": seed,
                        "subset": name,
                        "origins": int(mask.any(1).sum()),
                        "slots": int(mask.sum()),
                    }
                    for field in FIELDS:
                        row[f"u500_{field}"] = old[field]
                        row[f"u1000_{field}"] = cur[field]
                        row[f"delta_{field}"] = cur[field] - old[field]
                    rows.append(row)
                    if seed == 417:
                        previous = ref1000[uid, n, name]
                        checks.append(
                            {
                                "uid": uid,
                                "denoise": n,
                                "subset": name,
                                "reloaded_mae_diff": float(cur["six_mae_deg"] - float(previous["mae_deg"])),
                                "reloaded_amp_diff": float(
                                    cur["proximal_amplitude"] - float(previous["proximal_amplitude"])
                                ),
                                "reloaded_shape_diff": float(
                                    cur["proximal_shape_error_vs_static"]
                                    - float(previous["proximal_shape_relative_to_static"])
                                ),
                            }
                        )
    if args.check_old_only:
        print(
            "Verified two recordings, four A6-500 draws, two step counts and both window groups against published metrics."
        )
        return
    gates = []
    for n in (2, 10):
        for seed in SEEDS:
            gate = {"denoise": n, "seed": seed}
            for uid, label in zip(prot["held_out_run_uids"], ("bottle", "plush"), strict=True):
                matched = {
                    r["subset"]: r
                    for r in rows
                    if r["uid"] == uid and r["denoise"] == n and r["seed"] == seed
                }
                gate[f"{label}_mae_decreased_all"] = matched["all"]["delta_six_mae_deg"] < 0
                gate[f"{label}_amplitude_decreased_high_motion"] = (
                    matched["high_motion"]["delta_proximal_amplitude"] < 0
                )
                gate[f"{label}_shape_improved_all"] = (
                    matched["all"]["delta_proximal_shape_error_vs_static"] < 0
                )
                gate[f"{label}_shape_improved_high_motion"] = (
                    matched["high_motion"]["delta_proximal_shape_error_vs_static"] < 0
                )
                gate[f"{label}_direction_improved_high_motion"] = (
                    matched["high_motion"]["delta_within_direction_accuracy"] > 0
                )
            gate["same_joint_mae_down_amp_down_pattern"] = all(
                gate[label + s]
                for label in ("bottle", "plush")
                for s in ("_mae_decreased_all", "_amplitude_decreased_high_motion")
            )
            gates.append(gate)
    counts = []
    for n in (2, 10):
        group = [g for g in gates if g["denoise"] == n]
        for key in group[0]:
            if key in ("denoise", "seed"):
                continue
            met = [g["seed"] for g in group if g[key]]
            counts.append(
                {
                    "denoise": n,
                    "pattern": key,
                    "satisfied_seeds": len(met),
                    "total_seeds": len(group),
                    "seed_ids": ",".join(map(str, met)),
                }
            )
    assert any(
        g["denoise"] == 10 and g["seed"] == 417 and g["same_joint_mae_down_amp_down_pattern"] for g in gates
    )
    publish_csv(out / "u1000_noise_seed_pairs.csv", rows)
    publish_csv(out / "u1000_noise_gate_by_seed.csv", gates)
    publish_csv(out / "u1000_noise_direction_counts.csv", counts)
    proof = {
        "original_frozen_seed": 417,
        "original_stop_decision": True,
        "evaluation_only": True,
        "comparison_checkpoint_sha": checkpoint_sha,
        "bank_file_sha256": bank_sha,
        "noise_tensors": bank_raw,
        "uses_source_runs": input_hashes,
        "gpu_receipt_sha256": stage5.digest(args.packages / "receipt.json"),
        "matched_original_417": checks,
        "interpretation": "The additional three paired seeds test the sensitivity of the frozen 417 conclusion and do not retroactively redefine its stopping rule.",
    }
    publish(
        out / "u1000_noise_receipt.json",
        json.dumps(proof, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    print([(g["denoise"], g["seed"], g["same_joint_mae_down_amp_down_pattern"]) for g in gates])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, default=SOURCE / "extension_1000")
    parser.add_argument("--diagnostics", type=Path, default=HERE.parent / "training/extend/diagnostics")
    parser.add_argument(
        "--weights",
        type=Path,
        default=HERE.parent / "training/extend/checkpoints/001000/pretrained_model/model.safetensors",
    )
    parser.add_argument("--check-old-only", action="store_true")
    main(parser.parse_args())
