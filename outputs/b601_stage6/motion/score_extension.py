"""Independently score completed cumulative A6 updates against the exact Stage 5 A6-500 grid."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from analyze_motion import CORPUS, HERE, PAIR, PREFIXES, SLOTS, measure, stage5
from audit_exposure import recover_trace

STAGE6 = HERE.parent
FIT = STAGE6 / "train"
ORIGINAL_HASH = "792fa3b4daff822fddf3f680b42236cf35350dfe7a2316a220f115a999309d9b"
METRICS = (
    "mae_deg",
    "source_first_target_mae_deg",
    "aligned_shape_mae_deg",
    "proximal_amplitude",
    "proximal_shape_relative_to_static",
    "proximal_signed_projection_gain",
    "direction_accuracy",
    "fk_mm",
    "first_teacher_aligned_fk_mm",
    "orientation_deg",
    "last_slot_mae_deg",
)


def publish(path, content):
    """Permit a reproducible recheck without overwriting any previously issued result."""
    encoded = content.encode("utf-8")
    if path.exists():
        if path.read_bytes() != encoded:
            raise ValueError(f"Existing independent result differs: {path}")
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(encoded)
    tmp.replace(path)


def publish_csv(path, rows):
    """Write physical metrics with stable columns and a fixed line-ending convention."""
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    publish(path, buf.getvalue())


def protocol_sources():
    """Bind the comparison to the previously scored whole-run split, noise file and coordinates."""
    assert (
        stage5.digest(FIT / "paired_protocol.json") == stage5.digest(PAIR / "protocol.json") == ORIGINAL_HASH
    )
    protocol = json.loads((PAIR / "protocol.json").read_text(encoding="utf-8"))
    noise = FIT / "paired_noise.npy"
    assert (
        stage5.digest(noise)
        == stage5.digest(PAIR / protocol["noise_artifact"])
        == protocol["noise_artifact_sha256"]
    )
    z = np.load(noise, allow_pickle=False)
    assert z.dtype == np.float32 and z.shape == (1, 50, 32)
    assert hashlib.sha256(z.tobytes()).hexdigest() == protocol["noise_float32_cpu_bytes_sha256"]
    return protocol


def get_new(folder, uid, split, starts, raw):
    """Match every new source and target to the original underlying B601 episode, in degrees."""
    path = folder / f"{split}_{uid}.npz"
    with np.load(path, allow_pickle=False) as d:
        assert stage5.np_scalar(d["uid"]) == uid and stage5.np_scalar(d["split"]) == split
        np.testing.assert_array_equal(d["frame"], starts)
        np.testing.assert_array_equal(d["anchor"], raw["state"][starts])
        ids = starts[:, None] + SLOTS
        np.testing.assert_array_equal(d["target"], raw["action"][ids, :6])
        assert d["valid"].dtype == np.bool_ and d["valid"].shape == (len(starts), 50) and d["valid"].all()
        preds = {}
        for step in (2, 10):
            a = d[f"pred_{step}"]
            assert a.dtype == np.float32 and a.shape == (len(starts), 50, 6) and np.isfinite(a).all()
            preds[step] = a.astype(np.float64)
    return preds, {"name": path.name, "sha256": stage5.digest(path), "windows": len(starts)}


def compact(groups, condition, updates):
    """Keep each development recording separate and take equal-run training means."""
    bins = defaultdict(list)
    for r in groups:
        partition = (
            "train_equal_run"
            if r["split"] == "train"
            else ({"7816e7b8": "dev_bottle", "9d6d8602": "dev_plush"}[r["uid"][:8]])
        )
        bins[(int(r["denoise"]), partition, r["subset"], int(r["prefix_slots"]))].append(r)
    rows = []
    for (denoise, part, subset, k), rs in bins.items():
        row = {
            "condition": condition,
            "updates": updates,
            "denoise": denoise,
            "partition": part,
            "subset": subset,
            "prefix_slots": k,
            "runs": len(rs),
            "sources": sum(r["sources"] for r in rs),
            "slots": sum(r["slots"] for r in rs),
            "direction_support": sum(r["direction_support"] for r in rs),
        }
        assert len(rs) == len({r["uid"] for r in rs})
        for metric in METRICS:
            v = [r[metric] for r in rs if r[metric] is not None]
            row[metric] = float(np.mean(v)) if v else None
        rows.append(row)
    return rows


def check_server_gates(prot, groups, old_rows, server, updates):
    """Evaluate the predeclared signed test from independent physical predictions, retaining all metrics."""

    def get(rows, uid, label):
        return next(
            r
            for r in rows
            if r["uid"] == uid and r["denoise"] == 10 and r["subset"] == label and r["prefix_slots"] == 50
        )

    checks = {}
    old_reference = json.loads((FIT / "previous500_metrics.json").read_text(encoding="utf-8"))
    for uid in prot["held_out_run_uids"]:
        old, old_high = get(old_rows, uid, "all"), get(old_rows, uid, "high_motion")
        now, now_high = get(groups, uid, "all"), get(groups, uid, "high_motion")
        np.testing.assert_allclose(
            [old["mae_deg"], old_high["proximal_amplitude"]],
            [old_reference[uid]["mae"], old_reference[uid]["amplitude"]],
            rtol=2e-6,
            atol=2e-6,
        )
        if server:
            actual = [
                now["mae_deg"],
                now_high["proximal_amplitude"],
                now["proximal_shape_relative_to_static"],
            ]
            logged = [server["dev"][uid][k] for k in ("mae", "amplitude", "shape")]
            np.testing.assert_allclose(actual, logged, rtol=2e-6, atol=2e-6)
        checks[uid] = {
            "reference_all_mae_deg": old["mae_deg"],
            "current_all_mae_deg": now["mae_deg"],
            "reference_high_amplitude": old_high["proximal_amplitude"],
            "current_high_amplitude": now_high["proximal_amplitude"],
            "all_mae_decreased": bool(now["mae_deg"] < old["mae_deg"]),
            "high_amplitude_decreased": bool(now_high["proximal_amplitude"] < old_high["proximal_amplitude"]),
        }
    criterion = all(v["all_mae_decreased"] and v["high_amplitude_decreased"] for v in checks.values())
    if server:
        assert criterion == server["prespecified_mae_down_amp_down"]
        assert bool(criterion or updates == 2000) == server["stop"]
    return checks, criterion


def training_seen(diagnostics, update, origins):
    """Separate exact training sources from overlapping nearby windows using completed optimizer records."""
    logs, _ = recover_trace(PAIR / "training/A6/paired_receipts", 500)
    if update > 500:
        extension_log = diagnostics / "training_from_500.jsonl"
        if not extension_log.is_file():
            return None
        with extension_log.open(encoding="utf-8") as f:
            extra = [r for r in map(json.loads, f) if r["step"] <= update]
        assert [r["step"] for r in extra] == list(range(501, update + 1))
        assert all(len(r["windows"]) == 2 and abs(r["lr"] - 2.5e-6) < 1e-15 for r in extra)
        logs.extend(extra)
    counts = Counter((uid, int(i)) for row in logs for uid, i in row["windows"])
    assert counts.total() == 2 * update
    drawn_frames = defaultdict(list)
    for uid, frame in counts:
        drawn_frames[uid].append(frame)
    result = []
    for r in origins:
        key = (r["uid"], r["frame"])
        distance = min(abs(i - key[1]) for i in drawn_frames[key[0]])
        result.append(
            {**r, "exact_draws_through_checkpoint": counts[key], "nearest_source_distance_frames": distance}
        )
    unique = {(r["uid"], r["frame"]): r for r in result}
    assert len(unique) == 64
    n = sum(r["exact_draws_through_checkpoint"] > 0 for r in unique.values())
    by_seen = defaultdict(list)
    for r in result:
        by_seen[r["denoise"], bool(r["exact_draws_through_checkpoint"])].append(r)
    summary = [
        {
            "updates": update,
            "denoise": step,
            "exact_seen": seen,
            "sources": len(rs),
            "represented_runs": len({r["uid"] for r in rs}),
            "mean_over_origins_six_mae_deg": float(np.mean([r["mae_deg"] for r in rs])),
        }
        for (step, seen), rs in sorted(by_seen.items())
    ]
    return (
        result,
        summary,
        {
            "sources": 64,
            "exact_seen": n,
            "other_starts": 64 - n,
            "unique_draws": len(counts),
            "total_draws": counts.total(),
        },
    )


def main(args):
    """Produce baseline evidence immediately; consume later operational results only if present."""
    protocol = protocol_sources()
    old_arms = HERE / "horizon_metrics.csv"
    with old_arms.open(encoding="utf-8", newline="") as stream:
        refs = {
            (r["uid"], int(r["denoise"]), r["subset"], int(r["prefix_slots"])): r
            for r in csv.DictReader(stream)
            if r["condition"] == "A6" and r["updates"] == "500"
        }
    chain = stage5.load_end_chain(stage5.LEGACY / "B601-DM.urdf")
    scales = np.array(protocol["fixed_axis_scales_deg"][:3])
    updates = sorted({500, *args.updates})
    groups = defaultdict(list)
    packets = defaultdict(list)
    exact_sources = defaultdict(list)
    metrics_checked = 0
    for uid, origins in protocol["starts_by_run"].items():
        meta = protocol["runs"][uid]
        raw = stage5.read_raw(CORPUS, uid, meta)
        starts = np.asarray(origins)
        ids = starts[:, None] + SLOTS
        target = raw["action"][ids].astype(np.float64)
        anchor = raw["state"][starts].astype(np.float64)
        masks = stage5.masks_for(starts, ids, meta)
        for up in updates:
            if up == 500:
                pred, info = stage5.check_native(PAIR / "predictions", "A6", 500, uid, starts, raw, protocol)
                info = {
                    "name": Path(info["path"]).name,
                    "sha256": info["sha256"],
                    "windows": len(starts),
                    "checkpoint_weight_sha256": info["checkpoint_weight_sha256"],
                }
            else:
                pred, info = get_new(args.diagnostics / f"step_{up:06d}", uid, meta["split"], starts, raw)
            packets[up].append(info)
            for denoise, arr in pred.items():
                if meta["split"] == "train":
                    for frame, e in zip(
                        starts, np.abs(arr - target[:, :, :6]).mean(axis=(1, 2)), strict=True
                    ):
                        exact_sources[up].append(
                            {
                                "uid": uid,
                                "frame": int(frame),
                                "updates": up,
                                "denoise": denoise,
                                "mae_deg": float(e),
                            }
                        )
                tag = {
                    "condition": "A6",
                    "updates": up,
                    "denoise": denoise,
                    "split": meta["split"],
                    "uid": uid,
                }
                rows, _ = measure(arr, target, anchor, masks, scales, chain, tag)
                if up == 500:
                    for row in rows:
                        earlier = refs[(uid, denoise, row["subset"], row["prefix_slots"])]
                        for metric in METRICS:
                            if row[metric] is not None:
                                np.testing.assert_allclose(
                                    row[metric], float(earlier[metric]), rtol=1e-10, atol=1e-10
                                )
                                metrics_checked += 1
                groups[up].extend(rows)
    out = HERE / "extension"
    out.mkdir(exist_ok=True)
    old_compact = compact(groups[500], "A6", 500)
    by_key = {(r["denoise"], r["partition"], r["subset"], r["prefix_slots"]): r for r in old_compact}
    for up in updates:
        server = None
        proof = {}
        if up != 500:
            score = args.diagnostics / f"step_{up:06d}" / "score.json"
            server = json.loads(score.read_text(encoding="utf-8"))
            assert (
                server["mode"] == "extend"
                and server["step"] == server["actual_updates"] == server["scheduler_position"] == up
            )
            assert server["cumulative_windows"] == 2 * up
            init = json.loads((args.diagnostics / "initial.json").read_text(encoding="utf-8"))
            parent = json.loads((FIT / "A6_saved_500.json").read_text(encoding="utf-8"))
            assert init["stage5_state_restored"] and init["step"] == init["real_old_updates"] == 500
            assert init["initial_parameter_sha"] == parent["parameter_sha"]
            files = [x.name for x in (args.diagnostics / f"step_{up:06d}").glob("*.npz")]
            assert set(files) == {x["name"] for x in packets[up]}
            proof = {
                "score_sha256": stage5.digest(score),
                "restored_parent_parameter_sha": parent["parameter_sha"],
                "actual_optimizer_updates": server["actual_updates"],
                "cumulative_window_draws": server["cumulative_windows"],
                "saved_trained_delta_sha256": server["delta"]["sha256"],
            }
        gates, criterion = check_server_gates(protocol, groups[up], groups[500], server, up)
        subset = compact(groups[up], "A6", up)
        publish_csv(out / f"u{up:04d}_run_horizons.csv", groups[up])
        publish_csv(out / f"u{up:04d}_summary.csv", subset)
        if up != 500:
            diff = []
            for row in subset:
                reference = by_key[(row["denoise"], row["partition"], row["subset"], row["prefix_slots"])]
                assert row["slots"] == reference["slots"] and row["sources"] == reference["sources"]
                diff.append(
                    {
                        **{
                            k: row[k]
                            for k in (
                                "condition",
                                "updates",
                                "denoise",
                                "partition",
                                "subset",
                                "prefix_slots",
                                "runs",
                                "sources",
                                "slots",
                            )
                        },
                        **{
                            f"change_from_500_{k}": row[k] - reference[k]
                            if row[k] is not None and reference[k] is not None
                            else None
                            for k in METRICS
                        },
                    }
                )
            publish_csv(out / f"u{up:04d}_paired_changes.csv", diff)
        result = {
            "condition": "A6",
            "updates": up,
            "protocol_sha256": ORIGINAL_HASH,
            "noise_payload_sha256": protocol["noise_float32_cpu_bytes_sha256"],
            "noise_file_sha256": protocol["noise_artifact_sha256"],
            "num_run_packets": len(packets[up]),
            "sources": sum(x["windows"] for x in packets[up]),
            "prefixes": list(PREFIXES),
            "comparison": "Ten-step primary on same fixed seed; both native 2- and 10-step included.",
            "matched_previous_baseline_values": metrics_checked,
            "packets": packets[up],
            "primary_gate_per_dev": gates,
            "primary_joint_gate": criterion if up != 500 else None,
            **proof,
        }
        publish(
            out / f"u{up:04d}_receipt.json",
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        )
        exposure = training_seen(args.diagnostics, up, exact_sources[up])
        if exposure is not None:
            details, summary, counts = exposure
            publish_csv(out / f"u{up:04d}_training_origins.csv", details)
            publish_csv(out / f"u{up:04d}_training_seen_summary.csv", summary)
            publish(out / f"u{up:04d}_training_seen.json", json.dumps(counts, indent=2) + "\n")
        print(
            up,
            sum(x["windows"] for x in packets[up]),
            metrics_checked,
            criterion if up != 500 else "reference",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path, default=STAGE6 / "training/extend/diagnostics")
    parser.add_argument("--updates", nargs="+", type=int, choices=(500, 1000, 2000), default=[500])
    main(parser.parse_args())
