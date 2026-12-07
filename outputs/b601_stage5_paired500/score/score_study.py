"""Score the frozen A6/A7 paired pilot from physical prediction packets and raw recordings."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

PAIR = Path(__file__).resolve().parents[1]
PROJECT = PAIR.parents[1]
LEGACY = PROJECT / "outputs/b601_algorithm_stage3/arm"
FROZEN_SHA = "792fa3b4daff822fddf3f680b42236cf35350dfe7a2316a220f115a999309d9b"
sys.path.insert(0, str(PROJECT / "examples/force_teacher"))
from score_b601_arm_plan import fk, load_end_chain, orientation_error_deg  # noqa: E402


def digest(path):
    """Return a SHA256 digest for the recorded source, protocol or prediction artifact."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ratio(a, b):
    """Unidentifiable ratios are absent instead of receiving an arbitrary zero."""
    return float(a / b) if b else None


def np_scalar(value):
    """Interpret string metadata saved using either Unicode or bytes."""
    item = np.asarray(value).item()
    return item.decode("ascii") if isinstance(item, bytes) else str(item)


def write_csv(path, rows):
    """Write a rectangular CSV only after all required packets validate."""
    if not rows:
        raise ValueError(f"No data to publish for {path.name}")
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def read_raw(corpus, uid, meta):
    """Materialize only the observed state/targets and actual Teacher evidence per frame."""
    root = corpus / meta["root"]
    (fpath,) = list((root / "data").rglob("*.parquet"))
    tab = pq.read_table(fpath, columns=["action", "observation.state", "frame_index"])
    state = np.array(tab["observation.state"].to_pylist(), np.float32)
    action = np.array(tab["action"].to_pylist(), np.float32)
    np.testing.assert_array_equal(tab["frame_index"].to_numpy(), np.arange(len(action)))
    assert state.shape == action.shape == (meta["recorded_frames"], 7)
    evidence = root / "teacher" / meta["episode_uid"]
    with (evidence / "frames.jsonl").open(encoding="utf-8") as f:
        frames = [json.loads(line) for line in f]
    with (evidence / "control.jsonl").open(encoding="utf-8") as f:
        controls = {r["tick_id"]: r for r in map(json.loads, f)}
    rows = [controls[f["control_tick_id"]] for f in frames]
    assert all(r["run_uid"] == uid for r in rows)
    sign = {r["close_sign"] for r in rows}
    assert len(sign) == 1 and sign.issubset({-1, 1})
    return {
        "action": action,
        "state": state,
        "clock": np.array([f["decision_anchor_ns"] for f in frames], np.int64),
        "source": np.array([r["gripper_action_source"] for r in rows]),
        "phase": np.array([f["teacher_phase"] for f in frames]),
        "close_sign": int(sign.pop()),
        "meta": meta,
    }


def check_native(directory, arm, update, uid, starts, raw, protocol):
    """Prove this packet predicts the agreed observation, targets, noise, axes and physical slots."""
    split = raw["meta"]["split"]
    path = directory / arm / f"step_{update:06d}" / f"{split}_{uid}.npz"
    export = json.loads((path.parent / "receipt.json").read_text(encoding="utf-8"))
    checkpoint = export["identity"]
    expected_identity = hashlib.sha256(json.dumps(checkpoint, sort_keys=True).encode()).hexdigest()
    expected_hash = digest(path)
    assert export["passed"] and checkpoint["arm"] == arm and checkpoint["update"] == update
    assert checkpoint["protocol_sha256"] == FROZEN_SHA and export["packages"][path.name] == expected_hash
    assert export["optimizer_updates"] == 0 and not export["grad_enabled"]
    assert export["noise_sha256"] == protocol["noise_float32_cpu_bytes_sha256"]
    with np.load(path, allow_pickle=False) as d:
        assert np_scalar(d["identity_sha256"]) == expected_identity
        assert np_scalar(d["uid"]) == uid and np_scalar(d["split"]) == split
        np.testing.assert_array_equal(d["frame"], starts)
        np.testing.assert_array_equal(d["anchor"], raw["state"][starts])
        ids = starts[:, None] + np.arange(50)
        dim = int(arm[1])
        target = d["target"]
        assert target.shape == (len(starts), 50, dim)
        np.testing.assert_array_equal(target, raw["action"][ids, :dim])
        assert d["valid"].shape == (len(starts), 50) and d["valid"].dtype == np.bool_ and d["valid"].all()
        assert np_scalar(d["noise_sha"]) == protocol["noise_float32_cpu_bytes_sha256"]
        values = {}
        for steps in protocol["denoising_steps"]:
            a = d[f"pred_{steps}"]
            if a.shape != target.shape or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError(f"Bad shape, dtype or numeric value: {path} {steps}")
            values[steps] = a.astype(np.float64)
    return values, {
        "arm": arm,
        "update": update,
        "uid": uid,
        "split": split,
        "origins": len(starts),
        "path": str(path.relative_to(directory)),
        "sha256": expected_hash,
        "checkpoint_weight_sha256": checkpoint["checkpoint_files"]["model.safetensors"],
    }


def read_old(uid, starts, raw):
    """Select exactly the same origins from the existing Stage 3 measured-history model."""
    split = "held" if raw["meta"]["split"] == "dev" else "train"
    path = LEGACY / "all_history_rel" / f"{split}_{uid[:8]}.npz"
    with np.load(path, allow_pickle=False) as d:
        assert np_scalar(d["uid"]) == uid
        loc = np.searchsorted(d["frame"], starts)
        np.testing.assert_array_equal(d["frame"][loc], starts)
        np.testing.assert_array_equal(d["anchor"][loc], raw["state"][starts])
        ids = starts[:, None] + np.arange(50)
        np.testing.assert_array_equal(d["target"][loc], raw["action"][ids])
        np.testing.assert_array_equal(d["timestamp_ns"][loc], raw["clock"][starts])
        assert d["valid"][loc].all()
        result = {}
        for steps in (2, 10):
            p = d[f"pred_{steps}"][loc]
            np.testing.assert_array_equal(
                p[:, :, :6], d[f"delta_{steps}"][loc] + raw["state"][starts, None, :6]
            )
            result[steps] = p.astype(np.float64)
    return result, digest(path)


def masks_for(starts, ids, meta):
    """Keep recording phases on actual target frames and high-motion on whole source windows."""
    masks = {
        "all": np.ones(ids.shape, dtype=bool),
        "high_motion": np.broadcast_to(np.isin(starts, meta["high_motion_origins"])[:, None], ids.shape),
    }
    for phase, bounds in {**meta.get("visual_phases", {}), "confirmed_air": meta["confirmed_air"]}.items():
        masks[phase] = (bounds[0] <= ids) & (ids < bounds[1])
    return masks


def measure_arm(prediction, truth, source, masks, labels, weights, chain, common):
    """Measure per-record physical errors, within-block trajectories, directions and nominal FK."""
    pred = prediction[:, :, :6]
    target = truth[:, :, :6]
    q = source[:, None, :6]
    p = pred - pred[:, :1]
    t = target - target[:, :1]
    p_from_q = pred - q
    t_from_q = target - q
    actual_xyz, actual_rot = fk(pred, chain)
    true_xyz, true_rot = fk(target, chain)
    distance = np.linalg.norm(actual_xyz - true_xyz, axis=-1) * 1000.0
    rot = orientation_error_deg(actual_rot, true_rot)
    shape_weights = np.asarray(weights[:3], dtype=np.float64)
    groups, axes = [], []
    for subset, mask in masks.items():
        if not mask.any():
            continue
        count = int(mask.sum())
        pp, tt = p[mask], t[mask]
        qp, qt = p_from_q[mask], t_from_q[mask]
        abs_error = np.abs(pred[mask] - target[mask])
        within = np.abs(tt) > 0.5
        from_q = np.abs(qt) > 0.5
        within_ok = (np.sign(tt) == np.sign(pp)) & within
        origin_ok = (np.sign(qt) == np.sign(qp)) & from_q
        scaled_true = tt[:, :3] / shape_weights
        scaled_pred = pp[:, :3] / shape_weights
        den = np.abs(scaled_true).sum()
        key = {**common, "subset": subset}
        groups.append(
            {
                **key,
                "origins": int(np.count_nonzero(mask.any(axis=1))),
                "slots": count,
                "axis_slots": count * 6,
                "six_mae_deg": float(abs_error.sum() / (6 * count)),
                "fk_mean_mm": float(distance[mask].mean()),
                "fk_p95_mm": float(np.quantile(distance[mask], 0.95)),
                "fk_mean_orientation_deg": float(rot[mask].mean()),
                "proximal_amplitude_ratio": ratio(np.abs(scaled_pred).sum(), den),
                "proximal_shape_error_vs_static": ratio(np.abs(scaled_pred - scaled_true).sum(), den),
                "within_direction_accuracy": ratio(within_ok.sum(), within.sum()),
                "within_direction_n": int(within.sum()),
                "source_direction_accuracy": ratio(origin_ok.sum(), from_q.sum()),
                "source_direction_n": int(from_q.sum()),
            }
        )
        for j, axis in enumerate(labels):
            axes.append(
                {
                    **key,
                    "axis": axis,
                    "physical_slots": count,
                    "mae_deg": float(abs_error[:, j].mean()),
                    "pred_within_mean_abs_deg": float(np.abs(pp[:, j]).mean()),
                    "true_within_mean_abs_deg": float(np.abs(tt[:, j]).mean()),
                    "within_amplitude_ratio": ratio(np.abs(pp[:, j]).sum(), np.abs(tt[:, j]).sum()),
                    "within_shape_error_vs_static": ratio(
                        np.abs(pp[:, j] - tt[:, j]).sum(), np.abs(tt[:, j]).sum()
                    ),
                    "within_direction_accuracy": ratio(within_ok[:, j].sum(), within[:, j].sum()),
                    "within_direction_n": int(within[:, j].sum()),
                    "source_direction_accuracy": ratio(origin_ok[:, j].sum(), from_q[:, j].sum()),
                    "source_direction_n": int(from_q[:, j].sum()),
                }
            )
    return groups, axes


def boundaries(starts, pred, target, common):
    """Evaluate only adjacent scored blocks; their source clocks span 50 decision slots."""
    pair = np.flatnonzero(np.diff(starts) == 50)
    if len(pair) == 0:
        return []
    delta = pred[pair + 1, 0, :6] - pred[pair, -1, :6]
    truth = target[pair + 1, 0, :6] - target[pair, -1, :6]
    error = np.abs(delta - truth)
    return [
        {
            **common,
            "adjacent_block_pairs": len(pair),
            "max_abs_jump_deg": float(np.abs(delta).max()),
            "teacher_max_abs_jump_deg": float(np.abs(truth).max()),
            "max_abs_excess_deg": float(error.max()),
            "p95_abs_excess_deg": float(np.quantile(error, 0.95)),
        }
    ]


def gripper_metrics(starts, predicted, raw, common):
    """Score angle and opening corrections, with true human release separated from hold micro-openings."""
    ids = starts[:, None] + np.arange(50)
    source = raw["source"][ids]
    phases = raw["phase"][ids]
    teacher = raw["action"][ids, 6].astype(np.float64)
    pred = predicted[:, :, 6]
    sign = raw["close_sign"]
    pred_inc = -sign * np.diff(pred, axis=1)
    teacher_inc = -sign * np.diff(teacher, axis=1)
    groups = []
    bins = {"all": np.ones(ids.shape, dtype=bool)}
    bins.update({"source_" + s: source == s for s in ("teleop", "transition", "teacher")})
    bins.update({"mode_" + s: phases == s for s in ("FOLLOW", "FOLLOW_WAIT_CLEAR", "FORCE_TRACK")})
    continuous_teleop = np.zeros(ids.shape, dtype=bool)
    continuous_teleop[:, 1:] = (source[:, 1:] == "teleop") & (source[:, :-1] == "teleop")
    bins["continuous_teleop_within_block"] = continuous_teleop
    if raw["meta"]["split"] == "dev":
        release_frame = raw["meta"]["effective_open"]
        bins["true_effective_open_and_next20"] = (ids >= release_frame) & (ids < release_frame + 21)
    for name, mask in bins.items():
        active = mask[:, 1:] & (np.abs(teacher_inc) > 1e-6)
        opening = mask[:, 1:] & (teacher_inc > 1e-6)
        closing = mask[:, 1:] & (teacher_inc < -1e-6)
        err = pred[mask] - teacher[mask]
        groups.append(
            {
                **common,
                "group": name,
                "slots": int(mask.sum()),
                "mae_gripper_deg": float(np.abs(err).mean()) if len(err) else None,
                "rmse_gripper_deg": float(np.sqrt(np.square(err).mean())) if len(err) else None,
                "nonzero_within_block_increments": int(active.sum()),
                "increment_direction_accuracy": ratio(
                    np.sum((np.sign(pred_inc) == np.sign(teacher_inc)) & active), active.sum()
                ),
                "opening_n": int(opening.sum()),
                "opening_correct": int(np.count_nonzero(opening & (pred_inc > 0))),
                "opening_direction_fraction": ratio(
                    np.count_nonzero(opening & (pred_inc > 0)), opening.sum()
                ),
                "closing_n": int(closing.sum()),
                "closing_correct": int(np.count_nonzero(closing & (pred_inc < 0))),
                "closing_direction_fraction": ratio(
                    np.count_nonzero(closing & (pred_inc < 0)), closing.sum()
                ),
            }
        )
    holding = (
        (source[:, 1:] == "teacher") & (phases[:, 1:] == "FORCE_TRACK") & (phases[:, :-1] == "FORCE_TRACK")
    )
    events = []
    for name, mask in (
        ("hold_opening_all", holding & (teacher_inc > 0)),
        ("hold_micro_open_0_to_0.5deg", holding & (teacher_inc > 0) & (teacher_inc <= 0.5)),
    ):
        truth, est = teacher_inc[mask], pred_inc[mask]
        events.append(
            {
                **common,
                "event": name,
                "increments": len(truth),
                "true_mean_open_deg": float(truth.mean()) if len(truth) else None,
                "pred_mean_open_deg": float(est.mean()) if len(est) else None,
                "open_direction_fraction": ratio(np.sum(est > 0), len(est)),
                "open_increment_mae_deg": float(np.abs(est - truth).mean()) if len(est) else None,
            }
        )
    release_rows = []
    if raw["meta"]["split"] == "dev":
        tick = raw["meta"]["effective_open"]
        assert raw["source"][tick - 1] == "teacher" and raw["source"][tick] == "teleop"
        locations = {int(frame): (i, k) for i, chunk in enumerate(ids) for k, frame in enumerate(chunk)}

        def at(t):
            return float(pred[locations[t]])

        def true_at(t):
            return float(raw["action"][t, 6])

        at0, t0 = at(tick - 1), true_at(tick - 1)
        for h in range(21):
            dst = tick + h
            release_rows.append(
                {
                    **common,
                    "release_frame": tick,
                    "relative_slot": h,
                    "frozen_reporting_milestone": h in (0, 4, 9, 20),
                    "absolute_frame": dst,
                    "actual_time_from_last_hold_ms": float(
                        (raw["clock"][dst] - raw["clock"][tick - 1]) / 1e6
                    ),
                    "gripper_deg": at(dst),
                    "teacher_gripper_deg": true_at(dst),
                    "absolute_error_deg": abs(at(dst) - true_at(dst)),
                    "single_step_open_deg": -sign * (at(dst) - at(dst - 1)),
                    "teacher_single_step_open_deg": -sign * (true_at(dst) - true_at(dst - 1)),
                    "target_is_new_chunk_first_slot": locations[dst][1] == 0,
                    "open_travel_from_last_hold_deg": -sign * (at(dst) - at0),
                    "teacher_open_travel_from_last_hold_deg": -sign * (true_at(dst) - t0),
                    "crossed_plan_boundary": locations[dst][0] != locations[tick - 1][0],
                }
            )
        tvals = np.array([true_at(i) for i in range(tick - 1, tick + 21)])
        pvals = np.array([at(i) for i in range(tick - 1, tick + 21)])
        tdelta, pdelta = -sign * np.diff(tvals), -sign * np.diff(pvals)
        active = tdelta > 1e-6
        events.append(
            {
                **common,
                "event": "release_first21_positive_teacher_increments",
                "increments": int(active.sum()),
                "true_mean_open_deg": float(tdelta[active].mean()),
                "pred_mean_open_deg": float(pdelta[active].mean()),
                "open_direction_fraction": ratio(np.sum(pdelta[active] > 0), active.sum()),
                "open_increment_mae_deg": float(np.abs(tdelta[active] - pdelta[active]).mean()),
            }
        )
    return groups, events, release_rows


def compare_reference_table(rows):
    """Require exact-window agreement with the prior independent Stage 5 coordinate audit."""
    path = PROJECT / "outputs/b601_stage5_native/data/within_chunk_metrics.csv"
    with path.open(encoding="utf-8", newline="") as f:
        previous = [
            r
            for r in csv.DictReader(f)
            if r["model"] == "all_history_rel" and r["subset"] in {"complete_grid", "high_motion_grid"}
        ]
    lookup = {
        (r["uid"], r["denoise"], r["subset"]): r
        for r in rows
        if r["condition"] == "old_force_vla" and r["split"] == "dev"
    }
    for r in previous:
        name = "all" if r["subset"] == "complete_grid" else "high_motion"
        now = lookup[(r["run_uid"], int(r["steps"]), name)]
        assert now["slots"] == int(r["physical_slots"])
        for k0, k1 in [
            ("mae_six_deg", "six_mae_deg"),
            ("proximal_amplitude_ratio", "proximal_amplitude_ratio"),
            ("proximal_shape_error_vs_static", "proximal_shape_error_vs_static"),
        ]:
            np.testing.assert_allclose(now[k1], float(r[k0]), rtol=2e-6, atol=2e-6)
    return len(previous)


def main(args):
    """Validate independent observations and every required prediction before publishing scores."""
    assert digest(args.protocol) == FROZEN_SHA
    prot = json.loads(args.protocol.read_text(encoding="utf-8"))
    noise_path = args.protocol.parent / prot["noise_artifact"]
    noise = np.load(noise_path, allow_pickle=False)
    assert (
        digest(noise_path) == prot["noise_artifact_sha256"]
        and noise.shape == (1, 50, 32)
        and noise.dtype == np.dtype("<f4")
    )
    assert hashlib.sha256(noise.tobytes()).hexdigest() == prot["noise_float32_cpu_bytes_sha256"]
    assert digest(LEGACY / "B601-DM.urdf") == prot["raw_sources_sha256"]["B601-DM.urdf"]
    chain = load_end_chain(LEGACY / "B601-DM.urdf")
    groups, axes, bounds, grips, events, releases = [], [], [], [], [], []
    training_origins = []
    readers, archives = [], {}
    for uid, source_list in prot["starts_by_run"].items():
        meta = prot["runs"][uid]
        raw = read_raw(args.corpus, uid, meta)
        starts = np.array(source_list, dtype=int)
        ids = starts[:, None] + np.arange(50)
        truth = raw["action"][ids].astype(np.float64)
        observed = raw["state"][starts].astype(np.float64)
        masks = masks_for(starts, ids, meta)
        predictions = {
            ("teacher_oracle", 0, 0): truth,
            ("source_hold", 0, 0): np.broadcast_to(observed[:, None, :], truth.shape),
            ("teacher_first_static", 0, 0): np.broadcast_to(truth[:, :1], truth.shape),
        }
        old, archives[uid] = read_old(uid, starts, raw)
        for step, p in old.items():
            predictions[("old_force_vla", 0, step)] = p
        if not args.references_only:
            for arm in prot["conditions"]:
                for update in args.updates:
                    chosen, receipt = check_native(args.predictions, arm, update, uid, starts, raw, prot)
                    readers.append(receipt)
                    for step, p in chosen.items():
                        predictions[(arm, update, step)] = p
        for (arm, update, step), pred in predictions.items():
            common = {
                "condition": arm,
                "updates": update,
                "denoise": step,
                "split": meta["split"],
                "uid": uid,
            }
            grouped, per_axis = measure_arm(
                pred, truth, observed, masks, prot["arms"], prot["fixed_axis_scales_deg"], chain, common
            )
            groups.extend(grouped)
            axes.extend(per_axis)
            bounds.extend(boundaries(starts, pred, truth, common))
            if meta["split"] == "train":
                diff = np.abs(pred[:, :, :6] - truth[:, :, :6]).mean(axis=(1, 2))
                within_true = (truth[:, :, :3] - truth[:, :1, :3]) / np.asarray(
                    prot["fixed_axis_scales_deg"][:3]
                )
                within_pred = (pred[:, :, :3] - pred[:, :1, :3]) / np.asarray(
                    prot["fixed_axis_scales_deg"][:3]
                )
                for i, frame in enumerate(starts):
                    denom = np.abs(within_true[i]).sum()
                    training_origins.append(
                        {
                            **common,
                            "frame": int(frame),
                            "six_mae_deg": float(diff[i]),
                            "proximal_amplitude_ratio": ratio(np.abs(within_pred[i]).sum(), denom),
                            "proximal_shape_error_vs_static": ratio(
                                np.abs(within_pred[i] - within_true[i]).sum(), denom
                            ),
                        }
                    )
            if arm in ("A7", "teacher_oracle", "old_force_vla", "source_hold", "teacher_first_static"):
                g, e, r = gripper_metrics(starts, pred, raw, common)
                grips.extend(g)
                events.extend(e)
                releases.extend(r)
    check_count = compare_reference_table(groups)
    for row in groups:
        if row["condition"] == "teacher_oracle":
            assert (
                row["six_mae_deg"] == 0 and row["fk_mean_mm"] == 0 and row["fk_mean_orientation_deg"] < 1e-5
            )
        if (
            row["condition"] in ("source_hold", "teacher_first_static")
            and row["proximal_shape_error_vs_static"] is not None
        ):
            np.testing.assert_allclose(row["proximal_shape_error_vs_static"], 1.0)
            assert row["proximal_amplitude_ratio"] == 0.0
    if args.references_only:
        print(
            f"Verified {len(archives)} old model files, {check_count} prior metric rows and {len(groups)} CPU reference groups."
        )
        return
    assert Counter(r["split"] for r in readers) == {
        "dev": 4 * len(args.updates),
        "train": 16 * len(args.updates),
    }
    args.output.mkdir(exist_ok=True, parents=True)
    for filename, rows in (
        ("arm_metrics", groups),
        ("axis_metrics", axes),
        ("block_boundaries", bounds),
        ("gripper_sources", grips),
        ("gripper_events", events),
        ("gripper_release", releases),
        ("training_origin_metrics", training_origins),
    ):
        write_csv(args.output / f"{filename}.csv", rows)
    receipt = {
        "protocol_sha256": FROZEN_SHA,
        "scorer_sha256": digest(Path(__file__)),
        "updates": args.updates,
        "legacy_npz_sha256": archives,
        "native_packets": readers,
        "prior_held_metric_rows_verified": check_count,
        "teacher_identity": True,
        "source_and_first_slot_static_checks": True,
        "physical_robot_runs": 0,
    }
    (args.output / "score_receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Scored {len(readers)} native packets and {len(groups)} run/phase/condition combinations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PAIR / "protocol.json")
    parser.add_argument("--corpus", type=Path, default=Path.home() / "work/force-vla/data/b601_demos")
    parser.add_argument("--predictions", type=Path, default=PAIR / "predictions")
    parser.add_argument("--output", type=Path, default=PAIR / "score/results")
    parser.add_argument("--updates", type=int, nargs="+", choices=(300, 500), default=[300, 500])
    parser.add_argument("--references-only", action="store_true")
    main(parser.parse_args())
