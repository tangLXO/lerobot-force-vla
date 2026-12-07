"""CPU replay of frozen B601 plans, source-time control baselines and horizon error decomposition."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
PAIR = PROJECT / "outputs/b601_stage5_paired500"
sys.path.insert(0, str(PAIR / "score"))
import score_study as stage5  # noqa: E402

PREFIXES = (1, 5, 10, 20, 50)
SLOTS = np.arange(50)
HISTORY_NS = 100_000_000
CORPUS = Path.home() / "work/force-vla/data/b601_demos"


def load_feedback(raw, meta):
    """Get true host receipt times for each measured joint and each previous completed command."""
    path = CORPUS / meta["root"] / "teacher" / meta["episode_uid"] / "frames.jsonl"
    with path.open(encoding="utf-8") as f:
        frames = [json.loads(line) for line in f]
    names = tuple(j["name"] for j in frames[0]["joint_feedback"][:6])
    assert all(tuple(j["name"] for j in f["joint_feedback"][:6]) == names for f in frames)
    ts = np.array(
        [[j["receive_timestamp_ns"] for j in f["joint_feedback"][:6]] for f in frames], dtype=np.int64
    )
    seq = np.array([[j["receive_sequence"] for j in f["joint_feedback"][:6]] for f in frames], dtype=np.int64)
    end = np.array([f["send_end_ns"] for f in frames], dtype=np.int64)
    pos = np.asarray([[j["position_deg"] for j in f["joint_feedback"][:6]] for f in frames], dtype=np.float32)
    np.testing.assert_array_equal(pos, raw["state"][:, :6])
    assert np.all(ts <= raw["clock"][:, None]) and np.all(end >= raw["clock"])
    assert np.all(np.diff(ts, axis=0) >= 0) and np.all(np.diff(seq, axis=0) >= 0)
    # The timestamp plus its receive sequence identifies a real distinct measurement.
    assert np.array_equal(np.diff(ts, axis=0) == 0, np.diff(seq, axis=0) == 0)
    assert np.all(np.diff(end) > 0)
    return ts, end


def forecast(frame, anchor, known_times, known_values, q0, *, previous_commands):
    """Estimate each velocity only from prefix observations that had arrived by the source time."""
    last = frame if previous_commands else frame + 1
    plan = np.empty((50, 6), dtype=np.float64)
    evidence = []
    for j in range(6):
        stamps = known_times[:last, j]
        xy = known_values[:last, j]
        indices = np.flatnonzero((stamps <= anchor) & (stamps >= anchor - HISTORY_NS))
        if len(indices):
            indices = indices[np.r_[True, np.diff(stamps[indices]) > 0]]
        if len(indices):
            st = stamps[indices]
            vals = xy[indices].astype(np.float64)
            rel = (st - st[-1]).astype(np.float64) * 1e-9
            cent = rel - rel.mean()
            v = float((cent @ (vals - vals.mean())) / (cent @ cent)) if len(st) > 1 else 0.0
            baseline = vals[-1] + v * ((anchor - st[-1]) * 1e-9) if previous_commands else q0[j]
            lo, hi, max_index = int(st[0]), int(st[-1]), int(indices[-1])
            assert hi <= anchor and max_index < (frame if previous_commands else frame + 1)
        else:
            v, baseline = 0.0, q0[j]
            lo = hi = max_index = None
        # Only the nominal future 20 ms schedule is known at inference.
        plan[:, j] = baseline + v * (SLOTS / 50)
        evidence.append(
            {
                "axis_index": j,
                "n_distinct_received": len(indices),
                "earliest_receive_ns": lo,
                "latest_receive_ns": hi,
                "last_frame_used": max_index,
                "origin_command_deg": float(baseline),
                "velocity_deg_s": v,
            }
        )
    return plan, evidence


def causal_baselines(starts, raw, meta, uid):
    """Build both a measured-feedback comparator and a separately identified Teacher-history replay."""
    ts, end = load_feedback(raw, meta)
    forecasts, audit = {}, []
    for name, times, vals, is_cmd in (
        ("q_history_velocity", ts, raw["state"][:, :6], False),
        ("past_submitted_velocity", np.broadcast_to(end[:, None], ts.shape), raw["action"][:, :6], True),
    ):
        plans = []
        for frame in starts:
            clock = int(raw["clock"][frame])
            q = raw["state"][frame, :6]
            plan, trace = forecast(frame, clock, times, vals, q, previous_commands=is_cmd)
            # A source truncated in storage after its own frame must give identical output.
            truncated, _ = forecast(
                frame, clock, times[: frame + 1], vals[: frame + 1], q, previous_commands=is_cmd
            )
            np.testing.assert_array_equal(plan, truncated)
            if is_cmd:
                # Even removing the entire current Teacher command cannot change this forecast.
                without_current, _ = forecast(
                    frame, clock, times[:frame], vals[:frame], q, previous_commands=True
                )
                np.testing.assert_array_equal(plan, without_current)
            plans.append(plan)
            audit.extend(
                {
                    "uid": uid,
                    "split": meta["split"],
                    "source_frame": int(frame),
                    "source_anchor_ns": clock,
                    "comparator": name,
                    **row,
                }
                for row in trace
            )
        forecasts[name] = np.stack(plans)
    return forecasts, audit


def measure(pred, target, observed, masks, scale, chain, common):
    """Quantify first-slot error, within-block shape, signed cross term and aligned absolute position."""
    target, pred = target[:, :, :6], pred[:, :, :6]
    source_error = pred[:, :1] - target[:, :1]
    tp = target - target[:, :1]
    pp = pred - pred[:, :1]
    shape_error = pp - tp
    physical_error = pred - target
    np.testing.assert_allclose(physical_error, source_error + shape_error, rtol=1e-11, atol=1e-11)
    xyz, rot = stage5.fk(pred, chain)
    target_xyz, target_rot = stage5.fk(target, chain)
    aligned_xyz, _ = stage5.fk(target[:, :1] + pp, chain)
    dist = np.linalg.norm(xyz - target_xyz, axis=-1) * 1000
    aligned_dist = np.linalg.norm(aligned_xyz - target_xyz, axis=-1) * 1000
    orient = stage5.orientation_error_deg(rot, target_rot)
    rows, axes = [], []
    for family, subset_mask in masks.items():
        for n in PREFIXES:
            prefix = subset_mask & (SLOTS[None, :] < n)
            if not prefix.any():
                continue
            # In phase subsets, the first slot is always that of the original plan, even if outside the phase.
            key = {**common, "subset": family, "prefix_slots": n}
            se = np.broadcast_to(source_error, pred.shape)[prefix]
            sh = shape_error[prefix]
            e = physical_error[prefix]
            pd, td = pp[prefix], tp[prefix]
            proximal_true = td[:, :3] / scale
            proximal_pred = pd[:, :3] / scale
            denom = np.abs(proximal_true).sum()
            v = np.abs(td) > 0.5
            mae_axis = np.abs(e).mean(0)
            in_window = np.any(prefix, axis=1)
            ending = subset_mask[:, n - 1]
            mse = float(np.mean(e * e))
            init_sq = float(np.mean(se * se))
            sh_sq = float(np.mean(sh * sh))
            cross = float(2 * np.mean(se * sh))
            assert abs(mse - init_sq - sh_sq - cross) < 1e-8 * max(mse, 1)
            row = {
                **key,
                "sources": int(in_window.sum()),
                "slots": int(prefix.sum()),
                "mae_deg": float(np.abs(e).mean()),
                "rmse_deg": float(np.sqrt(mse)),
                "source_first_target_mae_deg": float(np.abs(source_error[in_window]).mean()),
                "first_error_mae_weighted_by_slots_deg": float(np.abs(se).mean()),
                "aligned_shape_mae_deg": float(np.abs(sh).mean()),
                "signed_cross_mse_deg2": cross,
                "total_mse_deg2": mse,
                "source_mse_deg2": init_sq,
                "shape_mse_deg2": sh_sq,
                "proximal_amplitude": stage5.ratio(np.abs(proximal_pred).sum(), denom),
                "proximal_shape_relative_to_static": stage5.ratio(
                    np.abs(proximal_pred - proximal_true).sum(), denom
                ),
                "proximal_signed_projection_gain": stage5.ratio(
                    np.sum(proximal_pred * proximal_true), np.sum(proximal_true**2)
                ),
                "direction_accuracy": stage5.ratio(
                    np.count_nonzero(v & (np.sign(pd) == np.sign(td))), v.sum()
                ),
                "direction_support": int(v.sum()),
                "fk_mm": float(dist[prefix].mean()),
                "first_teacher_aligned_fk_mm": float(aligned_dist[prefix].mean()),
                "orientation_deg": float(orient[prefix].mean()),
                "last_slot_count": int(ending.sum()),
                "last_slot_mae_deg": float(np.abs(physical_error[ending, n - 1]).mean())
                if ending.any()
                else None,
                "last_slot_aligned_shape_mae_deg": float(np.abs(shape_error[ending, n - 1]).mean())
                if ending.any()
                else None,
                "last_slot_fk_mm": float(dist[ending, n - 1].mean()) if ending.any() else None,
            }
            rows.append(row)
            for j in range(6):
                nv = np.abs(td[:, j]) > 0.5
                axes.append(
                    {
                        **key,
                        "axis_index": j,
                        "physical_slots": int(prefix.sum()),
                        "first_mae_deg": float(np.abs(source_error[in_window, 0, j]).mean()),
                        "command_mae_deg": float(mae_axis[j]),
                        "shape_mae_deg": float(np.abs(sh[:, j]).mean()),
                        "teacher_abs_excursion_deg": float(np.abs(td[:, j]).mean()),
                        "pred_abs_excursion_deg": float(np.abs(pd[:, j]).mean()),
                        "signed_direction_accuracy": stage5.ratio(
                            np.count_nonzero(nv & (np.sign(pd[:, j]) == np.sign(td[:, j]))), nv.sum()
                        ),
                        "direction_support": int(nv.sum()),
                    }
                )
    return rows, axes


def main():
    """Replay all existing predictions, including training diagnostics and fixed development phases."""
    protocol = json.loads((PAIR / "protocol.json").read_text(encoding="utf-8"))
    assert stage5.digest(PAIR / "protocol.json") == stage5.FROZEN_SHA
    chain = stage5.load_end_chain(stage5.LEGACY / "B601-DM.urdf")
    scales = np.asarray(protocol["fixed_axis_scales_deg"][:3])
    metrics, axes, velocity_rows = [], [], []
    trajectory_rows = []
    reference_count = 0
    with (PAIR / "score/results/arm_metrics.csv").open(encoding="utf-8") as f:
        stage5rows = {
            (r["condition"], int(r["updates"]), int(r["denoise"]), r["uid"], r["subset"]): r
            for r in csv.DictReader(f)
        }
    for uid, origins in protocol["starts_by_run"].items():
        meta = protocol["runs"][uid]
        raw = stage5.read_raw(CORPUS, uid, meta)
        starts = np.asarray(origins)
        ids = starts[:, None] + SLOTS
        q = raw["state"][starts].astype(np.float64)
        a = raw["action"][ids].astype(np.float64)
        masks = stage5.masks_for(starts, ids, meta)
        preds = {
            ("teacher_oracle", 0, 0): a,
            ("source_hold", 0, 0): np.broadcast_to(q[:, None, :], a.shape),
            ("teacher_first_static", 0, 0): np.broadcast_to(a[:, :1], a.shape),
        }
        past, proof = causal_baselines(starts, raw, meta, uid)
        velocity_rows.extend(proof)
        for key, val in past.items():
            preds[(key, 0, 0)] = val
        old, _ = stage5.read_old(uid, starts, raw)
        for steps, arr in old.items():
            preds[("old_force_vla", 0, steps)] = arr
        for condition in ("A6", "A7"):
            for update in (300, 500):
                out, _ = stage5.check_native(
                    PAIR / "predictions", condition, update, uid, starts, raw, protocol
                )
                for step, arr in out.items():
                    preds[condition, update, step] = arr
        if meta["split"] == "dev":
            for phase, (first, last) in meta["visual_phases"].items():
                if phase == "approach":
                    continue
                for frame in range(first, last):
                    origin = 50 * (frame // 50)
                    loc = np.searchsorted(starts, origin)
                    for j, axis in enumerate(protocol["arms"]):
                        trajectory_rows.append(
                            {
                                "uid": uid,
                                "phase": phase,
                                "axis": axis,
                                "frame": frame,
                                "source_frame": origin,
                                "slot": frame - origin,
                                "decision_anchor_ns": int(raw["clock"][frame]),
                                "time_s_from_first_anchor": float(
                                    (raw["clock"][frame] - raw["clock"][0]) / 1e9
                                ),
                                "teacher_submitted_deg": float(raw["action"][frame, j]),
                                "recorded_feedback_deg": float(raw["state"][frame, j]),
                                **{
                                    f"{arm}_500_{n}step_deg": float(
                                        preds[arm, 500, n][loc, frame - origin, j]
                                    )
                                    for arm in ("A6", "A7")
                                    for n in (2, 10)
                                },
                            }
                        )
        for (cond, update, denoise), pred in preds.items():
            info = {
                "condition": cond,
                "updates": update,
                "denoise": denoise,
                "split": meta["split"],
                "uid": uid,
            }
            m, per = measure(pred, a, q, masks, scales, chain, info)
            for row in m:
                addr = (cond, update, denoise, uid, row["subset"])
                if row["prefix_slots"] == 50 and addr in stage5rows:
                    ref = stage5rows[addr]
                    np.testing.assert_allclose(
                        [row["mae_deg"], row["fk_mm"]],
                        [float(ref["six_mae_deg"]), float(ref["fk_mean_mm"])],
                        rtol=1e-9,
                        atol=1e-9,
                    )
                    reference_count += 1
            metrics.extend(m)
            axes.extend(per)
    stage5.write_csv(HERE / "horizon_metrics.csv", metrics)
    stage5.write_csv(HERE / "horizon_axes.csv", axes)
    stage5.write_csv(HERE / "causal_velocity_sources.csv", velocity_rows)
    stage5.write_csv(HERE / "phase_trajectory_source.csv", trajectory_rows)
    summary = {
        "protocol_sha256": stage5.FROZEN_SHA,
        "reevaluated_native_packets": 40,
        "prefixes": list(PREFIXES),
        "full_length_previous_rows_matched": reference_count,
        "source_run_counts": {"train": 8, "dev": 2},
        "causal_velocity_lookback_ms": 100,
        "future_schedule_ms": 20,
        "actual_future_timestamps_used_for_velocity_forecasts": False,
        "slope_estimator": "OLS of distinct same-joint host receive observations in trailing 100ms, including the current observation; q0 stays measured. Prior submitted reference uses only successfully submitted labels from strictly earlier frames received by t, and extrapolates last completed label from its send_end to t+k/50. If there is no earlier command, use measured q0 and zero velocity.",
        "verified_truncation_at_source": True,
        "verified_removal_of_current_teacher_command_for_past_submitted_baseline": True,
        "scored_metrics": len(metrics),
        "per_axis_rows": len(axes),
    }
    (HERE / "motion_receipt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(reference_count, len(metrics), len(axes), len(velocity_rows))


if __name__ == "__main__":
    main()
