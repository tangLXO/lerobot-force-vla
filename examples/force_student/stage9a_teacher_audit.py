"""Read-only paired native-rate analysis on ten hash-checked Teacher grasps. No model fitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from stage9a_export import read_recording
from stage9a_response import ProbeTrial

from lerobot.force_student.contact_response import HORIZONS_MS, MS, encode_history
from lerobot.force_student.pilot_data import CONTRACT_PATH, load_pilot_data, sha256_file

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/b601_stage9a"
SIDES = ["force_left_N", "force_right_N"]


def slope_ns(time, values):
    seconds = (time - time[-1]) / 1e9
    centered = seconds - np.mean(seconds)
    return centered @ (values - values.mean(0)) / (centered @ centered)


def clock_check(episode, config):
    ticks = episode.ticks.assign(physical_context=episode.ticks.history_start_frame)
    raw = episode.native
    trial = ProbeTrial.read(ticks, raw, max_gap_ms=config["max_control_gap_ms"])
    t = ticks.decision_anchor_ns.to_numpy()
    examples = []
    active = np.flatnonzero(ticks.valid_feedback_label.to_numpy())
    for i in active[[len(active) // 4, len(active) // 2, 3 * len(active) // 4]]:
        anchor = int(t[i])
        truncated = ProbeTrial.read(
            ticks.iloc[: i + 1],
            raw[raw.arrival_timestamp_ns <= anchor],
            max_gap_ms=config["max_control_gap_ms"],
        )
        kwargs = {
            "decision_ns": anchor,
            "max_age_ms": tuple(config["current_max_age_ms"]),
            "start_ns": int(t[np.searchsorted(trial.boundary, trial.boundary[i])]),
        }
        a, b = (encode_history(s.force, s.position, s.commands, **kwargs) for s in (trial, truncated))
        for field in ("bins", "state", "baseline", "force_trend_n_s", "reference_deg"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
        # Excluding the current wire result entirely must leave every history value intact.
        before = trial.commands.source_ns.searchsorted(anchor, side="right") - 1
        if not trial.commands.source_ns[before] < ticks.grip_send_end_ns.iat[i]:
            raise ValueError("Current candidate leaked into command history")
        examples.append(int(ticks.tick_id.iat[i]))
    base = ticks.loc[ticks.valid_feedback_label]
    next_frame = base.frame_index.to_numpy() + 1
    if (next_frame >= len(ticks)).any():
        raise ValueError("Expected one subsequent observation for each archived Teacher correction")
    lag = (ticks.grip_rx_ns.to_numpy()[next_frame] - base.grip_send_end_ns.to_numpy()) / MS
    wire_lag = (ticks.grip_rx_ns.to_numpy()[next_frame] - base.grip_write_end_ns.to_numpy()) / MS
    return (
        {
            "run_uid": episode.run_uid,
            "split": episode.split,
            "cutoff_verified_tick_ids": examples,
            "feedback_origins": len(base),
            "same_or_prior_q_at_next_tick": int((lag <= 0).sum()),
            "duplicated_position_receipts": int(ticks.duplicated(["grip_rx_seq", "grip_rx_ns"]).sum()),
            "device_force_stamps_present": int(raw.hardware_timestamp_ns.notna().sum()),
        },
        lag,
        wire_lag,
    )


def audit(episode):
    t = episode.ticks
    r = episode.native.sort_values(["timestamp_ns", "sequence"]).reset_index(drop=True)
    rf = r[SIDES].to_numpy(float)
    rt, ra = r.timestamp_ns.to_numpy(), r.arrival_timestamp_ns.to_numpy()
    valid = r.is_valid.to_numpy() & np.isfinite(rf).all(1)
    tick_idx = pd.Index(r.sequence).get_indexer(t.force_sequence)
    if (tick_idx < 0).any():
        raise ValueError("Selected control sequence missing from native stream")
    np.testing.assert_allclose(rf[tick_idx], t[SIDES], rtol=0, atol=1e-6)
    anchors = t.decision_anchor_ns.to_numpy()
    if (ra[tick_idx] > anchors).any() or (rt[tick_idx] > anchors).any():
        raise ValueError("Force seen after the Owner decision")
    rows, peak_misses = [], []
    okay = (t.current_force_valid & t.contact).to_numpy()
    for i in np.flatnonzero(okay):
        if i < 2 or not okay[i - 2 : i + 1].all() or t.observation_start_frame.iat[i] > i - 2:
            continue
        ix = tick_idx[i - 2 : i + 1]
        if not (np.diff(ix) > 0).all():
            continue
        all_ix = np.arange(ix[0], ix[-1] + 1)
        all_ix = all_ix[(ra[all_ix] <= anchors[i]) & valid[all_ix]]
        if len(all_ix) < 3:
            continue
        # Both fits use exactly the same first/last measurements and the same current force.
        low = slope_ns(rt[ix], rf[ix])
        high = slope_ns(rt[all_ix], rf[all_ix])
        now = rf[ix[-1]]
        within = all_ix[all_ix >= ix[-2]]
        peak_misses.append(np.maximum(0, rf[within].max(0) - np.maximum(rf[ix[-2]], now)))
        labels = []
        for ms in HORIZONS_MS:
            target = anchors[i] + ms * MS
            j = int(rt.searchsorted(target))
            if j == 0 or j == len(rt):
                break
            label = j if rt[j] - target < target - rt[j - 1] else j - 1
            end = int(anchors.searchsorted(rt[label]))
            if (
                not valid[label]
                or abs(rt[label] - target) > 2_531_000
                or end >= len(t)
                or t.observation_start_frame.iat[end] > i
            ):
                break
            labels.append((label, ms))
        if len(labels) != len(HORIZONS_MS):
            continue
        for j, ms in labels:
            elapsed = (anchors[i] + ms * MS - rt[ix[-1]]) / 1e9
            truth = rf[j] - now
            errors = [abs(v * elapsed - truth) for v in (np.zeros(2), low, high)]
            rows.append([episode.run_uid, episode.split, ms, len(all_ix), *np.concatenate(errors)])
    columns = ["run_uid", "split", "horizon_ms", "native_count"]
    columns.extend(
        f"{method}_{side}" for method in ("hold", "tick50", "native400") for side in ("left", "right")
    )
    grouped = (
        pd.DataFrame(rows, columns=columns)
        .groupby(columns[:3], as_index=False)
        .agg(
            origins=("native_count", "size"),
            native_samples_mean=("native_count", "mean"),
            **{c: (c, "mean") for c in columns[4:]},
        )
    )
    missing = np.asarray(peak_misses)
    return grouped, {
        "run_uid": episode.run_uid,
        "split": episode.split,
        "contact_intervals": len(missing),
        "source_rows": len(r),
        "control_rows": len(t),
        "peak_excess_p95_N_LR": np.quantile(missing, 0.95, axis=0).tolist(),
        "peak_excess_max_N_LR": missing.max(0).tolist(),
        "over_0_05N_either": int((missing.max(1) > 0.05).sum()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUT)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    episodes = load_pilot_data(ROOT)
    index = json.loads(
        (ROOT / "outputs/model_development_20261126/teacher_pilot_index.json").read_text(encoding="utf-8")
    )
    meta = index["episodes"][0]
    archive_episode = next(e for e in episodes if e.episode_uid == meta["episode_uid"])
    ticks, native, receipt = read_recording(ROOT / meta["root"], meta["episode_uid"])
    aligned = ticks.set_index("tick_id").loc[archive_episode.ticks.tick_id]
    for key in (
        "q_sent_deg",
        "q_measured_deg",
        "grip_rx_ns",
        "grip_rx_seq",
        "grip_send_end_ns",
        "decision_anchor_ns",
        "contact",
    ):
        np.testing.assert_array_equal(aligned[key], archive_episode.ticks[key])
    for key in ("force_left_N", "force_right_N", "timestamp_ns", "arrival_timestamp_ns", "sequence"):
        np.testing.assert_array_equal(native[key], archive_episode.native[key])
    rebuilt = ProbeTrial.read(ticks, native, max_gap_ms=60)
    receipt.update(
        verified_saved_frames=len(aligned),
        extra_control_rows_preserved=len(ticks) - len(aligned),
        source_angles=len(rebuilt.position.value),
        successful_commands=len(rebuilt.commands.value),
        raw_checked=len(native),
    )
    (args.output / "export_check.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    results = [audit(e) for e in episodes]
    table = pd.concat([x[0] for x in results], ignore_index=True)
    table.to_csv(args.output / "sampling_by_grasp.csv", index=False)
    columns = [c for c in table if c.endswith(("_left", "_right"))]
    means = table.groupby(["split", "horizon_ms"])[columns].mean().reset_index()
    raw_report = {
        "source_contract_sha256": sha256_file(ROOT / CONTRACT_PATH),
        "trial_equal_mae_N": means.to_dict("records"),
        "native_peaks": [x[1] for x in results],
        "method": "Paired, parameter-free linear fits on the three Owner-selected measurements or all available native samples over their identical source span. Contact at the three past ticks. Both predict from the same current pair with the nominal decision-to-target horizon plus known current measurement age.",
    }
    (args.output / "sampling_audit.json").write_text(
        json.dumps(raw_report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    config = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))["response"]
    checks = [clock_check(e, config) for e in episodes]
    probe_fields = {"known_at_ns", "candidate_delta_deg", "hold_until_ns"}
    missing_probe_fields = {e.run_uid: sorted(probe_fields - set(e.ticks.columns)) for e in episodes}
    registered = 0
    for e in episodes:
        if not missing_probe_fields[e.run_uid]:
            t = e.ticks
            registered += int(
                (
                    t.candidate_delta_deg.notna()
                    & t.known_at_ns.le(t.decision_anchor_ns)
                    & t.hold_until_ns.gt(t.decision_anchor_ns)
                ).sum()
            )
    lag = np.concatenate([x[1] for x in checks])
    wire_lag = np.concatenate([x[2] for x in checks])
    archive = ROOT / "outputs/b601_contact_dynamics_pilot/force_prediction_samples_wide_ridge.parquet"
    labels = pd.read_parquet(archive)
    col = "intervening_submissions_for_interpretation_only"
    coverage = []
    for ms in HORIZONS_MS:
        by_time = labels[labels.horizon_ms.eq(ms)]
        for group, frame in (("all", by_time), ("contact", by_time[by_time.stage.ne("no_contact")])):
            coverage.append(
                {
                    "horizon_ms": ms,
                    "group": group,
                    "origins": len(frame),
                    "intervening_successful_writes": {
                        str(k): int(n) for k, n in frame[col].value_counts().items()
                    },
                }
            )
    clocks = {
        "per_grasp": [x[0] for x in checks],
        "feedback_origins": len(lag),
        "next_tick_q_rx_minus_gripper_send_end_ms_p05_p50_p95": np.quantile(lag, [0.05, 0.5, 0.95]).tolist(),
        "next_tick_q_at_or_before_gripper_receipt_end": int((lag <= 0).sum()),
        "next_tick_q_rx_minus_driver_write_end_ms_p05_p50_p95": np.quantile(
            wire_lag, [0.05, 0.5, 0.95]
        ).tolist(),
        "next_tick_q_at_or_before_driver_write_end": int((wire_lag <= 0).sum()),
        "legacy_submission_anchored_dev_labels": coverage,
        "registered_predecision_held_action_blocks_in_frozen_teacher_contract": registered,
        "missing_registration_fields_in_frozen_view": missing_probe_fields,
        "archive_label_source_sha256": sha256_file(archive),
        "no_response_fitting": True,
    }
    (args.output / "response_clock_audit.json").write_text(
        json.dumps(clocks, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(means.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
