"""Check real source windows against independent clock filters and emit the pilot golden examples."""

import argparse
import hashlib
import json
import platform
from dataclasses import replace

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq

from freeze_pilot import DATA, ROOT, freeze_bytes, read_json
from lerobot.datasets.sensor_window import SensorStreamReader
from lerobot.force_student.pilot_data import CONTRACT_PATH, causal_inputs, load_pilot_data, sha256_file


def real_rows(path):
    with path.open("rb") as stream:
        return [json.loads(line) for line in stream]


def source_arrays(meta):
    files = meta["files"]
    raw = pq.read_table(ROOT / files["raw_force_parquet"]["path"])
    forces = raw["values"].combine_chunks()
    native = pd.DataFrame(
        {
            "measurement": raw["timestamp_ns"].to_numpy(),
            "arrival": raw["arrival_timestamp_ns"].to_numpy(),
            "sequence": raw["sequence"].to_numpy(),
            "valid": raw["is_valid"].to_numpy(),
            "left": forces.field("left.normal_force").to_numpy(),
            "right": forces.field("right.normal_force").to_numpy(),
        }
    ).sort_values(["measurement", "sequence"])
    frames = real_rows(ROOT / files["frames"]["path"])
    by_tick = {frame["control_tick_id"]: frame["frame_index"] for frame in frames}
    receipts = []
    for frame in frames:
        joint = next(j for j in frame["joint_feedback"] if j["name"] == "gripper")
        if joint["is_valid"]:
            receipts.append(
                {
                    "frame": frame["frame_index"],
                    "time": joint["receive_timestamp_ns"],
                    "sequence": joint["receive_sequence"],
                    "position": joint["position_deg"],
                }
            )
    positions = pd.DataFrame(receipts).drop_duplicates(["sequence", "time"]).sort_values(["time", "frame"])
    commands = []
    for row in real_rows(ROOT / files["control"]["path"]):
        index = by_tick.get(row["tick_id"])
        if index is None or row["send_status"] != "submitted":
            continue
        gripper = next(j for j in row["per_joint_results"] if j["name"] == "gripper")
        write = row["device_io_evidence"]["command_feedback_group"]["commands"]["gripper"]
        if gripper["status"] == "success" and write["submission"] == "complete":
            q = gripper["submitted_deg"]
            commands.append(
                {
                    "frame": index,
                    "time": write["write_completed_ns"],
                    "target": q,
                    "delta": row["close_sign"] * (q - row["q_prev_sent_deg"]),
                }
            )
    return native, positions, pd.DataFrame(commands).sort_values(["time", "frame"])


def check_window(history, frame, window_ms, ticks, native, positions, submissions, exit_frame):
    t = int(ticks.decision_anchor_ns.iat[frame])
    first = exit_frame + 1 if frame > exit_frame else 0
    lower = t - window_ms * 1_000_000
    if first:
        lower = max(lower, int(ticks.decision_anchor_ns.iat[first]) - 1)
    raw = native[
        (native.measurement > lower) & (native.measurement <= t) & (native.arrival <= t) & native.valid
    ]
    pos = positions[(positions.time > lower) & (positions.time <= t) & positions.frame.between(first, frame)]
    cmd = submissions[
        (submissions.time > lower) & (submissions.time <= t) & submissions.frame.between(first, frame - 1)
    ]
    for key, mask, expected in (
        ("force_sequence", "force_mask", raw.sequence),
        ("force_time_ns", "force_mask", raw.measurement),
        ("force_arrival_ns", "force_mask", raw.arrival),
        ("force", "force_mask", raw[["left", "right"]]),
        ("position_sequence", "position_mask", pos.sequence),
        ("position", "position_mask", pos.position),
        ("position_time_ns", "position_mask", pos.time),
        ("command_source_frame", "command_mask", cmd.frame),
        ("command_time_ns", "command_mask", cmd.time),
        ("command", "command_mask", cmd.target),
        ("command_delta", "command_mask", cmd.delta),
    ):
        np.testing.assert_array_equal(history[key][frame][history[mask][frame]], np.asarray(expected))
    return raw, pos, cmd


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def stage_summary(episode):
    t = episode.ticks
    result = []
    for name in (
        "no_contact",
        "initial_contact",
        "loading",
        "stable_hold",
        "underforce_recovery",
        "overforce_correction",
        "unloading_release",
    ):
        s = t[t.stage == name]
        segments = s.drop_duplicates("event_id")
        labelled = s[s.valid_feedback_label]
        result.append(
            {
                "run_uid": episode.run_uid,
                "split": episode.split,
                "object_id": t.object_id.iat[0],
                "gain_id": t.gain_id.iat[0],
                "target_N": t.target_N.iat[0],
                "stage": name,
                "saved_frames": len(s),
                "feedback_labels": len(labelled),
                "all_segments": len(segments),
                "labelled_segments": labelled.event_id.nunique(),
                "supported_segments": int(segments.event_supported.sum()),
                "segments_returning_to_band": int(segments.event_returned_to_band.sum()),
                "unique_position_rx": s.grip_rx_ns.nunique(),
                "reused_position_frames": int(s.grip_reused.sum()),
            }
        )
    return result


def verify(emit=False):
    contract = read_json(ROOT / CONTRACT_PATH)
    episodes = load_pilot_data(ROOT)
    cases, summaries = [], []
    checked_windows = checked_prefixes = checked_sidecars = 0
    roundtrip, rate_error = 0.0, 0.0
    for ep, meta in zip(episodes, contract["episodes"], strict=True):
        t = ep.ticks
        labels = t[t.valid_feedback_label]
        restored = labels.q_prev_sent_deg + labels.close_sign * labels.delta_close_deg
        roundtrip = max(roundtrip, np.abs(restored - labels.q_sent_deg).max())
        rate_error = max(
            rate_error, np.abs(labels.delta_close_deg - labels.u_label_deg_s * labels.dt_control_s).max()
        )
        assert labels.current_force_valid.all() and labels.current_position_valid.all()
        assert len(labels) == meta["feedback_labels"]
        summaries.extend(stage_summary(ep))
        if ep.split != "dev":
            continue
        raw, pos, cmd = source_arrays(meta)
        sidecar = SensorStreamReader(
            ROOT / meta["root"], instance="gripper_force", episode_uid=ep.episode_uid
        )
        reset = int(t.loc[t.feedback_stage.eq("reset"), "frame_index"].iloc[0])
        exit_frame = int(labels.frame_index.iat[-1]) + 1
        anchors = {0, reset - 1, reset, reset + 1, reset + 2, exit_frame - 1, exit_frame, exit_frame + 1}
        anchors.update(t.loc[t.grip_reused, "frame_index"].tolist())
        examples = {}
        for index in sorted(anchors):
            row = t.iloc[index]
            examples[index] = {
                "run_uid": ep.run_uid,
                "episode_uid": ep.episode_uid,
                "split": ep.split,
                "frame_index": index,
                "tick_id": int(row.tick_id),
                "decision_anchor_ns": int(row.decision_anchor_ns),
                "feedback_stage": row.feedback_stage,
                "current_position_deg": float(row.q_measured_deg),
                "previous_successful_deg": float(row.q_prev_sent_deg),
                "close_sign": int(row.close_sign),
                "current_force_N": [float(row.force_left_N), float(row.force_right_N)],
                "current_force_sequence": int(row.force_sequence),
                "is_feedback_label": bool(row.valid_feedback_label),
                "previous_feedback_delta_close_deg": float(row.prev_delta_close_deg),
                "label_delta_close_deg": float(row.delta_close_deg) if row.valid_feedback_label else None,
                "successful_absolute_deg": float(row.q_sent_deg),
                "windows": {},
            }
        for ms in contract["history_windows_ms"]:
            h = causal_inputs(ep, ms)
            for index in sorted(anchors):
                rr, pp, cc = check_window(h, index, ms, t, raw, pos, cmd, exit_frame)
                ref = {
                    "force_sources": len(rr),
                    "measured_positions": len(pp),
                    "previous_commands": len(cc),
                    "sequence_sha256_le_i64": hashlib.sha256(
                        rr.sequence.to_numpy(dtype="<i8").tobytes()
                    ).hexdigest(),
                }
                if ms == 20:
                    ref["force"] = rr[["sequence", "measurement", "arrival", "left", "right"]].to_dict(
                        "records"
                    )
                    ref["positions"] = pp.to_dict("records")
                    ref["prior_commands"] = cc.to_dict("records")
                examples[index]["windows"][str(ms)] = ref
                checked_windows += 1
            # Independent canonical Sidecar read at the first feedback anchor for every length.
            anchor = int(t.decision_anchor_ns.iat[reset + 1])
            w = sidecar.get_window(anchor, ms, episode_uid=ep.episode_uid)
            np.testing.assert_array_equal(
                w.sequence[w.valid_mask], h["force_sequence"][reset + 1][h["force_mask"][reset + 1]]
            )
            checked_sidecars += 1
            if ms in (20, 1500):
                prefix = replace(
                    ep,
                    ticks=t.iloc[: reset + 2],
                    native=ep.native.loc[ep.native.arrival_timestamp_ns <= anchor],
                )
                prefix_h = causal_inputs(prefix, ms)
                for key, mask in (
                    ("force", "force_mask"),
                    ("force_sequence", "force_mask"),
                    ("position", "position_mask"),
                    ("command", "command_mask"),
                    ("command_delta", "command_mask"),
                ):
                    np.testing.assert_array_equal(
                        prefix_h[key][-1][prefix_h[mask][-1]], h[key][reset + 1][h[mask][reset + 1]]
                    )
                checked_prefixes += 1
        cases.extend(examples.values())
    table = pd.DataFrame(summaries)
    totals = table.groupby(["split", "stage"]).sum(numeric_only=True)
    assert totals.feedback_labels.sum() == 2735
    assert totals.loc[("train", "no_contact"), "feedback_labels"] == 76
    assert roundtrip < 1e-8 and rate_error < 1e-4
    summary = {
        "contract_sha256": sha256_file(ROOT / CONTRACT_PATH),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__,
        "episodes": len(episodes),
        "saved_frames": sum(len(ep.ticks) for ep in episodes),
        "native_force_pairs": sum(len(ep.native) for ep in episodes),
        "unique_position_receipts": sum(ep.ticks.grip_rx_ns.nunique() for ep in episodes),
        "saved_invalid_current_force": sum(int((~ep.ticks.current_force_valid).sum()) for ep in episodes),
        "saved_invalid_current_position": sum(
            int((~ep.ticks.current_position_valid).sum()) for ep in episodes
        ),
        "original_source_files_hashed": sum(len(m["files"]) for m in contract["episodes"]),
        "independently_checked_real_windows": checked_windows,
        "sidecar_window_crosschecks": checked_sidecars,
        "prefix_window_crosschecks": checked_prefixes,
        "feedback_labels_roundtrip_checked": int(totals.feedback_labels.sum()),
        "max_absolute_roundtrip_difference_deg": float(roundtrip),
        "max_rate_times_dt_difference_deg": float(rate_error),
    }
    freeze_bytes(
        DATA / "run_stage_counts.csv", table.to_csv(index=False, lineterminator="\n").encode(), not emit
    )
    freeze_bytes(
        DATA / "golden.json", json_bytes({"contract_version": contract["version"], "cases": cases}), not emit
    )
    freeze_bytes(DATA / "verification.json", json_bytes(summary), not emit)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--emit",
        action="store_true",
        help="Create missing golden/regression artifacts; never overwrite a changed file.",
    )
    verify(parser.parse_args().emit)
