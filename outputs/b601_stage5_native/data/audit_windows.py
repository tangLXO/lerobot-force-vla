"""Rebuild the B601 window manifest and normalization from the recorded Teacher evidence."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

OUTPUT = Path(__file__).resolve().parent
CORPUS = Path.home() / "work/force-vla/data/b601_demos"
RUNS = Path.home() / "work/force-vla/runs"
INDEX = (
    Path.home()
    / ".codex/worktrees/force-vla-training-sync/lerobot-force-vla/examples/force_teacher/teacher_pilot_index.json"
)
HELD = ("7816e7b8-4bfe-4650-ac69-aa9c9383cb0c", "9d6d8602-f8c4-4377-bbde-326fb7bc955a")
AXES = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_yaw.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
CAMERAS = ("front", "wrist")
HORIZON = 50
OFFSETS = np.arange(HORIZON)


def read_json(path):
    """Read an input or audit result, accepting a UTF-8 BOM on older indices."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    """Replace a complete derived JSON file after serializing finite values."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    """Hash a local source or receipt without loading it fully into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def quantiles(a):
    """Return the same tail summaries for every physical clock."""
    return dict(
        zip(
            ("min", "p01", "median", "p95", "p99", "max"),
            np.quantile(a, (0, 0.01, 0.5, 0.95, 0.99, 1)).tolist(),
            strict=True,
        )
    )


def read_table(path, directory, columns):
    """Read the indexed single-file capture layout and reject an ambiguous root."""
    parts = list((path / directory).rglob("*.parquet"))
    if len(parts) != 1:
        raise ValueError(f"Expected one indexed episode table, got {parts}")
    return pq.read_table(parts[0], columns=columns)


def scan_run(corpus, e, note):
    """Match frame/control evidence and return accepted source windows and their actual targets."""
    uid = e["run_uid"]
    root = corpus / e["root"]
    n = e["frames"]
    manifest = read_json(root / e["manifest"])
    assert (
        manifest["complete"] and manifest["frame_count"] == n and manifest["episode_uid"] == e["episode_uid"]
    )
    info = read_json(root / "meta/info.json")
    assert info["fps"] == 50 and e["task"] == manifest["config"]["task"]
    for k in ("observation.state", "action"):
        assert tuple(info["features"][k]["names"]) == AXES
    files = manifest["files"]
    for k in ("frames", "control"):
        assert digest(root / files[k]["path"]) == files[k]["sha256"] == e[f"{k}_sha256"]
    with (root / files["frames"]["path"]).open(encoding="utf-8") as f:
        frames = [json.loads(line) for line in f]
    with (root / files["control"]["path"]).open(encoding="utf-8") as f:
        control = {r["tick_id"]: r for r in map(json.loads, f)}
    assert len(control) == files["control"]["rows"]
    indexed = np.arange(n)
    assert np.array_equal([r["frame_index"] for r in frames], indexed)
    columns = [
        "action",
        "teacher.action_pre_safety",
        "observation.state",
        "timestamp",
        "frame_index",
        "episode_index",
        "task_index",
    ]
    table = read_table(root, "data", columns)
    assert np.array_equal(table["frame_index"].to_numpy(), indexed)
    assert np.all(table["episode_index"].to_numpy() == e["episode_index"])
    tasks = pq.read_table(root / "meta/tasks.parquet").to_pandas()
    assert set(table["task_index"].to_pylist()) == {int(tasks.loc[e["task"], "task_index"])}
    action = np.asarray(table["action"].to_pylist(), np.float32)
    state = np.asarray(table["observation.state"].to_pylist(), np.float32)
    clock = np.array([r["decision_anchor_ns"] for r in frames])
    ticks = np.array([r["control_tick_id"] for r in frames])
    epoch = np.array([r["epoch"] for r in frames])
    sync = pq.read_table(
        root / "raw/sync" / f"{e['episode_uid']}.parquet",
        columns=["frame_index", "episode_uid", "frame_anchor_ns"],
    )
    assert np.array_equal(sync["frame_index"].to_numpy(), indexed)
    assert set(sync["episode_uid"].to_pylist()) == {e["episode_uid"]}
    assert np.array_equal(sync["frame_anchor_ns"].to_numpy(), clock)
    assert len(frames) == n and np.all(np.diff(clock) > 0)
    rows = [control[t] for t in ticks]
    assert all(r["run_uid"] == uid for r in rows)
    assert np.array_equal([r["decision_anchor_ns"] for r in rows], clock)
    submitted = np.array([[r["submitted_action"][axis] for axis in AXES] for r in rows])
    pre_safety = np.array([r["action_pre_safety_deg"] for r in frames])
    np.testing.assert_array_equal(
        table["teacher.action_pre_safety"].to_pylist(), pre_safety.astype(np.float32)
    )
    for r, final, candidate in zip(rows, submitted, pre_safety, strict=True):
        receipts = {item["name"] + ".pos": item for item in r["per_joint_results"]}
        assert set(receipts) == set(AXES) and all(item["status"] == "success" for item in receipts.values())
        np.testing.assert_array_equal([receipts[axis]["submitted_deg"] for axis in AXES], final)
        np.testing.assert_array_equal(
            [*(receipts[axis]["candidate_deg"] for axis in AXES[:6]), r["q_candidate_deg"]], candidate
        )
    sampled_state = np.array([[v["position_deg"] for v in r["joint_feedback"]] for r in frames])
    assert all(tuple(v["name"] + ".pos" for v in r["joint_feedback"]) == AXES for r in frames)
    np.testing.assert_array_equal(submitted, np.array([r["action_deg"] for r in frames]))
    np.testing.assert_array_equal(action, submitted.astype(np.float32))
    np.testing.assert_array_equal(sampled_state, np.array([r["state_deg"] for r in frames]))
    np.testing.assert_array_equal(state, sampled_state.astype(np.float32))
    good = np.array(
        [
            r["action_valid"]
            and c["action_label_valid"]
            and c["send_status"] == "submitted"
            and c["feedback_valid"]
            and all(
                v["is_valid"] and v["receive_timestamp_ns"] <= r["decision_anchor_ns"]
                for v in r["joint_feedback"]
            )
            for r, c in zip(frames, rows, strict=True)
        ],
        dtype=bool,
    )
    good &= np.isfinite(state).all(1) & np.isfinite(action).all(1)
    joint_age = (
        clock[:, None] - np.array([[v["receive_timestamp_ns"] for v in r["joint_feedback"]] for r in frames])
    ) / 1e6
    camera_times = {}
    for cam in CAMERAS:
        ts = np.array([r["cameras"][cam]["timestamp_ns"] for r in frames])
        arrival = np.array([r["cameras"][cam]["arrival_timestamp_ns"] for r in frames])
        age = (clock - ts) / 1e6
        good &= (ts <= arrival) & (arrival <= clock) & (age <= manifest["config"]["camera_max_age_ms"])
        camera_times[cam] = {
            "age_ms": quantiles(age),
            "arrival_age_ms": quantiles((clock - arrival) / 1e6),
            "repeated_adjacent_stamps": int(np.sum(np.diff(ts) == 0)),
            "reversed_adjacent_stamps": int(np.sum(np.diff(ts) < 0)),
        }
    phase = np.array([r["teacher_phase"] for r in frames])
    raw_sources = [r["action_sources"] for r in rows]
    assert all(all(row[axis] == "teleop" for axis in AXES[:6]) for row in raw_sources)
    grip = np.array([row[AXES[-1]] for row in raw_sources])
    np.testing.assert_array_equal(grip, [r["gripper_action_source"] for r in rows])
    spans = [
        span["gripper_source"]
        for span in e["gripper_stage_ranges"]
        for _ in range(span["start"], span["stop"])
    ]
    np.testing.assert_array_equal(grip, spans)
    np.testing.assert_array_equal(phase == "FORCE_TRACK", np.isin(grip, ["transition", "teacher"]))
    consecutive = (np.diff(ticks) == 1) & (np.diff(clock) > 0) & (np.diff(epoch) == 0)
    valid = np.lib.stride_tricks.sliding_window_view(good, HORIZON).all(axis=1)
    valid &= np.lib.stride_tricks.sliding_window_view(consecutive, HORIZON - 1).all(axis=1)
    starts = np.flatnonzero(valid)
    physical = (clock[starts + HORIZON - 1] - clock[starts]) / 1e6
    ranges = [
        int(note[k]) for k in ("teacher_hold_on", "air_start", "air_stop_exclusive", "teacher_effective_open")
    ]
    assert ranges == sorted(ranges) and uid == note["run_uid"]
    stages = np.array(["approach", "contact_to_air", "confirmed_air", "air_to_release", "after_release"])
    stage = stages[np.searchsorted(ranges, starts, side="right")]
    target = action[starts[:, None] + OFFSETS]
    high = np.quantile(np.abs(target[:, :, :3] - target[:, :1, :3]), 0.9, axis=1).max(axis=1) >= 3.0
    relative = target.copy()
    relative[:, :, :6] -= state[starts, None, :6]
    diagnosis = {
        "run_uid": uid,
        "episode_uid": e["episode_uid"],
        "root": e["root"],
        "split": "dev" if uid in HELD else "train",
        "frames": n,
        "eligible_frames": int(good.sum()),
        "window_count": len(starts),
        "tail_starts_excluded": HORIZON - 1,
        "internal_starts_excluded": int(n - HORIZON + 1 - len(starts)),
        "high_motion_windows": int(high.sum()),
        "stage_window_counts": dict(Counter(stage.tolist())),
        "gripper_sources": dict(Counter(grip.tolist())),
        "modes": dict(Counter(phase.tolist())),
        "saved_action_log_max_abs_deg": float(np.abs(submitted - action).max()),
        "pre_safety_to_submission_abs_max_deg_per_axis": np.abs(pre_safety - submitted).max(0).tolist(),
        "saved_state_log_max_abs_deg": float(np.abs(sampled_state - state).max()),
        "control_tick_discontinuities": int((~consecutive).sum()),
        "nominal_fps": info["fps"],
        "main_timestamp_grid_error_ms": float(
            np.max(np.abs(table["timestamp"].to_numpy() - indexed / 50)) * 1000
        ),
        "decision_interval_ms": quantiles(np.diff(clock) / 1e6),
        "span_0_to_49_ms": quantiles(physical),
        "joint_feedback_age_ms": quantiles(joint_age),
        "camera_times": camera_times,
        "frames_sha256": files["frames"]["sha256"],
        "control_sha256": files["control"]["sha256"],
    }
    return diagnosis, starts, stage, high, relative, clock, state, action


def main(args):
    """Publish the fixed whole-run split and fit statistics only on accepted training windows."""
    entries = read_json(args.index)["episodes"]
    assert len(entries) == len({e["run_uid"] for e in entries}) == 10
    notes_path = args.runs / "pi0-b601-history-learning-20261201/annotations.csv"
    with notes_path.open(encoding="utf-8-sig", newline="") as f:
        notes = {r["run_uid"]: r for r in csv.DictReader(f)}
    args.output.mkdir(exist_ok=True, parents=True)
    starts_by_run, receipts, blocks, clocks, spans, train_actions = {}, [], [], [], [], []
    data_rows = []
    for e in entries:
        uid = e["run_uid"]
        rec, starts, stage, high, relative, clock, state, actions = scan_run(args.corpus, e, notes[uid])
        assert (notes[uid]["split"] == "train") == (rec["split"] == "train")
        starts_by_run[uid] = starts.tolist()
        receipts.append(rec)
        clocks.append(np.diff(clock) / 1e6)
        spans.append((clock[starts + HORIZON - 1] - clock[starts]) / 1e6)
        if rec["split"] == "train":
            blocks.append(relative.reshape(-1, 7))
            train_actions.append(actions)
        for i, p, h in zip(starts, stage, high, strict=True):
            data_rows.append(
                (rec["split"], uid, e["episode_uid"], int(i), int(i + HORIZON), int(clock[i]), p, int(h))
            )
    assert len(receipts) == 10 and set(HELD).issubset(starts_by_run)
    write_json(
        args.output / "window_manifest.json",
        {"chunk_size": HORIZON, "held_out_run_uids": list(HELD), "starts_by_run": starts_by_run},
    )
    csv_path = args.output / "windows.csv"
    with csv_path.with_suffix(".csv.tmp").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "split",
                "run_uid",
                "episode_uid",
                "frame_index",
                "frame_stop_exclusive",
                "decision_anchor_ns",
                "phase",
                "high_motion",
            )
        )
        writer.writerows(data_rows)
    csv_path.with_suffix(".csv.tmp").replace(csv_path)
    train = np.concatenate(blocks).astype(np.float64)
    stats = {
        "mean": train.mean(0).tolist(),
        "std": train.std(0, ddof=0).tolist(),
        "min": train.min(0).tolist(),
        "max": train.max(0).tolist(),
        "count": [len(train)],
    }
    assert min(stats["std"]) > 0
    raw = np.concatenate(train_actions).astype(np.float64)
    write_json(
        args.output / "action_stats.json",
        {
            "action": stats,
            "axes": list(AXES),
            "coordinates": "action[t+k,:6]-state[t,:6]; action[t+k,6] absolute; degrees",
            "population": "all 50 valid slots per eligible train origin, stride 1, population standard deviation",
            "training_uids": [r["run_uid"] for r in receipts if r["split"] == "train"],
            "excluded_development_uids": list(HELD),
            "absolute_one_value_per_training_frame": {
                "mean": raw.mean(0).tolist(),
                "std": raw.std(0).tolist(),
                "count": [len(raw)],
            },
            "window_manifest_sha256": digest(args.output / "window_manifest.json"),
            "window_csv_sha256": digest(args.output / "windows.csv"),
        },
    )
    write_json(
        args.output / "window_audit.json",
        {
            "index_sha256": digest(args.index),
            "annotation_sha256": digest(notes_path),
            "selection": "Fifty consecutive saved frames within one run/epoch and adjacent monotonic control ticks, each valid submitted label, finite state/action, valid predecision joint receipt and both cameras available within capture age limit.",
            "phase": "source frame phase from prior annotated contact, clear air interval and effective opening; windows may cross phases",
            "high_motion": "On a complete 50-slot window, any proximal axis has the 90th percentile absolute movement from slot zero at least 3 degrees.",
            "true_decision_interval_ms": quantiles(np.concatenate(clocks)),
            "true_49_intervals_ms": quantiles(np.concatenate(spans)),
            "runs": receipts,
        },
    )
    print(
        f"Wrote {len(data_rows)} windows from {len(entries)} runs, including {len(train) // HORIZON} training windows."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    main(parser.parse_args())
