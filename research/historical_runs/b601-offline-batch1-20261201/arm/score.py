"""Score archived six-joint commands against aligned successful Teacher submissions on the CPU."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1]
DATA = RUNS.parent / "data/b601_demos"
REPLAY = RUNS / "b601-execution-replay-20261201"
ANN = RUNS / "pi0-b601-history-learning-20261201/annotations.csv"
PROTOCOL = HERE / "phase_protocol.json"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(name, data):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def index_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def read_inputs(a):
    path = DATA / a["root"]
    eid = a["episode_uid"]
    frames_path = path / "teacher" / eid / "frames.jsonl"
    controls_path = frames_path.with_name("control.jsonl")
    frame_rows = index_rows(frames_path)
    control_rows = index_rows(controls_path)
    lookup = {(c["epoch"], c["tick_id"]): c for c in control_rows}
    assert len(lookup) == len(control_rows)
    controls = [lookup[f["epoch"], f["control_tick_id"]] for f in frame_rows]
    n = len(frame_rows)
    assert n == int(a["frames"]) and len({c["epoch"] for c in controls}) == 1
    index = np.arange(n)
    np.testing.assert_array_equal([f["frame_index"] for f in frame_rows], index)
    ticks = np.array([c["tick_id"] for c in controls])
    assert (np.diff(ticks) == 1).all()
    ns = np.array([f["decision_anchor_ns"] for f in frame_rows])
    assert np.all(np.diff(ns) > 0)
    np.testing.assert_array_equal(ns, [c["decision_anchor_ns"] for c in controls])
    meta = json.loads((path / "meta/teacher_episodes" / f"{eid}.json").read_text())
    assert meta["joint_names"] == JOINTS + ["gripper"] and meta["episode_uid"] == eid
    assert meta["frame_count"] == n and meta["complete"] and meta["task_result"] == "success"
    keys = [f"{j}.pos" for j in meta["joint_names"]]
    assert all(f["action_valid"] for f in frame_rows)
    assert all(
        c["run_uid"] == a["run_uid"] and c["mode"] == "TEACHER"
        and c["send_status"] == "submitted" and c["action_label_valid"]
        and all(c["action_sources"][k] == "teleop" for k in keys[:-1]) for c in controls
    )
    teacher = np.asarray([[c["submitted_action"][k] for k in keys] for c in controls])
    state = np.asarray([f["state_deg"] for f in frame_rows])
    np.testing.assert_array_equal(teacher, [f["action_deg"] for f in frame_rows])
    files = list((path / "data").rglob("*.parquet"))
    assert len(files) == 1
    tab = pq.read_table(files[0], columns=["frame_index", "episode_index", "action", "observation.state"])
    np.testing.assert_array_equal(index, tab["frame_index"].to_numpy())
    assert set(tab["episode_index"].to_pylist()) == {meta["episode_index"]}
    np.testing.assert_array_equal(teacher.astype(np.float32), tab["action"].to_pylist())
    np.testing.assert_array_equal(state.astype(np.float32), tab["observation.state"].to_pylist())
    info = json.loads((path / "meta/info.json").read_text())
    assert info["features"]["action"]["names"] == info["features"]["observation.state"]["names"] == keys
    npz = REPLAY / f"joint_{a['run']}.npz"
    receipt = npz.with_suffix(".json")
    replay = json.loads(receipt.read_text())
    assert replay["queue_steps"] == replay["horizon"] == 50
    assert replay["run_uid"] == a["run_uid"] and replay["noise_seed_per_refill"] == 417
    assert replay["models"]["current"]["refill_frames"] == list(range(0, n, 50))
    with np.load(npz, allow_pickle=False) as saved:
        assert str(saved["run_uid"]) == a["run_uid"] and saved["joint_names"].tolist() == keys
        origin = saved["source_frame"].copy()
        np.testing.assert_array_equal(origin, index // 50 * 50)
        pred = saved["current"].astype(float)
    assert pred.shape == teacher.shape == state.shape == (n, 7)
    assert np.isfinite(np.stack((pred, teacher, state))).all()
    provenance = {
        "run_uid": a["run_uid"], "episode_uid": eid, "frames": n, "first_tick": int(ticks[0]),
        "last_tick": int(ticks[-1]), "refills": len(set(origin)), "last_chunk_frames": n - int(origin[-1]),
        "current_head_signature": replay["models"]["current"]["signature"],
        "evidence_sha256": {str(p): digest(p) for p in [frames_path, controls_path, files[0], npz, receipt]},
    }
    return teacher[:, :6], state[:, :6], pred[:, :6], origin, ns, ticks, provenance


def stats(demo, model, persist, mask):
    truth, prediction, base = demo[mask], model[mask], persist[mask]
    e = np.abs(prediction - truth)
    eb = np.abs(base - truth)
    result = {"n": len(e), "model_mae_deg": None, "hold_mae_deg": None, "mae_gain_deg": None,
              "model_p95_deg": None, "direction_correct_pct": None,
              "median_signed_ratio": None, "pooled_abs_ratio": None}
    if len(e):
        result.update(model_mae_deg=e.mean(), hold_mae_deg=eb.mean(), mae_gain_deg=(eb - e).mean(),
                      model_p95_deg=np.percentile(e, 95))
        dp, dt = prediction - base, truth - base
        nonzero = np.abs(dt) > 1e-9
        if nonzero.any():
            result.update(direction_correct_pct=100 * (np.sign(dp[nonzero]) == np.sign(dt[nonzero])).mean(),
                          median_signed_ratio=np.median(dp[nonzero] / dt[nonzero]),
                          pooled_abs_ratio=np.abs(dp[nonzero]).sum() / np.abs(dt[nonzero]).sum())
    return result


def run():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert digest(ANN) == protocol["source_annotations_sha256"]
    with ANN.open(encoding="utf-8-sig") as f:
        ordered = [a for a in csv.DictReader(f) if a["split"] == "held_out"]
    assert {a["run"] for a in ordered} == {"7816e7b8", "9d6d8602"}
    metric_rows, boundary_rows, jump_summaries, seg_rows, aligned, audit = [], [], [], [], [], []
    for a in ordered:
        run_id = a["run"]
        truth, state, pred, origin, ns, ticks, proof = read_inputs(a)
        audit.append(proof)
        n = len(ns)
        indices = np.arange(n)
        zero = state[origin]
        mark = protocol[run_id]
        masks = {}

        def add_window(name, span):
            masks[name] = np.zeros(n, dtype=bool) if span is None else (indices >= span[0]) & (indices < span[1])

        for name, span in (mark["windows"] | mark.get("supplement", {})).items():
            add_window(name, span)
        primary = np.stack([masks[k] for k in mark["windows"]])
        assert np.max(primary.sum(axis=0)) == 1
        phase = np.full(n, "unscored", dtype=object)
        for key, mask in masks.items():
            assert all(phase[mask] == "unscored")
            phase[mask] = key
        masks["task_phases"] = primary.any(axis=0)
        add_window("confirmed_air", [int(a["air_start"]), int(a["air_stop_exclusive"])])
        masks["all_frames"] = np.ones(n, dtype=bool)
        model_step, teacher_step = np.diff(pred, axis=0), np.diff(truth, axis=0)
        jump = model_step - teacher_step
        boundaries = np.flatnonzero(origin[1:] != origin[:-1]) + 1
        assert len(boundaries) == 26
        inside = (indices[1:] % 50) != 0
        all_grounded_errors = np.abs(pred - truth)
        for j, name in enumerate(JOINTS):
            teacher_change = np.abs(truth[:, j] - truth[origin, j])
            displacement = np.abs(truth[:, j] - zero[:, j])
            for scope, mask in masks.items():
                for h in (None, .25, .5, 1.0):
                    keep = mask if h is None else mask & (teacher_change > h) & (displacement > h)
                    metric_rows.append({"run": run_id, "scope": scope, "axis": name, "motion_deg": h, "scope_frames": int(mask.sum()),
                                        **stats(truth[:, j], pred[:, j], zero[:, j], keep)})
            for t in boundaries:
                boundary_rows.append({"run": run_id, "axis": name, "frame": t, "phase": phase[t],
                                      "confirmed_air": bool(masks["confirmed_air"][t]), "elapsed_ms": (ns[t]-ns[t-1])/1e6,
                                      "model_step_deg": model_step[t-1, j], "teacher_step_deg": teacher_step[t-1, j],
                                      "signed_excess_deg": jump[t-1, j], "abs_excess_deg": abs(jump[t-1, j])})
            for group, active in (("boundary", ~inside), ("within", inside)):
                vals = np.abs(jump[active, j])
                jump_summaries.append({"run": run_id, "axis": name, "group": group, "steps": len(vals),
                                       "median_abs_excess_deg": np.median(vals), "p95_abs_excess_deg": np.percentile(vals, 95),
                                       "max_abs_excess_deg": vals.max()})
        for t in range(n):
            base = {"run": run_id, "frame": t, "tick_id": ticks[t], "anchor_ns": ns[t],
                    "source_frame": origin[t], "phase": phase[t], "confirmed_air": bool(masks["confirmed_air"][t])}
            for j, name in enumerate(JOINTS):
                for column, v in (("teacher", truth[t,j]), ("model", pred[t,j]), ("source_measured", zero[t,j])):
                    base[f"{name}_{column}_deg"] = v
            aligned.append(base)
        segment_width = 10
        for criterion in ("worst_task", "worst_air", "worst_boundary"):
            if criterion == "worst_boundary":
                vals = np.abs(jump[boundaries-1])
                k, j = np.unravel_index(np.argmax(vals), vals.shape)
                t = int(boundaries[k])
                start, stop, score = t - 1, t + 1, vals[k, j]
            else:
                tested = list(mark["windows"]) if criterion == "worst_task" else ["confirmed_air"]
                accum = np.vstack([np.zeros(6), np.cumsum(all_grounded_errors, axis=0)])
                means = (accum[segment_width:] - accum[:-segment_width]) / segment_width
                valid = np.zeros(len(means), dtype=bool)
                for scope in tested:
                    valid |= np.convolve(masks[scope].astype(int), np.ones(segment_width, int), "valid") == segment_width
                valid_starts = np.flatnonzero(valid)
                k, j = np.unravel_index(np.argmax(means[valid]), (len(valid_starts), 6))
                start = int(valid_starts[k])
                stop, score = start + segment_width, means[start,j]
            j = int(j)
            clip_start = min(max(0, (start+stop)//2 - 25), n-50)
            seg_rows.append({"run": run_id, "selection": criterion, "axis": JOINTS[j], "phase": phase[start],
                             "start": start, "stop": stop, "model_score_deg": score,
                             "persistence_mae_deg": np.mean(np.abs(zero[start:stop,j] - truth[start:stop,j])),
                             "source_first": origin[start], "source_last": origin[stop-1],
                             "clip_start": clip_start, "clip_stop": clip_start+50, "clip": f"{run_id}_{criterion}.mp4"})
    write_rows("metrics.csv", metric_rows)
    write_rows("boundaries.csv", boundary_rows)
    write_rows("boundary_summary.csv", jump_summaries)
    write_rows("worst_segments.csv", seg_rows)
    write_rows("aligned_frames.csv", aligned)
    assert len(aligned) == 2667 and len(boundary_rows) == 26 * 2 * 6
    (HERE / "verification.json").write_text(json.dumps({"phase_protocol_sha256": digest(PROTOCOL),
        "held_annotations_sha256": digest(ANN), "validated_inputs": audit, "aligned_frames": len(aligned),
        "boundary_steps_joint_rows": len(boundary_rows)}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
