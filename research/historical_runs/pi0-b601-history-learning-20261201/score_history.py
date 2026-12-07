"""Compare the original current-only head and a learned history head on identical full replays."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / "pi0-b601-release-sampling-20261201"
sys.path.insert(0, str(CONTROL))
from score_release import score

OBJECTS = {"7816e7b8": "瓶子", "9d6d8602": "玩偶"}
FROZEN_ANNOTATIONS = "ecf4a62eb05e62884c139f06d5fb5abb9bd77acae8a617b036bf1edd7fa5b994"
H = 50


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def first_offsets(pred):
    any_follow = (~pred).any(axis=1)
    return np.where(any_follow, (~pred).argmax(axis=1), -1)


def plan_stats(pred, anchors, offsets):
    a = np.asarray(anchors, dtype=int)
    times = offsets[a]
    return {
        "windows": len(a),
        "predict_follow_now": int((~pred[a, 0]).sum()),
        "predict_follow_in_future_1_to_49": int((~pred[a, 1:]).any(axis=1).sum()),
        "incorrect_any_follow_0_to_49": int((times >= 0).sum()),
        "end_in_follow": int((~pred[a, -1]).sum()),
        "first_follow_offset_median_when_present": float(np.median(times[times >= 0]))
        if (times >= 0).any()
        else None,
    }


def metrics(
    probs,
    truth,
    annotation,
    anchor_ns,
    force,
    reference_windows,
    airborne,
    training_range,
):
    pred = probs >= 0.5
    off = first_offsets(pred)
    current = pred[:, 0]
    sc = score(truth, current, anchor_ns)
    start, end = int(annotation["air_start"]), int(annotation["air_stop_exclusive"])
    stable, leader, release = (
        int(annotation[k])
        for k in ("stable_start", "leader_final_open_stroke", "teacher_effective_open")
    )
    assert (
        sc["teacher_exit"] == release
        and np.all(truth[start:end])
        and np.all(truth[stable:release])
    )
    edges = np.array(sc["all_drops"], dtype=np.int64)
    f = sc["first_release_frame"]
    after = sc["release_from_hold_at_true_exit_or_after"]
    middle = int(airborne[(len(airborne) - 1) // 2])
    next_follow = int(off[middle])
    example = {
        "frame": middle,
        "recorded_force_mean_N": float(force[middle]),
        "seconds_to_recorded_release": (
            int(anchor_ns[release]) - int(anchor_ns[middle])
        )
        / 1e9,
        "forecast_first_follow_s": (
            (int(anchor_ns[middle + next_follow]) - int(anchor_ns[middle])) / 1e9
            if next_follow >= 0
            else None
        ),
    }
    reference_force = float(np.median(force[release - 10 : release]))
    unload = {}
    measured = force[stable : min(len(force), release + 51)]
    for fall_percent in (5, 10):
        below = measured <= reference_force * (1 - fall_percent / 100)
        sustained = np.flatnonzero(
            np.lib.stride_tricks.sliding_window_view(below, 3).all(axis=1)
        )
        event = stable + int(sustained[0]) if len(sustained) else None
        unload[str(fall_percent)] = {
            "first_of_three_below_frame": event,
            "first_model_release_minus_force_fall_ms": (
                (int(anchor_ns[f]) - int(anchor_ns[event])) / 1e6
                if event is not None and f is not None
                else None
            ),
            "stable_drops_before_measured_fall": (
                edges[(edges >= stable) & (edges < event)].tolist()
                if event is not None
                else None
            ),
        }
    sc.update(
        middle_airborne_example=example,
        preopen_median_force_N=reference_force,
        measured_force_fall=unload,
        air_visible_frames=end - start,
        air_frames_with_follow_now=int((~current[start:end]).sum()),
        air_frames_with_hold_now=int(current[start:end].sum()),
        air_current_drops=edges[(edges >= start) & (edges < end)].tolist(),
        air_whole_plan=plan_stats(pred, airborne, off),
        common_control_holds_whole_plan=plan_stats(pred, reference_windows, off),
        all_recorded_still_holding_whole_plan=plan_stats(pred, training_range, off),
        pre_effective={
            "stable_start": stable,
            "frames": release - stable,
            "drops": edges[(edges >= stable) & (edges < release)].tolist(),
            "hold_frames": int(current[stable:release].sum()),
            "force_mean_range_N": [
                float(force[stable:release].min()),
                float(force[stable:release].max()),
            ],
            "plans_predicting_follow_before_effective": sum(
                int(0 <= off[i] < release - i) for i in range(stable, release)
            ),
        },
        pre_leader={
            "frames": max(0, leader - stable),
            "drops": edges[(edges >= stable) & (edges < leader)].tolist()
            if leader > stable
            else None,
            "plans_predicting_follow_before_leader": sum(
                int(0 <= off[i] < leader - i) for i in range(stable, leader)
            )
            if leader > stable
            else None,
        },
        force_at_teacher_effective_N=float(force[release]),
        force_at_first_model_release_N=float(force[f]) if f is not None else None,
        force_at_post_effective_release_N=float(force[after])
        if after is not None
        else None,
        probability_at_effective=float(probs[release, 0]),
        first_release_time_from_leader_ms=(int(anchor_ns[f]) - int(anchor_ns[leader]))
        / 1e6
        if f is not None
        else None,
    )
    return sc, off


def run(control_only):
    ann_path = HERE / "annotations.csv"
    assert hashlib.sha256(ann_path.read_bytes()).hexdigest() == FROZEN_ANNOTATIONS
    ann = {a["run"]: a for a in read_rows(ann_path) if a["split"] == "held_out"}
    assert set(ann) == set(OBJECTS)
    timeline = read_rows(CONTROL / "timelines.csv")
    rows, windows, results = [], [], {}
    if not control_only:
        train_old = read_rows(CONTROL / "new_training.csv")
        train_new = read_rows(HERE / "history_training.csv")
        training = json.loads((HERE / "training.json").read_text())
        assert len(train_old) == len(train_new) == training["updates"] == 512
        match = (
            "step",
            "draw",
            "run_uid",
            "frame",
            "hold_steps",
            "valid_steps",
            "crosses_release",
            "lr",
        )
        assert all(
            all(r[k] == s[k] for k in match)
            for r, s in zip(train_old, train_new, strict=True)
        )
        trained = {r["run_uid"] for r in train_new}
        assert len(trained) == 8 and trained.isdisjoint(
            {a["run_uid"] for a in ann.values()}
        )
        assert trained == {
            r["run_uid"] for r in train_new if r["crosses_release"] == "1"
        }
        assert (
            training["encoder_param_final_sha"] != training["encoder_param_initial_sha"]
        )
    for k, name in OBJECTS.items():
        raw = [r for r in timeline if r["run_uid"] == ann[k]["run_uid"]]
        n = int(ann[k]["frames"])
        assert len(raw) == n and [int(r["frame"]) for r in raw] == list(range(n))
        old = np.load(CONTROL / f"mode_{k}.npz")
        truth = old["truth"].astype(bool)
        baseline = old["probabilities"][1]
        assert baseline.shape == (n, H)
        np.testing.assert_array_equal(truth, [int(r["teacher_hold"]) for r in raw])
        np.testing.assert_array_equal(
            baseline[:, 0], [float(r["new_p_hold"]) for r in raw]
        )
        ns = np.array([int(r["anchor_ns"]) for r in raw], dtype=np.int64)
        force = np.array([float(r["recorded_force_mean_N"]) for r in raw])
        full = np.flatnonzero(
            np.lib.stride_tricks.sliding_window_view(truth, H).all(axis=1)
        )
        common = full[baseline[full, 0] >= 0.5]
        a, b, st, leader, rel = (
            int(ann[k][nm])
            for nm in (
                "air_start",
                "air_stop_exclusive",
                "stable_start",
                "leader_final_open_stroke",
                "teacher_effective_open",
            )
        )
        air = np.arange(a, b - H + 1)
        assert (
            set(air).issubset(full) and len(air) == {"7816e7b8": 36, "9d6d8602": 16}[k]
        )
        assert len(common) == {"7816e7b8": 199, "9d6d8602": 141}[k]
        arms = {"current": baseline}
        h, msg = None, None
        if not control_only:
            h = np.load(HERE / f"history_{k}.npz")
            msg = json.loads((HERE / f"evaluation_{k}.json").read_text())
            assert h["probabilities"].shape == (n, H) and msg["frames"] == n
            assert (
                np.isfinite(h["probabilities"]).all()
                and ((0 <= h["probabilities"]) & (h["probabilities"] <= 1)).all()
            )
            np.testing.assert_array_equal(truth, h["truth"])
            assert (
                str(h["signature"])
                == msg["head_signature"]
                == training["head_signature"]
            )
            assert msg["max_reference_delta"] < 5e-5
            assert h["history_active"][a:rel].all()
            arms["history"] = h["probabilities"]
        result = {"object": name, "annotation": ann[k], "evaluation": msg, "models": {}}
        offsets = {}
        for arm, probs in arms.items():
            sc, off = metrics(probs, truth, ann[k], ns, force, common, air, full)
            result["models"][arm] = sc
            offsets[arm] = off
            print(
                k,
                arm,
                "air-forecast",
                sc["air_whole_plan"],
                "release",
                sc["first_release_error_frames"],
                "stable drop",
                sc["pre_effective"]["drops"],
                "air now",
                sc["air_frames_with_follow_now"],
            )
        if len(arms) == 2:
            aset, fset, cset = set(air), set(full), set(common)
            for t in range(n):
                phase = (
                    "air"
                    if a <= t < b
                    else "stationary_clamped"
                    if st <= t < rel
                    else "effective_open"
                    if t == rel
                    else "unannotated"
                )
                row = {
                    "run": k,
                    "object": name,
                    "frame": t,
                    "recorded_t_s": (int(ns[t]) - int(ns[0])) / 1e9,
                    "teacher_hold": int(truth[t]),
                    "phase": phase,
                    "final_master_stroke_started": int(t >= leader),
                    "force_mean_N": force[t],
                    "history_active": int(h["history_active"][t]),
                    "valid_history_samples": int(h["valid_samples"][t]),
                }
                for arm, p in arms.items():
                    row[arm + "_p_hold_now"] = float(p[t, 0])
                    row[arm + "_first_follow_offset"] = int(offsets[arm][t])
                rows.append(row)
                if t in fset:
                    windows.append(
                        {
                            "run": k,
                            "frame": t,
                            "whole_air": int(t in aset),
                            "reference_set": int(t in cset),
                            "current_first_follow_offset": row[
                                "current_first_follow_offset"
                            ],
                            "history_first_follow_offset": row[
                                "history_first_follow_offset"
                            ],
                            "current_last_p_hold": float(arms["current"][t, -1]),
                            "history_last_p_hold": float(arms["history"][t, -1]),
                        }
                    )
        results[k] = result
    if control_only:
        return
    record = {
        "annotation_sha256": FROZEN_ANNOTATIONS,
        "threshold": 0.5,
        "fps": 50,
        "horizon": H,
        "training": training,
        "episodes": results,
    }
    (HERE / "trial_scores.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    save_rows(HERE / "frame_predictions.csv", rows)
    save_rows(HERE / "forecast_windows.csv", windows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-control", action="store_true")
    run(p.parse_args().check_control)
