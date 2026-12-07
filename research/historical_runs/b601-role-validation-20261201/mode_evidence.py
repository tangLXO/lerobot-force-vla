"""Rescore original mode forecasts without altering weights or the frozen release threshold."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
A = RUNS / "pi0-b601-release-sampling-20261201"
B = RUNS / "pi0-b601-history-concat-20261201"
C = RUNS / "pi0-b601-history-learning-20261201"
ARMS = {
    "A": (A, "new_heads.safetensors", "new_train.json", "final_parameter_sha", "mode"),
    "B": (B, "b_heads.safetensors", "training.json", "head_signature", "concat"),
    "C": (C, "history_heads.safetensors", "training.json", "head_signature", "history"),
}
HORIZON = 50


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def read_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hash_tensors(p):
    h = hashlib.sha256()
    for name, value in sorted(load_file(p).items()):
        h.update(name.encode("utf-8"))
        h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def summary(values):
    v = np.asarray(values)
    if not len(v):
        return None
    return {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}


def match_pairs(air, target, finger_forces):
    """Greedy 1:1 minimal largest per-finger force difference; no score or threshold informs the pairing."""
    costs = sorted(
        (float(np.max(abs(finger_forces[i] - finger_forces[j]))), int(i), int(j))
        for i in air
        for j in target
    )
    a_seen = set()
    t_seen = set()
    out = []
    for err, i, j in costs:
        if i in a_seen or j in t_seen:
            continue
        a_seen.add(i)
        t_seen.add(j)
        out.append([i, j, err])
        if len(out) == min(len(air), len(target)):
            break
    return sorted(out, key=lambda row: row[1])


def matched_check(p, pairs, first):
    if not pairs:
        return None
    air, settled, errors = zip(*pairs, strict=True)
    a = np.array(air)
    s = np.array(settled)
    diff = p[a, 0] - p[s, 0]
    return {
        "n": len(a),
        "maximum_per_finger_force_difference_N": max(errors),
        "median_air_minus_stable_current_p_hold": float(np.median(diff)),
        "air_p_hold_higher": int((diff > 0).sum()),
        "air_p_hold_lower": int((diff < 0).sum()),
        "air_median_first_follow_offset": float(np.median(first[a])),
        "settled_median_first_follow_offset": float(np.median(first[s])),
    }


def rescore(p, force, ns, ann, pairs):
    n = len(p)
    on, lo, hi, stable, leader, R = (
        int(ann[k])
        for k in (
            "teacher_hold_on",
            "air_start",
            "air_stop_exclusive",
            "stable_start",
            "leader_final_open_stroke",
            "teacher_effective_open",
        )
    )
    assert p.shape == (n, HORIZON) and np.isfinite(p).all()
    assert (p >= 0).all() and (p <= 1).all()
    hold = p >= 0.5
    first = np.where((~hold).any(axis=1), (~hold).argmax(axis=1), HORIZON)
    airborne = np.arange(lo, hi - HORIZON + 1)
    assert len(airborne) > 0
    first_entry = int(np.flatnonzero(hold[:, 0])[0])
    after = np.flatnonzero(~hold[first_entry:, 0])
    first_exit = int(first_entry + after[0])
    means = force.mean(axis=1)
    premedian = float(np.median(means[R - 10 : R]))
    falls = {}
    for percentage in [5, 10]:
        below = means <= (1 - percentage / 100) * premedian
        below3 = np.lib.stride_tricks.sliding_window_view(below, 3).all(axis=1)
        falls[str(percentage)] = int(stable + np.flatnonzero(below3[stable:])[0])
    # Foresee the exact release event, from origins for which R is in the output and operator has not opened.
    eligible = np.arange(max(on, R - HORIZON + 1), min(R, leader))
    assert hold[eligible, 0].all()
    points = eligible[first[eligible] < HORIZON]
    predicted_first = points + first[points]
    diff = predicted_first - R
    # Same future offset at positive and negative examples isolates horizon-dependent bias.
    leads = []
    fixed_horizons = []
    strict = np.arange(stable, min(leader, R))
    for d in range(1, HORIZON):
        # The longer full-air cohort stays fixed to check source selection.
        # The inclusive cohort additionally includes all later transport frames whose particular target is still in air.
        inclusive_air = np.arange(lo, hi - d)
        fixed_horizons.append(
            {
                "offset": d,
                "nominal_lead_ms": 20 * d,
                "strict_settled_sources_before_master": len(strict),
                "strict_settled_sources_follow_at_offset": int(
                    (p[strict, d] < 0.5).sum()
                )
                if len(strict)
                else None,
                "inclusive_air_source_target_still_in_air": len(inclusive_air),
                "inclusive_air_follow_at_offset": int(
                    (p[inclusive_air, d] < 0.5).sum()
                ),
                "fixed_all_50_in_air_origins": len(airborne),
                "fixed_all_50_in_air_follow_at_offset": int(
                    (p[airborne, d] < 0.5).sum()
                ),
            }
        )
        pos = np.arange(max(on, R - d), min(leader, R))
        if not len(pos):
            continue
        assert (
            (pos + d >= R).all()
            and (pos < leader).all()
            and ((airborne + d) < hi).all()
        )
        scores_pos = p[pos, d]
        scores_neg = p[airborne, d]
        better = scores_pos[:, None] < scores_neg[None, :]
        tied = scores_pos[:, None] == scores_neg[None, :]
        leads.append(
            {
                "offset": d,
                "pre_master_origins_targeting_post_teacher": len(pos),
                "post_teacher_targets_predicted_follow": int((scores_pos < 0.5).sum()),
                "air_origins_targeting_still_air": len(airborne),
                "still_air_targets_predicted_follow": int((scores_neg < 0.5).sum()),
                "p_hold_pos_range": summary(scores_pos),
                "p_hold_air_range": summary(scores_neg),
                "fraction_positive_scores_ranked_more_release_like_ties_half": float(
                    np.mean(better + 0.5 * tied)
                ),
                "source_positive_force_mean_N": summary(means[pos]),
            }
        )
    phases = {}
    for phase, ids, stop in (
        ("settled_before_master", np.arange(stable, min(R, leader)), min(R, leader)),
        ("settled_before_teacher", np.arange(stable, R), R),
        ("settled_before_5pct_force_fall", np.arange(stable, falls["5"]), falls["5"]),
    ):
        t = ids
        hit = first[t] < HORIZON
        phases[phase] = {
            "n": len(t),
            "force_mean_N": summary(means[t]),
            "follow_now": int(np.count_nonzero(~hold[t, 0])) if len(t) else None,
            "p_hold_now": summary(p[t, 0]),
            "first_follow_in_plan_target_before_window_end": int(
                np.count_nonzero(hit & ((t + first[t]) < stop))
            )
            if len(t)
            else None,
            "first_follow_target_span": summary((t + first[t])[hit]),
            "first_follow_offset": summary(first[t][hit]),
            "planned_first_follow_target_while_visibly_settled_and_before_teacher_open": int(
                np.count_nonzero(hit & (t + first[t] >= stable) & (t + first[t] < R))
            )
            if len(t)
            else None,
        }
    return {
        "first_current_hold": first_entry,
        "first_current_exit": first_exit,
        "current_exit_relative_teacher_ms": float((ns[first_exit] - ns[R]) / 1e6),
        "current_exit_relative_master_ms": float((ns[first_exit] - ns[leader]) / 1e6),
        "force_before_teacher_median_N": premedian,
        "force_at_teacher_N": float(means[R]),
        "first_three_frame_force_fall": falls,
        "force_at_current_exit_N": float(means[first_exit]),
        "current_exit_relative_5pct_fall_ms": float(
            (ns[first_exit] - ns[falls["5"]]) / 1e6
        ),
        "precontact_origins": on,
        "precontact_max_any_of_50_steps_p_hold": float(p[:on].max()),
        "precontact_origins_any_planned_hold": int(hold[:on].any(1).sum()),
        "air_origins_with_full_50_in_air": len(airborne),
        "air_plans_any_follow": int((first[airborne] < HORIZON).sum()),
        "air_plans_any_three_consecutive_follow": int(
            np.lib.stride_tricks.sliding_window_view(~hold[airborne], 3, axis=1)
            .all(-1)
            .any(-1)
            .sum()
        ),
        "air_current_follow": int((~hold[lo:hi, 0]).sum()),
        "phase": phases,
        "pre_master_origins_covering_teacher_release": {
            "all_origins": len(eligible),
            "origins_planning_follow": len(points),
            "first_planned_follow_targets_frame_range": summary(predicted_first),
            "error_relative_to_teacher_frames": summary(diff),
            "first_follow_target_exact": int(np.count_nonzero(diff == 0)),
            "first_follow_target_within_5_frames": int(
                np.count_nonzero(np.abs(diff) <= 5)
            ),
            "note": "A prediction earlier than observed Teacher opening is not automatically physically wrong if already stably supported.",
        },
        "leads": leads,
        "all_horizon_counterchecks": fixed_horizons,
        "matched_force": {
            name: matched_check(p, pp, first) for name, pp in pairs.items()
        },
    }


def main():
    annfile = C / "annotations.csv"
    assert (
        sha(annfile)
        == "ecf4a62eb05e62884c139f06d5fb5abb9bd77acae8a617b036bf1edd7fa5b994"
    )
    frozen = {}
    for arm, (folder, fn, train, key, _) in ARMS.items():
        sig = hash_tensors(folder / fn)
        assert sig == read_json(folder / train)[key]
        frozen[arm] = {
            "tensor_signature": sig,
            "file": fn,
            "weight_file_sha256": sha(folder / fn),
            "training_receipt_file_sha256": sha(folder / train),
            "predictions": {},
        }
    timeline = read_csv(A / "timelines.csv")
    episodes = {}
    for ann in read_csv(annfile):
        if ann["split"] != "held_out":
            continue
        k = ann["run"]
        frame_path = (
            RUNS.parent
            / "data"
            / "b601_demos"
            / ann["root"]
            / "teacher"
            / ann["episode_uid"]
            / "frames.jsonl"
        )
        with frame_path.open(encoding="utf-8") as stream:
            frame = [json.loads(row) for row in stream]
        ns = np.array([r["decision_anchor_ns"] for r in frame], dtype=np.int64)
        f = np.array([r["tactile_N"] for r in frame])
        tl = [z for z in timeline if z["run_uid"] == ann["run_uid"]]
        n = len(tl)
        assert n == len(frame) == int(ann["frames"]) and [
            r["frame_index"] for r in frame
        ] == list(range(n))
        np.testing.assert_array_equal(ns, [int(r["anchor_ns"]) for r in tl])
        np.testing.assert_allclose(
            f.mean(1),
            [float(r["recorded_force_mean_N"]) for r in tl],
            rtol=0,
            atol=1e-12,
        )
        truth = np.array([int(r["teacher_hold"]) for r in tl], dtype=bool)
        air = np.arange(int(ann["air_start"]), int(ann["air_stop_exclusive"]))
        stable = int(ann["stable_start"])
        leader = int(ann["leader_final_open_stroke"])
        rel = int(ann["teacher_effective_open"])
        pairs = {
            "strict_before_master": match_pairs(
                air, np.arange(stable, min(leader, rel)), f
            ),
            "clamped_before_teacher": match_pairs(air, np.arange(stable, rel), f),
        }
        e = {
            "run_uid": ann["run_uid"],
            "frames_sha256": sha(frame_path),
            "frame_count": n,
            "ground_truth": ann,
            "pairs_air_frame_settled_frame_max_per_finger_delta_N": pairs,
            "arms": {},
        }
        for arm, (folder, _, _, _, prefix) in ARMS.items():
            path = folder / f"{prefix}_{k}.npz"
            with np.load(path, allow_pickle=False) as ar:
                np.testing.assert_array_equal(ar["truth"], truth)
                sig = str(ar["signature"]).split("/")[-1]
                assert sig == frozen[arm]["tensor_signature"]
                p = ar["probabilities"][1] if arm == "A" else ar["probabilities"]
                frozen[arm]["predictions"][k] = sha(path)
                e["arms"][arm] = rescore(p, f, ns, ann, pairs)
        episodes[k] = e
    perturb = read_json(B / "trained_history_probe.json")
    changes = {}
    for arm in ("B", "C"):
        swap = [
            r
            for r in perturb["records"]
            if r["arm"] == arm and r["condition"] == "exchange"
        ]
        repeat = [
            r
            for r in perturb["records"]
            if r["arm"] == arm and r["condition"] == "repeat"
        ]
        assert len(swap) == len(repeat) == 4 and all(
            r["max_abs_p_hold"] == 0 for r in repeat
        )
        changes[arm] = {
            "rows": len(swap),
            "changed_p_hold": sum(r["max_abs_p_hold"] > 0 for r in swap),
            "max_abs_p_hold_range": summary([r["max_abs_p_hold"] for r in swap]),
            "current_threshold_flips": sum(r["current_mode_flipped"] for r in swap),
            "all_50_threshold_flips": sum(r["n_mode_threshold_flips"] for r in swap),
        }
    training = read_csv(C / "curriculum_phases.csv")
    result = {
        "cutoff": 0.5,
        "horizon": HORIZON,
        "threshold_selection": "unchanged",
        "annotations_sha256": sha(annfile),
        "training_schedule_sha256": sha(A / "sampling.csv"),
        "previously_archived_base_and_processors_manifest": read_json(
            A / "base_and_processors.json"
        ),
        "previously_archived_base_and_processors_manifest_sha256": sha(
            A / "base_and_processors.json"
        ),
        "previous_angle_comparison_report_sha256": sha(B / "RESULTS.md"),
        "frozen_weights_and_forecasts": frozen,
        "episodes": episodes,
        "trained_history_probe_file_sha256": sha(B / "trained_history_probe.json"),
        "older_history_swap": changes,
        "training_draws": sum(int(r["draws"]) for r in training),
        "training_confirmed_stable_before_leader_source_draws": sum(
            int(r["stationary_before_leader_anchors"]) for r in training
        ),
    }
    (HERE / "mode_evidence.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print("Verified heads", list(frozen), "episodes", list(episodes))


if __name__ == "__main__":
    main()
