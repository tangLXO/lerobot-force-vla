"""Cross-check saved replay against historical Control/Raw, without training."""
from collections import Counter
from pathlib import Path
from bisect import bisect_left, bisect_right
import hashlib
import json
import sys

import numpy as np
import torch

from audit_traces import BASE, ROOT, OUT, quantiles, read_json, save_result
from lerobot.force_control.types import ForceObservation
from lerobot.force_rl.reward import RewardConfig, RewardTracker

RUNS = {
    "sac9000_training": ROOT / "outputs/force_teacher_tuning/fee05055e43b4c59a5446a8b2385fc84/run",
    "live02": BASE / "rl_frontier_20261110/live02/9dbff02c6430487b8b2f086d1bd7d582/run",
    "early_contact_lost": ROOT / "outputs/force_teacher_tuning/2c42cf30d63c41d79d8905256b5f89d2/run",
}
SEED = BASE / "rl_frontier_20261110/live02_seed/last.pt"


def verified_file(path, details):
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as file:
        for line in file:
            count += 1
            digest.update(line)
            yield json.loads(line)
    assert count == details["rows"] and digest.hexdigest() == details["sha256"], path


def raw_points(run, manifest):
    path = run / "stream/raw_force.jsonl"
    left = manifest["metadata"].get("left_feature", "left.normal_force")
    right = manifest["metadata"].get("right_feature", "right.normal_force")
    points = []
    for row in verified_file(path, manifest["files"][path.name]):
        valid = row["is_valid"]
        values = row["values"] or {}
        points.append(ForceObservation(
            values[left] if valid else 0.0, values[right] if valid else 0.0, row["timestamp_ns"],
            row["arrival_timestamp_ns"], row["sequence"], valid, row["status"]))
    return sorted(points, key=lambda p: (p.timestamp_ns, p.sequence))


def compact(row):
    rl = row.get("rl") or {}
    return (row.get("decision_anchor_ns"), row.get("rl_window"), row.get("force_target_effective_N"),
            row.get("dt_control_s"), row.get("force_mean_N"), row.get("q_measured_deg"),
            row.get("q_prev_sent_deg"), row.get("feedback_received_ns"), row.get("force_timestamp_ns"),
            row.get("force_arrival_timestamp_ns"), row.get("u_label_deg_s"),
            (row.get("rl_prediction") or {}).get("speed_deg_s"), row.get("tick_id"),
            rl.get("stage"), row.get("close_sign", 1))


def check_input(checkpoint, obs_index, tick, points, stamps):
    data, state = checkpoint["replay"]["observations"][obs_index]
    history = data.numpy()
    anchor, window, target, dt, _, q, q_prev, feedback, _, _, _, _, tid, _, sign = tick
    if not window or not isinstance(anchor, int):
        return None
    lo = bisect_right(stamps, window["start_ns"])
    hi = bisect_right(stamps, anchor)
    eligible = [p for p in points[lo:hi] if p.arrival_timestamp_ns <= anchor]
    seq = [p.sequence for p in eligible]
    if len(eligible) != window["count"] or min(seq) != window["first_seq"] or max(seq) != window["last_seq"]:
        return {"id": tid, "history_window_count_expected": window["count"],
                "history_window_count_recovered": len(eligible)}
    expected = np.asarray([(p.left_N, p.right_N, 0.0, 0.0, 1.0) if p.is_valid else (0, 0, 0, 0, 0)
                           for p in eligible], dtype=np.float32)
    times = np.asarray([p.timestamp_ns for p in eligible], dtype=np.int64)
    expected[1:, 2] = np.diff(times) / 1e9
    expected[:, 3] = (anchor - times) / 1e9
    last = next(p for p in reversed(eligible) if p.is_valid)
    s = state.numpy()
    state_indices = [0, 1, 2, 4, 7, 8]
    ref = np.asarray([target, target - (last.left_N + last.right_N) / 2,
                      sign * (q_prev - q), dt, (times[-1] - times[0]) / 1e9,
                      expected[:, -1].mean()], dtype=np.float32)
    deltas = np.abs(s[state_indices] - ref)
    return {"id": tid, "history_exact": np.array_equal(history, expected),
            "state_max_abs_delta": float(deltas.max()),
            "feedback_from_future": isinstance(feedback, int) and feedback > anchor}


def transitions(run, checkpoint, prefix_count):
    manifest = read_json(run / "stream/manifest.json")
    settings = manifest["metadata"]["rl_config"]
    reward = RewardConfig(**settings["reward"])
    tracker = RewardTracker(reward)
    action = settings["action"]
    points = raw_points(run, manifest)
    stamps = [p.timestamp_ns for p in points]
    stats = Counter()
    values = {k: [] for k in ("reward_abs_delta", "action_speed_abs_delta_deg_s",
                               "applied_speed_abs_delta_deg_s", "proposal_minus_submitted_abs_deg_s",
                               "reward_beyond_next_observation_ms", "request_to_next_decision_ms",
                               "raw_post_next_anchor_count", "post_next_arrival_count",
                               "send_begin_to_end_ms", "proposal_magnitude_deg_s")}
    selected = []
    examples = []
    replay_rows = checkpoint["replay"]["rows"][prefix_count:]
    index = {r["action_ns"]: r for r in replay_rows}
    assert len(index) == len(replay_rows) and None not in index
    wanted = set(r["action_ns"] for r in replay_rows[16::max(1, len(replay_rows) // 80)])
    associated = set()
    prior = {}
    last_epoch = current_segment = None
    for row in verified_file(run / "stream/control.jsonl", manifest["files"]["control.jsonl"]):
        current = compact(row)
        if row["epoch"] != last_epoch:
            last_epoch, current_segment = row["epoch"], None
            tracker.reset_episode()
        sent = row.get("send_start_ns")
        if sent in index:
            prior[sent] = current
            if isinstance(row.get("send_end_ns"), int):
                values["send_begin_to_end_ms"].append((row["send_end_ns"]-sent)/1e6)
        for record in row.get("rl_reward") or []:
            stats["all_rewards"] += 1
            evidence = record["evidence"]
            segment = (record["target_n"], evidence["segment_start_ns"], evidence["direction"])
            if current_segment != segment:
                tracker.start_segment(*segment)
                current_segment = segment
            start, end = record["start_ns"], record["end_ns"]
            cut = bisect_left(stamps, start - reward.sample_lookback_ns)
            after = bisect_right(stamps, end)
            observed = tracker.score(
                start, end, points[cut:after], applied_action=evidence["applied_action"],
                previous_action=evidence["previous_action"], safety_intervened=evidence["safety_intervened"],
                fault_reason=record["fault_reason"], fault_timestamp_ns=record["fault_timestamp_ns"],
                truncated=record["truncated"], observation_available=evidence["observation_available"],
                attributed=evidence.get("attributed", True))
            assert observed is not None
            original_value = record["reward"]
            if original_value is None:
                assert observed.reward is None
                stats["diagnostic_no_reward"] += 1
            else:
                delta = abs(observed.reward - original_value)
                values["reward_abs_delta"].append(delta)
                stats["recomputed_rewards_match"] += delta <= 1e-7
            terms = record["terms"]
            if terms is not None:
                stats["normal_terms"] += 1
                if abs(terms["raw"]-terms["clipped"]) > 1e-9:
                    stats["clipped_terms"] += 1
                    stats["negative_clipped_terms"] += terms["raw"] < terms["clipped"]
            if start not in index:
                continue
            saved = index[start]
            associated.add(start)
            assert abs(saved["reward"] - original_value) <= 1e-7
            assert saved["terminated"] == record["terminated"] and saved["truncated"] == record["truncated"]
            stats["replay_reward_match"] += 1
            stats["replay_truncated_rows"] += saved["truncated"]
            stats["replay_terminal_rows"] += saved["terminated"]
            stats["replay_with_following"] += saved["next_observation"] is not None
            source = prior.pop(start, None)
            if source is not None and isinstance(source[11], (int, float)):
                magnitude = action["closing_deg_s"] if saved["action"] >= 0 else action["opening_deg_s"]
                speed = saved["action"] * magnitude
                values["action_speed_abs_delta_deg_s"].append(abs(speed-source[11]))
                values["proposal_magnitude_deg_s"].append(abs(speed))
                if saved["submitted_speed_deg_s"] is not None and source[10] is not None:
                    values["applied_speed_abs_delta_deg_s"].append(abs(saved["submitted_speed_deg_s"]-source[10]))
                    values["proposal_minus_submitted_abs_deg_s"].append(abs(speed-saved["submitted_speed_deg_s"]))
            if saved["next_observation"] is not None and current[0] is not None:
                values["reward_beyond_next_observation_ms"].append((end-current[0])/1e6)
                values["request_to_next_decision_ms"].append((current[0]-start)/1e6)
                stats["next_obs_has_reward_measured_past_anchor"] += end > current[0]
                after_next = bisect_right(stamps, current[0])
                section = points[after_next:after] if end > current[0] else []
                values["raw_post_next_anchor_count"].append(sum(p.is_valid and p.arrival_timestamp_ns <= end for p in section))
                arrival_count = sum(p.is_valid and current[0] < p.arrival_timestamp_ns <= end for p in points[max(cut, after_next-20):after])
                values["post_next_arrival_count"].append(arrival_count)
                stats["reward_can_use_valid_raw_unavailable_at_next_obs"] += arrival_count > 0
            if start in wanted and source is not None:
                selected.append(check_input(checkpoint, saved["observation"], source, points, stamps))
                if saved["next_observation"] is not None:
                    selected.append(check_input(checkpoint, saved["next_observation"], current, points, stamps))
            if saved["terminated"] or saved["truncated"]:
                examples.append({"action_ns": start, "reward": saved["reward"], "fault": saved["fault_kind"],
                                 "terminated": saved["terminated"], "truncated": saved["truncated"],
                                 "has_next": saved["next_observation"] is not None})
    stats["checkpoint_unmatched_tail_rows"] = len(index) - len(associated)
    assert stats["checkpoint_unmatched_tail_rows"] == 0
    assert max(values["action_speed_abs_delta_deg_s"], default=0) <= 1e-7
    assert max(values["applied_speed_abs_delta_deg_s"], default=0) <= 1e-7
    assert max(values["reward_abs_delta"], default=0) <= 1e-7
    selected = [x for x in selected if x is not None]
    return {
        "run": run.relative_to(ROOT).as_posix(), "checkpoint": (run / "rl/last.pt").relative_to(ROOT).as_posix(),
        "raw_and_control_verified": True, "updates": checkpoint["updates"], "actor_updates": checkpoint.get("actor_updates", max(0, checkpoint["updates"] - checkpoint["sac_config"]["warmup_updates"])),
        "actor_count_source": "explicit checkpoint field" if "actor_updates" in checkpoint else "legacy updates minus configured warmup",
        "replay_count": len(checkpoint["replay"]["rows"]), "new_tail_rows": len(index),
        "objects": {k: len(v) for k,v in checkpoint["replay"]["groups"].items()},
        "checkpoint_progress": checkpoint["progress"], "critic_version": checkpoint.get("critic_version", 1),
        "sampled_terminal_or_truncated": examples, "checked_input_windows": selected,
        "history_exact_windows": sum(x.get("history_exact", False) for x in selected),
        "normalization": checkpoint["normalization"], "counts": stats,
        "quantiles": {k: quantiles(v) for k,v in values.items()},
    }


def main():
    torch.set_num_threads(1)
    report = OUT / "replay_audit.json"
    output = read_json(report) if len(sys.argv) > 1 and report.exists() else {}
    for name in sys.argv[1:] or RUNS:
        run = RUNS[name]
        print(name, flush=True)
        checkpoint = torch.load(run / "rl/last.pt", map_location="cpu", weights_only=True, mmap=True)
        prefix = 122837 if name == "live02" else 0
        output[name] = transitions(run, checkpoint, prefix)
        save_result(report, output)
        del checkpoint
    print({name: value["counts"] for name, value in output.items()}, flush=True)


if __name__ == "__main__":
    main()

