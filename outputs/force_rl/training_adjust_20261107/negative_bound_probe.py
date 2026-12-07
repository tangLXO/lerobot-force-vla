"""Compare reward clipping on the two sealed hardware traces, without training."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import SACLearner
from prepare_refinement import ORIGINAL, REPEAT, ROOT, digest, rescore


def summary(values):
    if not values:
        return {"count": 0}
    data = np.array(values)
    raw, before, after = data[:, 0], data[:, 1], data[:, 2]
    return {
        "count": len(data),
        "negative_clip_rate_bound20": float((raw < -20).mean()),
        "negative_clip_rate_bound100": float((raw < -100).mean()),
        "raw_reward_min_median_max": [float(raw.min()), float(np.median(raw)), float(raw.max())],
        "before_reward_min_median_max": [float(before.min()), float(np.median(before)), float(before.max())],
        "after_reward_min_median_max": [float(after.min()), float(np.median(after)), float(after.max())],
        "rows_with_reward_changed": int(np.count_nonzero(before != after)),
        "maximum_absolute_reward_change": float(np.max(abs(before - after))),
        "time_scale_min_median_max": [
            float(data[:, 3].min()),
            float(np.median(data[:, 3])),
            float(data[:, 3].max()),
        ],
    }


def main():
    config = RLConfig.load(ROOT / "config.json")
    old = RLConfig.load(ORIGINAL / "rl/config.json").reward
    base = replace(config.reward, normal_negative_bound=20.0)
    candidate = replace(base, normal_negative_bound=100.0)
    _, replay, _, _ = SACLearner.load(ORIGINAL / "rl/last.pt", device="cpu")
    original_keys = {row.action_ns for row in replay._rows}
    report = {
        "source": "Two sealed physical B601 runs, all rewards recalculated from verified Raw",
        "changed_field": "normal_negative_bound",
        "baseline": asdict(base),
        "candidate": asdict(candidate),
        "baseline_reward_version": base.version,
        "candidate_reward_version": candidate.version,
        "baseline_return_floor": base.return_floor,
        "candidate_return_floor": candidate.return_floor,
        "baseline_fault_reward": base.fault_reward,
        "candidate_fault_reward": candidate.fault_reward,
        "runs": [],
    }
    all_steady, all_drop, all_rows = [], [], []
    for run in (ORIGINAL, REPEAT):
        records, baseline, first = rescore(run, old, base)
        _, updated, second = rescore(run, old, candidate)
        assert first == second and baseline.keys() == updated.keys()
        actual_keys = (
            original_keys
            if run == ORIGINAL
            else {
                row["send_start_ns"]
                for row in records
                if row.get("rl", {}).get("stage") == "deploy" and row["send_status"] == "submitted"
            }
        )
        segments = {}
        evidence = {}
        source = {}
        for row in records:
            if row.get("send_start_ns") is not None:
                source[row["send_start_ns"]] = row
            for saved in row.get("rl_reward", []):
                ev = saved["evidence"]
                segments[ev["segment_start_ns"]] = saved["target_n"]
                evidence[saved["start_ns"]] = ev
        prior = {
            key: previous_target
            for (previous_key, previous_target), (key, _) in zip(
                sorted(segments.items()), sorted(segments.items())[1:]
            )
        }
        values, steady, drop, first_drop = [], [], [], []
        drop_segments = {}
        raw_terms_identical = True
        for anchor in sorted(actual_keys):
            before, _ = baseline[anchor]
            after, _ = updated[anchor]
            if before.reward is None or before.terminated:
                continue
            assert before.terms is not None and after.terms is not None
            raw_terms_identical &= asdict(before.terms) | {"clipped": after.terms.clipped} == asdict(
                after.terms
            )
            stats = [before.terms.raw, before.reward, after.reward, before.terms.time_scale]
            values.append(stats)
            ev, row = evidence[anchor], source[anchor]
            elapsed = (anchor - ev["segment_start_ns"]) / 1e9
            force_error = row["force_mean_N"] - before.target_n
            if elapsed >= 1.5 and abs(force_error) <= 0.2:
                steady.append(stats)
            if before.target_n == 1 and prior.get(ev["segment_start_ns"]) == 10 and elapsed < 0.5:
                drop.append(stats)
                drop_segments.setdefault(ev["segment_start_ns"], []).append(stats)
                if elapsed < 0.04:
                    first_drop.append(
                        {
                            "tick_id": row["tick_id"],
                            "elapsed_s": elapsed,
                            "measured_force_N": row["force_mean_N"],
                            "raw_reward": before.terms.raw,
                            "reward20": before.reward,
                            "reward100": after.reward,
                            "time_scale": before.terms.time_scale,
                        }
                    )
        entry = {
            "run": str(run),
            "manifest_sha256": digest(run / "stream/manifest.json"),
            "verification": first,
            "included_experience_rows": len(actual_keys),
            "all_experience": summary(values),
            "steady": summary(steady),
            "10_to_1_first_0.5s": summary(drop),
            "drop_segments": {str(key): summary(value) for key, value in drop_segments.items()},
            "first_drop_samples": first_drop,
            "all_unclipped_terms_and_hold_identical": bool(raw_terms_identical),
        }
        assert raw_terms_identical
        report["runs"].append(entry)
        all_steady.extend(steady)
        all_drop.extend(drop)
        all_rows.extend(values)
    report["combined"] = {
        "all_experience": summary(all_rows),
        "steady": summary(all_steady),
        "10_to_1_first_0.5s": summary(all_drop),
    }
    report["steady_definition"] = (
        "Elapsed >=1.5 s in actual segment, abs(decision-time mean force - target)<=0.2 N"
    )
    path = ROOT / "negative_bound_probe.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    print(
        json.dumps(
            {"combined": report["combined"], "fault_reward": candidate.fault_reward, "output": str(path)}
        )
    )


if __name__ == "__main__":
    main()
