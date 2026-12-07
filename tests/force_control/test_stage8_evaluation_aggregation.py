"""The formal comparison counts attempts equally, including missing outcomes and hardware clocks."""

import json
import sys
from copy import deepcopy

from examples.force_teacher.stage8.evaluation import evaluate, main
from examples.force_teacher.stage8.evaluation_inputs import motion, synthetic_examples


def test_different_lengths_and_missing_observations_get_one_weight_per_attempt():
    long = synthetic_examples()[0]
    short = deepcopy(long)
    short["trial_id"] = short["independent_id"] = "short"
    short["samples"] = short["samples"][:5]
    missing = deepcopy(short)
    missing.update(trial_id="missing", independent_id="missing", samples=[], native=[], recovery_events=[])
    missing["outcomes"] = dict.fromkeys(long["outcomes"])
    for record, force, latency in ((long, 5.0, 1.0), (short, 3.0, 11.0)):
        for tick in record["samples"]:
            tick["left_N"] = tick["right_N"] = force
        record["recovery_events"] = []
        record["latency_ms"]["local_feedback"] = {
            "source": "scripted fixture clock",
            "values": [latency] * len(record["samples"]),
        }
    report = evaluate([long, short, missing])
    (group,) = report["groups"]
    metrics = group["trial_weighted_metrics"]
    assert metrics["in_band_observed_time_fraction"] == {
        "observed_trials": 2,
        "unknown_trials": 1,
        "mean_over_observed_trials": 0.5,
    }
    assert metrics["rmse_vs_effective_N"]["mean_over_observed_trials"] == 1.0
    assert metrics["local_feedback_trial_p99_ms"]["mean_over_observed_trials"] == 6.0
    assert metrics["brain_forward_trial_p99_ms"]["unknown_trials"] == 3
    assert group["task_outcomes_by_trial"]["dropped"] == {"yes": 2, "no": 0, "unknown": 1}


def test_cli_uses_prespecified_motion_tolerances_and_retains_their_values(tmp_path, monkeypatch):
    a = synthetic_examples()[0]
    b = deepcopy(a)
    a["comparison_block"] = b["comparison_block"] = "same simulated route"
    b["trial_id"] = b["independent_id"] = "other-grasp"
    b["method"].update(name="short-history", tactile_history="20ms")
    stamp = [0, 20_000_000]
    a["arm_motion"] = motion(stamp, [[1.0] * 6, [2.0] * 6])
    b["arm_motion"] = motion(stamp, [[1.05] * 6, [2.05] * 6])
    assert not evaluate([a, b])["matched_comparisons"][0]["eligible_for_matched_feedback_contrast"]
    src, dst = tmp_path / "trials.json", tmp_path / "scored.json"
    src.write_text(json.dumps([a, b]), encoding="utf8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluation", str(src), "--output", str(dst), "--motion-tolerances", "0.01", "0.01", "0.1"],
    )
    main()
    report = json.loads(dst.read_bytes())
    assert report["matched_comparisons"][0]["eligible_for_matched_feedback_contrast"]
    assert report["rules"]["motion_tolerances"]["allowed_profile_peak_deg"] == 0.1
