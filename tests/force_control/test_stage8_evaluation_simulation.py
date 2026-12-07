"""A2 trace summaries must keep model-scene pairs, missing fingers and recovery denominators distinct."""

from types import SimpleNamespace

import pandas as pd
import pytest

from examples.force_teacher.stage8.evaluation import compare, summarize
from examples.force_teacher.stage8.evaluation_simulation import projected_trial, validate_case_keys


def _row(**updates):
    fields = {
        "regime": "real_frozen",
        "variant": "S2",
        "fit_seed": 42,
        "profile": "test_soft1",
        "family": "soft",
        "target_N": 3.5,
        "pulse": 1,
        "trial_seed": 1103,
        "early_stop": False,
        "recovered": True,
        "eligible_departure": True,
        "recovery_after_end_s": 0.20,
        "mae_observed_N": 0.3,
        "peak_one_finger_N": 4.9,
    }
    return SimpleNamespace(**{**fields, **updates})


def _project(row):
    return projected_trial(
        row, protocol={"plant": {"pulse_start_s": 2.0, "pulse_end_s": 2.8}, "control_hz": 50}, dwell_ticks=10
    )


def test_shared_noise_blocks_and_fit_seeds_are_not_new_independent_cases():
    one = _project(_row())
    another = _project(_row(fit_seed=43))
    assert one["trial_id"] != another["trial_id"] and one["independent_id"] == another["independent_id"]
    groups = summarize([one, another])
    assert len(groups) == 2 and [g["unique_units"] for g in groups] == [1, 1]
    pair = compare(one, another)
    assert pair["matched_protocol"] and pair["matched_measured_motion"] is None
    assert not pair["eligible_for_matched_feedback_contrast"]
    single = pd.DataFrame(
        [{"trial_index": 0, "profile": "test_soft", "target_N": 3.5, "pulse": 1, "seed": 1103}]
    )
    with pytest.raises(ValueError, match="duplicate"):
        validate_case_keys(pd.concat([single, single.assign(trial_index=1)]))


def test_broad_returns_do_not_become_verified_departure_recoveries_or_physical_success():
    r = _project(_row(eligible_departure=False))
    (event,) = r["recovery_events"]
    assert event["returned_to_band"] and not event["effective_recovery"]
    assert event["confirmed_ns"] == 3_180_000_000
    assert r["manipulation_success"] is None and r["force_task_success"] is None
    assert (
        r["native_peak_N"] == {"left": None, "right": None} and r["archived_max_over_either_finger_N"] == 4.9
    )
    assert r["segments"][0]["source"]["language_N"] is None


def test_stop_is_retained_and_sham_has_no_external_recovery_event():
    r = _project(
        _row(early_stop=True, recovered=False, eligible_departure=False, recovery_after_end_s=float("nan"))
    )
    assert r["outcomes"]["protective_stop"] is True and r["manipulation_success"] is False
    assert r["outcomes"]["dropped"] is None and r["recovery_events"][0]["confirmed_ns"] is None
    sham = _project(_row(pulse=0, recovered=float("nan")))
    assert sham["recovery_events"] == [] and sham["regrasp_verified"] is False
