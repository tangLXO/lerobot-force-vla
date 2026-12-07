"""Retain shifted scenario identity, constant target equivalence and calibration exclusion in B5."""

from itertools import product
from types import SimpleNamespace

import pandas as pd
import pytest

from examples.force_teacher.stage8.evaluation import compare, summarize
from examples.force_teacher.stage8.evaluation_profiles import CASE, check_cases, project, selection_provenance


def test_packet_column_order_and_target_must_match_the_registry():
    registry = pd.DataFrame(
        [(0, "dev_soft", 4.0, -1, 1709), (1, "dev_soft", 4.0, -1, 1801)], columns=["trial_index", *CASE]
    )
    check_cases(registry, registry)
    for invalid in (registry.iloc[::-1], registry.assign(target_N=3.0), registry.assign(trial_seed=1709)):
        with pytest.raises(ValueError, match="Scenario identity"):
            check_cases(invalid, registry)


def test_shifted_banks_use_their_own_event_clocks_and_independent_ids():
    protocol = {"plant": {"pulse_start_s": 2.0, "pulse_end_s": 2.8, "sustain_ticks": 10}, "control_hz": 50}
    row = {
        "variant": "IP_profile",
        "regime": "reference",
        "fit_seed": -1,
        "profile": "dev_soft",
        "trial_seed": 1709,
        "target_N": 4.0,
        "pulse": -1,
        "early_stop": False,
        "recovered": True,
        "eligible_departure": True,
        "recovery_after_end_s": 0.1,
        "mae_observed_N": 0.13,
        "peak_one_finger_N": 6.0,
        "amplitude_deg": 3.0,
        "onset_s": 1.6,
        "end_s": 2.4,
    }

    def attempt(**changes):
        return project(SimpleNamespace(**(row | changes)), protocol, shifted=True)

    base = attempt()
    shifted = attempt(amplitude_deg=5.0, onset_s=2.2, end_s=3.1)
    assert base["recovery_events"][0]["marker_ns"] == 1_600_000_000
    assert shifted["recovery_events"][0]["confirmed_ns"] == 3_380_000_000
    assert summarize([base, shifted])[0]["unique_units"] == 2
    different_clock = compare(base, shifted)
    assert not different_clock["matched_protocol"] and different_clock["matched_effective_target_schedule"]
    same = compare(base, attempt(variant="IP_family"))
    assert same["matched_protocol"] and same["matched_effective_target_schedule"]
    assert same["matched_measured_motion"] is None and not same["eligible_for_matched_feedback_contrast"]
    assert not compare(base, attempt(target_N=5))["matched_effective_target_schedule"]


def test_tuning_scenario_cannot_be_reused_as_a_test_even_with_a_different_gain():
    tuning = pd.DataFrame(
        [(k, i, "dev_soft", 4.0, 1, seed) for k, i, seed in product(range(8), range(8), range(60))],
        columns=["kp", "ki", *CASE],
    )
    with pytest.raises(ValueError, match="overlap"):
        selection_provenance(tuning, None, {"selected": {"dev_soft": {}}}, [], tuning[CASE].iloc[:1])
