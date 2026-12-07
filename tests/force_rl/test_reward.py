import hashlib
import json
import math
from dataclasses import asdict, replace

import pytest

from lerobot.force_control.types import ForceObservation
from lerobot.force_rl.reward import RewardAudit, RewardConfig, RewardTracker

_MS = 1_000_000


def _sample(time_ms, force_n, *, arrival_ms=None, valid=True, sequence=None):
    stamp = round(time_ms * _MS)
    arrival = stamp if arrival_ms is None else round(arrival_ms * _MS)
    return ForceObservation(force_n, force_n, stamp, arrival, stamp if sequence is None else sequence, valid)


def _tracker(config=RewardConfig(), *, target=3.0, direction=1):
    tracker = RewardTracker(config)
    tracker.start_segment(target, 0, direction)
    return tracker


def _score(tracker, start_ms, end_ms, samples, **kwargs):
    options = {"applied_action": 0.0, "previous_action": 0.0, "safety_intervened": False}
    options.update(kwargs)
    return tracker.score(round(start_ms * _MS), round(end_ms * _MS), samples, **options)


def test_reward_integrates_irregular_native_timing_and_excludes_future_or_late_samples():
    config = RewardConfig(settle_deadline_s=0.005)
    tracker = _tracker(config)
    result = _score(
        tracker,
        0,
        10,
        [
            _sample(2.5, 3.4),
            _sample(0, 3.0),
            _sample(1, 999, arrival_ms=10.001),
            _sample(10.001, 999),
        ],
        applied_action=0.5,
        previous_action=-0.5,
        safety_intervened=True,
    )
    terms = result.terms
    assert terms.valid_fraction == 1
    assert terms.band_fraction == 0.25
    assert terms.late_fraction == 0.5
    assert terms.mean_huber == pytest.approx(1.125)
    assert terms.overshoot_n == pytest.approx(0.4)
    assert terms.time_scale == 0.5
    assert terms.safety == pytest.approx(-0.25)
    expected_rate = 0.25 - 1.125 - 2 * (0.4 / 0.5) ** 2 - 0.5 - 0.02 * 0.5**2 - 0.05 - 0.5
    assert terms.raw == pytest.approx(expected_rate / 2)
    assert result.reward == terms.clipped
    assert result.bootstrap


def test_downstep_penalizes_only_force_below_the_new_target_as_overshoot():
    tracker = _tracker(direction=-1)
    first = _score(tracker, 0, 10, [_sample(0, 8.0)])
    assert first.terms.mean_huber > 0.0
    assert first.terms.overshoot_n == 0.0
    second = _score(tracker, 10, 20, [_sample(10, 8.0), _sample(17, 2.1), _sample(20, 2.0)])
    assert second.terms.overshoot_n == pytest.approx(1.0)


def test_force_damping_integrates_causal_rate_near_target():
    config = RewardConfig(force_damping_weight=0.2)
    # A 2 N/s line arrives irregularly. An older measurement arriving after
    # the predecessor can inform neither its slope nor any earlier interval.
    samples = [
        _sample(10, 2.92),
        _sample(29, 2.958),
        _sample(35, 6, arrival_ms=60),
        _sample(50, 3),
        _sample(71, 8),
    ]
    near = _score(_tracker(config), 50, 70, samples)
    far = _score(_tracker(config, target=4), 50, 70, samples)
    plain = _score(_tracker(), 50, 70, samples)
    assert near.terms.damping == pytest.approx(-0.3)
    assert near.reward == pytest.approx(plain.reward - 0.3)
    assert abs(far.terms.damping) < 1e-7


def test_force_damping_does_not_bridge_invalid_history_or_reprice_faults():
    config = RewardConfig(force_damping_weight=0.5)
    samples = [_sample(10, 2.9), _sample(30, 0, valid=False), _sample(50, 3)]
    valid = _score(_tracker(config), 50, 70, samples)
    assert valid.terms.damping == 0.0
    assert valid.bootstrap
    fault = _score(
        _tracker(config),
        50,
        70,
        samples,
        fault_reason="force_limit",
        fault_timestamp_ns=60 * _MS,
    )
    assert fault.reward == RewardConfig().fault_reward
    assert not fault.bootstrap


def test_disabled_damping_preserves_historical_reward_version():
    config = RewardConfig()
    legacy = {
        key: value
        for key, value in asdict(config).items()
        if not key.startswith("force_damping_") and key != "interval_clock"
    }
    serialized = json.dumps(legacy, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert config.version == "force-rl-reward-v1:" + hashlib.sha256(serialized.encode()).hexdigest()
    assert replace(config, force_damping_weight=0.2).version != config.version
    assert replace(config, interval_clock="decision_v2").version.startswith("force-rl-reward-v2:")


def test_hold_requires_a_continuous_band_and_awards_once_per_segment():
    tracker = _tracker(RewardConfig(hold_duration_s=0.04))
    first = _score(tracker, 0, 20, [_sample(0, 3.2)])
    broken = _score(tracker, 20, 40, [_sample(20, 2.8), _sample(30, 0.0, valid=False)])
    next_result = _score(tracker, 40, 60, [_sample(40, 3.0)])
    held = _score(tracker, 60, 80, [_sample(60, 3.0)])
    more = _score(tracker, 80, 100, [_sample(80, 3.0)])
    assert [result.terms.hold for result in (first, broken, next_result, held, more)] == [0, 0, 0, 5, 0]
    assert broken.reward is None
    assert broken.diagnostic == "incomplete_native_force_coverage"
    tracker.start_segment(5, 100 * _MS, 1)
    _score(tracker, 100, 120, [_sample(100, 5.0)])
    assert _score(tracker, 120, 140, [_sample(120, 5.0)]).terms.hold == 5


def test_stale_or_not_yet_available_predecessor_does_not_fabricate_coverage():
    tracker = _tracker(RewardConfig(sample_max_age_s=0.005))
    result = _score(
        tracker,
        10,
        20,
        [_sample(0, 3), _sample(9, 3, arrival_ms=11), _sample(12, 3), _sample(15, 3)],
    )
    assert result.terms.valid_fraction == pytest.approx(0.8)
    assert result.reward is None
    assert not result.bootstrap


def test_incomplete_interval_cannot_consume_the_decision_clock_hold_bonus():
    tracker = _tracker(RewardConfig(interval_clock="decision_v2", hold_duration_s=0.010))
    incomplete = _score(tracker, 0, 20, [_sample(4, 3.0)])
    assert incomplete.terms.valid_fraction == pytest.approx(0.8)
    assert incomplete.reward is None and incomplete.terms.hold == 0.0
    paid = _score(tracker, 20, 40, [_sample(20, 3.0)])
    assert paid.reward is not None and paid.terms.hold == 5.0
    assert _score(tracker, 40, 60, [_sample(40, 3.0)]).terms.hold == 0.0


def test_new_target_can_activate_before_previous_action_finishes_submission_interval():
    tracker = _tracker()
    assert _score(tracker, 0, 20, [_sample(0, 3)]).target_n == 3
    tracker.start_segment(5, 19 * _MS, 1)
    assert _score(tracker, 20, 40, [_sample(20, 5)]).target_n == 5
    with pytest.raises(ValueError, match="chronological"):
        tracker.start_segment(4, 18 * _MS, -1)


def test_extreme_error_overlong_interval_and_action_still_have_bounded_reward():
    tracker = _tracker(RewardConfig(sample_max_age_s=1.0))
    result = _score(
        tracker,
        0,
        1000,
        [_sample(0, 1.7e308)],
        applied_action=1.7e308,
        previous_action=-1.7e308,
        safety_intervened=True,
    )
    assert result.reward == -20.0
    assert result.terms.raw < result.reward
    assert result.terms.time_scale == 50
    assert result.terms.late_fraction == 0.5
    json.dumps(asdict(result), allow_nan=False)


def test_fault_overrides_reward_and_hold_and_clips_evidence_to_fault_time():
    tracker = _tracker(RewardConfig(hold_duration_s=0.02))
    result = _score(
        tracker,
        0,
        40,
        [_sample(0, 3.0), _sample(20, 3.0), _sample(36, 9999.0)],
        fault_reason="raw_hard_force",
        fault_timestamp_ns=35 * _MS,
        truncated=True,
        observation_available=False,
    )
    assert result.reward == result.fault_override == -2030
    assert result.terminated and not result.truncated and not result.bootstrap
    assert result.terms.hold == 0.0
    assert result.terms.clipped == pytest.approx(1.75)
    assert result.end_ns == result.fault_timestamp_ns == 35 * _MS
    assert result.fault_reason == "raw_hard_force"
    assert _score(tracker, 35, 40, [], fault_reason="cleanup", fault_timestamp_ns=40 * _MS) is None
    with pytest.raises(RuntimeError, match="reset"):
        tracker.start_segment(3, 40 * _MS, 1)
    tracker.reset_episode()
    tracker.start_segment(3, 40 * _MS, 1)
    assert _score(tracker, 40, 50, [_sample(40, 3)]).reward == 0.5


def test_unattributed_fault_is_diagnostic_only_and_immediate_fault_needs_no_next_observation():
    tracker = _tracker()
    options = {
        "applied_action": None,
        "fault_reason": "send_failure",
        "fault_timestamp_ns": 0,
        "observation_available": False,
    }
    missing = _score(tracker, 0, 0, [], attributed=False, **options)
    assert missing.terminated and missing.reward is None and not missing.bootstrap
    assert missing.diagnostic == "missing_source_state_or_action"
    assert missing.fault_override == -2030
    attributable = _score(_tracker(), 0, 0, [], **options)
    assert attributable.terminated and attributable.reward == -2030 and not attributable.bootstrap
    assert attributable.terms is None
    with pytest.raises(ValueError, match="outside"):
        _score(_tracker(), 5, 10, [], **options)


def test_normal_truncation_bootstraps_only_with_a_real_final_observation():
    complete = _score(_tracker(), 0, 20, [_sample(0, 3)], truncated=True)
    missing = _score(_tracker(), 0, 20, [_sample(0, 3)], truncated=True, observation_available=False)
    assert complete.reward == 1.0
    assert complete.truncated and not complete.terminated and complete.bootstrap
    assert missing.reward is None
    assert missing.truncated and not missing.terminated and not missing.bootstrap
    assert missing.diagnostic == "missing_final_observation"


def test_fault_bound_includes_bounded_entropy_and_rejects_an_insufficient_override():
    default = RewardConfig()
    no_entropy = replace(default, entropy_backup_enabled=False)
    changed = replace(default, normal_negative_bound=4, entropy_backup_bound=0.5, gamma=0.5, fault_margin=2)
    assert (default.return_floor, default.fault_reward) == (-2010, -2030)
    assert (no_entropy.return_floor, no_entropy.fault_reward) == (-2000, -2020)
    assert (changed.return_floor, changed.fault_reward) == (-9, -11)
    assert replace(changed, manual_fault_penalty=-9.1).fault_reward == -9.1
    with pytest.raises(ValueError, match="strictly below return floor"):
        replace(changed, manual_fault_penalty=-9)
    assert RewardConfig(gamma=0.9999999999999994).return_floor <= -20.1 / (1 - 0.9999999999999994)
    assert replace(default, normal_negative_bound=20).version == default.version
    assert len({default.version, no_entropy.version, changed.version}) == 3


@pytest.mark.parametrize("field,value", [("gamma", 1), ("hold_weight", -1), ("error_band_n", float("nan"))])
def test_reward_config_rejects_invalid_parameters(field, value):
    with pytest.raises(ValueError, match=field):
        RewardConfig(**{field: value})


@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.99, 0.999])
def test_worst_case_delayed_fault_and_continuing_remain_preferable_to_immediate_fault(gamma):
    config = RewardConfig(gamma=gamma)
    worst_step = -config.normal_negative_bound - config.effective_entropy_bound
    for delay in (1, 2, 10, 1000):
        discounted_fault = math.fsum(gamma**step * worst_step for step in range(delay))
        discounted_fault += gamma**delay * config.fault_reward
        assert config.fault_reward < discounted_fault <= config.return_floor + 1e-9
    assert config.return_floor > config.fault_reward


def test_audit_separates_clips_fault_and_diagnostic_rows_and_rejects_mixed_contracts():
    tracker = _tracker()
    config = tracker.config
    audit = RewardAudit(config.version)
    normal = _score(tracker, 0, 20, [_sample(0, 99.0)])
    missing = _score(tracker, 20, 40, [])
    fault = _score(tracker, 40, 40, [], fault_reason="contact_lost", fault_timestamp_ns=40 * _MS)
    for row in (normal, missing, fault):
        audit.add(row)
    assert (audit.normal_count, audit.fault_count, audit.diagnostic_count) == (1, 1, 1)
    assert audit.normal_clip_rate == 1.0
    assert sum(audit.contributions.values()) == pytest.approx(audit.cumulative_reward)
    assert audit.cumulative_reward == -2050
    with pytest.raises(ValueError, match="different reward contracts"):
        audit.add(replace(normal, reward_version=replace(config, band_weight=2).version))
