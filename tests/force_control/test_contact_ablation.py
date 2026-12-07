"""The minimal contrast changes only force trend and exact-contact sampling."""

import numpy as np
import pytest

from lerobot.force_student.contact_ablation import ContactSampler, ImmediateForceHistory
from lerobot.force_student.teleop_contract import TeleopContract, TeleopHistory
from tests.force_control.test_teleop_contract import sample


def test_first_force_jump_is_immediate_without_altering_other_features():
    contract = TeleopContract("trend7", "measured_offset", history=5)
    base, instant = TeleopHistory(contract), ImmediateForceHistory(contract)
    for i in range(5):
        r = sample(i)
        r["force_left_N"] = r["force_right_N"] = 0 if i < 4 else 1
        a, b = base.observe(r), instant.observe(r)
        np.testing.assert_array_equal(a[:, [0, 1, 2, 3, 4, 6, 7]], b[:, [0, 1, 2, 3, 4, 6, 7]])
    assert a[-1, 5] == pytest.approx(10)
    assert b[-1, 5] == pytest.approx(50)
    r = sample(5)
    r["force_left_N"] = r["force_right_N"] = 1
    r["force_timestamp_ns"] = sample(4)["force_timestamp_ns"]
    assert instant.observe(r)[-1, 5] == pytest.approx(50)
    r = sample(6)
    r["force_timestamp_ns"] = sample(3)["force_timestamp_ns"]
    with pytest.raises(ValueError):
        instant.observe(r)
    assert not instant.values


def test_exact_weight_changes_contact_slots_only_and_is_reproducible():
    groups = np.repeat(np.arange(4), 40)
    alignment = np.zeros(160, bool)
    alignment[40:42] = True
    episodes = [{"groups": groups, "alignment": alignment}]
    a, b = ContactSampler(episodes, 42), ContactSampler(episodes, 42)
    rng = np.random.default_rng(1042)
    for _ in range(10):
        indices = np.concatenate([rng.choice(np.flatnonzero(groups == g), 32) for g in range(4)])
        rng.shuffle(indices)
        result = a(indices)
        np.testing.assert_array_equal(result, b(indices))
        np.testing.assert_array_equal(result[groups[indices] != 1], indices[groups[indices] != 1])
        assert alignment[result].sum() == 8
        assert [(groups[result] == g).sum() for g in range(4)] == [32] * 4
