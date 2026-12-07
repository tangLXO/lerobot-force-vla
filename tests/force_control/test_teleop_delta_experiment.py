"""Output-coordinate and retained-failure checks for the single D experiment."""

import numpy as np

from lerobot.force_student.contact_ablation import EVENT_INDEX, EVENT_UID, ContactSampler, details
from lerobot.force_student.teleop_delta_experiment import AuditedSampler, delta_episodes, stats


def test_delta_preserves_inputs_and_reconstructs_target_with_variable_dt():
    """Per-tick delta neither divides by dt nor uses a measured-position anchor."""
    ep = {
        "x": np.zeros((3, 5, 8)),
        "y": np.array([-0.95, 0.3, -0.4]),
        "lead": np.array([18.31, -0.2, 0.1]),
        "dt": np.array([0.01, 0.02, 0.04]),
    }
    converted = delta_episodes([ep])[0]
    assert converted["x"] is ep["x"]
    np.testing.assert_allclose(converted["y"], [-19.26, 0.5, -0.5])
    np.testing.assert_allclose(converted["y"] + ep["lead"], ep["y"])
    np.testing.assert_array_equal(ep["y"], [-0.95, 0.3, -0.4])


def test_sampler_digest_does_not_change_draws():
    """Recording samples must not consume any random draws."""
    eps = [{"groups": np.ones(40, dtype=int), "alignment": np.arange(40) < 8}]
    plain, audited = ContactSampler(eps, 42), AuditedSampler(eps, 42)
    for _ in range(5):
        np.testing.assert_array_equal(plain(np.arange(32)), audited(np.arange(32)))


def test_wrong_close_and_failure_are_retained_separately():
    """A positive predicted delta at a retreat event stays visible in counts."""
    ep = {
        "uid": EVENT_UID,
        "y": np.array([-0.95, 0.1, 0.0]),
        "lead": np.array([18.31, 0.1, 0.2]),
        "indices": np.array([EVENT_INDEX, 197, 198]),
        "groups": np.array([1, 2, 3]),
        "alignment": np.array([True, False, False]),
        "precontact": np.zeros(3, dtype=bool),
    }
    result = stats(details(np.array([19.0, 0.1, 0.0]), [ep]))
    assert result["alignment"]["wrong_close"] == 1
    assert result["alignment"]["wrong_ids"] == [(EVENT_UID, EVENT_INDEX)]
    assert result["hold_small"]["n"] == 1
    assert result["opening"]["wrong_close"] == 0
    assert result["event"]["delta_deg"] > 0
