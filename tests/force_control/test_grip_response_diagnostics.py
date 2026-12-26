"""Identifiability checks without fitting any control policy."""

import numpy as np

from examples.grip_response.analyze import GRID, estimates, feature, holdout
from examples.grip_response.evidence import HS, KS


def test_prefix_identical_until_reversal():
    x = np.arange(11)
    assert np.array_equal(feature(x, "S", 0.1, 1, True), feature(x, "P", 0.1, 1, True))
    assert not np.array_equal(feature(x, "S", 0.1, 2, True), feature(x, "P", 0.1, 2, True))
    assert np.array_equal(feature(x, "S", 0.1, 5, False), feature(x, "C", 0.1, 5, False))


def test_delayed_step_peak_and_history_gain():
    blocks = {}
    for i in range(6):
        blocks[i] = {}
        memory = (-1) ** i
        for a in "CSP":
            amp = (1 + 0.5 * memory) * (a != "C")
            y = np.clip((GRID - 30) / 70, 0.0, 1.0) * amp
            if a == "P":
                y -= np.clip((GRID - 50) / 70, 0.0, 1.0) * amp
            z = 0.03 * GRID + y
            x = {h: np.array([0, 0, memory * (h >= 100)]) for h in HS}
            blocks[i][a] = {
                "y": np.stack([z, z, z]),
                "ids": np.tile(GRID, (3, 1)),
                "x": x,
                "decision": {k: np.array([z[20 * k == GRID][0], 0, 20 * k, 20 * k]) for k in KS},
                "meta": {"delta": 0.1},
            }
    tables = estimates(blocks, [0.01, 0.01])
    step = next(r for r in tables["onset"] if r["pair"] == "SC" and r["quantile"] == 0.9)
    assert step["first_ms"] == 32.5 and step["peak_ms"] == 100 and step["right_censored"]
    errors = holdout(blocks)

    def mae(h, action=True):
        return np.mean(
            [
                r["SC_mae"]
                for r in errors
                if r["k"] == 5 and r["h"] == h and r["signal"] == "force_N" and r["action"] == action
            ]
        )

    assert mae(100) < mae(40) and mae(100) < mae(100, False)
