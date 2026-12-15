"""Cover the wire-independent input reconstruction with missing and unidentifiable controls."""

import importlib
from pathlib import Path

import numpy as np
import pytest

from lerobot.force_student.fv04 import COLUMNS


def test_two_term_reconstruction(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    law = importlib.import_module("fv04_ip_diagnosis")
    x = np.zeros((3, len(COLUMNS)))
    for key, data in [
        ("prev_valid", 1.0),
        ("prev_diff_L", [1.0, -0.2, 0.0]),
        ("prev_diff_R", [0.5, -0.2, 0.0]),
        ("dt_s", [0.020, 0.019, 0.022]),
        ("error_N", [0.03, -0.4, 1.0]),
    ]:
        x[:, COLUMNS.index(key)] = data
    b = law.terms(x)
    np.testing.assert_allclose(b, [[-0.75, 0], [0.2, -0.0076], [0, 0.022]])
    y = b @ np.array([2.0, 25.0])
    y[2] = 1e7
    fit, cond = law.fit_coefficients(b, y, np.array([True, True, False]))
    np.testing.assert_allclose(fit, [2.0, 25.0])
    assert np.isfinite(cond)
    with pytest.raises(ValueError):
        law.fit_coefficients(b, y, np.array([True, False, False]))
    x[2, COLUMNS.index("prev_valid")] = 0.0
    with pytest.raises(ValueError):
        law.terms(x)


def test_prefix_cannot_open_the_development_rows(monkeypatch):
    import pandas as pd

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    probe = importlib.import_module("fv04_blind_train")

    def it(root):
        for n in range(1, 17):
            yield root, {"station": f"D{n:02}", "split": "train"}, None
        pytest.fail("Attempted to read a development trace")

    def make(n):
        return {
            "station": f"D{n:02}",
            "run_uid": str(n),
            "grasp_uid": str(n),
            "session": str(n % 2),
            "target_N": 2.0,
            "slot": "AB"[n % 2],
            "passed": n not in (3, 14),
            "labels": int(n not in (3, 14)),
        }

    def extract(root, path, row, scope):
        r = make(int(row["station"][1:]))
        if not r["passed"]:
            return r, None, None
        return (
            r,
            np.zeros((1, len(COLUMNS))),
            pd.DataFrame(
                [
                    {
                        **r,
                        "delta_deg": 0.25,
                        "tick_id": 1,
                        "split": "train",
                        "demo_label_valid": True,
                        "controller": "fixed_ip",
                    }
                ]
            ),
        )

    monkeypatch.setattr(probe, "authorized_series", it)
    monkeypatch.setattr(probe, "rejected_start", lambda *args: make(14))
    monkeypatch.setattr(probe, "trajectory", extract)
    x, y, labels, entries = probe.training_material(Path("mock"))
    assert len(x) == len(y) == 14 and len(entries) == 16
    labels.loc[0, "split"] = "dev"
    with pytest.raises(ValueError):
        probe.validate_prefix(labels, entries)
