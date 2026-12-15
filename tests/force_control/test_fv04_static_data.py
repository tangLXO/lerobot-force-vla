"""Offline tests for dedicated D labels and same-input interventions."""

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lerobot.force_student.fv04 import CURRENT, N_CURRENT, N_STATE, WIDTH
from lerobot.force_student.fv04_station import demo_order


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv04_data"), importlib.import_module("fv04_action_queries")


def test_history_permutation_and_goal_query_do_not_change_current_samples(modules):
    _, query = modules
    x = np.arange(2 * WIDTH, dtype=np.float32).reshape(2, WIDTH)
    changed = query.perturbations(x)
    a = changed["ordered_reversed"]
    np.testing.assert_array_equal(a[:, :N_STATE], x[:, :N_STATE])
    np.testing.assert_array_equal(a[:, N_STATE : N_STATE + 7], x[:, -7:])
    np.testing.assert_array_equal(a[:, -7:], x[:, N_STATE : N_STATE + 7])
    np.testing.assert_array_equal(changed["ordered_hidden"][:, N_STATE:], 0)
    b = changed["previous_force_hidden"]
    np.testing.assert_array_equal(b[:, :N_CURRENT], x[:, :N_CURRENT])
    np.testing.assert_array_equal(b[:, N_CURRENT + 3 : N_CURRENT + 6], 0)
    d = changed["goal_plus_025"] - x
    for k in ("target_N", "error_N"):
        np.testing.assert_array_equal(d[:, CURRENT.index(k)], 0.25)
    assert np.count_nonzero(d) == 4


def minimal():
    plan = demo_order()
    rows = []
    for i in (0, 1, 16, 18):
        e = plan[i]
        rows.append(
            {
                "station": e["station"],
                "slot": e["slot"],
                "target_N": e["target_N"],
                "run_uid": "run" + str(i),
                "grasp_uid": "g" + str(i),
                "session": "s" + str(i),
                "instance": e["slot"],
                "split": e["split"],
                "tick_id": 2,
                "write_ns": i + 2,
                "anchor_ns": i + 1,
                "demo_label_valid": True,
                "controller": "fixed_ip",
                "labels": 1,
                "passed": True,
            }
        )
    return pd.DataFrame(rows), {"runs": rows, "source": "supported_teacher_25"}


@pytest.mark.parametrize(
    "column,value",
    [
        ("controller", "adaptive_ip"),
        ("station", "V01"),
        ("instance", "X"),
        ("session", "s16"),
        ("slot", "B"),
        ("grasp_uid", "g18"),
        ("demo_label_valid", False),
        ("target_N", 5.0),
        ("split", "dev"),
        ("write_ns", 99),
        ("run_uid", "run1"),
    ],
)
def test_cache_refuses_wrong_role_or_reused_placement(modules, column, value):
    data, _ = modules
    m, info = minimal()
    data.validate_split(m, info)
    m.loc[0, column] = value
    with pytest.raises(ValueError):
        data.validate_split(m, info)


def test_cannot_use_failed_or_mixed_demo_for_training(modules):
    data, _ = modules
    m, info = minimal()
    info["runs"][0]["passed"] = False
    with pytest.raises(ValueError):
        data.validate_split(m, info)
    m, info = minimal()
    info["runs"].append(info["runs"][0])
    with pytest.raises(ValueError):
        data.validate_split(m, info)
