"""Training isolation, target-unit metrics and reproducible CPU reload smoke test."""

import numpy as np
import pytest
import torch

from lerobot.force_student.teleop_contract import TeleopContract
from lerobot.force_student.train_teleop import fit, metrics, normalization, split_plan, tensors


def episode(uid="a", run="r", value=1.0):
    x = np.zeros((8, 20, 6))
    x[:, -1, :-1] = value
    x[:, -1, -1] = 1
    return {
        "uid": uid,
        "run": run,
        "x": x,
        "unique": x[:, -1, :-1],
        "y": np.arange(8, dtype=float),
        "groups": np.arange(8) % 4,
        "alignment": np.arange(8) == 1,
        "dt": np.full(8, 0.02),
        "lead": np.ones(8),
    }


def test_training_only_normalization_and_masked_padding():
    train, held = episode(), episode(value=999)
    norm = normalization([train])
    assert norm["feature_mean"] == [1] * 5
    x, _ = tensors([held], norm, "cpu")
    assert (x[:, :-1] == 0).all()
    assert (x[:, -1, 0] == 998).all()


def test_metrics_compare_equivalent_target_errors_in_degrees():
    ep = episode()
    a = metrics(ep["y"] + 5, [ep], "reference_velocity")
    b = metrics(ep["y"] + 0.1, [ep], "measured_offset")
    assert a["all"]["mae_deg"] == pytest.approx(b["all"]["mae_deg"])
    assert a["alignment_exact"]["n"] == 1


def test_split_plan_never_splits_an_episode():
    entries = [episode(str(i), "a" if i < 3 else "b") for i in range(6)]
    plan = split_plan(entries)
    assert len(plan) == 6
    assert sorted(uid for _, held in plan[:3] for uid in held) == [str(i) for i in range(6)]
    assert plan[-1] == ("all_train", [])


def test_cpu_training_is_reproducible_and_finite():
    torch.set_num_threads(1)
    args = (TeleopContract(), [episode()], [episode(value=2)], 42, 1, "cpu")
    a, norm, curve, pred = fit(*args)
    b, norm_b, curve_b, pred_b = fit(*args)
    assert norm == norm_b and curve == curve_b
    np.testing.assert_array_equal(pred, pred_b)
    assert np.isfinite(pred).all()
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
