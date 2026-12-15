"""Single-target FV04 regression tests without sensors, private weights or user recordings."""

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from lerobot.force_student.contact_simulation import ContactBatch, ContactProfile, Trial
from lerobot.force_student.fv04 import (
    METHODS,
    N_CURRENT,
    N_STATE,
    TARGET,
    FeedbackNet,
    Scales,
    features,
    load_policy,
    specification,
)


def plant():
    p = ContactProfile("test", "soft", "train", 0.31, 0.2, 0.1, 0.4, 0.036, 4, 90, 0.03)
    return ContactBatch([Trial(p, 3, 0, 201), Trial(p, 5, 0, 202)])


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv04_train")


def test_action_dependent_and_future_deletion():
    a, b = plant(), plant()
    first = features(a.observation())
    np.testing.assert_array_equal(first, features(b.observation()))
    for _ in range(5):
        a.advance([1.0, 1.0])
        b.advance([0.0, 0.0])
    assert np.all(a.observation().force_now > b.observation().force_now)
    np.testing.assert_array_equal(first, features(a.observation(back_ticks=5)))
    x = a.observation()
    late = x.force_arrival_ns.copy()
    late[:, 10] = x.anchor_ns + 1
    one = features(replace(x, force_arrival_ns=late))
    x.force[:, 10] += 100
    two = features(replace(x, force_arrival_ns=late))
    np.testing.assert_array_equal(one, two)
    with pytest.raises(ValueError, match="stale"):
        features(replace(x, force_mask=np.zeros_like(x.force_mask)))


def test_unavailable_history_slots_are_silent():
    obs = plant().observation()
    for m in (obs.force_mask, obs.position_mask, obs.command_mask):
        m[:, :-1] = False
    x = features(replace(obs, previous_anchor_ns=np.full(2, -1)))
    assert not np.any(x[:, N_CURRENT:N_STATE])
    assert not np.any(x[:, N_STATE:-7])
    assert (x[:, [-1, -3, -5]] == 1).all()


@pytest.mark.parametrize("method", METHODS)
def test_information_boundaries(method, tmp_path):
    torch.manual_seed(77)
    obs = plant().observation()
    x = features(obs)
    scale = Scales.fit(x, [0.1, -0.4])
    net = FeedbackNet(method, scale)
    changed = x.copy()
    if method == "MLP-Current":
        changed[:, N_CURRENT:] = 0
        np.testing.assert_array_equal(net.predict(x), net.predict(changed))
    if method == "MLP-Summary":
        changed[:, N_STATE:] = 0
        np.testing.assert_array_equal(net.predict(x), net.predict(changed))
    if method.startswith("GRU"):
        changed[:, [TARGET, TARGET + 1]] += 1.0
        z = net.context(net.normalize(torch.from_numpy(x)))
        z2 = net.context(net.normalize(torch.from_numpy(changed)))
        assert torch.equal(z, z2) == (method == "GRU-Late")
    checkpoint = tmp_path / "test.pt"
    spec = specification(method)
    state = {"model": net.state_dict(), "specification": spec, "provenance": {}}
    torch.save(state, checkpoint)
    np.testing.assert_array_equal(net.predict(x), load_policy(checkpoint)[0].predict(x))
    spec["unit"] = "velocity_deg_s"
    torch.save(state, checkpoint)
    with pytest.raises(ValueError):
        load_policy(checkpoint)


def test_measured_scoring_exact_stage9a_parity(example):
    bench = importlib.import_module("fv04_bench")
    cases = example.development()[:4]
    spec = {"fixed": [1.25, 36.0]}
    rows, _ = bench.rollout(cases, bench.controller("fixed", len(cases), spec), traces=True)
    prior = bench.benchmark.simulate(cases, bench.controller("fixed", len(cases), spec), bench.CFG)
    for i, row in enumerate(prior):
        for k, v in row.items():
            if v is None:
                assert rows.iloc[i][k] is None or np.isnan(rows.iloc[i][k])
            else:
                assert rows.iloc[i][k] == v


def test_plateau_requires_continuation(example):
    cfg = example.Schedule(METHODS[0], 42)
    track = {"best": None, "reference": None, "best_epoch": None, "wait": 0, "reduced_at": None}
    for i in range(5, 130, 5):
        status = example.progress_key([0, 0, 0, 0.15], track, i, True, cfg)
        expected = {100: "reduce", 125: "plateau_after_reduction"}.get(i, "continue")
        assert status == expected
    assert example.progress_key([0, 0, 0, 0.12], track, 130, True, cfg) == "continue"


@pytest.mark.parametrize("method", METHODS)
def test_relative_mask_changes_only_the_absolute_angle(method, tmp_path):
    from lerobot.force_student.fv04 import RELATIVE, SHARED

    env = plant()
    series = [features(env.observation())]
    for _ in range(6):
        env.advance([0.15, -0.15])
        series.append(features(env.observation()))
    x = np.vstack(series)
    scale = Scales.fit(x, np.linspace(-0.5, 0.5, len(x)), normalization=RELATIVE)
    a = FeedbackNet(method, scale, normalization=RELATIVE)
    b = FeedbackNet(method, scale, normalization=SHARED)
    assert torch.equal(torch.nonzero(a.gate != b.gate).ravel(), torch.tensor([2]))
    alt = x.copy()
    alt[:, 2] += 80.0
    np.testing.assert_array_equal(a.predict(x), a.predict(alt))
    dest = tmp_path / "test.pt"
    torch.save(
        {"specification": specification(method, RELATIVE), "model": a.state_dict(), "provenance": {}}, dest
    )
    np.testing.assert_array_equal(a.predict(x), load_policy(dest)[0].predict(alt))
