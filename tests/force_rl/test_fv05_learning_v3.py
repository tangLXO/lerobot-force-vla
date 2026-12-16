"""No hardware, archived checkpoints or external files for learner and pair tests."""

from dataclasses import replace
from shutil import copyfile

import numpy as np
import pytest
import torch

from lerobot.force_rl.fv05_learning_v3 import Options, Trainer, match, minibatches, replay_masks, stages
from tests.force_rl.test_fv05_learning import inputs as legacy_inputs
from tests.force_rl.test_fv05_reward import example

inputs = legacy_inputs


def pair():
    result = []
    for s in (1, -1):
        e = example(sign=s, bias=0.1 if s == 1 else 0.0)
        p = e.perturb.copy()
        n = int(np.flatnonzero(p)[0])
        p[n : n + 5] = s * np.array([0.1, 0.3, 0.4, 0.3, 0.1])
        result.append(replace(e, perturb=p, proposal=p, sent=p, before=np.r_[0, np.cumsum(p[:-1])]))
    return result


@pytest.fixture
def folder(inputs):
    s0, retention = inputs
    if not (s0.parent / "S0.pt").exists():
        copyfile(s0, s0.parent / "S0.pt")
    return retention.parent


def test_neighborhood_support_cannot_come_from_one_sign_or_a_different_goal():
    a, b = pair()
    m = replay_masks([a], "B")
    assert m["behavior"].sum() == 5 and not m["policy"].any()
    assert not (m["recovery"] & m["behavior"]).any()
    assert not m["recovery"][a.anchor > a.utility.edges[1]].any()
    assert replay_masks([a], "A")["policy"].sum() == 5
    modes = [replay_masks([a, b], k) for k in "ABC"]
    assert 10 == modes[0]["policy"].sum() < modes[1]["policy"].sum() < modes[2]["policy"].sum()
    assert not modes[2]["policy"][np.concatenate([a.x[:, 8], b.x[:, 8]]) == 3].any()
    q, actor = minibatches(modes[1], 64, 9, np.random.default_rng(42))
    local = modes[1]["behavior"] | modes[1]["recovery"]
    assert (local[q].sum(1) == 16).all()
    assert modes[1]["policy"][actor].all()
    assert not np.array_equal(actor[:, :16], q[:, :16])


def test_pair_has_five_unmodified_actions_and_common_support():
    a, b = pair()
    scores = {e.uid: stages(e) for e in (a, b)}
    p = match([a, b], scores, Options("R"))
    assert p["returns"][0] < p["returns"][1]
    assert p["short_400ms"][0] < p["short_400ms"][1]
    for e in (example(sign=-1), replace(b, parent="other")):
        with pytest.raises(ValueError):
            match([a, e], scores, Options("R"))
    b.x[0, 0] = 0.26
    with pytest.raises(ValueError, match="initial"):
        match([a, b], scores, Options("R"))


@pytest.mark.parametrize("route", ["A", "R"])
def test_full_actor_held_out_and_candidate_reload(folder, route, tmp_path):
    settings = Options(route, q_ratio=0.003, r_steps=2, actor_interval=2, batch=16)
    e = pair()
    learner = Trainer(folder, settings, source="mock")
    with pytest.raises(ValueError):
        learner.rank([replace(e[0], evidence="physical")])
    with pytest.raises(ValueError):
        learner.fit([replace(e[0], visible="")], lambda *_: None)
    # The legacy episode type rejects a frozen sign/visibility mismatch separately.
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        stats = learner.fit(e, lambda *_: None)
        assert stats["actor_steps"] == 2
        assert stats["q_steps"] == (37 if route == "A" else 0)
        assert any(v["changed"] for v in stats["change"].values())
        assert len(learner.save_candidate(tmp_path, e[0].x)) == 64
        with pytest.raises(ValueError):
            learner.rank(e)
        with pytest.raises(ValueError):
            learner.fit(e, lambda *_: None)
        other = [replace(z, uid=z.uid + "x", pair="other") for z in e]
        report = learner.rank(other)
        assert "other" in report["pairs"]
        assert len(learner.experience) == 2
    finally:
        torch.set_num_threads(prior)


@pytest.mark.parametrize(
    "kw",
    [
        {"scope": "T"},
        {"match_ms": -1},
        {"noise_scale": 0},
        {"q_scale": float("nan")},
        {"actor_lr": 0},
        {"r_steps": 0},
        {"batch": 3},
    ],
)
def test_bad_options(kw):
    with pytest.raises(ValueError):
        Options("A", **kw)
