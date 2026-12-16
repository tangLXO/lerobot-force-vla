"""Receipt clocks, route isolation, full-actor gradients and optimizer continuity, with no local data files."""

import csv
import hashlib
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from lerobot.force_rl.fv05_data import MS, WINDOW, Episode, band_intervals, matched, partition
from lerobot.force_rl.fv05_learning import Config, Learner, normalized_proposal, pair_list, pair_weights
from lerobot.force_rl.fv05_plan import RELEASES, plan, training_batches, write_plan
from lerobot.force_rl.fv05_release import release_at
from lerobot.force_student.fv04 import CONTRACT, RELATIVE, WIDTH, FeedbackNet, Scales, specification
from lerobot.force_student.fv04_ds42 import DS_ID
from lerobot.force_student.inference import load_inference
from lerobot.force_student.pilot_data import sha256_file


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    rng = np.random.default_rng(190)
    training = rng.normal(size=(2080, WIDTH)).astype("f4")
    retention = tmp_path / "retention.npz"
    np.savez(retention, x=training, build=np.arange(2080) < 474, uid=np.arange(2080) % 14)
    s0 = tmp_path / "s0.pt"
    with torch.random.fork_rng():
        torch.manual_seed(19)
        net = FeedbackNet(
            "MLP-Summary", Scales(torch.zeros(WIDTH), torch.ones(WIDTH), 0.0, 0.1), normalization=RELATIVE
        )
    torch.save(
        {
            "specification": specification(net.method, net.normalization),
            "model": net.state_dict(),
            "provenance": {"epoch": 135, "source": "test", "seed": 42},
        },
        s0,
    )
    monkeypatch.setitem(DS_ID, "sha256", sha256_file(s0))
    return s0, retention


def sample(sign, actor, *, offset=0, condition="X", pair="shared", version=0, route="AR", parent=None):
    start = 10**15 + offset
    t = start + np.arange(150, dtype=np.int64) * 20 * MS + 8 * MS
    raw = start + np.arange(1, 1201, dtype=np.int64) * 2_500_000
    f = np.where(raw >= start + (220 - 40 * sign) * MS, 2.0, 1.0)
    band = band_intervals(raw, raw, np.stack((f, f), axis=1), 2.0, start, start + WINDOW)
    clock = partition(t, start + WINDOW, band, known_end=True)
    x = np.random.default_rng(25).normal(size=(len(t), WIDTH)).astype("f4")
    x[:, 8] = 2.0
    x[:, 9] = np.where(t < start + 200 * MS, 1.0, 0.0)
    mu = actor.predict(x).astype(float)
    perturb = np.zeros(len(t))
    perturb[2:7] = sign * np.array([0.025, 0.075, 0.1, 0.075, 0.025])
    action = mu + perturb
    before = -250 + np.r_[0.0, np.cumsum(action[:-1])]
    return Episode(
        f"{pair}_{sign}",
        "simulation",
        route,
        condition,
        pair,
        sign,
        parent or DS_ID["sha256"],
        version,
        start,
        start + WINDOW,
        "timed",
        x,
        t,
        t + 2 * MS,
        before,
        mu,
        perturb,
        action,
        action,
        band,
        clock,
    )


def test_schedule_matches_saved_appendix_and_no_overwrite(tmp_path):
    rows = plan()
    write_plan(tmp_path)
    p = tmp_path / "fv05_plan.csv"
    with pytest.raises(FileExistsError):
        write_plan(tmp_path)
    published = Path(__file__).resolve().parents[2] / "research/tasks/FV-05-SAC-RWR/plan/fv05_plan.csv"
    assert p.read_text(encoding="utf-8-sig") == published.read_text(encoding="utf-8-sig")
    with p.open(encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == 336
    assert len(rows) == 336 and sum(bool(s.learn) for s in rows) == 194
    assert [r.version for r in rows[8:16]] == ["A6", "R6", "S0", "T", "T", "S0", "R6", "A6"]
    assert len(RELEASES) == 24
    assert len({s.placeholder for s in rows[288:]}) == 48
    assert all(not r.learn and not r.sign for r in rows[244:])
    assert {r.version for r in rows[232:244]} == {"A94", "R94"}
    for route in "AR":
        batches = training_batches(route)
        assert Counter(s.condition for group in batches.values() for s in group) == {"X": 50, "Y": 50}
        assert [len(group) for group in batches.values()] == [6] + [4] * 22 + [6]
        assert [s.condition for s in batches[100]] == list("YYXXYY")
        for n, slots in batches.items():
            assert [s.block for s in slots[::2]] == [s.block for s in slots[1::2]]
            assert all(a.sign != b.sign for a, b in zip(slots[::2], slots[1::2], strict=True))
            assert all(
                s.version == ("S0" if n == 6 else route + str(94 if n == 100 else n - 4)) for s in slots
            )
    assert [release_at(i) for i in (8, 16, 24, 72, 128, 232, 244)] == [6, None, 10, 30, 50, 94, 100]


def test_native_brackets_preserve_time_at_decisions_arrivals_and_holes():
    t = np.array([0, 2, 4, 7, 14, 17, 29, 32, 35, 39, 40], dtype="int64") * MS
    arrival = t.copy()
    arrival[-2:] += 5 * MS
    f = np.full((len(t), 2), 2.25)
    f[3] = [1.0, 1.0]
    f[7] = [1.0, 3.0]
    band = band_intervals(t, arrival, f, 2.0, 0, 40 * MS)
    assert band.after_ms(0) == 14.0
    assert band.after_ms(5 * MS) == 11.0
    anchors = np.array([3, 5, 15, 31], dtype=np.int64) * MS
    clock = partition(anchors, 40 * MS, band, known_end=True)
    assert clock.usable.tolist() == [True, True, False, True]
    assert clock.terminal.tolist() == [False, False, False, True]
    assert clock.successor_ns.tolist() == [5 * MS, 15 * MS, -1, -1]
    assert clock.reward.sum() * 3000 == pytest.approx(13.0)
    broken = clock.next_anchor_ns.copy()
    broken[0] += 1
    with pytest.raises(ValueError, match="clock"):
        replace(clock, next_anchor_ns=broken)
    cut = partition(anchors, 40 * MS, band, known_end=False)
    assert not cut.usable[-1] and not cut.terminal[-1] and cut.successor_ns[-1] == -1


def test_entropy_change_of_variables_and_action_coordinate():
    eps = torch.tensor([-3.0, 0.0, 0.7, 4.0, 300.0], dtype=torch.float64)
    sigma = torch.tensor(0.43, dtype=torch.float64, requires_grad=True)
    mean = torch.tensor([-2.0, 1.0, 1.5, -1.0, 0.0], dtype=torch.float64, requires_grad=True)
    active = torch.tensor([True, False, True, True, True])
    u, logp = normalized_proposal(mean, 0.1, sigma, eps, active)
    assert u.abs().max() > 10 and u[1] * 0.1 == mean[1] and logp[1] == 0 and torch.isfinite(logp).all()
    z = sigma * eps
    density = torch.distributions.Normal(0.0, sigma).log_prob(z) - torch.log1p(-torch.tanh(z).square())
    torch.testing.assert_close(logp[[0, 2, 3]], density[[0, 2, 3]])
    (logp.sum() + u.sum()).backward()
    assert sigma.grad.isfinite() and sigma.grad != 0 and torch.all(mean.grad == 10)


def test_paired_common_write_and_rejections(inputs):
    model = Learner(*inputs, Config("R", 0.1), "simulation")
    a = sample(1, model.s0)
    b = sample(-1, model.s0, offset=715 * MS)
    b = replace(b, write=b.write + MS)
    origin, returns = matched(a, b)
    assert origin == 51 * MS and returns[0] - returns[1] == 80
    assert pair_weights(returns, model.cfg)[0] > 0.9
    assert pair_weights(returns, replace(model.cfg, weight="reverse"))[0] < 0.1
    assert pair_weights([300, 305], model.cfg).tolist() == [0.5, 0.5]
    assert pair_list([a])[1] == {"shared": "missing or duplicate partner"}
    for altered in (
        replace(b, parent="other"),
        replace(b, condition="Y"),
        replace(b, pair="other"),
        replace(b, version=6),
        replace(b, clock=partition(b.anchor, b.stop, b.band, known_end=False)),
    ):
        with pytest.raises(ValueError):
            matched(a, altered)
    # All offsets removed by the simulated adapter, with references consistently re-based.
    stripped = replace(b, sent=b.mean, before=-250 + np.r_[0.0, np.cumsum(b.mean[:-1])])
    assert not stripped.attributed.any()
    with pytest.raises(ValueError):
        matched(a, stripped)


@pytest.mark.parametrize("route", ["A", "R"])
def test_full_actor_deployment_and_bitwise_resume(inputs, tmp_path, route):
    config = Config(
        route,
        0.1,
        warmup=4,
        q_per_transition=0.03,
        actor_interval=2,
        r_steps=5,
        pair_aux=0.5,
        mc_mix=0.5,
        focus=True,
        horizon_prior=True,
        stratify_q=True,
        replay_pairs=6,
    )
    model = Learner(*inputs, config, "simulation")
    new = [sample(i, model.s0) for i in (-1, 1)]
    for bad in (
        replace(new[0], visible=""),
        replace(new[0], visible="R" if route == "A" else "A"),
        replace(new[0], evidence="mock"),
        replace(new[0], parent="foreign"),
    ):
        with pytest.raises(ValueError):
            model.update([bad])
    stats = model.update(new)
    assert stats["actor_steps"] and all(s["changed"] > 0 for s in stats["change"].values())
    assert set(stats["change"]) == {f"action.{i}.{kind}" for i in (0, 2, 4) for kind in ("weight", "bias")}
    if route == "A":
        assert stats["q_steps"] == 13 and stats["alpha"] != config.alpha
        assert model.target.values[0][0].weight.data_ptr() != model.q.values[0][0].weight.data_ptr()
        assert not torch.equal(model.target.values[0][0].weight, model.q.values[0][0].weight)
    weights = tmp_path / "actor.pt"
    digest = model.export(weights, 6)
    deployed = load_inference(weights, history_contract=CONTRACT)
    assert deployed.identity["sha256"] == digest and not any(
        p.requires_grad for p in deployed.net.parameters()
    )
    np.testing.assert_array_equal(model.actor.predict(new[0].x), deployed.net.predict(new[0].x))
    ckpt = tmp_path / "resume.pt"
    model.checkpoint(ckpt)
    resume_kwargs = {
        "s0": inputs[0],
        "retention": inputs[1],
        "policy": weights,
        "expected_sha": sha256_file(ckpt),
    }
    other = Learner.resume(ckpt, **resume_kwargs)
    with pytest.raises(ValueError):
        other.update(new)
    more = [sample(i, other.actor, parent=digest, pair="another", route=route, version=6) for i in (-1, 1)]
    if route == "A":
        assert model.predict_batch(more)["next_valid"] == 2
        assert model.predict_batch(more)["next_ranked"] == 1
        with pytest.raises(ValueError):
            model.predict_batch(new)
    a = model.update(more)
    b = other.update(more)
    assert a["change"] == b["change"]
    assert torch.equal(model.rng.get_state(), other.rng.get_state())
    np.testing.assert_array_equal(other.actor.predict(more[0].x), model.actor.predict(more[0].x))
    raw = ckpt.read_bytes() + b"altered"
    ckpt.write_bytes(raw)
    with pytest.raises(ValueError, match="Changed training state"):
        Learner.resume(ckpt, **resume_kwargs)
    assert hashlib.sha256(raw).hexdigest() != resume_kwargs["expected_sha"]


def test_rwr_condition_balance_and_no_weight_update_when_unmatched(inputs):
    model = Learner(*inputs, Config("R", 0.1, r_steps=2, weight="equal"), "simulation")
    episodes = [
        sample(i, model.actor, condition=c, pair=str(j)) for j, c in enumerate("XYX") for i in (-1, 1)
    ]
    stats = model.update(episodes)
    assert stats["new_pairs"] == 3 and stats["non_equal"] == 0 and stats["ess"] == pytest.approx(16 / 3)
    other = Learner(*inputs, Config("R", 0.1), "simulation")
    status = other.update([episodes[0]])
    assert not status["actor_steps"] and status["unpaired"] and other.parent == DS_ID["sha256"]
