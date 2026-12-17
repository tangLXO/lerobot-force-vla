"""No physical data, serial transport or legacy learner required."""

import copy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.force_rl.fv05_v3b.advantage import (
    admission,
    adverse_evidence,
    compatible,
    contrasts,
    evaluate,
    goal_only,
    midrank,
    predict,
    support,
)
from lerobot.force_rl.fv05_v3b.common import LEVELS, MS, S0, STUDY, save, sha
from lerobot.force_rl.fv05_v3b.continual import check_role, extend, memory
from lerobot.force_rl.fv05_v3b.data import future_targets
from lerobot.force_rl.fv05_v3b.learning import (
    Corpus,
    choose_condition,
    event_lengths,
    event_mass,
    optimizer,
    restore,
    steady_bias,
)
from lerobot.force_rl.fv05_v3b.natural import neighbours
from lerobot.force_student.fv04 import RELATIVE, FeedbackNet, Scales, features, load_policy, specification
from lerobot.force_student.fv05_heads_v3b import JointFeedback, force_loss, value_loss
from lerobot.force_student.fv05_online_v3b import JointDeployment, JointWindow
from lerobot.force_student.multiscale_feedback import FeedbackBatch


@pytest.fixture
def base():
    torch.manual_seed(42)
    return (
        FeedbackNet("MLP-Summary", Scales(torch.zeros(79), torch.ones(79), 0.02, 0.2), normalization=RELATIVE)
        .eval()
        .requires_grad_(False)
    )


def test_ranks_are_not_the_condition_and_missing_normal_is_unsupported():
    q = np.array([[0.75, 0.90, 0.60], [0.99, 0.95, 0.03], [0.3, 0.21, 1.0], [1.0, 1.0, 1.0]])
    eps = np.zeros((len(q), 3, 3))
    counts = np.ones_like(q)
    ranks = np.stack([midrank(q, counts, eps, np.full(len(q), x)) for x in (-1, 0, 1)], axis=1)
    np.testing.assert_allclose(ranks[0], [0.5, 5 / 6, 1 / 6])
    assert ranks[1, 0] == ranks[2, 2] == 5 / 6
    assert (ranks[-1] == 0.5).all()
    assert choose_condition(0.5, True, 0.25)
    assert not choose_condition(0.5, True, 0.75)
    assert not choose_condition(0.75, False, 0.25)
    counts[:, 1] = 0
    assert np.isnan(midrank(q, counts, eps, np.zeros(len(q), int))).all()
    # A state-dependent baseline cannot change relative rankings at the same query point.
    v = np.arange(len(q), dtype=float)
    a = np.array([-1, 1, -1, 1])
    p = np.array([[0, 1], [2, 3]])
    np.testing.assert_allclose(contrasts(p, q, a), contrasts(p, q - v[:, None], a))


def test_training_fold_excludes_other_rewards_and_features():
    rnd = np.random.default_rng(42)
    n = 150
    state, inter = rnd.normal(size=(n, 6)), rnd.normal(size=(n, 3))
    act = rnd.integers(-1, 2, n)
    groups, grasp = np.arange(n) // 15, np.arange(n) // 5
    y = state[:, 0] + act * inter[:, 0]
    hold = groups == 9
    args = (act, groups, grasp, ~hold, hold, 25)
    before = predict(state, inter, y, *args, bootstrap=10)
    y[hold] = y[hold][::-1] + 10
    after = predict(state, inter, y, *args, bootstrap=10)
    for a, b in zip(before, after, strict=True):
        np.testing.assert_array_equal(a, b)
    x = np.zeros((n, 79))
    x[:, 8] = 2.0
    data = {
        "x": x,
        "group": groups,
        "grasp": grasp,
        "mean": np.zeros(n),
        "stage": np.zeros(n),
        "reward_age": np.ones(n) * 2,
        "direction": np.zeros(n),
    }
    assert (support(data, np.arange(n), act, ~hold, hold) > 0).all()
    x[hold, 8] = 3.0
    assert not support(data, np.arange(n), act, ~hold, hold).any()


def test_force_labels_use_successful_write_and_separate_fingers():
    ts = np.arange(200, dtype=np.int64) * 2_500_000
    arr = ts + 20_000
    force = np.column_stack((ts / 1e9, ts / 5e8))
    seq = np.arange(len(ts))
    anchor = np.array([10 * MS + 20_000])
    write = np.array([15 * MS])

    def label(stop):
        return future_targets(ts, arr, force, seq, anchor, write, force[[4]], stop, 10 * MS)

    targets, mask, elapsed = label(write + 125 * MS)
    np.testing.assert_array_equal(mask, [[True, True, False]])
    np.testing.assert_allclose(targets[0, :2], [[0.055, 0.11], [0.105, 0.21]])
    np.testing.assert_array_equal(elapsed, [[50, 100, 200]])
    assert np.isnan(targets[0, 2]).all()
    seq[40:] += 1
    assert label(write + 300 * MS)[1].tolist() == [[True, False, False]]
    assert not label(write + 20 * MS)[1].any()
    with pytest.raises(ValueError):
        future_targets(ts, arr, force, seq, anchor, anchor - 1, force[[4]], write, 10 * MS)


def test_event_mass_five_and_nine_ticks():
    mass = event_mass(
        {"event": np.r_[np.zeros(5), np.zeros(9), -1], "grasp": np.r_[np.zeros(5), np.ones(10)]}
    )
    np.testing.assert_allclose([mass[:5].sum(), mass[5:14].sum(), mass[14]], [1, 1, 1])


@pytest.mark.parametrize(("history", "local"), [(False, False), (True, False), (False, True)])
def test_initialisation_shared_gradients_and_export(base, history, local, tmp_path):
    initial = {k: v.clone() for k, v in base.state_dict().items()}
    x = torch.randn(32, 79)
    model = JointFeedback(base, 10, history=history, local=local)
    cfg = {"actor_lr": 1e-5, "head_lr": 3e-4, "condition_lr": 3e-4}
    opt = optimizer(model, cfg)
    for q in LEVELS:
        assert torch.equal(model(x, q), base(x))
    edited = x.clone()
    edited[:, 8:10] += 50
    assert torch.equal(model.first(x, physical=True), model.first(edited, physical=True))
    action = torch.randn(32, requires_grad=True)
    pred = model.predict_force(x, action)
    valid = torch.ones(32, 3, dtype=torch.bool)
    valid[:, 2] = False
    labels = torch.randn_like(pred)
    labels[:, 2] = torch.nan
    scale = torch.ones(3, 2)
    fl = force_loss(pred, labels, valid, scale * 0, scale)
    assert fl.isfinite() and force_loss(pred, labels, ~torch.ones_like(valid), scale * 0, scale) is None
    fl.backward()
    assert model.c.grad is None and model.actor.action[2].weight.grad is None and action.grad is None
    assert model.actor.action[0].weight.grad.norm() > 0 and model.force[0].weight.grad.norm() > 0
    opt.zero_grad(set_to_none=True)
    v, a = model.predict_values(x, torch.rand(32, 10), torch.rand(32, 2))
    with pytest.raises(ValueError):
        value_loss(v[:, None], a, torch.rand(32))
    value_loss(v, a, torch.rand(32)).backward()
    assert model.actor.action[0].weight.grad.norm() > 0 and model.c.grad is None
    assert model.value[0].weight.grad.norm() > 0 and model.quality[0].weight.grad.norm() > 0
    assert model.force[0].weight.grad is None
    before = {k: p.clone() for k, p in model.actor.named_parameters()}
    model(x, torch.rand(len(x)) * 0.75).square().mean().backward()
    assert model.c.grad.norm() > 0
    if local:
        assert model.local.grad.norm() > 0
    opt.step()
    assert all(not torch.equal(p, before[k]) for k, p in model.actor.named_parameters())
    mask = model.actor.gate == 0
    assert torch.equal(model.actor.action[0].weight[:, mask], before["action.0.weight"][:, mask])
    assert all(torch.equal(v, initial[k]) for k, v in base.state_dict().items())
    original = model.actor.action[2].bias.clone()
    for q in [*LEVELS, 0.75, 0.25, 0]:
        copy = model.deploy(q)
        assert sum(p.numel() for p in copy.parameters()) == 26881
        assert torch.equal(copy(x), model(x, q))
        assert torch.allclose(copy(x), model(x, torch.full((len(x),), float(q))), atol=1e-6)
        assert torch.equal(model.actor.action[2].bias, original)
        path = tmp_path / "actor.pt"
        torch.save(
            {
                "model": copy.state_dict(),
                "specification": specification(copy.method, RELATIVE),
                "provenance": {},
            },
            path,
        )
        assert torch.equal(copy(x), load_policy(path)[0](x))
    with pytest.raises(ValueError):
        model.deploy(1.0)


def test_explicit_one_target_window():
    w = JointWindow(
        5000 * MS,
        0.1,
        3000,
        "1" * 64,
        approach_ns=6000 * MS,
        last_slot_min_ns=10 * MS,
        parent_sha256=S0,
        model="S0",
        slot="A",
        goal=2.0,
        role="screen",
        number=1,
        evidence="mock",
    )
    assert w.stop_on_loss
    for field in (
        {"model": "v3b"},
        {"goal": 5.0},
        {"duration_ns": 3000 * MS},
        {"role": "learning"},
        {"number": 25},
    ):
        with pytest.raises(ValueError):
            replace(w, **field)


def test_original_pair_calipers_and_pretrigger_gap():
    # G13P1 had a similar trigger state but a 0.426 N initial discrepancy.
    assert not compatible(np.array([0.426, 0.20, 0.43, 0.02]), np.array([0.10, 0.09, 0, 0.15]), 0)
    assert compatible(np.array([0.05, 0.04, 0.02, 0.02]), np.array([0.045, 0.054, 0.02, 0.075]), 62_300)
    assert not compatible(np.zeros(4), np.array([0, 0, 0, 0.501]), 0)
    assert not compatible(np.zeros(4), np.zeros(4), 40 * MS + 1)


def test_only_observed_complete_windows_can_receive_condition():
    ids = np.array([0, 9, 14, 23])
    scores = {"ix": ids, "eligible": np.array([True, True, True, False]), "act": np.array([0, 0, -1, 0])}
    d = {
        "span": np.ones(24, dtype=int),
        "group": np.r_[np.ones(9), np.zeros(5), np.ones(10)],
        "grasp": np.r_[np.zeros(9), np.ones(5), np.ones(10) * 2],
        "stage": np.zeros(24),
        "write": np.arange(24) * 20 * MS,
        "until": np.ones(24) * 1000 * MS,
        "natural": np.ones(24, bool),
        "clean": np.ones(24, bool),
    }
    d["span"][14] = 9
    d["natural"][14:23] = False
    np.testing.assert_array_equal(event_lengths(d, scores)[ids], [9, 5, 9, 1])
    # Test both historical widths and reject even a single tick of another intervention.
    for field in ("natural", "clean", "grasp", "stage", "write"):
        bad = {k: v.copy() for k, v in d.items()}
        bad[field][3] = False if field in ("clean", "natural") else 4000 * MS
        with pytest.raises(ValueError):
            event_lengths(bad, scores)
    empty = SimpleNamespace(request={})
    assert Corpus.positive(empty, np.random.default_rng(42), 10) is None


def test_natural_actions_use_one_sample_per_other_grasp_without_label_access():
    x = np.zeros((9, 79))
    x[:, 8] = 2
    x[5, 8] = 3
    x[7, 0] = 0.26
    d = {"x": x, "reward_age": np.zeros(len(x)), "grasp": np.array([0, 0, 1, 1, 1, 2, 3, 4, 0])}
    hold = np.arange(9) == 8
    pairs = neighbours(d, np.arange(9), np.zeros(9, int), ~hold, hold)
    np.testing.assert_array_equal(pairs, [[8, 2], [8, 6]])
    action = np.arange(9) % 3 - 1
    g = np.arange(9, dtype=float)
    before = goal_only(x[:, 8], g, action, ~hold, hold)
    g[hold] = 1e12
    np.testing.assert_array_equal(before, goal_only(x[:, 8], g, action, ~hold, hold))


@pytest.mark.parametrize("physical", [True, False])
def test_collect_time_role_is_not_a_boolean_coercion(physical):
    sha_id = "d" * 64
    w = JointWindow(
        5000 * MS,
        0.1,
        3000,
        "a" * 64,
        approach_ns=6000 * MS,
        last_slot_min_ns=10 * MS,
        parent_sha256=sha_id,
        model="v3b",
        slot="B",
        goal=2.0,
        role="learning",
        number=1,
        evidence="physical" if physical else "mock",
    )
    plan = {
        "number": 1,
        "seconds": 5,
        "role": "learning",
        "goal": 2.0,
        "slot": "B",
        "model": "v3b",
        "allow_replay": True,
        "sha256": sha_id,
        "design_only": not physical,
        "update": True,
        "exploration": False,
    }
    info = {
        "profile": STUDY,
        "supported": asdict(w),
        "plan": plan,
        "policy": {"sha256": sha_id},
        "target_N": 2.0,
    }
    assert check_role(info, sha_id, physical=physical) == w
    for change in [
        {"role": "screen"},
        {"design_only": None},
        {"design_only": int(not physical)},
        {"number": 24},
        {"slot": "A"},
        {"seconds": 4},
        {"goal": 3.0},
        {"model": "S0"},
        {"allow_replay": False},
        {"exploration": True},
        {"update": False},
        {"sha256": "f" * 64},
    ]:
        with pytest.raises(ValueError):
            check_role({**info, "plan": {**plan, **change}}, sha_id, physical=physical)
    with pytest.raises(ValueError):
        check_role(info, sha_id, physical=not physical)


def test_broken_replay_chain_and_duplicate_ids_fail_closed(tmp_path):
    corpus = SimpleNamespace(top=[{"uid": "frozen"}], d={})
    for row in [
        {"uid": "frozen", "v3b_role": "learning"},
        {"uid": "new", "v3b_role": "screen"},
        {"uid": "new", "v3b_role": "learning", "group": 26, "split": "test"},
    ]:
        with pytest.raises(ValueError):
            extend(corpus, [({}, row)])
    p = tmp_path / "new_experience.json"
    state = {"parent": S0}
    assert memory({}, tmp_path, corpus, state) is corpus
    save(p, {"kind": "isolated_rehearsal", "parent": S0})
    with pytest.raises(ValueError, match="initial"):
        memory({}, tmp_path, corpus, state)
    state.update(evidence="physical", update_evidence=sha(p))
    with pytest.raises(ValueError, match="mock"):
        memory({}, tmp_path, corpus, state)
    save(p, {"kind": "physical", "parent": S0})
    with pytest.raises(ValueError, match="SHA-256"):
        memory({}, tmp_path, corpus, state)


def test_resumed_step_equals_uninterrupted_training(base):
    settings = {"local": True, "actor_lr": 1e-5, "condition_lr": 3e-4, "head_lr": 3e-4}
    c = SimpleNamespace(seed=42, base=base, context=torch.zeros(5, 10))
    net = JointFeedback(base, 10, local=True)
    opt = optimizer(net, settings)
    local = np.random.default_rng(42)

    def step(model, optimizer_, generator):
        x = torch.randn(12, 79)
        q = torch.tensor(generator.uniform(0, 0.75, 12), dtype=x.dtype)
        y = model(x, q).square().mean()
        optimizer_.zero_grad(set_to_none=True)
        y.backward()
        optimizer_.step()

    step(net, opt, local)
    snapshot = {
        "history": False,
        "config": settings,
        "network": net.state_dict(),
        "optimizer": opt.state_dict(),
        "random": local.bit_generator.state,
        "torch_random": torch.get_rng_state(),
    }

    snapshot = copy.deepcopy(snapshot)
    step(net, opt, local)
    model, resumed, rng = restore(c, settings, snapshot)
    step(model, resumed, rng)
    for k, v in net.state_dict().items():
        assert torch.equal(model.state_dict()[k], v)


def test_counterbalanced_frozen_screen_and_closed_loop_selection(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples" / "force_student"))
    from fv05_v3b import select_level
    from fv05_v3b_field import schedule

    plan = schedule({"S0": S0, "v3b": "a" * 64})
    assert len(plan) == 24 and len({item["pair"] for item in plan}) == 12
    for a, b in zip(plan[::2], plan[1::2], strict=True):
        assert a["pair"] == b["pair"] and a["goal"] == b["goal"] and a["model"] != b["model"]
    for item in plan:
        assert item["role"] == "screen" and item["reposition_each"] and item["seconds"] == 5
        assert not item["update"] and not item["exploration"] and not item["allow_replay"]
    ref = {
        "failed": 0,
        "incomplete": 0,
        "missing": 0,
        "cap_ms": 800.0,
        "overshoot_N": 0.02,
        "late_mae_N": 0.01,
    }
    sim = {
        "S0": ref,
        "joint-0": {**ref, "cap_ms": 770.0, "overshoot_N": 0.03},
        "joint-0.25": {**ref, "cap_ms": 780.0},
        "joint-0.5": {**ref, "cap_ms": 710.0, "failed": 1},
        "joint-0.75": {**ref, "missing": 1, "cap_ms": 635.0},
    }
    assert select_level(sim) == 0.25


@pytest.mark.parametrize("lag_ns", [0, 1, 3_000_000])
def test_fast_features_are_byte_identical_at_zero_age(lag_ns):
    anchor = np.array([1_000_000_000])
    stamps = anchor[:, None] - np.array([[40, 20, 0]]) * MS - lag_ns
    valid = np.ones((1, 3), bool)
    f = np.array([[[1.0, 0.5], [1.25, 1.0], [1.5, 1.5]]], dtype="f4")
    angle = np.array([[-222.0, -221.0, -220.0]])
    batch = FeedbackBatch(
        anchor,
        np.array([0.02]),
        np.array([2.0]),
        np.ones(1, bool),
        angle[:, 2],
        angle[:, 2],
        np.array([0.0]),
        f[:, -1].astype(float),
        f,
        stamps,
        stamps,
        valid,
        angle,
        stamps,
        valid,
        angle,
        np.ones_like(angle),
        stamps,
        valid,
        valid,
        anchor - 20 * MS,
    )
    x = JointDeployment.single_features(batch)
    expected = features(batch)
    if lag_ns == 0:
        assert np.signbit(expected[:, 5:8]).all()
    assert expected.tobytes() == x.tobytes()
    future = stamps.copy()
    future[0, -1] = anchor[0] + 1
    with pytest.raises(ValueError):
        JointDeployment.single_features(replace(batch, force_arrival_ns=future))


def test_paired_loser_never_becomes_a_positive_single_state_label():
    # The observed probe lost at both horizons, even though its own state's Q was high.
    # The averaged two-state predictor correctly favored normal; that cannot rescue the probe.
    pairs = np.array([[0, 1, -0.005462, 0.0, -0.003420, 0.0, np.nan, np.nan, 0.0, 600.0]])
    flag = adverse_evidence(pairs, 2)
    np.testing.assert_array_equal(flag, [True, False])
    action = np.array([1, 0])
    q = np.array([[0.021828, 0.025373, 0.028710], [0.020, 0.040, 0.024]])
    eps = np.zeros((2, 3, 3))
    counts = np.ones((2, 3), int)
    assert contrasts(pairs, q, action)[0] < 0
    rank, admit = admission(q, counts, eps, action, np.ones(2, bool), flag)
    assert rank[0] == 5 / 6 and not admit[0] and admit[1]
    pairs[0, 4] = 0.003
    assert adverse_evidence(pairs, 2).all()
    pairs[0, 4] = np.nan
    np.testing.assert_array_equal(adverse_evidence(pairs, 2), [True, False])


def test_always_normal_is_a_competing_decision():
    action = np.tile([0, 1], 3)
    pairs = np.array([[0, 1, 0.8, 0.6], [2, 3, 0.8, 0.6], [4, 5, 0.6, 0.8]], float)
    g = pairs[:, 2:].flatten()
    phase = np.full(6, 3)
    group = np.arange(6) // 2
    hold = np.ones(6, bool)
    pred = np.array([[0.4, 0.8, 0.6]] * 6)
    null = np.array([[0.4, 0.5, 0.9]] * 6)

    def report():
        return evaluate(pairs, phase, hold, g, np.zeros(6), pred, null, action, group, null)["hold"]

    ordinary = report()
    assert ordinary["reliable"] and ordinary["allow_normal_credit"]
    assert ordinary["direction"] == ordinary["always_normal_direction"] == 2 / 3
    assert ordinary["selected_interventions"] == 0 and ordinary["mean_gain_vs_normal"] == 0
    assert not ordinary["allow_probe_credit"]
    pred[4:, 1:] = [0.6, 0.8]
    better = report()
    assert better["direction_against_normal"] == 1.0 and better["mean_gain_vs_normal"] > 0
    assert better["allow_probe_credit"]


def test_measured_normal_must_not_be_dominated():
    q = np.array([[0.2, 0.5, 0.9], [0.2, 0.9, 0.5]])
    scores, valid = admission(
        q, np.ones((2, 3)), np.zeros((2, 3, 3)), np.zeros(2, int), np.ones(2, bool), np.zeros(2, bool)
    )
    np.testing.assert_array_equal(valid, [False, True])
    assert scores[0] == 0.5


def test_opposite_steady_bias_does_not_cancel_across_targets_or_requests():
    a = torch.tensor([0.02, -0.02, -0.02, 0.02], requires_grad=True)
    goals = torch.tensor([2.0, 3.0, 2.0, 3.0])
    q = torch.tensor([0.0, 0.0, 0.75, 0.75])
    assert a.mean().item() == 0
    loss = steady_bias(a, q, goals, 0.02)
    torch.testing.assert_close(loss, torch.tensor(1.0))
    loss.backward()
    assert torch.equal(torch.sign(a.grad), torch.sign(a))
    # Group by the actual goal, without requiring a particular two-goal schedule.
    assert steady_bias(a, q, torch.full_like(goals, 4.1), 0.02).item() == 0.0
    with pytest.raises(ValueError):
        steady_bias(a, q[:1], goals, 0.02)


def test_steady_selection_uses_both_objectives(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples" / "force_student"))
    from fv05_v3b import improves

    pooled = {
        "failed": 0,
        "incomplete": 0,
        "missing": 0,
        "cost_by_goal": {"2.0": 1.1, "3.0": 0.9},
        "max_drift_deg": 0.002,
    }
    improved = {**pooled, "cost_by_goal": {"2.0": 0.96, "3.0": 1.0}, "max_drift_deg": 0.001}
    assert improves(pooled, improved)
    for change in [
        {"failed": 1},
        {"missing": 1},
        {"incomplete": 1},
        {"max_drift_deg": 0.002},
        {"cost_by_goal": {"2.0": None, "3.0": 1.0}},
        {"cost_by_goal": {"2.0": 1.12, "3.0": 0.70}},
        {"cost_by_goal": {"2.0": 1.02, "3.0": 1.02}},
    ]:
        assert not improves(pooled, {**improved, **change})
