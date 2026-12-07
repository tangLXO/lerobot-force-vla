import copy
import math
import random
from dataclasses import dataclass, replace

import numpy as np
import pytest
import torch

from lerobot.force_rl.learner import (
    BCConfig,
    SACConfig,
    SACLearner,
    load_policy,
    save_bc,
    save_policy,
    train_bc,
)
from lerobot.force_rl.model import (
    ActionScale,
    Actor,
    ModelConfig,
    Normalization,
    TwinCritic,
    collate,
    predict_speed,
)
from lerobot.force_rl.observations import HISTORY_FEATURES, STATE_FEATURES, Observation
from lerobot.force_rl.replay import ReplayBuffer, Transition
from lerobot.force_rl.reward import RewardConfig

SCALE = ActionScale(opening_deg_s=20, closing_deg_s=40)
POLICY_SCALE = ActionScale(
    opening_deg_s=1200, closing_deg_s=3000, learning_scale_deg_s=20, policy_limit_deg_s=400
)
SMALL_MODEL = ModelConfig(gru_width=4, state_widths=(4,), actor_widths=(5,), critic_widths=(5,))


@pytest.fixture(autouse=True)
def single_torch_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(original)


def observation(value=1.0, count=3, anchor=1):
    history = np.zeros((count, len(HISTORY_FEATURES)), dtype=np.float32)
    history[:, :2] = value
    history[:, -1] = 1.0
    state = np.full(len(STATE_FEATURES), value, dtype=np.float32)
    return Observation(history, state, anchor_ns=anchor)


def make_learner(*, config=None, reward=None):
    return SACLearner.from_bc(
        Actor(SMALL_MODEL),
        Normalization.identity(),
        SCALE,
        config or SACConfig(batch_size=2, warmup_updates=1, utd=2),
        reward or RewardConfig(),
    )


def row(before, after, reward_config, **kwargs):
    fields = {
        "observation": before,
        "action": 0.25,
        "reward": 0.0,
        "next_observation": after,
        "object_id": "bottle",
        "reward_version": reward_config.version,
    }
    return Transition(**(fields | kwargs))


def test_asymmetric_signed_speed_mapping():
    assert SCALE.normalize(-10.0) == -0.5
    assert SCALE.normalize(20.0) == 0.5
    for speed in (-20.0, -1.0, 0.0, 2.0, 40.0):
        assert SCALE.denormalize(SCALE.normalize(speed)) == speed
    with pytest.raises(ValueError, match="Speed outside"):
        SCALE.normalize(-21.0)


@pytest.mark.parametrize("mean", [-200.0, -1.0, 0.0, 1.0, 200.0])
def test_policy_speed_and_sample_density_use_the_same_physical_action(mean):
    actor = Actor(SMALL_MODEL, action_scale=POLICY_SCALE)
    actor.reset_exploration(0.15)
    with torch.no_grad():
        actor.mean.weight.zero_()
        actor.mean.bias.fill_(mean)
    batch = collate([observation()], Normalization.identity())
    speed = POLICY_SCALE.denormalize(actor(batch).item())
    assert speed == pytest.approx(400 * math.tanh(mean / 20), abs=5e-5)

    generator = torch.Generator().manual_seed(2)
    samples, log_density = actor.sample(batch, generator=generator, num_samples=8)
    noise = torch.randn((1, 8), generator=torch.Generator().manual_seed(2)).double()
    x = mean + 0.15 * noise
    physical = 400 * torch.tanh(x / 20)
    hardware = torch.where(x < 0, 1200.0, 3000.0)
    # Density is measured in replay units a=u/M, including on the two asymmetric sides.
    gaussian = -0.5 * (noise.square() + math.log(2 * math.pi)) - math.log(0.15)
    expected_density = gaussian - torch.log(20 / hardware) + 2 * torch.cosh(x / 20).log()
    torch.testing.assert_close(samples.double(), physical / hardware, atol=4e-8, rtol=1e-6)
    torch.testing.assert_close(log_density.double(), expected_density, atol=5e-6, rtol=1e-6)


def test_entropy_gradient_includes_probability_of_crossing_asymmetric_zero():
    batch = collate([observation()], Normalization.identity())
    gradients = []
    for scale in (replace(POLICY_SCALE, opening_deg_s=3000), POLICY_SCALE):
        actor = Actor(SMALL_MODEL, action_scale=scale)
        with torch.no_grad():
            actor.mean.weight.zero_()
            actor.mean.bias.zero_()
        actor.reset_exploration(0.15)
        _, log_density = actor.sample(batch, generator=torch.Generator().manual_seed(2), num_samples=8)
        gradients.append(torch.autograd.grad(log_density.mean(), actor.mean.bias)[0].item())
    expected = math.log(3000 / 1200) / (math.sqrt(2 * math.pi) * 0.15)
    assert gradients[1] - gradients[0] == pytest.approx(expected, rel=1e-6)


def test_short_empty_and_invalid_windows_keep_independent_masks():
    short = observation(count=1)
    invalid = observation(value=9.0, count=4)
    invalid.history[1, :2] = 99_999
    invalid.history[1, -1] = 0
    empty = observation(count=0)
    normalization = Normalization.fit([short, invalid, empty])
    assert normalization.history_mean[:2] == (7.0, 7.0)
    batch = collate([short, invalid, empty], normalization)
    assert batch.mask.tolist() == [[True, False, False, False], [True] * 4, [False] * 4]
    assert batch.history[1, 1, :2].tolist() == [0.0, 0.0]
    assert batch.history[1, 1, -1].item() == 0.0
    actor = Actor(SMALL_MODEL)
    individual = predict_speed(actor, short, normalization, SCALE)
    assert SCALE.denormalize(actor(batch)[0].item()) == pytest.approx(individual, abs=1e-6)
    assert torch.isfinite(actor(batch)).all()


@pytest.mark.parametrize("relative", [False, True])
def test_force_rate_fit_and_collate_share_the_raw_observation_contract(relative):
    obs = observation(count=6)
    obs.state[:5] = [5, -2, -1.5, 40, 0.02]
    obs.history[:, :2] = [[2, 4], [80, 90], [3, 5], [30, 34], [6, 8], [92, 93]]
    obs.history[:, 3] = [0.05, 0.025, 0.02, 0.015, 0.005, 0.001]
    obs.history[:, 4] = [1, 0, 1, 1, 1, 0]
    raw_history, raw_state = obs.history.copy(), obs.state.copy()
    obs.history.flags.writeable = obs.state.flags.writeable = False

    unscaled = collate([obs], Normalization.identity(relative_force_rate=relative))
    valid = raw_history[:, 4] == 1
    expected_history = raw_history.copy()
    expected_history[valid, :2] -= 5 if relative else 0
    expected_history[~valid, :2] = 0
    torch.testing.assert_close(unscaled.history[0], torch.from_numpy(expected_history))
    expected_state = raw_state.copy()
    # Current valid mean is 7 N; the newest valid sample aged at least dt is exactly 4 N at 20 ms.
    expected_state[0] = 150 if relative else 5
    torch.testing.assert_close(unscaled.state[0], torch.from_numpy(expected_state))

    fitted = Normalization.fit([obs], relative_force_rate=relative)
    assert fitted.relative_force_rate is relative
    assert fitted.history_mean[:2] == pytest.approx(expected_history[valid, :2].mean(axis=0))
    assert fitted.state_mean[0] == pytest.approx(expected_state[0])
    normalized = collate([obs], fitted)
    torch.testing.assert_close(normalized.state[0, 0], torch.tensor(0.0), atol=1e-5, rtol=0)
    torch.testing.assert_close(
        normalized.history[0, valid, :2].mean(dim=0), torch.zeros(2), atol=1e-6, rtol=0
    )
    np.testing.assert_array_equal(obs.history, raw_history)
    np.testing.assert_array_equal(obs.state, raw_state)


@pytest.mark.parametrize("ages,validity", [([], []), ([0.005], [1]), ([0.03, 0.002], [0, 0])])
def test_force_rate_without_a_valid_predecessor_is_zero(ages, validity):
    obs = observation(count=len(ages))
    obs.history[:, 3] = ages
    obs.history[:, 4] = validity
    obs.state[4] = 0.02
    batch = collate([obs], Normalization.identity(relative_force_rate=True))
    assert batch.state[0, 0] == 0
    assert batch.mask.sum() == len(ages)
    assert torch.isfinite(batch.history).all()


@dataclass
class Label:
    observation: Observation | None
    speed_deg_s: float | None


def test_bc_optimizes_speed_in_learning_units(monkeypatch):
    def zero_prediction(self, batch):
        return (self.mean.bias * 0).expand(len(batch.state))

    monkeypatch.setattr(Actor, "forward", zero_prediction)
    fit = train_bc(
        [Label(observation(), -40.0), Label(observation(2), 60.0)],
        [],
        action_scale=POLICY_SCALE,
        model_config=SMALL_MODEL,
        config=BCConfig(epochs=1, batch_size=2),
    )
    # In u/20, the residuals are -2 and 3 and their mean Huber loss is 2.
    assert fit.metrics[0]["train_loss"] == pytest.approx(2.0)


@pytest.mark.parametrize("relative", [False, True])
def test_new_critic_uses_unclipped_replay_and_resumes_without_actor_whitening(tmp_path, relative):
    actor = Actor(SMALL_MODEL, action_scale=POLICY_SCALE)
    learner = SACLearner.from_bc(
        actor,
        Normalization.identity(relative_force_rate=relative),
        POLICY_SCALE,
        SACConfig(batch_size=4, warmup_updates=0, exploration_std=0.15),
        RewardConfig(),
    )
    replay = ReplayBuffer(reward_version=learner.reward_version, capacity=4)
    speeds = [-60, 0, 400, 600]
    for speed in speeds:
        replay.append(
            row(observation(), observation(2), learner.reward_config, action=POLICY_SCALE.normalize(speed))
        )
    observed_inputs = []
    handle = learner.critic.heads[0][0][0].register_forward_pre_hook(
        lambda _, inputs: observed_inputs.append(inputs[0][:, -1].detach().tolist())
    )
    batch = collate([observation()] * len(speeds), learner.normalization)
    learner.critic(batch, torch.tensor([POLICY_SCALE.normalize(speed) for speed in speeds]))
    handle.remove()
    assert observed_inputs[0] == pytest.approx([-3, 0, 20, 30])
    metrics = learner.update(replay)
    assert learner.critic_version == 3 and metrics["actor_updates"] == 1
    assert metrics["conservative_loss"] is None and not learner.actor.mean_features_ready.item()
    path = tmp_path / "sac.pt"
    learner.save(path, replay, observation_contract={}, progress={})
    restored, restored_replay, _, _ = SACLearner.load(path)
    assert restored.action_scale == POLICY_SCALE
    assert restored.normalization.relative_force_rate is relative
    stored = restored_replay.state_dict()
    for saved_row, speed in zip(stored["rows"], speeds, strict=True):
        assert saved_row["action"] == POLICY_SCALE.normalize(speed)
        raw_history, raw_state = stored["observations"][saved_row["observation"]]
        np.testing.assert_array_equal(raw_history, observation().history)
        np.testing.assert_array_equal(raw_state, observation().state)
    assert restored.update(restored_replay) == learner.update(replay)
    portable = tmp_path / "policy.pt"
    save_policy(portable, learner.actor, learner.normalization, POLICY_SCALE, observation_contract={})
    policy, norm, scale, _ = load_policy(portable)
    assert norm.relative_force_rate is relative
    assert predict_speed(policy, observation(), norm, scale) == predict_speed(
        learner.actor, observation(), learner.normalization, POLICY_SCALE
    )


@pytest.mark.parametrize("relative,normalize", [(False, True), (True, True), (True, False)])
def test_bc_fits_training_rows_and_exactly_transfers_deterministic_output(tmp_path, relative, normalize):
    train = [Label(observation(1.0), 10.0), Label(observation(2.0), -3.0), Label(None, None)]
    val = [Label(observation(20.0), 1.0)]
    metrics = []
    run = train_bc(
        train,
        val,
        action_scale=SCALE,
        config=BCConfig(epochs=2, batch_size=2, relative_force_rate=relative, normalize_inputs=normalize),
        model_config=SMALL_MODEL,
        progress=metrics.append,
    )
    assert metrics == run.metrics
    assert run.independent_validation
    assert run.normalization.history_mean[0] == (0.0 if relative else 1.5)
    path = tmp_path / "bc.pt"
    save_bc(path, run, SCALE, observation_contract={"window_s": 0.4})
    if not relative:
        legacy = torch.load(path, weights_only=True)
        del legacy["normalization"]["relative_force_rate"]
        del legacy["bc_config"]["relative_force_rate"]
        torch.save(legacy, path)
    actor, normalization, scale, contract = load_policy(path)
    assert contract == {"window_s": 0.4}
    assert normalization == run.normalization and normalization.relative_force_rate is relative
    test_batch = collate([train[0].observation, val[0].observation], normalization)
    learner = SACLearner.from_bc(actor, normalization, scale, SACConfig(exploration_std=0.2), RewardConfig())
    if relative:
        assert torch.count_nonzero(test_batch.history[:, :, :2]) == 0
        assert torch.count_nonzero(test_batch.state[:, 0]) == 0
    assert predict_speed(actor, val[0].observation, normalization, scale) == predict_speed(
        learner.actor, val[0].observation, learner.normalization, learner.action_scale
    )
    torch.testing.assert_close(learner.actor(test_batch), actor(test_batch), rtol=0, atol=0)
    torch.testing.assert_close(learner.actor(test_batch), run.actor(test_batch), rtol=0, atol=0)
    for actor_value, critic_value, target_value in zip(
        learner.actor.encoder.parameters(),
        learner.critic.encoder.parameters(),
        learner.target.encoder.parameters(),
        strict=True,
    ):
        assert len({actor_value.data_ptr(), critic_value.data_ptr(), target_value.data_ptr()}) == 3
        torch.testing.assert_close(actor_value, critic_value, rtol=0, atol=0)
        torch.testing.assert_close(critic_value, target_value, rtol=0, atol=0)


def test_reward_backup_skips_missing_and_terminal_next_observations(monkeypatch):
    learner = make_learner(reward=RewardConfig(gamma=0.9, entropy_backup_bound=0.1))
    reward = learner.reward_config
    current = observation()
    marker = observation(2)
    counts = []

    def actor_sample(batch, **kwargs):
        counts.append(len(batch.state))
        assert batch.state[:, 0].tolist() == [2.0, 2.0]
        return torch.tensor([0.0, 0.0]), torch.tensor([1000.0, -1000.0])

    def q_values(batch, action):
        return torch.tensor([[2.0, 2.0], [3.0, 3.0]])

    monkeypatch.setattr(learner.actor, "sample", actor_sample)
    monkeypatch.setattr(learner.target, "forward", q_values)
    with torch.no_grad():
        learner.log_temperature.fill_(5.0)
    rows = [
        row(current, observation(99), reward, terminated=True, reward=reward.fault_reward),
        row(current, None, reward, terminated=True, reward=reward.fault_reward),
        row(current, None, reward, truncated=True, reward=1.0),
        row(current, marker, reward, truncated=True, reward=1.0),
        row(current, marker, reward, reward=2.0),
    ]
    targets, clipped, eligible = learner._critic_targets(rows)
    assert targets.tolist() == pytest.approx([reward.fault_reward] * 2 + [1.0, 2.71, 3.89])
    assert counts == [2]
    assert (clipped, eligible) == (2, 2)


def test_all_terminal_targets_never_run_actor_or_target(monkeypatch):
    learner = make_learner()
    reward = learner.reward_config

    def unexpected(*args, **kwargs):
        pytest.fail("Terminal target tried to run next observation inference")

    monkeypatch.setattr(learner.actor, "sample", unexpected)
    monkeypatch.setattr(learner.target, "forward", unexpected)
    targets, clipped, eligible = learner._critic_targets(
        [row(observation(), None, reward, terminated=True, reward=reward.fault_reward)]
    )
    assert targets.tolist() == [reward.fault_reward]
    assert (clipped, eligible) == (0, 0)


def test_replay_deduplicates_queue_observations_and_guards_reward_version():
    reward = RewardConfig()
    buffer = ReplayBuffer(reward_version=reward.version, capacity=3)
    one, two, three = (observation(value, anchor=value) for value in (1, 2, 3))
    buffer.append(row(one, two, reward))
    buffer.append(row(copy.deepcopy(two), three, reward, object_id="box"))
    checkpoint = buffer.state_dict()
    assert len(checkpoint["observations"]) == 3
    assert checkpoint["rows"][0]["next_observation"] == checkpoint["rows"][1]["observation"]
    with pytest.raises(ValueError, match="reward version"):
        buffer.append(row(three, one, RewardConfig(gamma=0.9)))
    buffer.append(row(three, one, reward, object_id="box"))
    buffer.append(row(one, two, reward, object_id="box"))
    assert buffer.object_counts == {"box": 3}
    assert len(buffer) == 3


@pytest.mark.parametrize("conservative_weight", [0.0, 5.0])
def test_checkpoint_preserves_rng_optimizers_replay_and_warmup(tmp_path, conservative_weight):
    learner = make_learner(
        config=SACConfig(batch_size=2, warmup_updates=1, utd=2, conservative_weight=conservative_weight)
    )
    reward = learner.reward_config
    replay = ReplayBuffer(reward_version=reward.version, capacity=3)
    one, two = observation(1), observation(2)
    replay.append(row(one, two, reward))
    replay.append(row(two, one, reward, object_id="box"))
    actor_before = copy.deepcopy(learner.actor.state_dict())
    target_before = copy.deepcopy(learner.target.state_dict())
    warmup = learner.update(replay)
    assert warmup["updates"] == 1
    assert not warmup["warmup"]
    assert warmup["actor_loss"] is None
    assert learner.temperature == pytest.approx(0.01)
    assert any(
        not torch.equal(value, target_before[key]) for key, value in learner.target.state_dict().items()
    )
    for key, value in learner.actor.state_dict().items():
        torch.testing.assert_close(value, actor_before[key], rtol=0, atol=0)
    path = tmp_path / "sac.pt"
    learner.save(path, replay, observation_contract={"window_s": 0.4}, progress={"contact_s": 1.2})
    loaded, loaded_replay, contract, progress = SACLearner.load(path)
    assert contract == {"window_s": 0.4}
    assert progress == {"contact_s": 1.2}
    assert loaded.updates == 1
    assert loaded_replay.object_counts == replay.object_counts
    assert len(loaded_replay.state_dict()["observations"]) == 3
    before = [item.object_id for item in replay.sample(20, random.Random(7))]
    after = [item.object_id for item in loaded_replay.sample(20, random.Random(7))]
    assert before == after
    continued = learner.update(replay)
    resumed = loaded.update(loaded_replay)
    assert continued == resumed
    assert continued["updates"] == 3
    assert continued["actor_loss"] is not None
    for key, value in learner.actor.state_dict().items():
        torch.testing.assert_close(value, loaded.actor.state_dict()[key], rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_loaded_eval_actor_can_train_and_resume(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    path = tmp_path / "bc.pt"
    save_policy(
        path,
        Actor(SMALL_MODEL).eval(),
        Normalization.identity(),
        SCALE,
        observation_contract={"window_s": 0.4},
    )
    actor, normalization, scale, contract = load_policy(path)
    assert not actor.training
    learner = SACLearner.from_bc(
        actor, normalization, scale, SACConfig(batch_size=2, warmup_updates=2), RewardConfig(), device=device
    )
    assert learner.actor.training
    assert learner.critic.training
    assert not learner.target.training
    reward = learner.reward_config
    replay = ReplayBuffer(reward_version=reward.version, capacity=3)
    before, after = observation(1.0), observation(2.0)
    replay.append(row(before, after, reward))
    replay.append(row(after, before, reward))
    metrics = [learner.update(replay) for _ in range(4)]
    assert [item["actor_loss"] is None for item in metrics] == [True, True, False, False]
    checkpoint = tmp_path / "last.pt"
    learner.save(checkpoint, replay, observation_contract=contract)
    resumed, replay, _, _ = SACLearner.load(checkpoint, device=device)
    assert resumed.actor.training
    assert not resumed.target.training
    for _ in range(2):
        assert resumed.update(replay)["actor_loss"] is not None
    assert resumed.updates == 6


def test_failed_checkpoint_save_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "last.pt"
    learner = make_learner()
    replay = ReplayBuffer(reward_version=learner.reward_version)
    learner.save(path, replay, observation_contract={"window_s": 0.4})
    previous = path.read_bytes()

    def interrupted_save(checkpoint, staging):
        staging.write_bytes(b"partial checkpoint")
        raise OSError("Injected checkpoint write failure")

    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(OSError, match="Injected checkpoint"):
        learner.save(path, replay, observation_contract={"window_s": 0.4})
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]


def test_critic_only_continues_past_warmup_without_changing_actor_or_temperature(tmp_path):
    learner = make_learner()
    replay = ReplayBuffer(reward_version=learner.reward_version)
    replay.append(row(observation(1), observation(2), learner.reward_config))
    replay.append(row(observation(2), None, learner.reward_config, terminated=True, reward=-2030))
    before = copy.deepcopy(learner.actor.state_dict())
    temperature = learner.temperature
    for _ in range(5):
        metrics = learner.update(replay, update_actor=False)
        assert metrics["actor_loss"] is None and metrics["actor_updates"] == 0
    assert not learner.warming_up and learner.temperature == temperature
    assert learner.actor_optimizer.state == {} and learner.temperature_optimizer.state == {}
    for key, value in learner.actor.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    path = tmp_path / "critic_only.pt"
    learner.save(path, replay, observation_contract={})
    restored, replay, _, _ = SACLearner.load(path)
    assert restored.actor_updates == 0
    assert restored.update(replay, update_actor=True)["actor_updates"] > 0


def test_resume_optimization_preserves_optimizer_moments_and_rejects_other_changes():
    learner = make_learner()
    replay = ReplayBuffer(reward_version=learner.reward_version)
    replay.append(row(observation(1), observation(2), learner.reward_config))
    replay.append(row(observation(2), observation(1), learner.reward_config))
    learner.update(replay)
    learner.update(replay)
    state = copy.deepcopy(learner.actor_optimizer.state_dict())
    requested = replace(
        learner.config, actor_lr=1e-6, critic_lr=1e-5, temperature_lr=1e-5, utd=4, conservative_weight=5
    )
    changes = learner.resume_optimization(requested)
    assert set(changes) == {"actor_lr", "critic_lr", "temperature_lr", "utd", "conservative_weight"}
    assert learner.actor_optimizer.param_groups[0]["lr"] == 1e-6
    for key, value in state["state"].items():
        for field, tensor in value.items():
            torch.testing.assert_close(learner.actor_optimizer.state_dict()["state"][key][field], tensor)
    with pytest.raises(ValueError, match="only learning rates"):
        learner.resume_optimization(replace(requested, exploration_std=0.2))
    assert learner.config == requested


@pytest.mark.parametrize("utd", [1, 4])
def test_extra_critic_updates_keep_one_actor_and_temperature_step(tmp_path, utd):
    learner = make_learner(config=SACConfig(batch_size=2, warmup_updates=0, utd=utd))
    replay = ReplayBuffer(reward_version=learner.reward_version)
    replay.append(row(observation(1), observation(2), learner.reward_config))
    replay.append(row(observation(2), observation(1), learner.reward_config))
    for step in range(1, 4):
        metrics = learner.update(replay)
        assert metrics["updates"] == step * utd
        assert metrics["actor_updates"] == step
        assert learner.actor_optimizer.state[learner.actor.mean.bias]["step"] == step
        assert learner.temperature_optimizer.state[learner.log_temperature]["step"] == step
        critic_parameter = next(learner.critic.parameters())
        assert learner.critic_optimizer.state[critic_parameter]["step"] == step * utd
    checkpoint = tmp_path / "ratio.pt"
    learner.save(checkpoint, replay, observation_contract={})
    restored, retained, _, _ = SACLearner.load(checkpoint)
    assert restored.config.utd == utd
    assert restored.update(retained) == learner.update(replay)
    assert restored.actor_updates == 4 and restored.updates == 4 * utd


def test_extra_critic_updates_finish_partial_warmup_before_actor_can_update():
    learner = make_learner(config=SACConfig(batch_size=2, warmup_updates=6, utd=4))
    replay = ReplayBuffer(reward_version=learner.reward_version)
    replay.append(row(observation(1), observation(2), learner.reward_config))
    replay.append(row(observation(2), observation(1), learner.reward_config))
    assert learner.update(replay)["warmup"]
    assert learner.updates == 4 and learner.actor_updates == 0
    assert not learner.update(replay)["warmup"]
    assert learner.updates == 6 and learner.actor_updates == 0
    assert learner.actor_optimizer.state == {} and learner.temperature_optimizer.state == {}
    learner.update(replay)
    assert learner.updates == 10 and learner.actor_updates == 1
    temperature = learner.temperature
    actor = copy.deepcopy(learner.actor.state_dict())
    learner.update(replay, update_actor=False)
    assert learner.updates == 14 and learner.actor_updates == 1
    assert learner.temperature == temperature
    for name, value in actor.items():
        torch.testing.assert_close(learner.actor.state_dict()[name], value, rtol=0, atol=0)


def test_critic_action_units_preserve_initial_values_and_physical_action_range():
    with torch.random.fork_rng():
        torch.manual_seed(42)
        original = TwinCritic(SMALL_MODEL, layer_norm=True)
        torch.manual_seed(42)
        scaled = TwinCritic(SMALL_MODEL, layer_norm=True, action_std=0.001)
    batch = collate([observation()] * 5, Normalization.identity())
    actions = torch.tensor([-1.0, -0.001, 0.0, 0.001, 1.0], requires_grad=True)
    before, after = original(batch, actions), scaled(batch, actions)
    torch.testing.assert_close(before, after)
    torch.testing.assert_close(
        torch.autograd.grad(before.sum(), actions)[0],
        torch.autograd.grad(after.sum(), actions)[0],
    )
    physical = ActionScale(opening_deg_s=3000, closing_deg_s=3000)
    assert [physical.denormalize(value) for value in actions.tolist()] == pytest.approx(
        [-3000, -3, 0, 3, 3000]
    )


def test_legacy_critic_checkpoint_keeps_exact_optimizer_and_rng_resume(tmp_path):
    learner = SACLearner(
        Actor(SMALL_MODEL),
        Normalization.identity(),
        SCALE,
        SACConfig(batch_size=2, warmup_updates=0),
        RewardConfig(),
        "cpu",
        _critic_version=1,
    )
    replay = ReplayBuffer(reward_version=learner.reward_version)
    replay.append(row(observation(1), observation(2), learner.reward_config))
    replay.append(row(observation(2), None, learner.reward_config, terminated=True, reward=-2030))
    learner.update(replay)
    path = tmp_path / "legacy.pt"
    learner.save(path, replay, observation_contract={})
    checkpoint = torch.load(path, weights_only=False)
    del checkpoint["critic_version"]
    del checkpoint["normalization"]["relative_force_rate"]
    del checkpoint["sac_config"]["conservative_weight"]
    del checkpoint["cql_rng"]
    for name in ("mean_feature_center", "mean_feature_transform", "mean_features_ready"):
        del checkpoint["actor"][name]
    torch.save(checkpoint, path)
    restored, retained, _, _ = SACLearner.load(path)
    assert not restored.normalization.relative_force_rate
    assert restored.critic_version == 1 and restored.critic.action_std == 1.0
    assert restored.config.conservative_weight == 0
    assert not any(isinstance(module, torch.nn.LayerNorm) for module in restored.critic.modules())
    assert restored.update(retained) == learner.update(replay)
    for name, value in learner.actor.state_dict().items():
        torch.testing.assert_close(restored.actor.state_dict()[name], value, rtol=0, atol=0)


@pytest.mark.parametrize("optimum", [-3.0, 3.0])
def test_narrow_action_critic_learns_an_optimum_instead_of_runaway_actor(optimum, monkeypatch):
    """Known offline returns distinguish convergence from a smaller drift rate."""
    config = ModelConfig(
        gru_width=4,
        state_widths=(4,),
        actor_widths=(4,),
        critic_widths=(32, 32),
        log_std_min=-9,
        log_std_max=-5.7,
    )
    physical = ActionScale(opening_deg_s=3000, closing_deg_s=3000)
    sac = SACConfig(exploration_std=0.001, initial_temperature=1e-6, learn_temperature=False)
    with torch.random.fork_rng():
        torch.manual_seed(42)
        actor = Actor(config)
    learners = [
        SACLearner(
            actor, Normalization.identity(), physical, sac, RewardConfig(), "cpu", _critic_version=version
        )
        for version in (1, 2)
    ]
    batch = collate([observation()] * 128, Normalization.identity())
    for learner in learners:
        # This fixture has one constant state; only action dependence is identifiable.
        feature = learner.critic.encoder(batch)[:1].detach()
        monkeypatch.setattr(
            learner.critic.encoder, "forward", lambda batch, value=feature: value.expand(len(batch.state), -1)
        )
    generator = torch.Generator().manual_seed(123)
    for _ in range(2500):
        speeds = torch.randn(128, generator=generator) * 3
        target = -0.5 * ((speeds - optimum) / 3).square()
        for learner in learners:
            loss = (learner.critic(batch, speeds / 3000).double() - target.double()).square().mean()
            learner.critic_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learner.critic.parameters(), sac.grad_clip)
            learner.critic_optimizer.step()
    final = []
    for learner in learners:
        learner.critic.requires_grad_(False)
        # A scalar Gaussian mean isolates the SAC Q gradient from state approximation.
        mean = torch.nn.Parameter(torch.tensor(0.0))
        optimizer = torch.optim.Adam([mean], lr=1e-5)
        tail = []
        for step in range(2000):
            action = (mean + torch.randn(128, generator=generator) * sac.exploration_std).tanh()
            loss = -learner.critic(batch, action).min(dim=0).values.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step >= 1600:
                tail.append(physical.denormalize(mean.detach().tanh().item()))
        final.append(tail)
    assert abs(final[0][-1]) > 20
    assert max(abs(value - optimum) for value in final[1]) < 0.6
    assert max(final[1]) - min(final[1]) < 0.4


def test_multiple_policy_samples_and_q_values_match_single_action_evaluation():
    learner = make_learner()
    batch = collate([observation(), observation(2)], learner.normalization)
    one, log_one = learner.actor.sample(batch, generator=torch.Generator().manual_seed(42))
    many, log_many = learner.actor.sample(batch, generator=torch.Generator().manual_seed(42), num_samples=1)
    torch.testing.assert_close(one, many[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(log_one, log_many[:, 0], rtol=0, atol=0)
    actions = torch.tensor([[-1.0, 0.0, 1.0], [-0.01, 0.01, 0.1]], requires_grad=True)
    together = learner.critic(batch, actions)
    separately = torch.stack([learner.critic(batch, actions[:, index]) for index in range(3)], dim=2)
    torch.testing.assert_close(together, separately)
    torch.testing.assert_close(
        torch.autograd.grad(together.sum(), actions)[0],
        torch.autograd.grad(separately.sum(), actions)[0],
    )


@pytest.mark.parametrize("scale", [SCALE, POLICY_SCALE])
def test_cql_importance_correction_cancels_constant_q_and_does_not_train_actor(monkeypatch, scale):
    learner = SACLearner.from_bc(
        Actor(SMALL_MODEL, action_scale=scale), Normalization.identity(), scale, SACConfig(), RewardConfig()
    )
    batch = collate([observation(), observation(2)], learner.normalization)
    level = torch.nn.Parameter(torch.tensor(10.0))
    low = -1 if scale.policy_limit_deg_s is None else -scale.policy_limit_deg_s / scale.opening_deg_s
    high = 1 if scale.policy_limit_deg_s is None else scale.policy_limit_deg_s / scale.closing_deg_s
    width = high - low

    def proposals(batch, **kwargs):
        assert not torch.is_grad_enabled()
        shape = (2, kwargs["num_samples"])
        return torch.zeros(shape), torch.full(shape, -math.log(width))

    def constant_q(batch, actions):
        assert actions.min() >= low and actions.max() <= high
        return level.expand(2, *actions.shape)

    monkeypatch.setattr(learner.actor, "sample", proposals)
    monkeypatch.setattr(learner.critic, "forward", constant_q)
    before = learner._torch_rng.get_state().clone()
    recorded, penalty = learner._conservative_values(batch, torch.zeros(2))
    torch.testing.assert_close(recorded, level.expand(2, 2))
    assert penalty.item() == pytest.approx(math.log(20 * width), abs=1e-6)
    assert torch.autograd.grad(penalty, level)[0].item() == pytest.approx(0, abs=1e-6)
    assert torch.equal(before, learner._torch_rng.get_state())
    assert all(parameter.grad is None for parameter in learner.actor.parameters())


def test_cql_corrects_unsupported_closing_value_that_bellman_data_cannot_identify(monkeypatch):
    learner = make_learner()
    batch = collate([observation()] * 8, learner.normalization)
    slope = torch.nn.Parameter(torch.tensor(10.0))
    proposed = []

    def linear_q(batch, actions):
        proposed.append(actions.detach())
        return (slope * actions).unsqueeze(0).expand(2, *actions.shape)

    monkeypatch.setattr(learner.critic, "forward", linear_q)
    recorded, penalty = learner._conservative_values(batch, torch.zeros(8))
    bellman_gradient = torch.autograd.grad(recorded.square().mean(), slope, retain_graph=True)[0]
    assert bellman_gradient.item() == 0
    assert torch.autograd.grad(penalty, slope)[0].item() > 0.1
    assert proposed[0].min() < -0.5 and proposed[0].max() > 0.5
    assert all(parameter.grad is None for parameter in learner.actor.parameters())


def test_actor_feature_coordinates_preserve_policy_without_adding_parameters(tmp_path):
    with torch.random.fork_rng():
        torch.manual_seed(42)
        actor = Actor(SMALL_MODEL)
    observations = [observation(value=value) for value in np.linspace(-2, 4, 64)]
    batch = collate(observations, Normalization.identity())
    heldout = collate(
        [observation(value=value) for value in np.linspace(-3, 5, 32)], Normalization.identity()
    )
    parameters = [id(parameter) for parameter in actor.parameters()]
    before = actor(heldout).detach()
    action, log_prob = actor.sample(heldout, generator=torch.Generator().manual_seed(42))
    actor.normalize_mean_features(batch)
    assert [id(parameter) for parameter in actor.parameters()] == parameters
    assert actor.mean.weight.dtype == torch.float64
    torch.testing.assert_close(actor(heldout), before, rtol=1e-5, atol=1e-6)
    after_action, after_log_prob = actor.sample(heldout, generator=torch.Generator().manual_seed(42))
    torch.testing.assert_close(after_action, action, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(after_log_prob, log_prob, rtol=1e-5, atol=1e-6)
    weights = copy.deepcopy(actor.state_dict())
    actor.normalize_mean_features(heldout)
    for name, value in actor.state_dict().items():
        torch.testing.assert_close(value, weights[name], rtol=0, atol=0)
    path = tmp_path / "conditioned.pt"
    save_policy(path, actor, Normalization.identity(), SCALE, observation_contract={})
    restored, _, _, _ = load_policy(path)
    assert restored._mean_features_fitted
    torch.testing.assert_close(restored(heldout), actor(heldout), rtol=0, atol=0)


@pytest.mark.parametrize("value", [0, 1, None, "false"])
def test_actor_target_age_requires_a_boolean(value):
    with pytest.raises(ValueError, match="actor_target_age must be boolean"):
        replace(SMALL_MODEL, actor_target_age=value)


@pytest.mark.parametrize("num_samples", [None, 4])
@pytest.mark.parametrize(
    ("flag", "feature"), [("actor_target_age", "target_age_s"), ("actor_control_dt", "dt_s")]
)
def test_actor_can_ignore_state_feature_without_changing_the_critic_batch(num_samples, flag, feature):
    index = STATE_FEATURES.index(feature)
    early, late = observation(), observation()
    early.state[index], late.state[index] = 2.0, 120.0
    means = [0.0] * len(STATE_FEATURES)
    scales = [1.0] * len(STATE_FEATURES)
    means[index], scales[index] = 4.0, 2.0
    normalization = replace(Normalization.identity(), state_mean=tuple(means), state_scale=tuple(scales))
    batch = collate([early, late], normalization)
    original = tuple(value.clone() for value in (batch.history, batch.mask, batch.state))
    with torch.random.fork_rng():
        torch.manual_seed(42)
        config = replace(SMALL_MODEL, **{flag: False})
        actor = Actor(config, action_scale=POLICY_SCALE)
        critic = TwinCritic(config)
        legacy_actor = Actor(SMALL_MODEL, action_scale=POLICY_SCALE)
    legacy_actor.load_state_dict(actor.state_dict())

    actions = actor(batch)
    assert torch.equal(actions[0], actions[1])
    samples = [
        actor.sample(
            collate([obs], normalization),
            generator=torch.Generator().manual_seed(87),
            num_samples=num_samples,
        )
        for obs in (early, late)
    ]
    for first, second in zip(*samples, strict=True):
        assert torch.equal(first, second)

    masked_state = batch.state.clone()
    masked_state[:, index] = 0.0
    expected = legacy_actor(replace(batch, state=masked_state))
    torch.testing.assert_close(actions, expected, atol=0, rtol=0)
    legacy_expected = legacy_actor._squash(
        legacy_actor._mean(legacy_actor.fusion(legacy_actor.encoder(batch))).squeeze(-1)
    )[0]
    torch.testing.assert_close(legacy_actor(batch), legacy_expected, atol=0, rtol=0)
    assert not torch.equal(legacy_expected[0], legacy_expected[1])
    values = critic(batch, torch.zeros(2))
    assert not torch.equal(values[:, 0], values[:, 1])

    actor.normalize_mean_features(batch)
    torch.testing.assert_close(actor(batch), actions, atol=1e-6, rtol=1e-5)
    for value, before in zip((batch.history, batch.mask, batch.state), original, strict=True):
        assert torch.equal(value, before)
    assert early.state[index] == 2.0 and late.state[index] == 120.0


@pytest.mark.parametrize("flag", [False, True, None])
@pytest.mark.parametrize("field", ["actor_target_age", "actor_control_dt"])
def test_actor_input_flag_survives_policy_save_and_legacy_loading(tmp_path, flag, field):
    config = replace(SMALL_MODEL, **{field: flag if flag is not None else True})
    actor = Actor(config, action_scale=POLICY_SCALE)
    batch = collate([observation(), observation(2.0)], Normalization.identity())
    path = tmp_path / "age_policy.pt"
    save_policy(path, actor, Normalization.identity(), POLICY_SCALE, observation_contract={})
    if flag is None:
        legacy = torch.load(path, weights_only=True)
        del legacy["model_config"][field]
        torch.save(legacy, path)
    restored, _, _, _ = load_policy(path)
    assert getattr(restored.config, field) is (True if flag is None else flag)
    assert restored.state_dict().keys() == actor.state_dict().keys()
    torch.testing.assert_close(restored(batch), actor(batch), atol=0, rtol=0)
    before = actor.sample(batch, generator=torch.Generator().manual_seed(42))
    after = restored.sample(batch, generator=torch.Generator().manual_seed(42))
    for expected, actual in zip(before, after, strict=True):
        assert torch.equal(expected, actual)
