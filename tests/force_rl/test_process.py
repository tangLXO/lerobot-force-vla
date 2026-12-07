"""Exercise learner failure preservation and shutdown through real spawn transport."""

import multiprocessing as mp
import time
from contextlib import suppress
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import SACConfig, SACLearner, save_policy
from lerobot.force_rl.model import ActionScale, Actor, ModelConfig, Normalization
from lerobot.force_rl.observations import HISTORY_FEATURES, STATE_FEATURES, Observation
from lerobot.force_rl.process import LearnerProcess, _learner_main
from lerobot.force_rl.replay import ReplayBuffer, Transition

FAILURE = "injected learner update failure"
SAVE_FAILURE = "injected checkpoint write failure"


def _failing_learner_main(
    config, source, output, incoming, outgoing, stop, learning, actor_learning, fail_save
):
    """Inject failures only inside the spawned learner, after one real critic update."""
    original_update = SACLearner.update
    original_save = SACLearner.save

    def update(learner, replay, **kwargs):
        if learner.updates >= 1:
            raise RuntimeError(FAILURE)
        return original_update(learner, replay, **kwargs)

    def save(learner, path, replay, **kwargs):
        # Give the supervisor time to receive the error before checkpoint completion.
        time.sleep(0.2)
        if fail_save:
            raise OSError(SAVE_FAILURE)
        original_save(learner, path, replay, **kwargs)

    SACLearner.update = update
    SACLearner.save = save
    _learner_main(config, source, None, output, incoming, outgoing, stop, learning, actor_learning)


def _new_process(tmp_path, *, fail_save=False):
    config = RLConfig()
    config = replace(
        config,
        action=ActionScale(opening_deg_s=5, closing_deg_s=5),
        model=ModelConfig(gru_width=4, state_widths=(4,), actor_widths=(4,), critic_widths=(4,)),
        sac=SACConfig(batch_size=2, warmup_updates=1),
        session=replace(
            config.session,
            learner_device="cpu",
            replay_capacity=8,
            transition_queue=8,
            weights_interval_updates=1,
            learner_start_timeout_s=20,
            save_timeout_s=20,
        ),
    )
    source = tmp_path / "bc.pt"
    actor = Actor(config.model).eval()
    contract = {"observation": asdict(config.observation)}
    save_policy(source, actor, Normalization.identity(), config.action, observation_contract=contract)
    output = tmp_path / "run"
    output.mkdir()
    baseline = SACLearner.from_bc(actor, Normalization.identity(), config.action, config.sac, config.reward)
    replay = ReplayBuffer(capacity=config.session.replay_capacity, reward_version=config.reward.version)
    baseline.save(output / "last.pt", replay, observation_contract=contract, progress={"prior": True})
    baseline_bytes = (output / "last.pt").read_bytes()
    process = LearnerProcess(config, source, None, output)
    process.worker = mp.get_context("spawn").Process(
        target=_failing_learner_main,
        args=(
            config,
            source,
            output,
            process.incoming,
            process.outgoing,
            process.stop,
            process.learning,
            process.actor_learning,
            fail_save,
        ),
    )
    return config, process, output, baseline_bytes


def _transition(config, tick, *, terminated=False):
    history = np.zeros((3, len(HISTORY_FEATURES)), dtype=np.float32)
    history[:, :2] = tick
    history[:, -1] = 1
    state = np.zeros(len(STATE_FEATURES), dtype=np.float32)
    observation = Observation(history, state, anchor_ns=tick)
    return Transition(
        observation=observation,
        next_observation=None if terminated else observation,
        action=0.25,
        reward=config.reward.fault_reward if terminated else 0.0,
        terminated=terminated,
        object_id="failed_object" if terminated else "bottle",
        reward_version=config.reward.version,
        action_ns=tick,
        fault_kind="injected_owner_fault" if terminated else None,
    )


def _fail_after_warmup(config, process):
    process.start(lambda: False)
    process.learning.value = 1
    for tick in range(1, 4):
        process.submit("transition", (_transition(config, tick), True, {"contact_s": tick * 0.02}))
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        try:
            process.poll()
        except RuntimeError as exc:
            assert FAILURE in str(exc)
            return
        time.sleep(0.02)
    pytest.fail("Spawned learner did not report the injected update failure")


def test_failure_saves_interrupted_state_and_final_fault_before_join(tmp_path):
    """An error remains visible while close waits for the final evidence and checkpoint."""
    config, process, output, baseline_bytes = _new_process(tmp_path)
    try:
        _fail_after_warmup(config, process)
        assert process.learning.value == 0
        process.submit("transition", (_transition(config, 4, terminated=True), False, {"contact_s": 0.08}))
        with pytest.raises(RuntimeError, match=FAILURE):
            process.close()
    finally:
        with suppress(RuntimeError):
            process.close()

    assert not process.started
    assert not process.worker.is_alive()
    assert process.worker.exitcode == 1
    assert process.stop.is_set()
    assert process.saved["interrupted"] is True
    assert process.saved["path"] == str(output / "interrupted.pt")
    assert (output / "last.pt").read_bytes() == baseline_bytes
    restored, replay, _, progress = SACLearner.load(output / "interrupted.pt")
    assert restored.updates == progress["completed_updates"] == 1
    assert progress["update_interrupted"] is True
    assert FAILURE in progress["failure"]
    assert progress["pending_update_batches"] >= 1
    assert progress["contact_s"] == 0.08
    assert replay.object_counts == {"bottle": 3, "failed_object": 1}
    assert restored.critic_optimizer.state
    assert not list(output.glob("actor_*.pt"))  # Critic-only steps do not publish unchanged weights.


def test_normal_close_reports_both_saved_artifacts_after_final_transition(tmp_path):
    config, process, output, _ = _new_process(tmp_path)
    process.worker = mp.get_context("spawn").Process(
        target=_learner_main,
        args=(
            config,
            tmp_path / "bc.pt",
            None,
            output,
            process.incoming,
            process.outgoing,
            process.stop,
            process.learning,
            process.actor_learning,
        ),
    )
    try:
        process.start(lambda: False)
        process.submit("transition", (_transition(config, 1, terminated=True), False, {"contact_s": 0.02}))
    finally:
        process.close()
    assert process.saved["updates"] == 0
    assert process.saved["path"] == str(output / "last.pt")
    assert process.saved["deployment_path"] == str(output / "deployment.pt")
    assert (output / "last.pt").is_file() and (output / "deployment.pt").is_file()
    _, replay, _, progress = SACLearner.load(output / "last.pt")
    assert len(replay) == 1 and progress["contact_s"] == 0.02


def test_interrupted_save_failure_keeps_original_error_and_prior_checkpoint(tmp_path):
    """A failed backup reports both failures without replacing the completed checkpoint."""
    config, process, output, baseline_bytes = _new_process(tmp_path, fail_save=True)
    try:
        _fail_after_warmup(config, process)
        with pytest.raises(RuntimeError, match=FAILURE):
            process.close()
    finally:
        with suppress(RuntimeError):
            process.close()

    assert not process.started
    assert not process.worker.is_alive()
    assert process.worker.exitcode == 1
    assert FAILURE in process.error
    assert SAVE_FAILURE in process.error
    assert process.saved is None
    assert not (output / "interrupted.pt").exists()
    assert (output / "last.pt").read_bytes() == baseline_bytes


def test_initialization_failure_exits_without_inventing_interrupted_state(tmp_path):
    """Failure before learner construction preserves the startup exception."""
    config = RLConfig()
    config = replace(
        config,
        session=replace(config.session, learner_start_timeout_s=20, save_timeout_s=20),
    )
    process = LearnerProcess(config, tmp_path / "missing.pt", None, tmp_path)
    try:
        with pytest.raises(RuntimeError, match="FileNotFoundError"):
            process.start(lambda: False)
        with pytest.raises(RuntimeError, match="FileNotFoundError"):
            process.close()
    finally:
        with suppress(RuntimeError):
            process.close()
    assert not process.started
    assert not process.worker.is_alive()
    assert process.worker.exitcode == 1
    assert process.saved is None
    assert not (tmp_path / "interrupted.pt").exists()


def test_spawn_resume_keeps_failure_replay_and_weights_when_changing_optimization(tmp_path):
    config, unused, output, _ = _new_process(tmp_path)
    unused.incoming.close()
    unused.outgoing.close()
    source = tmp_path / "bc.pt"
    learner, replay, contract, _ = SACLearner.load(output / "last.pt")
    for tick in (1, 2, 3):
        replay.append(_transition(config, tick, terminated=tick == 3))
    learner.update(replay)
    learner.update(replay)
    learner.save(output / "last.pt", replay, observation_contract=contract, progress={"contact_s": 0.06})
    original = (output / "last.pt").read_bytes()
    new_config = replace(config, sac=replace(config.sac, actor_lr=1e-6, utd=4))
    new_output = tmp_path / "resume"
    new_output.mkdir()
    process = LearnerProcess(new_config, source, output / "last.pt", new_output)
    try:
        process.start(lambda: False)
        assert process.status["updates"] == learner.updates
        assert process.actor_learning.value == 0
        process.submit("transition", (_transition(config, 4), False, {"contact_s": 0.08}))
    finally:
        process.close()
    restored, retained, _, progress = SACLearner.load(new_output / "last.pt")
    assert restored.updates == learner.updates and restored.actor_updates == learner.actor_updates
    assert len(retained) == 4 and sum(row.terminated for row in retained._rows) == 1
    assert next(row.reward for row in retained._rows if row.terminated) == config.reward.fault_reward
    assert restored.actor_optimizer.param_groups[0]["lr"] == 1e-6
    assert restored.config.utd == 4
    assert progress["optimization_change"]["settings"]["actor_lr"]["after"] == 1e-6
    assert progress["optimization_change"]["settings"]["utd"]["after"] == 4
    for key, tensor in learner.actor.state_dict().items():
        torch.testing.assert_close(restored.actor.state_dict()[key], tensor, rtol=0, atol=0)
    assert (output / "last.pt").read_bytes() == original
