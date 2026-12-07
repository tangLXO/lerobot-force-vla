"""Bounded spawn transport for the independent SAC learner."""

import hashlib
import multiprocessing as mp
import queue
import time
from contextlib import suppress
from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    """A warmed policy with immutable inference metadata."""

    actor: object
    normalization: object
    scale: object
    contract: dict
    version: str


def load_cpu_policy(path, version, *, exploration_std=None, supervised_only=False):
    """Load and exercise the CPU actor before handing it to the gripper Owner."""
    import numpy as np
    import torch

    from lerobot.sensors import SensorSample

    from .learner import load_policy
    from .model import predict_speed
    from .observations import DecisionState, ObservationBuilder, ObservationConfig

    torch.set_num_threads(1)
    actor, normalization, scale, contract = load_policy(
        path, device="cpu", allowed_kinds=("bc",) if supervised_only else ("bc", "policy")
    )
    actor.eval()
    if exploration_std is not None:
        actor.reset_exploration(exploration_std)
    builder = ObservationBuilder(ObservationConfig(**contract["observation"]))
    # Exercise a representative full window before starting or switching the Owner.
    anchor = round(1e9 * builder.config.window_s) + 1_000_000_000
    for sequence, timestamp in enumerate(
        range(anchor - round(1e9 * builder.config.window_s), anchor, 2_500_000)
    ):
        builder.extend(
            (
                SensorSample(
                    timestamp_ns=timestamp,
                    arrival_timestamp_ns=timestamp,
                    sequence=sequence,
                    values={"left.normal_force": np.float32(3), "right.normal_force": np.float32(3)},
                ),
            )
        )
    observation = builder.build(
        DecisionState(
            anchor_ns=anchor,
            target_N=3,
            q_measured_deg=0,
            q_prev_sent_deg=0,
            previous_speed_deg_s=0,
            dt_s=0.02,
            target_changed_ns=anchor,
            close_sign=1,
            in_contact=True,
            feedback_received_ns=anchor,
            feedback_max_age_ms=50,
            force_max_age_ms=50,
        )
    )
    predict_speed(actor, observation, normalization, scale)
    return Policy(actor, normalization, scale, contract, version)


def _learner_main(
    config,
    source,
    resume,
    output,
    incoming,
    outgoing,
    stop,
    learning,
    actor_learning,
    interaction_contract=None,
):
    """Own all optimizers, replay, CUDA context and checkpoint writes."""
    import traceback

    import torch

    from .learner import SACLearner, load_policy, save_policy
    from .model import Actor
    from .replay import ReplayBuffer

    parent = mp.parent_process()
    learner = replay = None
    progress = {}
    credit = 0
    initial_updates = initial_actor_updates = new_replay_transitions = 0

    def publish(kind, value):
        if parent is not None and not parent.is_alive():
            outgoing.cancel_join_thread()
            raise SystemExit("RL learner lost its supervisor")
        outgoing.put((kind, value), timeout=config.session.learner_start_timeout_s)

    def save_actor(path):
        identity = {"reward_version": config.reward.version, "bc_sha256": source_digest}
        if config.stage10:
            identity.update(
                policy_kind="residual" if config.session.residual_limit_deg_s is not None else "full",
                proposal_limit_deg_s=config.session.proposal_limit_deg_s,
                training_backend=(interaction_contract or {}).get("backend"),
            )
        save_policy(
            path,
            learner.actor,
            learner.normalization,
            learner.action_scale,
            observation_contract={
                **contract,
                **identity,
                "sac_updates": learner.updates,
                "sac_actor_updates": learner.actor_updates,
                "warmup_updates": config.sac.warmup_updates,
            },
        )

    def save():
        segment = {
            "new_replay_transitions": new_replay_transitions,
            "critic_updates_this_segment": learner.updates - initial_updates,
            "actor_updates_this_segment": learner.actor_updates - initial_actor_updates,
        }
        if config.stage10:
            progress["segment_summary"] = segment
        learner.save(output / "last.pt", replay, observation_contract=contract, progress=progress)
        save_actor(output / "deployment.pt")
        publish(
            "saved",
            {
                "path": str(output / "last.pt"),
                "deployment_path": str(output / "deployment.pt"),
                "updates": learner.updates,
                "actor_updates": learner.actor_updates,
                "replay_size": len(replay),
                "object_counts": replay.object_counts,
                **segment,
                "progress": progress.copy(),
            },
        )

    try:
        torch.set_num_threads(1)
        with source.open("rb") as checkpoint:
            source_digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        device = config.session.learner_device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if resume is None:
            actor, normalization, scale, contract = load_policy(source, device="cpu")
            if (
                actor.config != config.model
                or scale != config.action
                or normalization.relative_force_rate != config.bc.relative_force_rate
            ):
                raise ValueError("BC checkpoint differs from the configured input, model or action contract")
            if config.session.residual_limit_deg_s is not None:
                residual = Actor(actor.config, action_scale=config.learner_action)
                residual.load_state_dict(actor.state_dict())
                torch.nn.init.zeros_(residual.mean.weight)
                torch.nn.init.zeros_(residual.mean.bias)
                actor = residual
            learner = SACLearner.from_bc(
                actor, normalization, config.learner_action, config.sac, config.reward, device=device
            )
            replay = ReplayBuffer(
                capacity=config.session.replay_capacity,
                reward_version=config.reward.version,
                balanced=config.session.balance_objects,
            )
            progress = {"contact_s": 0.0, "evaluation_index": 0, "target_index": 0}
        else:
            learner, replay, contract, progress = SACLearner.load(resume, device=device)
            if (
                learner.reward_config != config.reward
                or replay.capacity != config.session.replay_capacity
                or replay.balanced != config.session.balance_objects
            ):
                raise ValueError("Resume requires the same replay and reward contract")
            if progress.get("bc_sha256", source_digest) != source_digest:
                raise ValueError("Resume requires the original BC checkpoint")
            if config.stage10 and (
                progress.get("interaction_contract") != interaction_contract
                or progress.get("update_interrupted", False)
            ):
                raise ValueError(
                    "Resume requires a completed checkpoint with the same Stage 10 action and safety contract"
                )
            actor, normalization, scale, source_contract = load_policy(source, device="cpu")
            if (
                learner.actor.config != config.model
                or actor.config != config.model
                or learner.normalization != normalization
                or normalization.relative_force_rate != config.bc.relative_force_rate
                or learner.action_scale != config.learner_action
                or scale != config.action
                or contract != source_contract
            ):
                raise ValueError("Resume requires the original input, model and action contract")
            changes = learner.resume_optimization(config.sac)
            if changes:
                progress["optimization_change"] = {"at_update": learner.updates, "settings": changes}
        progress["bc_sha256"] = source_digest
        initial_updates, initial_actor_updates = learner.updates, learner.actor_updates
        if config.stage10:
            progress["interaction_contract"] = interaction_contract
        dirty = True
        if (resume is not None and (config.stage10 or learner.actor_updates > 0)) or (
            config.session.residual_limit_deg_s is not None
        ):
            path = output / "resumed_actor.pt"
            save_actor(path)
            with path.open("rb") as saved_actor:
                actor_digest = hashlib.file_digest(saved_actor, "sha256").hexdigest()[:12]
            publish("policy", (str(path), f"sac:{learner.updates}:{actor_digest}"))
        credit = progress.pop("pending_update_batches", 0)
        if type(credit) is not int or credit < 0:
            raise ValueError("Invalid pending update count")
        publish(
            "ready",
            {
                "device": device,
                "updates": learner.updates,
                "actor_updates": learner.actor_updates,
                "warmup": learner.warming_up,
                "replay_size": len(replay),
                "progress": progress.copy(),
            },
        )
        closing = False
        last_metrics = {}
        published_actor_updates = learner.actor_updates
        while True:
            if parent is not None and not parent.is_alive():
                outgoing.cancel_join_thread()
                return
            # Drain incoming experience ahead of the next gradient step. If the GPU
            # falls behind, carry update credit instead of filling the IPC channel.
            for index in range(config.session.transition_queue):
                try:
                    if index == 0 and not (credit and learning.value):
                        kind, value = incoming.get(timeout=0.1)
                    else:
                        kind, value = incoming.get_nowait()
                except queue.Empty:
                    closing = stop.is_set()
                    break
                if kind == "close":
                    closing = True
                    break
                if kind == "save":
                    progress.update(value)
                    progress["pending_update_batches"] = credit
                    save()
                    dirty = False
                    continue
                transition, learn, state = value
                if config.stage10 and transition.action_kind != (
                    "residual" if config.session.residual_limit_deg_s is not None else "full"
                ):
                    raise ValueError("Replay action does not match the configured Critic coordinates")
                replay.append(transition)
                new_replay_transitions += 1
                dirty = True
                progress.update(state)
                if learn and len(replay) >= config.sac.batch_size:
                    credit += 1
            if closing:
                break
            if credit and learning.value and len(replay) >= config.sac.batch_size:
                before = learner.updates
                actor_before = learner.actor_updates
                was_warming_up = learner.warming_up
                last_metrics = learner.update(replay, update_actor=bool(actor_learning.value))
                credit -= 1
                dirty = True
                updates = learner.updates
                period = config.session.weights_interval_updates
                phase_changed = was_warming_up != learner.warming_up
                if (
                    not config.stage10
                    and learner.actor_updates > published_actor_updates
                    and (actor_before == 0 or updates // period != before // period)
                ):
                    path = output / f"actor_{updates:08d}.pt"
                    save_actor(path)
                    publish("policy", (str(path), f"sac:{updates}"))
                    published_actor_updates = learner.actor_updates
                if phase_changed or updates // 10 != before // 10:
                    with suppress(queue.Full):
                        outgoing.put_nowait(
                            (
                                "status",
                                {
                                    **last_metrics,
                                    "replay_size": len(replay),
                                    "device": device,
                                    "pending_update_batches": credit,
                                    "object_counts": replay.object_counts,
                                },
                            )
                        )
        if dirty:
            progress["pending_update_batches"] = credit
            save()
    except Exception:
        failure = traceback.format_exc()
        learning.value = 0
        publish("error", failure)
        if learner is not None and replay is not None:
            # The supervisor stops the Owner first. Preserve the final fault
            # transition it sends while hardware and recording are being closed.
            drain_deadline = time.monotonic() + min(5.0, config.session.save_timeout_s)
            while time.monotonic() < drain_deadline:
                try:
                    kind, value = incoming.get(timeout=0.1)
                except queue.Empty:
                    continue
                if kind == "close":
                    break
                if kind == "save":
                    progress.update(value)
                elif kind == "transition":
                    transition, _, state = value
                    replay.append(transition)
                    new_replay_transitions += 1
                    progress.update(state)
            progress.update(
                failure=failure,
                completed_updates=learner.updates,
                update_interrupted=True,
                pending_update_batches=credit,
                new_replay_transitions_before_interruption=new_replay_transitions,
            )
            try:
                path = output / "interrupted.pt"
                learner.save(path, replay, observation_contract=contract, progress=progress)
                publish(
                    "saved",
                    {
                        "path": str(path),
                        "updates": learner.updates,
                        "actor_updates": learner.actor_updates,
                        "progress": progress.copy(),
                        "interrupted": True,
                    },
                )
            except Exception:
                publish("error", failure + "\nInterrupted checkpoint save failed\n" + traceback.format_exc())
        raise


class LearnerProcess:
    """Control-side transport. Only the supervisor polls files and joins processes."""

    def __init__(self, config, source, resume, output, *, interaction_contract=None):
        """Prepare the bounded channels without starting a child."""
        context = mp.get_context("spawn")
        self.incoming = context.Queue(maxsize=config.session.transition_queue)
        self.outgoing = context.Queue(maxsize=32)
        self.stop = context.Event()
        self.learning = context.RawValue("b", 0)
        self.actor_learning = context.RawValue("b", 0)
        self.worker = context.Process(
            target=_learner_main,
            name="force-rl-learner",
            args=(
                config,
                source,
                resume,
                output,
                self.incoming,
                self.outgoing,
                self.stop,
                self.learning,
                self.actor_learning,
                interaction_contract,
            ),
        )
        self.config = config.session
        self.started = False
        self.status = {}
        self.progress = {}
        self.saved = None
        self.error = None
        self.policy = None

    def start(self, cancelled):
        """Wait for learner readiness before enabling any hardware."""
        self.worker.start()
        self.started = True
        deadline = time.monotonic() + self.config.learner_start_timeout_s
        initial_policy = None
        while not self.progress:
            initial_policy = self.poll() or initial_policy
            if cancelled():
                raise RuntimeError("RL learner initialization cancelled")
            if time.monotonic() >= deadline:
                raise TimeoutError("RL learner initialization timed out")
            time.sleep(0.025)
        self.policy = initial_policy

    def submit(self, kind, value):
        """Enqueue ordered evidence without waiting for learner work."""
        try:
            self.incoming.put_nowait((kind, value))
        except queue.Full as exc:
            raise RuntimeError("RL learner queue is full; transition evidence is incomplete") from exc

    def poll(self, *, require_alive=True, raise_errors=True):
        """Drain scalar status and return the latest prepared snapshot path."""
        while True:
            try:
                kind, value = self.outgoing.get_nowait()
            except queue.Empty:
                break
            if kind == "ready":
                self.progress = value.pop("progress")
                self.status = value
            elif kind == "status":
                self.status = value
            elif kind == "saved":
                self.saved = value
            elif kind == "policy":
                self.policy = value
            elif kind == "error":
                self.error = value
        if self.error and raise_errors:
            raise RuntimeError(self.error)
        if require_alive and self.started and not self.worker.is_alive():
            raise RuntimeError(f"RL learner exited unexpectedly ({self.worker.exitcode})")
        policy, self.policy = self.policy, None
        return policy

    def close(self):
        """Drain experience and join the child with a bounded save deadline."""
        if not self.started:
            return
        deadline = time.monotonic() + self.config.save_timeout_s
        try:
            if self.worker.is_alive():
                self.incoming.put(("close", None), timeout=max(0.1, deadline - time.monotonic()))
                while self.worker.is_alive() and time.monotonic() < deadline:
                    self.poll(require_alive=False, raise_errors=False)
                    self.worker.join(0.05)
            self.poll(require_alive=False, raise_errors=False)
            if self.worker.is_alive():
                raise TimeoutError("RL learner checkpoint or shutdown timed out")
            if self.worker.exitcode != 0:
                raise RuntimeError(self.error or f"RL learner failed ({self.worker.exitcode})")
        finally:
            self.stop.set()
            if self.worker.is_alive():
                self.worker.terminate()
                self.worker.join(5)
            self.incoming.cancel_join_thread()
            self.incoming.close()
            self.outgoing.close()
            self.started = False
