"""Offline-only paired SAC coordinate comparison on one recorded bottle session."""

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import random
import time
from collections import deque
from dataclasses import asdict, replace
from pathlib import Path
from types import MethodType

import numpy as np
import torch

from lerobot.force_rl.learner import SACLearner, load_policy
from lerobot.force_rl.model import ActionScale, Actor, collate
from lerobot.force_rl.observations import Observation
from lerobot.force_rl.replay import ReplayBuffer


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
BC = REPO / "outputs/force_rl/candidate_std3_actor1e6_20261105/best.pt"
REAL = REPO / "outputs/force_teacher_tuning/11698e2eb1f1426fb14fe93a7a48cebf/run/rl/last.pt"
PLANT = REPO / "outputs/force_rl/closure_resolution_20261105/plant_identification.json"
M = 3000.0
SIGMA = 3.0
TARGETS = (1.0, 3.0, 5.0, 7.0, 10.0)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_report(report):
    temporary = ROOT / "report.tmp"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(ROOT / "report.json")


def make_learner(source, normalization, old, scale, bound, device):
    action_scale = ActionScale(
        opening_deg_s=M, closing_deg_s=M, learning_scale_deg_s=scale, policy_limit_deg_s=bound
    )
    shift = math.log(M / scale)
    model = replace(
        source.config,
        log_std_min=source.config.log_std_min + shift,
        log_std_max=source.config.log_std_max + shift,
    )
    actor = Actor(model, action_scale=action_scale)
    actor.load_state_dict(source.state_dict())
    assert not actor._mean_features_fitted
    with torch.no_grad():
        actor.mean.weight.mul_(M / scale)
        actor.mean.bias.mul_(M / scale)
    config = replace(
        old.config,
        actor_lr=1e-7,
        exploration_std=SIGMA / scale,
        conservative_weight=0.0,
        whiten_actor=False,
        warmup_updates=3000,
        utd=1,
    )
    learner = SACLearner.from_bc(actor, normalization, action_scale, config, old.reward_config, device=device)
    learner._replay_rng.seed(456)
    assert learner.critic_version == 3
    return learner


def verified_fast_updates(learner, rows):
    # Reuse the earlier offline implementation that omits per-update UI scalars. It still
    # uses production Actor, Critic, Bellman backup, optimizers and target networks.
    path = PLANT.with_name("cql_core.py")
    spec = importlib.util.spec_from_file_location("offline_core", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    direct, fast = copy.deepcopy(learner), copy.deepcopy(learner)
    for model in (direct, fast):
        for network in (model.actor, model.critic, model.target):
            network.encoder.history.flatten_parameters()
        model.updates = model.config.warmup_updates - 2
    fast.weight = 0.0
    fast._update_batch = MethodType(module.Experiment._update_batch, fast)
    rng = random.Random(17)
    for _ in range(5):
        batch = rng.choices(rows, k=learner.config.batch_size)
        direct._update_batch(batch)
        fast._update_batch(batch)
    for name in ("actor", "critic", "target", "actor_optimizer", "critic_optimizer", "temperature_optimizer"):
        torch.testing.assert_close(
            getattr(direct, name).state_dict(), getattr(fast, name).state_dict(), rtol=0, atol=0
        )
    torch.testing.assert_close(direct.log_temperature, fast.log_temperature, rtol=0, atol=0)
    assert (direct.updates, direct.actor_updates, direct._backup_count, direct._clip_count) == (
        fast.updates,
        fast.actor_updates,
        fast._backup_count,
        fast._clip_count,
    )
    assert torch.equal(direct._torch_rng.get_state(), fast._torch_rng.get_state())
    assert torch.equal(direct._cql_rng.get_state(), fast._cql_rng.get_state())
    learner.weight = 0.0
    learner._update_batch = MethodType(module.Experiment._update_batch, learner)
    return {
        "exact": True,
        "critic_steps": 5,
        "actor_steps": 3,
        "optimizers": "all",
        "core_sha256": digest(path),
    }


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    return dict(
        count=len(values),
        p50=float(np.median(values)),
        p95=float(np.quantile(values, 0.95)),
        p99=float(np.quantile(values, 0.99)),
        max=float(np.max(values)),
    )


@torch.no_grad()
def baseline_differences(learners, rows):
    physical = {name: [] for name in learners}
    noises = {name: [] for name in learners}
    rngs = {name: torch.Generator().manual_seed(109) for name in learners}
    for start in range(0, len(rows), 128):
        observations = [row.observation for row in rows[start : start + 128]]
        for name, learner in learners.items():
            batch = collate(observations, learner.normalization, learner.device)
            mean = learner.actor(batch)
            sampled, _ = learner.actor.sample(batch, generator=rngs[name])
            physical[name].extend((mean * M).cpu().tolist())
            noises[name].extend(((sampled - mean) * M).cpu().tolist())
    delta = np.array(physical["new"]) - np.array(physical["old"])
    noise_delta = np.array(noises["new"]) - np.array(noises["old"])
    return {
        "absolute_mean_delta_deg_s": summary(abs(delta)),
        "signed_mean_delta_deg_s": float(delta.mean()),
        "common_noise_absolute_delta_deg_s": summary(abs(noise_delta)),
        "physical_noise_std_deg_s": {k: float(np.std(v)) for k, v in noises.items()},
        "legacy_mean_outside_new_bound": sum(abs(v) > 400 for v in physical["old"]),
        "original_proposals_outside_new_bound": sum(abs(row.action * M) > 400 for row in rows),
    }


def observation(history, target, lead, previous, age):
    native = np.zeros((160, 5), dtype=np.float32)
    native[:, :2] = np.asarray(history)[:, None]
    native[1:, 2] = 0.0025
    native[:, 3] = np.arange(159, -1, -1) * 0.0025
    native[:, 4] = 1
    state = np.array([target, target - history[-1], lead, previous, 0.02, age, 1, 0.3975, 1, 0], np.float32)
    return Observation(native, state)


@torch.inference_mode()
def closed_loop(learner, plant):
    coefficients = np.array(plant["force_polynomial"])
    reference = plant["reference_q_deg"]
    roots = np.roots([coefficients[3], coefficients[2], coefficients[1], coefficients[0] - 5])
    q = q_ref = reference + next(root.real for root in roots if abs(root.imag) < 1e-6)
    alpha = 1 - (1 - plant["alpha_20ms"]) ** (1 / 8)
    history = deque([5.0] * 160, maxlen=160)
    previous = 0.0
    low_count = 0
    segments = []
    fault = None
    for segment, target in enumerate(TARGETS * 3):
        forces = []
        for tick in range(100):
            obs = observation(history, target, q_ref - q, previous, tick * 0.02)
            action = learner.actor(collate([obs], learner.normalization, learner.device)).item()
            previous = learner.action_scale.denormalize(action)
            q_ref += previous * 0.02
            if not -270 <= q_ref <= 0:
                fault = "original_position_limit"
                break
            for _ in range(8):
                q += alpha * (q_ref - q)
                history.append(max(0.0, float(np.polynomial.polynomial.polyval(q - reference, coefficients))))
            forces.append(history[-1])
            low_count = low_count + 1 if history[-1] < 0.1 else 0
            if low_count >= 8 or history[-1] >= 14.709975:
                fault = "original_contact_loss" if low_count >= 8 else "original_force_limit"
                break
        segments.append(
            {
                "cycle": segment // 5,
                "target": target,
                "ticks": len(forces),
                "steady_force": float(np.mean(forces[-25:])) if forces else None,
                "peak_force": max(forces, default=None),
            }
        )
        if fault:
            break
    return {
        "failure": fault,
        "all_15_segments_completed": fault is None and len(segments) == 15,
        "segments": segments,
    }


@torch.no_grad()
def measure(learner, plant, heldout):
    probes = [(target, error) for target in TARGETS for error in (-1.0, 0.0, 1.0) if target > error]
    states = [observation([target - error] * 160, target, 0.0, 0.0, 1.0) for target, error in probes]
    signed = learner.actor(collate(states, learner.normalization, learner.device)) * M
    held = collate([row.observation for row in heldout], learner.normalization, learner.device)
    actions = torch.tensor([row.action for row in heldout], dtype=torch.float32, device=learner.device)
    rng_before = learner._torch_rng.get_state()
    try:
        target, _, _ = learner._critic_targets(heldout)
    finally:
        learner._torch_rng.set_state(rng_before)
    error = (learner.critic(held, actions).double() - target).square().mean().item()
    assert not learner.actor._mean_features_fitted
    return {
        "actor_updates": learner.actor_updates,
        "critic_updates": learner.updates,
        "td_mse_temporal_tail": error,
        "probes_target_error": probes,
        "signed_speeds_deg_s": signed.tolist(),
        "closed_loop": closed_loop(learner, plant),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--actor-updates", type=int, default=12000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--equivalent-fast", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    original, norm, old_scale, contract = load_policy(BC)
    old, replay, _, _ = SACLearner.load(REAL)
    assert old_scale.closing_deg_s == old_scale.opening_deg_s == M
    split = int(0.75 * len(replay))
    training = ReplayBuffer(
        capacity=replay.capacity, reward_version=replay.reward_version, balanced=replay.balanced
    )
    for row in replay._rows[:split]:
        training.append(row)
    tail = replay._rows[split + 25 :]
    heldout = random.Random(42).sample(tail, 256)
    learners = {
        name: make_learner(original, norm, old, scale, bound, args.device)
        for name, scale, bound in [("old", 3000.0, 3000.0), ("new", 20.0, 400.0)]
    }
    plant = json.loads(PLANT.read_text(encoding="utf-8"))
    equivalence = (
        {name: verified_fast_updates(learner, training._rows) for name, learner in learners.items()}
        if args.equivalent_fast
        else None
    )
    report = {
        "status": "running",
        "source_bc_sha256": digest(BC),
        "source_replay_sha256": digest(REAL),
        "model_sha256": digest(PLANT),
        "real_rows": len(replay),
        "train_rows": len(training),
        "verified_fast_path": equivalence,
        "learner_source_sha256": digest(REPO / "src/lerobot/force_rl/learner.py"),
        "model_source_sha256": digest(REPO / "src/lerobot/force_rl/model.py"),
        "temporal_tail_rows": len(tail),
        "purge_ticks": 25,
        "terminal_faults_in_train": sum(
            row.terminated and row.fault_kind is not None for row in replay._rows[:split]
        ),
        "variants": {
            k: {"action": asdict(v.action_scale), "sac": asdict(v.config), "critic_version": v.critic_version}
            for k, v in learners.items()
        },
        "initial_physical_comparison": {
            "train": baseline_differences(learners, replay._rows[:split]),
            "temporal_tail": baseline_differences(learners, tail),
        },
        "checks": [],
        "note": "Frozen replay training, same-session chronological tail and identified bottle simulation. Partial segments are not scored as successful evaluations.",
    }
    checkpoint_steps = {0, 4000, 6000, 9000, 12000, 15000, 3000 + args.actor_updates}
    started = time.monotonic()
    for step in range(3000 + args.actor_updates + 1):
        if step in checkpoint_steps:
            checks = {name: measure(learner, plant, heldout) for name, learner in learners.items()}
            report["checks"].append(
                {"critic_steps": step, "elapsed_s": time.monotonic() - started, "variants": checks}
            )
            write_report(report)
            print(
                json.dumps(
                    {
                        "step": step,
                        "elapsed_s": round(time.monotonic() - started, 1),
                        "goals_final_cycle": {
                            name: [r["steady_force"] for r in v["closed_loop"]["segments"][-5:]]
                            for name, v in checks.items()
                        },
                        "failures": {name: v["closed_loop"]["failure"] for name, v in checks.items()},
                    }
                ),
                flush=True,
            )
        if step == 3000 + args.actor_updates:
            break
        for learner in learners.values():
            learner.update(training)
    assert learners["new"]._replay_rng.getstate() == learners["old"]._replay_rng.getstate()
    assert torch.equal(learners["new"]._torch_rng.get_state(), learners["old"]._torch_rng.get_state())
    for name, learner in learners.items():
        learner.save(
            ROOT / f"{name}_offline_only.pt",
            replay,
            observation_contract=contract,
            progress={
                "offline_diagnostic": True,
                "hardware_not_validated": True,
                "training_replay_rows": split,
                "real_source_sha256": report["source_replay_sha256"],
            },
        )
    report["status"] = "complete"
    report["paired_rng_equal"] = True
    write_report(report)


if __name__ == "__main__":
    main()
