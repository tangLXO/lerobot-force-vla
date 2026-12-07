"""Matched full-action and bounded residual SAC over the same submitted-action coordinate."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from stage9r_env import PLANT, REWARD, Step
from torch import nn
from torch.nn import functional


@dataclass(frozen=True)
class Optim:
    width: int = 64
    batch: int = 128
    bc_lr: float = 0.001
    bc_steps: int = 1800
    actor_lr: float = 0.00015
    critic_lr: float = 0.0005
    critic_after: int = 256
    actor_after: int = 1256
    gamma: float = 0.99
    tau: float = 0.01
    alpha: float = 0.006
    entropy_backup_limit: float = 0.01
    residual_deg: float = 0.36
    exploration_deg: float = 0.125
    grad_clip: float = 5.0


OPTIM = Optim()


class Actor(nn.Module):
    def __init__(self, dim, cfg=OPTIM, *, bc=None, residual=False):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(dim, cfg.width), nn.SiLU(), nn.Linear(cfg.width, cfg.width), nn.SiLU()
        )
        self.mean = nn.Linear(cfg.width, 1)
        self.std_head = nn.Linear(cfg.width, 1)
        nn.init.zeros_(self.std_head.weight)
        nn.init.zeros_(self.std_head.bias)
        self.residual = residual
        self.residual_norm = cfg.residual_deg / PLANT.max_increment_deg
        self.initial_sigma = cfg.exploration_deg / PLANT.max_increment_deg
        self.base = None
        if bc is not None:
            self.features.load_state_dict(bc.features.state_dict())
            self.mean.load_state_dict(bc.mean.state_dict())
        if residual:
            if bc is None:
                raise ValueError("A residual needs its original frozen BC weights")
            self.base = copy.deepcopy(bc).eval().requires_grad_(False)
            nn.init.zeros_(self.mean.weight)
            nn.init.zeros_(self.mean.bias)

    def coordinates(self, x):
        low, high = x[:, -2:-1], x[:, -1:]
        features = self.features(x)
        mean = self.mean(features)
        if self.base is None:
            half = (high - low) / 2
            middle = (high + low) / 2
        else:
            with torch.no_grad():
                base = self.base(x)
                low = torch.maximum(low, base - self.residual_norm)
                high = torch.minimum(high, base + self.residual_norm)
                half = (high - low) / 2
                middle = (high + low) / 2
                bias = torch.atanh(((base - middle) / half).clamp(-0.99999, 0.99999))
            mean = mean + bias
        return features, mean, middle, half

    def forward(self, x):
        _, mean, middle, half = self.coordinates(x)
        return middle + half * mean.tanh()

    def sample(self, x, rng):
        features, mean, middle, half = self.coordinates(x)
        # Match local initial physical scale at the center of each allowable interval.
        log_std = (self.std_head(features) + (self.initial_sigma / half).log()).clamp(-5.5, -0.5)
        noise = torch.randn(mean.shape, dtype=mean.dtype, generator=rng)
        latent = mean + log_std.exp() * noise
        action = middle + half * latent.tanh()
        log_det_tanh = 2 * (math.log(2) - latent - functional.softplus(-2 * latent))
        log_prob = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std - log_det_tanh - half.log()
        return action, log_prob


def make_critic(dim, width):
    return nn.Sequential(
        nn.Linear(dim + 1, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1)
    )


class Replay:
    """CPU store for successful physical submissions in a single versioned reward contract."""

    def __init__(self, capacity, dim):
        self.size = 0
        self.state = torch.empty((capacity, dim))
        self.next_state = torch.empty_like(self.state)
        self.action = torch.empty((capacity, 1))
        self.reward = torch.empty_like(self.action)
        self.continue_ = torch.empty_like(self.action)
        self.proposed = np.empty(capacity, dtype=np.float32)
        self.stamps = np.empty((capacity, 6), dtype=np.int64)
        self.episode = np.empty((capacity, 2), dtype=np.int32)
        self.flags = np.empty((capacity, 3), dtype=bool)
        self.targets = np.empty((capacity, 2), dtype=np.float32)

    def append(self, state, step: Step, next_state, episode, tick):
        index = self.size
        if not step.submitted_mask[0]:
            raise ValueError("Only actual simulator submissions enter replay")
        terminal, truncated, projected = step.terminated[0], step.truncated[0], step.projected[0]
        self.state[index] = state[0]
        self.next_state[index] = torch.zeros_like(next_state[0]) if terminal else next_state[0]
        self.action[index] = float(step.submitted_deg[0] / PLANT.max_increment_deg)
        self.reward[index] = float(step.reward[0])
        self.continue_[index] = float(step.bootstrap[0])
        self.proposed[index] = step.proposed_deg[0]
        self.stamps[index] = (
            step.start_ns[0],
            step.receipt_ns[0],
            step.end_ns[0],
            -1 if terminal else step.next_batch.anchor_ns[0],
            step.raw_ns[step.raw_mask][-1],
            step.raw_arrival_ns[step.raw_mask][-1],
        )
        self.episode[index] = (episode, tick)
        self.flags[index] = (terminal, truncated, projected)
        self.targets[index] = (step.target_n[0], np.nan if terminal else step.next_batch.target_n[0])
        self.size += 1

    def sample(self, size, rng):
        ix = torch.randint(self.size, (size,), generator=rng)
        return (self.state[ix], self.action[ix], self.reward[ix], self.next_state[ix], self.continue_[ix])

    def save(self, path):
        kept = slice(0, self.size)
        np.savez_compressed(
            path,
            state=self.state[kept].numpy(),
            next_state=self.next_state[kept].numpy(),
            submitted_action_norm=self.action[kept].numpy(),
            reward=self.reward[kept].numpy(),
            bootstrap=self.continue_[kept].numpy(),
            proposed_deg=self.proposed[kept],
            clocks_ns=self.stamps[kept],
            episode_tick=self.episode[kept],
            flags=self.flags[kept],
            targets_N=self.targets[kept],
            reward_version=REWARD.version,
            clock_columns=[
                "decision",
                "virtual_receipt",
                "reward_end",
                "next_decision",
                "last_raw",
                "last_arrival",
            ],
            flag_columns=["terminated", "truncated", "projected"],
        )


class SAC:
    def __init__(self, actor, dim, seed, cfg=OPTIM):
        self.actor = actor
        self.cfg = cfg
        torch.manual_seed(seed)
        self.critics = nn.ModuleList(make_critic(dim, cfg.width) for _ in range(2))
        self.targets = copy.deepcopy(self.critics).eval().requires_grad_(False)
        self.actor_opt = torch.optim.Adam((p for p in actor.parameters() if p.requires_grad), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=cfg.critic_lr)
        self.batch_rng = torch.Generator().manual_seed(seed + 1)
        self.sample_rng = torch.Generator().manual_seed(seed + 2)
        self.critic_updates = self.actor_updates = 0

    @staticmethod
    def _value(models, state, action):
        joint = torch.cat((state, action), 1)
        q1, q2 = (model(joint) for model in models)
        return q1, q2

    def update(self, replay, actor_enabled):
        s, action, reward, ns, cont = replay.sample(self.cfg.batch, self.batch_rng)
        with torch.no_grad():
            # Do not query the policy for terminal records, which have no next decision or bounds.
            live = cont[:, 0].bool()
            label = reward.clone()
            if live.any():
                a, logp = self.actor.sample(ns[live], self.sample_rng)
                minimum = torch.minimum(*self._value(self.targets, ns[live], a))
                entropy = (-self.cfg.alpha * logp).clamp(
                    -self.cfg.entropy_backup_limit, self.cfg.entropy_backup_limit
                )
                label[live] += self.cfg.gamma * (minimum + entropy)
        one, two = self._value(self.critics, s, action)
        loss = functional.mse_loss(one, label) + functional.mse_loss(two, label)
        self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.critics.parameters(), self.cfg.grad_clip, error_if_nonfinite=True)
        self.critic_opt.step()
        self.critic_updates += 1
        actor_loss = None
        if actor_enabled:
            self.critics.requires_grad_(False)
            candidate, logp = self.actor.sample(s, self.sample_rng)
            q = torch.minimum(*self._value(self.critics, s, candidate))
            actor_loss = (self.cfg.alpha * logp - q).mean()
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip, error_if_nonfinite=True)
            self.actor_opt.step()
            self.critics.requires_grad_(True)
            self.actor_updates += 1
        with torch.no_grad():
            for online, target in zip(self.critics.parameters(), self.targets.parameters(), strict=True):
                target.lerp_(online, self.cfg.tau)
        return float(loss.detach()), None if actor_loss is None else float(actor_loss.detach())
