import copy
import json
import math
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lerobot.force_rl.learner import SACLearner
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation

ROOT = Path(__file__).parent
torch.set_num_threads(1)

def proposals(actor, batch, generator, count=10):
    features = actor.fusion(actor.encoder(batch))
    mean = actor._mean(features)
    logstd = actor.log_std(features).clamp(actor.config.log_std_min, actor.config.log_std_max)
    noise = torch.randn((len(mean), count), generator=generator).to(mean.device)
    z = mean + logstd.exp() * noise
    logp = -.5 * (noise.square() + math.log(2 * math.pi)) - logstd
    logp -= 2 * (math.log(2) - z - nn.functional.softplus(-2*z))
    return z.tanh(), logp

def many_q(network, batch, actions):
    features = network.encoder(batch)
    inputs = torch.cat((features[:, None, :].expand(-1, actions.shape[1], -1), actions[:, :, None] / network.action_std), -1)
    return torch.stack([head(inputs).squeeze(-1) for head in network.heads])

class Experiment(SACLearner):
    def _update_batch(self, rows, *, update_actor=True):
        batch = collate([r.observation for r in rows], self.normalization, self.device)
        actions = torch.tensor([r.action for r in rows], device=self.device)
        targets, clipped, backed_up = self._critic_targets(rows)
        if self.weight:
            with torch.no_grad():
                policy_actions, logp = proposals(self.actor, batch, self.cql_rng)
                uniform = torch.rand(policy_actions.shape, generator=self.cql_rng).to(self.device) * 2 - 1
            values = many_q(self.critic, batch, torch.cat((actions[:, None], uniform, policy_actions), 1))
            q = values[:, :, 0]
            candidates = torch.cat((values[:, :, 1:11] + math.log(2), values[:, :, 11:] - logp), 2)
            regularizer = (candidates.logsumexp(2) - q).mean()
        else:
            q = self.critic(batch, actions)
            regularizer = 0.
        critic_loss = (q.double() - targets).square().mean() + self.weight * regularizer
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.grad_clip)
        self.critic_optimizer.step()
        if update_actor and not self.warming_up:
            if self.critic_version == 2 and self.actor_updates == 0:
                self.actor.normalize_mean_features(batch)
            self.critic.requires_grad_(False)
            sampled, logp = self.actor.sample(batch, generator=self._torch_rng)
            q = self.critic(batch, sampled).min(0).values
            loss = (self.log_temperature.detach().exp() * logp.double() - q).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.grad_clip)
            self.actor_optimizer.step()
            self.actor_updates += 1
            self.critic.requires_grad_(True)
            if self.config.learn_temperature:
                tloss = -(self.log_temperature * (logp.detach().double() + self.config.target_entropy)).mean()
                self.temperature_optimizer.zero_grad(set_to_none=True)
                tloss.backward()
                nn.utils.clip_grad_norm_([self.log_temperature], self.config.grad_clip)
                self.temperature_optimizer.step()
        with torch.no_grad():
            for target, value in zip(self.target.parameters(), self.critic.parameters()):
                target.lerp_(value, self.config.tau)
        self.updates += 1
        self._backup_count += backed_up
        self._clip_count += clipped

