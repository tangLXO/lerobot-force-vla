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
    mean = actor.mean(features)
    logstd = actor.log_std(features).clamp(actor.config.log_std_min, actor.config.log_std_max)
    noise = torch.randn((len(mean), count), generator=generator).to(mean.device)
    z = mean + logstd.exp() * noise
    logp = -.5 * (noise.square() + math.log(2 * math.pi)) - logstd
    logp -= 2 * (math.log(2) - z - nn.functional.softplus(-2*z))
    return z.tanh(), logp

def many_q(network, batch, actions):
    features = network.encoder(batch)
    inputs = torch.cat((features[:, None, :].expand(-1, actions.shape[1], -1), actions[:, :, None]), -1)
    return torch.stack([head(inputs).squeeze(-1) for head in network.heads])

class Experiment(SACLearner):
    def _update_batch(self, rows, *, update_actor=True):
        batch = collate([r.observation for r in rows], self.normalization, self.device)
        actions = torch.tensor([r.action for r in rows], device=self.device)
        targets, _, _ = self._critic_targets(rows)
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
        if update_actor:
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
            tloss = -(self.log_temperature * (logp.detach().double() + self.config.target_entropy)).mean()
            self.temperature_optimizer.zero_grad(set_to_none=True)
            tloss.backward()
            self.temperature_optimizer.step()
        with torch.no_grad():
            for target, value in zip(self.target.parameters(), self.critic.parameters()):
                target.lerp_(value, self.config.tau)
        self.updates += 1

source = 'outputs/force_rl/hardware_resume_20261105_151229/offline_sac_candidate_900/step_0100.pt'
base, _, contract, progress = Experiment.load(source, 'cuda')
base.resume_optimization(replace(base.config, actor_lr=1e-7))
learners = {}
for weight in [0., 1., 5.]:
    learner = copy.deepcopy(base)
    learner.weight = weight
    learner.cql_rng = torch.Generator().manual_seed(1234)
    for model in (learner.actor, learner.critic, learner.target):
        model.encoder.history.flatten_parameters()
    learners[str(weight)] = learner
_, replay, _, _ = SACLearner.load('outputs/force_teacher_tuning/11698e2eb1f1426fb14fe93a7a48cebf/run/rl/last.pt')
train = replay._rows[:int(.75 * len(replay))]
validation = replay._rows[int(.75 * len(replay))+25:]
probe, labels = [], []
for target in [1., 3., 5., 7., 10.]:
    for error in [-1., 0., 1.]:
        force = target - error
        if force <= 0:
            continue
        history = np.zeros((160, 5), dtype=np.float32)
        history[:, :2] = force
        history[:, 2] = .0025
        history[:, 3] = np.arange(159, -1, -1) * .0025
        history[:, 4] = 1.
        probe.append(Observation(history, np.array([target,error,0,0,.02,1,1,.3975,1,0], dtype=np.float32)))
        labels.append([target,error])
probe_batch = collate(probe, base.normalization, 'cuda')
heldout = random.Random(42).sample(validation, 256)
heldout_batch = collate([r.observation for r in heldout], base.normalization, 'cuda')

def measure(learner):
    with torch.no_grad():
        speeds = (learner.actor(probe_batch) * 3000).tolist()
        recorded = torch.tensor([r.action for r in heldout], device=learner.device)
        actor_action = learner.actor(heldout_batch)
        q_pi = learner.critic(heldout_batch, actor_action).min(0).values
        q_data = learner.critic(heldout_batch, recorded).min(0).values
    return {'actor_updates':learner.actor_updates,'speeds':speeds,
            'q_actor_minus_data_mean': (q_pi - q_data).mean().item()}

rng = random.Random(123)
report = {'labels_target_error':labels, 'checks':[]}
started = time.monotonic()
for step in range(4001):
    if step % 500 == 0:
        entry = {'critic_steps':step,'actor_steps':max(0,step-1000),'elapsed_s':time.monotonic()-started,
                 'variants':{name:measure(learner) for name,learner in learners.items()}}
        report['checks'].append(entry)
        (ROOT/'cql_ablation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(entry),flush=True)
    if step < 4000:
        selected = rng.choices(train,k=256)
        for learner in learners.values():
            learner._update_batch(selected,update_actor=step>=1000)
for name,learner in learners.items():
    learner.save(ROOT/f'ablation_weight_{name}.pt',replay,observation_contract=contract,
                 progress={**progress,'diagnostic_cql_weight':learner.weight,'hardware_not_validated':True})
