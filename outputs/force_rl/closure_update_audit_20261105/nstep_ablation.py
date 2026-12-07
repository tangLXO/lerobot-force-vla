import copy
import json
import random
import time
from dataclasses import replace
from pathlib import Path
from types import MethodType

import torch

from lerobot.force_rl.learner import SACLearner, load_policy
from lerobot.force_rl.model import collate

ROOT = Path(__file__).parent
torch.set_num_threads(1)
baseline, replay, contract, progress = SACLearner.load('outputs/force_teacher_tuning/11698e2eb1f1426fb14fe93a7a48cebf/run/rl/last.pt', 'cuda')
multi = copy.deepcopy(baseline)
for learner in (baseline, multi):
    for network in (learner.actor, learner.critic, learner.target):
        network.encoder.history.flatten_parameters()
rows = replay._rows
split = int(len(rows) * .75)
train = rows[:split]
following = {id(row.observation): row for row in train}

def multi_targets(self, selected):
    aggregated, lengths = [], []
    for first in selected:
        last, reward, count = first, first.reward, 1
        while count < 5 and not (last.terminated or last.truncated):
            nxt = following.get(id(last.next_observation))
            if nxt is None or nxt is last:
                break
            reward += self.reward_config.gamma ** count * nxt.reward
            last = nxt
            count += 1
        aggregated.append(replace(first, reward=reward, next_observation=last.next_observation,
                                  terminated=last.terminated, truncated=last.truncated, fault_kind=last.fault_kind))
        lengths.append(count)
    target, clipped, count = SACLearner._critic_targets(self, aggregated)
    rewards = torch.tensor([r.reward for r in aggregated], dtype=torch.float64, device=self.device)
    discount = torch.tensor([self.reward_config.gamma ** (n-1) for n in lengths], device=self.device)
    return rewards + discount * (target - rewards), clipped, count

multi._critic_targets = MethodType(multi_targets, multi)
validation = [r for r in rows[split:] if r.action_ns > rows[split].action_ns + 500_000_000]
probes = {}
for name, condition in [('under', lambda r: r.observation.state[1] > .5),
                         ('over', lambda r: r.observation.state[1] < -.5),
                         ('near', lambda r: abs(r.observation.state[1]) < .2)]:
    eligible = [r for r in validation if condition(r)]
    probes[name] = random.Random(42).sample(eligible, min(128, len(eligible)))
bc, _, _, _ = load_policy('outputs/force_rl/candidate_std3_actor1e6_20261105/best.pt', 'cuda')

def measure(learner):
    result = {}
    for name, selected in probes.items():
        if not selected:
            continue
        batch = collate([r.observation for r in selected], learner.normalization, 'cuda')
        with torch.no_grad():
            at = learner.actor(batch)
        action = at.detach().requires_grad_(True)
        q = learner.critic(batch, action).min(0).values
        gradient = torch.autograd.grad(q.sum(), action)[0]
        result[name] = {'closing_fraction': (gradient > 0).float().mean().item(),
                        'median_gradient': gradient.median().item(),
                        'actor_speed_median': (at * 3000).median().item()}
    return result

report = []
rng = random.Random(123)
started = time.monotonic()
for step in range(3001):
    if step % 250 == 0:
        entry = {'step': step, 'elapsed_s': time.monotonic() - started,
                 'one_step': measure(baseline), 'five_step': measure(multi)}
        report.append(entry)
        (ROOT / 'nstep_ablation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(entry), flush=True)
    if step < 3000:
        batch = rng.choices(train, k=256)
        baseline._update_batch(batch, update_actor=step >= 1000)
        multi._update_batch(batch, update_actor=step >= 1000)
