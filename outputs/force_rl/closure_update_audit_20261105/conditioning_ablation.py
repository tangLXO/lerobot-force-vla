import copy
import json
import random
import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch

from lerobot.force_rl.learner import SACLearner, load_policy
from lerobot.force_rl.model import collate

ROOT = Path(__file__).parent
SOURCE = 'outputs/force_teacher_tuning/11698e2eb1f1426fb14fe93a7a48cebf/run/rl/last.pt'
torch.set_num_threads(1)
baseline, replay, contract, progress = SACLearner.load(SOURCE, 'cuda')
scaled = copy.deepcopy(baseline)
gain = max(scaled.action_scale.opening_deg_s, scaled.action_scale.closing_deg_s) / scaled.normalization.state_scale[3]

def scaled_forward(self, batch, action):
    inputs = torch.cat((self.encoder(batch), (action * gain).unsqueeze(-1)), dim=-1)
    return torch.stack([head(inputs).squeeze(-1) for head in self.heads])

for network in (scaled.critic, scaled.target):
    network.forward = MethodType(scaled_forward, network)
    for head in network.heads:
        weight = head[0][0].weight
        with torch.no_grad():
            weight[:, -1].div_(gain)
        state = scaled.critic_optimizer.state.get(weight, {})
        for field, exponent in [('exp_avg', 1), ('exp_avg_sq', 2)]:
            if field in state:
                state[field][:, -1].mul_(gain ** exponent)

rows = replay._rows
split = int(len(rows) * .75)
train = rows[:split]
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
    # cuDNN input backward requires train mode; dropout is absent in this model.
    for name, selected in probes.items():
        if not selected:
            continue
        batch = collate([r.observation for r in selected], learner.normalization, 'cuda')
        with torch.no_grad():
            at = learner.actor(batch)
            bc_action = bc(batch)
        action = at.detach().requires_grad_(True)
        q = learner.critic(batch, action).min(0).values
        gradient = torch.autograd.grad(q.sum(), action)[0]
        result[name] = {'n': len(selected), 'closing_fraction': (gradient > 0).float().mean().item(),
                        'median_gradient': gradient.median().item(),
                        'actor_speed': torch.quantile(at * 3000, torch.tensor([0., .5, 1.], device='cuda')).tolist(),
                        'drift_from_bc': ((at - bc_action) * 3000).mean().item()}
    with torch.no_grad():
        selected = random.Random(24).sample(validation, 256)
        batch = collate([r.observation for r in selected], learner.normalization, 'cuda')
        actions = torch.tensor([r.action for r in selected], device='cuda')
        targets, _, _ = learner._critic_targets(selected)
        values = learner.critic(batch, actions)
        result['validation_td_mse'] = ((values.double() - targets) ** 2).mean().item()
        result['validation_action_shuffle_mse'] = ((learner.critic(batch, actions.flip(0)).double() - targets) ** 2).mean().item()
    return result

report = {'gain': gain, 'train_rows': len(train), 'validation_rows': len(validation), 'checks': []}
rng = random.Random(123)
started = time.monotonic()
for step in range(1001):
    if step % 100 == 0:
        entry = {'step': step, 'elapsed_s': time.monotonic() - started,
                 'baseline': measure(baseline), 'scaled': measure(scaled)}
        report['checks'].append(entry)
        (ROOT / 'conditioning_ablation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(entry), flush=True)
    if step < 1000:
        batch = rng.choices(train, k=256)
        baseline._update_batch(batch, update_actor=False)
        scaled._update_batch(batch, update_actor=False)
