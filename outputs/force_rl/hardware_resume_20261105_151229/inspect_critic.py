import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from lerobot.force_rl.learner import SACLearner, load_policy
from lerobot.force_rl.model import collate

parser = argparse.ArgumentParser()
parser.add_argument('checkpoint')
parser.add_argument('--output', required=True)
args = parser.parse_args()
torch.set_num_threads(2)
learner, replay, contract, progress = SACLearner.load(args.checkpoint, 'cpu')
bc, norm, scale, _ = load_policy('outputs/force_rl/candidate_std3_actor1e6_20261105/best.pt')
learner.actor.eval()
learner.critic.eval()
rows = replay._rows
report = {'checkpoint': str(Path(args.checkpoint).resolve()), 'updates': learner.updates,
          'actor_updates': learner.actor_updates, 'replay': len(rows), 'progress': progress,
          'faults': [{'kind': r.fault_kind, 'reward': r.reward, 'bootstrap': r.bootstrap}
                     for r in rows if r.fault_kind], 'groups': {}}
for name, predicate in [('underforce', lambda r: r.observation.state[1] > .5),
                        ('overforce', lambda r: r.observation.state[1] < -.5),
                        ('near_target', lambda r: abs(r.observation.state[1]) < .2)]:
    candidates = [r for r in rows if predicate(r) and not r.terminated]
    sample = random.Random(42).sample(candidates, min(96, len(candidates)))
    if not sample:
        continue
    batch = collate([r.observation for r in sample], norm)
    with torch.no_grad():
        a_bc = bc(batch)
        a_actor = learner.actor(batch)
        q_actor = learner.critic(batch, a_actor).min(0).values
        q_bc = learner.critic(batch, a_bc).min(0).values
        q_closing = learner.critic(batch, (a_bc + .01).clamp(-1, 1)).min(0).values
        q_opening = learner.critic(batch, (a_bc - .01).clamp(-1, 1)).min(0).values
    action = a_bc.detach().requires_grad_(True)
    q = learner.critic(batch, action).min(0).values
    gradient = torch.autograd.grad(q.sum(), action)[0]
    def quantiles(x):
        return np.quantile(x.detach().numpy(), [0, .1, .5, .9, 1]).tolist()
    report['groups'][name] = {
        'available': len(candidates), 'n': len(sample),
        'targets': sorted({float(r.observation.state[0]) for r in sample}),
        'actor_speed_deg_s': quantiles(a_actor * 3000),
        'bc_speed_deg_s': quantiles(a_bc * 3000),
        'actor_minus_bc_deg_s': quantiles((a_actor - a_bc) * 3000),
        'q_actor_minus_bc': quantiles(q_actor - q_bc),
        'q_closing_minus_opening': quantiles(q_closing - q_opening),
        'q_gradient': quantiles(gradient),
        'closing_preferred_fraction': float((q_closing > q_opening).float().mean()),
    }
Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps({k: v for k, v in report.items() if k != 'progress'}, indent=2))
