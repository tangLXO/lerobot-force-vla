import json
import random
from pathlib import Path

import numpy as np
import torch

from lerobot.force_rl.learner import SACLearner, load_policy
from lerobot.force_rl.model import collate

ROOT = Path(__file__).parent
SOURCES = {
    'critic_preheat': 'outputs/force_teacher_tuning/fb6c7fdaa30e42b681eca8d322350a7e/run/rl/last.pt',
    'repaired_900': 'outputs/force_rl/hardware_resume_20261105_151229/offline_sac_candidate_900/step_0100.pt',
    'final': 'outputs/force_teacher_tuning/11698e2eb1f1426fb14fe93a7a48cebf/run/rl/last.pt',
}
torch.set_num_threads(2)
torch.backends.cudnn.enabled = False
bc, norm, scale, _ = load_policy('outputs/force_rl/candidate_std3_actor1e6_20261105/best.pt')
report = {}

def quantile(value):
    value = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    return np.quantile(value, [0, .1, .5, .9, 1]).tolist()

for name, source in SOURCES.items():
    learner, replay, contract, progress = SACLearner.load(source)
    groups = {'under': [], 'over': [], 'near': []}
    for row in replay._rows:
        if row.terminated:
            continue
        error = row.observation.state[1]
        key = 'under' if error > .5 else 'over' if error < -.5 else 'near' if abs(error) < .2 else None
        if key:
            groups[key].append(row)
    details = {}
    for group, rows in groups.items():
        rows = random.Random(42).sample(rows, min(128, len(rows)))
        batch = collate([r.observation for r in rows], norm)
        recorded = torch.tensor([r.action for r in rows])
        with torch.no_grad():
            actor_a = learner.actor(batch)
            bc_a = bc(batch)
            features = learner.actor.fusion(learner.actor.encoder(batch))
            sigma = learner.actor.log_std(features).squeeze(-1).clamp(learner.actor.config.log_std_min,
                                                                    learner.actor.config.log_std_max).exp()
        derivatives = {}
        for action_name, value in [('bc', bc_a), ('recorded', recorded), ('actor', actor_a)]:
            action = value.detach().requires_grad_(True)
            q = learner.critic(batch, action).min(0).values
            grad = torch.autograd.grad(q.sum(), action)[0]
            derivatives[action_name] = {'gradient': quantile(grad),
                                        'closing_fraction': (grad > 0).float().mean().item(),
                                        'q': quantile(q)}
        sampled, logp = learner.actor.sample(batch, generator=torch.Generator().manual_seed(42))
        q = learner.critic(batch, sampled).min(0).values
        q_grad = torch.autograd.grad(-q.mean(), learner.actor.mean.bias, retain_graph=True)[0]
        ent_grad = torch.autograd.grad(learner.log_temperature.detach().exp() * logp.double().mean(),
                                       learner.actor.mean.bias)[0]
        details[group] = {'n': len(rows), 'available': len(groups[group]), 'derivatives': derivatives,
                          'actor_speed': quantile(actor_a * 3000),
                          'recorded_speed': quantile(recorded * 3000),
                          'actor_minus_recorded_sigma': quantile((actor_a - recorded).abs() / sigma),
                          'q_loss_mean_bias_gradient': q_grad.item(),
                          'entropy_mean_bias_gradient': ent_grad.item(),
                          'sigma_deg_s': quantile(sigma * 3000)}
    report[name] = {'updates': learner.updates, 'actor_updates': learner.actor_updates,
                    'replay': len(replay), 'groups': details}
    print(json.dumps({name: report[name]}), flush=True)
    (ROOT / 'gradient_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
