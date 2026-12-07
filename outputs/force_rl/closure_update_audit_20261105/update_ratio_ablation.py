import copy
import json
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from lerobot.force_rl.learner import SACLearner
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation

ROOT = Path(__file__).parent
torch.set_num_threads(1)
source = 'outputs/force_rl/hardware_resume_20261105_151229/offline_sac_candidate_900/step_0100.pt'
one, _, _, _ = SACLearner.load(source, 'cuda')
one.resume_optimization(replace(one.config, actor_lr=1e-7))
four = copy.deepcopy(one)
_, replay, _, _ = SACLearner.load('outputs/force_teacher_tuning/11698e2eb1f1426fb14fe93a7a48cebf/run/rl/last.pt')
for learner in (one, four):
    for network in (learner.actor, learner.critic, learner.target):
        network.encoder.history.flatten_parameters()
train = replay._rows[:int(.75 * len(replay))]
validation = replay._rows[int(.75 * len(replay))+25:]
probe = []
labels = []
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
        state = np.array([target, error, 0, 0, .02, 1., 1., .3975, 1., 0], dtype=np.float32)
        probe.append(Observation(history, state))
        labels.append([target, error])
batch = collate(probe, one.normalization, 'cuda')
heldout = random.Random(42).sample(validation, 256)
heldout_batch = collate([r.observation for r in heldout], one.normalization, 'cuda')

def measure(learner):
    with torch.no_grad():
        speeds = (learner.actor(batch) * 3000).tolist()
        actions = torch.tensor([r.action for r in heldout], device='cuda')
        target, _, _ = learner._critic_targets(heldout)
        td = (learner.critic(heldout_batch, actions).double() - target).square().mean().item()
    action = learner.actor(batch).detach().requires_grad_(True)
    q = learner.critic(batch, action).min(0).values
    grad = torch.autograd.grad(q.sum(), action)[0].tolist()
    return {'actor_updates': learner.actor_updates, 'speeds': speeds, 'q_gradients': grad, 'heldout_td_mse': td}

report = {'labels_target_error': labels, 'checks': []}
rng = random.Random(123)
started = time.monotonic()
for step in range(4001):
    if step % 500 == 0:
        entry = {'critic_steps': step, 'elapsed_s': time.monotonic() - started,
                 'one_to_one': measure(one), 'four_to_one': measure(four)}
        report['checks'].append(entry)
        (ROOT / 'update_ratio_ablation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(entry), flush=True)
    if step < 4000:
        selected = rng.choices(train, k=256)
        one._update_batch(selected, update_actor=True)
        four._update_batch(selected, update_actor=step % 4 == 3)
