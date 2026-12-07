import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from lerobot.force_rl.learner import SACLearner, load_policy
from lerobot.force_rl.model import collate

torch.set_num_threads(1)
parser = argparse.ArgumentParser()
parser.add_argument('--source', default='outputs/force_teacher_tuning/fb6c7fdaa30e42b681eca8d322350a7e/run/rl/last.pt')
parser.add_argument('--output', default=str(Path(__file__).parent / 'offline_sac_repair'))
parser.add_argument('--steps', type=int, default=500)
args = parser.parse_args()
root = Path(args.output)
root.mkdir(exist_ok=False)
source = Path(args.source)
learner, replay, contract, progress = SACLearner.load(source, 'cuda')
prior_offline = progress.get('offline_sac_updates', 0)
bc, norm, scale, _ = load_policy('outputs/force_rl/candidate_std3_actor1e6_20261105/best.pt', 'cuda')
sample = random.Random(42).sample(replay._rows, 128)
batch = collate([r.observation for r in sample], norm, 'cuda')
with torch.inference_mode():
    baseline = bc(batch)
log = []
for step in range(args.steps + 1):
    if step % 50 == 0 or step == args.steps:
        with torch.inference_mode():
            action = learner.actor(batch)
        speeds = (action * 3000).cpu().numpy()
        delta = ((action - baseline) * 3000).cpu().numpy()
        row = {'offline_steps': step, 'updates': learner.updates, 'actor_updates': learner.actor_updates,
               'mean_drift_deg_s': float(delta.mean()), 'mae_from_bc_deg_s': float(np.abs(delta).mean()),
               'drift_quantiles': np.quantile(delta, [0, .1, .5, .9, 1]).tolist(),
               'speed_quantiles': np.quantile(speeds, [0, .1, .5, .9, 1]).tolist()}
        log.append(row)
        print(json.dumps(row), flush=True)
        if step in (100, 200, 300, 500) or step == args.steps:
            learner.save(root / f'step_{step:04}.pt', replay, observation_contract=contract,
                         progress={**progress, 'offline_sac_source': str(source.resolve()),
                                   'offline_sac_updates': prior_offline + step})
        (root / 'progress.json').write_text(json.dumps(log, indent=2), encoding='utf-8')
    if step < args.steps:
        learner.update(replay, update_actor=True)
