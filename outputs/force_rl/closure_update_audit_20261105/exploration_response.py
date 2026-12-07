import json
from pathlib import Path

import numpy as np
import torch

from lerobot.force_rl.learner import SACLearner, load_policy
from lerobot.force_rl.model import collate

torch.set_num_threads(1)
learner, replay, _, _ = SACLearner.load('outputs/force_teacher_tuning/fb6c7fdaa30e42b681eca8d322350a7e/run/rl/last.pt', 'cuda')
bc, norm, _, _ = load_policy('outputs/force_rl/candidate_std3_actor1e6_20261105/best.pt', 'cuda')
rows = replay._rows[2412:]
means = []
with torch.inference_mode():
    for start in range(0, len(rows), 128):
        batch = collate([r.observation for r in rows[start:start+128]], norm, 'cuda')
        means.extend((bc(batch) * 3000).tolist())
state = np.array([r.observation.state for r in rows])
force = state[:, 0] - state[:, 1]
noise = np.array([r.action * 3000 for r in rows]) - means
result = {'rows': len(rows), 'noise_std_deg_s': float(noise.std()), 'noise_mean_deg_s': float(noise.mean()), 'response': {}}
for name, mask in [('all', np.ones(len(rows), dtype=bool)), ('under', state[:, 1] > .5), ('over', state[:, 1] < -.5)]:
    entries = []
    for lag in [1, 2, 3, 4, 5]:
        indices = np.arange(len(rows)-lag)
        eligible = mask[:-lag] & (state[:-lag, 0] == state[lag:, 0])
        eligible &= np.array([rows[i+lag].action_ns - rows[i].action_ns < lag * 30_000_000 for i in indices])
        indices = indices[eligible]
        x = np.column_stack((np.ones(len(indices)), noise[indices], state[indices, 1], state[indices, 2], state[indices, 3]))
        y = force[indices+lag] - force[indices]
        coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
        residual = y - x @ coef
        variance = (residual @ residual) / (len(y) - x.shape[1])
        se = np.sqrt(variance * np.linalg.inv(x.T @ x)[1, 1])
        entries.append({'lag_ticks': lag, 'n': len(indices), 'dF_dspeed_N_per_deg_s': coef[1], 'standard_error': se})
    result['response'][name] = entries
Path(__file__).with_name('exploration_response.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2))
