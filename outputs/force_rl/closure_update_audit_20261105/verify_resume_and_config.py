import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import SACLearner

ROOT = Path(__file__).parent
source = Path('outputs/force_teacher_tuning/11698e2eb1f1426fb14fe93a7a48cebf/run/rl/last.pt')
config = RLConfig.load(source.parent / 'config.json')
reviewed = replace(config, sac=replace(config.sac, utd=4))
assert reviewed.action == config.action
assert reviewed.reward == config.reward
assert reviewed.sac.actor_lr == config.sac.actor_lr == 1e-7
reviewed.save(ROOT / 'sac_utd4_config.json')
digest_before = hashlib.sha256(source.read_bytes()).hexdigest()
torch.set_num_threads(1)
learner, replay, contract, progress = SACLearner.load(source, 'cuda')
actor_before = copy.deepcopy(learner.actor.state_dict())
optimizer_before = copy.deepcopy(learner.actor_optimizer.state_dict())
changes = learner.resume_optimization(reviewed.sac)
assert changes == {'utd': {'before': 1, 'after': 4}}
for key, tensor in actor_before.items():
    torch.testing.assert_close(learner.actor.state_dict()[key], tensor, rtol=0, atol=0)
for key, values in optimizer_before['state'].items():
    for name, tensor in values.items():
        torch.testing.assert_close(learner.actor_optimizer.state_dict()['state'][key][name], tensor)
before = learner.updates, learner.actor_updates
temperature = learner.temperature
critic_only = learner.update(replay, update_actor=False)
assert learner.updates == before[0] + 4 and learner.actor_updates == before[1]
assert learner.temperature == temperature
for key, tensor in actor_before.items():
    torch.testing.assert_close(learner.actor.state_dict()[key], tensor, rtol=0, atol=0)
enabled = learner.update(replay, update_actor=True)
assert learner.updates == before[0] + 8 and learner.actor_updates == before[1] + 1
assert hashlib.sha256(source.read_bytes()).hexdigest() == digest_before
report = {'source': str(source.resolve()), 'source_sha256': digest_before, 'source_unchanged': True,
          'changes': changes, 'action': reviewed.document()['action'], 'reward_unchanged': True,
          'original_replay_rows': len(replay), 'original_updates': before[0],
          'original_actor_updates': before[1], 'critic_only': critic_only, 'actor_enabled': enabled,
          'actor_weights_and_optimizer_preserved_on_resume': True,
          'note': 'Offline verification only. No new deployment policy selected; existing biased weights were not reset.'}
(ROOT / 'resume_verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
