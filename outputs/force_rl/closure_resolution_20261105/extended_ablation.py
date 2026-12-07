import copy
import json
import random
import time
import types
from dataclasses import replace

import numpy as np
import torch

import cql_core as core
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation

original_many_q = core.many_q
def scaled_many_q(network, batch, actions):
    return original_many_q(network, batch, actions * getattr(network, 'diagnostic_gain', 1.))
core.many_q = scaled_many_q

def forward_scaled(self, batch, action):
    inputs = torch.cat((self.encoder(batch), (action * self.diagnostic_gain).unsqueeze(-1)), -1)
    return torch.stack([head(inputs).squeeze(-1) for head in self.heads])

learners = {}
for name, weight, gain in [('sac', 0., 1.), ('cql', 5., 1.), ('cql_gain50', 5., 50.)]:
    learner, replay, contract, progress = core.Experiment.load(core.ROOT/f'ablation_weight_{weight}.pt', 'cuda')
    learner.weight = weight
    learner.cql_rng = torch.Generator().manual_seed(2345)
    if gain != 1.:
        for network in (learner.critic, learner.target):
            network.diagnostic_gain = gain
            network.forward = types.MethodType(forward_scaled, network)
            with torch.no_grad():
                for head in network.heads:
                    parameter = head[0][0].weight
                    parameter[:, -1] /= gain
                    if network is learner.critic:
                        state = learner.critic_optimizer.state[parameter]
                        state['exp_avg'][:, -1] *= gain
                        state['exp_avg_sq'][:, -1] *= gain**2
    learners[name] = learner

train = replay._rows[:int(.75 * len(replay))]
validation = replay._rows[int(.75 * len(replay))+25:]
probe, labels = [], []
for target in [1., 3., 5., 7., 10.]:
    for error in [-1., 0., 1.]:
        force = target-error
        if force <= 0:
            continue
        h = np.zeros((160,5),dtype=np.float32)
        h[:,:2] = force
        h[1:,2] = .0025
        h[:,3] = np.arange(159,-1,-1)*.0025
        h[:,4] = 1.
        probe.append(Observation(h,np.array([target,error,0,0,.02,1,1,.3975,1,0],dtype=np.float32)))
        labels.append([target,error])
batch = collate(probe,learner.normalization,'cuda')
def measure(learner):
    with torch.no_grad():
        return {'actor_updates':learner.actor_updates,'speeds':(learner.actor(batch)*3000).tolist()}

rng=random.Random(456)
report={'labels_target_error':labels,'checks':[]}
start=time.monotonic()
for step in range(15001):
    if step % 1000 == 0:
        entry={'extra_steps':step,'elapsed_s':time.monotonic()-start,
               'variants':{name:measure(learner) for name,learner in learners.items()}}
        report['checks'].append(entry)
        (core.ROOT/'extended_ablation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(entry),flush=True)
    if step % 5000 == 0 and step:
        for name,learner in learners.items():
            # Undo only the diagnostic input reparameterization in the serialized Q networks.
            gain=getattr(learner.critic,'diagnostic_gain',1.)
            if gain!=1.:
                with torch.no_grad():
                    for network in (learner.critic,learner.target):
                        for head in network.heads:
                            head[0][0].weight[:,-1] *= gain
            learner.save(core.ROOT/f'extended_{name}_{step}.pt',replay,observation_contract=contract,
                         progress={**progress,'diagnostic_cql_weight':learner.weight,
                                   'diagnostic_gain':gain,'hardware_not_validated':True})
            if gain!=1.:
                with torch.no_grad():
                    for network in (learner.critic,learner.target):
                        for head in network.heads:
                            head[0][0].weight[:,-1] /= gain
    if step < 15000:
        selected=rng.choices(train,k=256)
        for learner in learners.values():
            learner._update_batch(selected)
