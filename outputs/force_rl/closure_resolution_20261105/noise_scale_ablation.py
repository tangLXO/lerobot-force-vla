import json
import random
import time
import types
from dataclasses import replace

import numpy as np
import torch

import cql_core as core
from lerobot.force_rl.learner import save_policy
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation

original_many_q=core.many_q
def many_q(network,batch,actions):
    return original_many_q(network,batch,actions*1000)
core.many_q=many_q
def forward(self,batch,action):
    inputs=torch.cat((self.encoder(batch),(action*1000).unsqueeze(-1)),-1)
    return torch.stack([head(inputs).squeeze(-1) for head in self.heads])

learners={}
for weight in [0.,5.]:
    learner,replay,contract,progress=core.Experiment.load(core.ROOT/f'ablation_weight_{weight}.pt','cuda')
    learner.weight=weight
    learner.cql_rng=torch.Generator().manual_seed(2345)
    for network in (learner.critic,learner.target):
        network.forward=types.MethodType(forward,network)
        with torch.no_grad():
            for head in network.heads:
                parameter=head[0][0].weight
                parameter[:,-1]/=1000
                if network is learner.critic:
                    state=learner.critic_optimizer.state[parameter]
                    state['exp_avg'][:,-1]*=1000
                    state['exp_avg_sq'][:,-1]*=1000**2
    learners[str(weight)]=learner

train=replay._rows[:int(.75*len(replay))]
probe=[]
labels=[]
for target in [1.,3.,5.,7.,10.]:
    for error in [-1.,0.,1.]:
        if target-error<=0:
            continue
        h=np.zeros((160,5),dtype=np.float32)
        h[:,:2]=target-error
        h[1:,2]=.0025
        h[:,3]=np.arange(159,-1,-1)*.0025
        h[:,4]=1.
        probe.append(Observation(h,np.array([target,error,0,0,.02,1,1,.3975,1,0],dtype=np.float32)))
        labels.append([target,error])
batch=collate(probe,learner.normalization,'cuda')
def measure(learner):
    with torch.no_grad():
        return {'actor_updates':learner.actor_updates,'speeds':(learner.actor(batch)*3000).tolist()}

rng=random.Random(456)
report={'labels_target_error':labels,'checks':[]}
started=time.monotonic()
for step in range(12001):
    if step%1000==0:
        entry={'extra_steps':step,'actor_steps':max(0,step-2000),'elapsed_s':time.monotonic()-started,
               'variants':{name:measure(learner) for name,learner in learners.items()}}
        report['checks'].append(entry)
        (core.ROOT/'noise_scale_ablation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(entry),flush=True)
        for name,learner in learners.items():
            save_policy(core.ROOT/f'noise_scale_weight_{name}_{step}.pt',learner.actor,
                        learner.normalization,learner.action_scale,observation_contract=contract)
    if step<12000:
        selected=rng.choices(train,k=256)
        for learner in learners.values():
            learner._update_batch(selected,update_actor=step>=2000)
