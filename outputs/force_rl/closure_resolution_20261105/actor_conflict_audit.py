import copy
import json
import random

import numpy as np
import torch

import cql_core as core
from lerobot.force_rl.learner import SACLearner
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation

learner,replay,_,_=SACLearner.load(core.ROOT/'fresh_normalized_cql_latest.pt','cuda')
learner.critic.requires_grad_(False)
parameters=list(learner.actor.parameters())
train=replay._rows[:int(.75*len(replay))]
groups=[]
counts=[]
gradients=[]
rng=random.Random(42)
for target in [1.,3.,5.,7.,10.]:
    candidates=[row for row in train if abs(row.observation.state[0]-target)<1e-5]
    rows=rng.sample(candidates,64)
    batch=collate([row.observation for row in rows],learner.normalization,'cuda')
    action,logp=learner.actor.sample(batch,generator=torch.Generator().manual_seed(42))
    q=learner.critic(batch,action).min(0).values
    loss=(learner.log_temperature.detach().exp()*logp.double()-q).mean()
    gradient=torch.cat([value.detach().flatten().cpu() for value in torch.autograd.grad(loss,parameters)])
    gradients.append(gradient)
    counts.append(len(candidates))
    groups.append(batch)
weights=torch.tensor(counts,dtype=torch.float32)
weights/=weights.sum()
stack=torch.stack(gradients)
normal=(stack*weights[:,None]).sum(0)
projected=[]
for i,gradient in enumerate(gradients):
    updated=gradient.clone()
    others=list(range(len(gradients)))
    rng.shuffle(others)
    for j in others:
        if j!=i:
            peer=gradients[j]
            updated-=((updated@peer)/peer.square().sum().clamp_min(1e-12)).clamp_max(0)*peer
    projected.append(updated)
pcgrad=(torch.stack(projected)*weights[:,None]).sum(0)
matrix=(stack@stack.T)/(stack.norm(dim=1)[:,None]*stack.norm(dim=1)[None,:])
report={'targets':[1,3,5,7,10],'gradient_norms':stack.norm(dim=1).tolist(),
        'cosine':matrix.tolist(),'goal_directional_derivative_normal':(stack@normal).tolist(),
        'goal_directional_derivative_pcgrad':(stack@pcgrad).tolist()}
probe=[]
for target in [1.,3.,5.,7.,10.]:
    h=np.zeros((160,5),dtype=np.float32)
    h[:,:2]=target
    h[1:,2]=.0025
    h[:,3]=np.arange(159,-1,-1)*.0025
    h[:,4]=1.
    probe.append(Observation(h,np.array([target,0,0,0,.02,1,1,.3975,1,0],dtype=np.float32)))
batch=collate(probe,learner.normalization,'cuda')
initial=copy.deepcopy(learner.actor.state_dict())
optim=copy.deepcopy(learner.actor_optimizer.state_dict())
with torch.no_grad():
    report['before_speeds']=(learner.actor(batch)*3000).tolist()
for name,gradient in [('normal',normal),('pcgrad',pcgrad)]:
    learner.actor.load_state_dict(initial)
    learner.actor_optimizer.load_state_dict(copy.deepcopy(optim))
    offset=0
    for parameter in parameters:
        parameter.grad=gradient[offset:offset+parameter.numel()].view_as(parameter).to('cuda')
        offset+=parameter.numel()
    torch.nn.utils.clip_grad_norm_(parameters,learner.config.grad_clip)
    learner.actor_optimizer.step()
    with torch.no_grad():
        report[name+'_after_speeds']=(learner.actor(batch)*3000).tolist()
(core.ROOT/'actor_conflict_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report),flush=True)
