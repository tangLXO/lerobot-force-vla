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
train=replay._rows[:int(.75*len(replay))]
rng=random.Random(42)
calibration=collate([row.observation for row in rng.sample(train,256)],learner.normalization,'cuda')
holdout=collate([row.observation for row in rng.sample(replay._rows[int(.75*len(replay))+25:],256)],learner.normalization,'cuda')
with torch.no_grad():
    original_output=learner.actor(holdout)
    features=learner.actor.fusion(learner.actor.encoder(calibration)).double().cpu()
    center=features.mean(0)
    centered=features-center
    covariance=centered.T@centered/len(features)
    eigenvalues,vectors=torch.linalg.eigh(covariance)
    scales=eigenvalues.clamp_min(0).sqrt()
    scales=torch.where(scales>=1e-5,scales,torch.ones_like(scales))
    root=(vectors*scales)@vectors.T
    inverse=(vectors/scales)@vectors.T
    weight=learner.actor.mean.weight.detach().double().cpu()
    learner.actor.mean.double()
    learner.actor.mean.weight.copy_((weight@root).to('cuda'))
    learner.actor.mean.bias.add_((weight@center).to('cuda'))
center,inverse=center.to('cuda'),inverse.to('cuda')
def normalized(module,args):
    return (((args[0].double()-center)@inverse),)
learner.actor.mean.register_forward_pre_hook(normalized)
learner.actor.mean.register_forward_hook(lambda module,args,result: result.float())
for parameter in learner.actor.mean.parameters():
    learner.actor_optimizer.state.pop(parameter,None)
with torch.no_grad():
    output_error=((learner.actor(holdout)-original_output)*3000).abs().max().item()

parameters=list(learner.actor.parameters())
gradients=[]
counts=[]
for target in [1.,3.,5.,7.,10.]:
    candidates=[row for row in train if abs(row.observation.state[0]-target)<1e-5]
    batch=collate([row.observation for row in rng.sample(candidates,64)],learner.normalization,'cuda')
    action,logp=learner.actor.sample(batch,generator=torch.Generator().manual_seed(42))
    q=learner.critic(batch,action).min(0).values
    loss=(learner.log_temperature.detach().exp()*logp.double()-q).mean()
    gradients.append(torch.cat([value.detach().flatten().cpu() for value in torch.autograd.grad(loss,parameters)]))
    counts.append(len(candidates))
stack=torch.stack(gradients)
weights=torch.tensor(counts,dtype=torch.float32);weights/=weights.sum()
gradient=(stack*weights[:,None]).sum(0)
matrix=(stack@stack.T)/(stack.norm(dim=1)[:,None]*stack.norm(dim=1)[None,:])
report={'physical_output_max_change_deg_s':output_error,'retained_covariance_modes':int((eigenvalues>=1e-10).sum()),
        'targets':[1,3,5,7,10],'gradient_cosine':matrix.tolist(),
        'goal_directional_derivative':(stack@gradient).tolist()}
probe=[]
for target in [1.,3.,5.,7.,10.]:
    h=np.zeros((160,5),dtype=np.float32);h[:,:2]=target;h[1:,2]=.0025
    h[:,3]=np.arange(159,-1,-1)*.0025;h[:,4]=1.
    probe.append(Observation(h,np.array([target,0,0,0,.02,1,1,.3975,1,0],dtype=np.float32)))
batch=collate(probe,learner.normalization,'cuda')
with torch.no_grad(): report['before_speeds']=(learner.actor(batch)*3000).tolist()
offset=0
for parameter in parameters:
    parameter.grad=gradient[offset:offset+parameter.numel()].view_as(parameter).to(device='cuda',dtype=parameter.dtype)
    offset+=parameter.numel()
torch.nn.utils.clip_grad_norm_(parameters,learner.config.grad_clip)
learner.actor_optimizer.step()
with torch.no_grad(): report['after_speeds']=(learner.actor(batch)*3000).tolist()
(core.ROOT/'actor_whitening_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report),flush=True)
