import copy
import json
import random
import time
from dataclasses import replace

import numpy as np
import torch
from torch import nn

import cql_core as core
from lerobot.force_rl.learner import SACLearner, load_policy, save_policy
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation

ROOT=core.ROOT
actor,norm,scale,contract=load_policy('outputs/force_rl/candidate_std3_actor1e6_20261105/best.pt')
old,replay,_,progress=SACLearner.load('outputs/force_teacher_tuning/11698e2eb1f1426fb14fe93a7a48cebf/run/rl/last.pt')
config=replace(old.config,actor_lr=1e-7,warmup_updates=3000)
learners={}
for name,version in [('baseline',1),('layer_norm_only',1),('normalized',2)]:
    learner=core.Experiment(actor,norm,scale,config,old.reward_config,'cuda',_critic_version=version)
    learner.weight=0.
    if name=='layer_norm_only':
        for network in (learner.critic,learner.target):
            for head in network.heads:
                layers=[]
                for module in head[0]:
                    layers.append(module)
                    if isinstance(module,nn.Linear):
                        layers.append(nn.LayerNorm(module.out_features).to('cuda'))
                head[0]=nn.Sequential(*layers)
        learner.target.requires_grad_(False)
        learner.critic_optimizer=torch.optim.Adam(learner.critic.parameters(),lr=config.critic_lr)
    learners[name]=learner
del old

# Check that avoiding per-step display scalars preserves every learning tensor.
reference=copy.deepcopy(learners['normalized'])
reference.__class__=SACLearner
probe_rows=random.Random(17).choices(replay._rows,k=256)
reference.updates=3000
fast=copy.deepcopy(learners['normalized'])
fast.updates=3000
for _ in range(3):
    reference._update_batch(probe_rows)
    fast._update_batch(probe_rows)
for attribute in ['actor','critic','target']:
    for key,value in getattr(reference,attribute).state_dict().items():
        torch.testing.assert_close(value,getattr(fast,attribute).state_dict()[key],rtol=0,atol=0)
torch.testing.assert_close(reference.log_temperature,fast.log_temperature,rtol=0,atol=0)
assert reference._backup_count==fast._backup_count and reference._clip_count==fast._clip_count
assert torch.equal(reference._torch_rng.get_state(),fast._torch_rng.get_state())
(ROOT/'fast_step_equivalence.json').write_text(json.dumps({'exact_weights_rng_counters':True,'steps':3}),encoding='utf-8')
del reference,fast
torch.cuda.empty_cache()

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
batch=collate(probe,norm,'cuda')
def measure(learner):
    with torch.no_grad():
        action=learner.actor(batch)
        q=learner.critic(batch,action)
        return {'actor_updates':learner.actor_updates,'speeds':(action*3000).tolist(),
                'q_min':q.min().item(),'q_max':q.max().item()}
rng=random.Random(456)
report={'labels_target_error':labels,'checks':[],'fast_step_equivalence':True}
started=time.monotonic()
for step in range(15001):
    if step%1000==0:
        entry={'critic_steps':step,'actor_steps':max(0,step-3000),'elapsed_s':time.monotonic()-started,
               'variants':{name:measure(learner) for name,learner in learners.items()}}
        report['checks'].append(entry)
        (ROOT/'fast_layer_norm_ablation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(entry),flush=True)
        for name,learner in learners.items():
            save_policy(ROOT/f'fast_{name}_{step}.pt',learner.actor,norm,scale,observation_contract=contract)
            if name!='layer_norm_only':
                learner.save(ROOT/f'fast_{name}_latest.pt',replay,observation_contract=contract,
                             progress={**progress,'offline_diagnostic':True,'hardware_not_validated':True,
                                       'source':'original BC mean, no BC retraining','step':step})
        assert all(torch.isfinite(p).all() for learner in learners.values()
                   for model in (learner.actor,learner.critic,learner.target) for p in model.parameters())
    if step<15000:
        selected=rng.choices(train,k=256)
        for learner in learners.values():
            learner._update_batch(selected)
