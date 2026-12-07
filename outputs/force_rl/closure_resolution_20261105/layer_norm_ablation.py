import copy
import json
import random
import time
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from lerobot.force_rl.learner import SACLearner, load_policy, save_policy
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation

from pathlib import Path
ROOT=Path(__file__).parent
torch.set_num_threads(1)
source='outputs/force_rl/candidate_std3_actor1e6_20261105/best.pt'
actor,norm,scale,contract=load_policy(source)
old,replay,_,progress=SACLearner.load('outputs/force_teacher_tuning/11698e2eb1f1426fb14fe93a7a48cebf/run/rl/last.pt')
config=replace(old.config,actor_lr=1e-7,warmup_updates=3000)
base=SACLearner(actor,norm,scale,config,old.reward_config,'cuda',_critic_version=1)
learners={}
for name,layer_norm,gain in [('baseline',False,1.),('layer_norm',True,1.),('layer_norm_noise_scale',True,1000.)]:
    learner=copy.deepcopy(base)
    if layer_norm:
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
    if gain!=1.:
        # Add a fixed action feature transform without altering physical actions.
        for network in (learner.critic,learner.target):
            with torch.no_grad():
                for head in network.heads:
                    head[0][0].weight[:,-1]/=gain
            def scale_action(module,args):
                return args[0],args[1]*1000
            network.register_forward_pre_hook(scale_action)
    for network in (learner.actor,learner.critic,learner.target):
        network.encoder.history.flatten_parameters()
    learners[name]=learner
del base,old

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
        return {'actor_updates':learner.actor_updates,'speeds':(learner.actor(batch)*3000).tolist()}

rng=random.Random(456)
report={'labels_target_error':labels,'checks':[]}
started=time.monotonic()
for step in range(15001):
    if step%1000==0:
        entry={'critic_steps':step,'actor_steps':max(0,step-3000),'elapsed_s':time.monotonic()-started,
               'variants':{name:measure(learner) for name,learner in learners.items()}}
        report['checks'].append(entry)
        (ROOT/'layer_norm_ablation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(entry),flush=True)
        for name,learner in learners.items():
            save_policy(ROOT/f'layernorm_{name}_{step}.pt',learner.actor,norm,scale,observation_contract=contract)
    if step<15000:
        selected=rng.choices(train,k=256)
        for learner in learners.values():
            learner._update_batch(selected)
