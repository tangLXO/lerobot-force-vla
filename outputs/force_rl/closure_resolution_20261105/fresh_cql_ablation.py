import json
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

import cql_core as core
from lerobot.force_rl.learner import SACConfig, SACLearner, _atomic_save, load_policy, save_policy
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation

@dataclass(frozen=True,kw_only=True)
class ExperimentalConfig(SACConfig):
    conservative_weight: float=5.

ROOT=core.ROOT
actor,norm,scale,contract=load_policy('outputs/force_rl/candidate_std3_actor1e6_20261105/best.pt')
old,replay,_,progress=SACLearner.load('outputs/force_teacher_tuning/11698e2eb1f1426fb14fe93a7a48cebf/run/rl/last.pt')
config=ExperimentalConfig(**{**asdict(old.config),'actor_lr':1e-7,'warmup_updates':3000,'conservative_weight':5.})
learners={}
for name,version in [('raw_cql',1),('normalized_cql',2)]:
    learner=core.Experiment(actor,norm,scale,config,old.reward_config,'cuda',_critic_version=version)
    learner.weight=config.conservative_weight
    learner.cql_rng=torch.Generator().manual_seed(config.seed)
    learners[name]=learner
del old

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
report={'labels_target_error':labels,'checks':[],'conservative_weight':5.,
        'note':'Fresh Critic and original BC mean; only RL updates, no new demos or BC retraining.'}
started=time.monotonic()
for step in range(15001):
    if step%1000==0:
        entry={'critic_steps':step,'actor_steps':max(0,step-3000),'elapsed_s':time.monotonic()-started,
               'variants':{name:measure(learner) for name,learner in learners.items()}}
        report['checks'].append(entry)
        (ROOT/'fresh_cql_ablation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(entry),flush=True)
        for name,learner in learners.items():
            save_policy(ROOT/f'fresh_{name}_{step}.pt',learner.actor,norm,scale,observation_contract=contract)
            path=ROOT/f'fresh_{name}_latest.pt'
            learner.save(path,replay,observation_contract=contract,
                         progress={**progress,'offline_diagnostic':True,'hardware_not_validated':True,
                                   'source':'original BC mean, no BC retraining','step':step})
            checkpoint=torch.load(path,map_location='cpu',weights_only=False)
            checkpoint['cql_rng']=learner.cql_rng.get_state()
            _atomic_save(path,checkpoint)
        assert all(torch.isfinite(p).all() for learner in learners.values()
                   for model in (learner.actor,learner.critic,learner.target) for p in model.parameters())
    if step<15000:
        selected=rng.choices(train,k=256)
        for learner in learners.values():
            learner._update_batch(selected)
