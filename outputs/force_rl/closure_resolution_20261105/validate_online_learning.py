import copy
import argparse
import json
import math
import random
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import cql_core as core
from lerobot.force_control.types import ForceObservation
from lerobot.force_rl.learner import SACLearner, save_policy
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation
from lerobot.force_rl.replay import Transition
from lerobot.force_rl.reward import RewardTracker

ROOT=core.ROOT
parser=argparse.ArgumentParser()
parser.add_argument('--utd',type=int,default=1)
parser.add_argument('--steps',type=int,default=10000)
parser.add_argument('--name',default='online_learning_validation')
parser.add_argument('--whiten-actor',action='store_true')
args=parser.parse_args()
source=ROOT/'fresh_normalized_cql_latest.pt'
learner,replay,contract,progress=core.Experiment.load(source,'cuda')
learner.resume_optimization(replace(learner.config,utd=args.utd))
learner.weight=learner.config.conservative_weight
learner.cql_rng=learner._cql_rng
train=replay._rows[:int(.75*len(replay))]
if args.whiten_actor:
    calibration=collate([row.observation for row in random.Random(42).sample(train,256)],learner.normalization,'cuda')
    with torch.no_grad():
        before=learner.actor(calibration)
        learner.actor.normalize_mean_features(calibration)
        change=((learner.actor(calibration)-before)*3000).abs().max().item()
    for parameter in learner.actor.mean.parameters():
        learner.actor_optimizer.state.pop(parameter,None)
    (ROOT/f'{args.name}_coordinate_change.json').write_text(json.dumps({'output_max_change_deg_s':change,
        'head_optimizer_reinitialized':True,'note':'Offline existing-actor coordinate migration; original checkpoint unchanged.'}),encoding='utf-8')
reference=copy.deepcopy(learner)
reference.__class__=SACLearner
fast=copy.deepcopy(learner)
for item in (reference,fast):
    for network in (item.actor,item.critic,item.target):
        network.encoder.history.flatten_parameters()
rows=random.Random(17).choices(train,k=256)
for _ in range(3):
    reference._update_batch(rows)
    fast._update_batch(rows)
for attribute in ['actor','critic','target']:
    for key,value in getattr(reference,attribute).state_dict().items():
        torch.testing.assert_close(value,getattr(fast,attribute).state_dict()[key],rtol=0,atol=0)
torch.testing.assert_close(reference.log_temperature,fast.log_temperature,rtol=0,atol=0)
assert torch.equal(reference._torch_rng.get_state(),fast._torch_rng.get_state())
assert torch.equal(reference._cql_rng.get_state(),fast._cql_rng.get_state())
(ROOT/'cql_step_equivalence.json').write_text(json.dumps({'exact_weights_both_rng':True,'steps':3}),encoding='utf-8')
del reference,fast
torch.cuda.empty_cache()

model=json.loads((ROOT/'plant_identification.json').read_text(encoding='utf-8'))
coeff=np.array(model['force_polynomial'])
q0=model['reference_q_deg']
alpha=1-(1-model['alpha_20ms'])**(1/8)
q_start=q0+next(r.real for r in np.roots([coeff[3],coeff[2],coeff[1],coeff[0]-5]) if abs(r.imag)<1e-6)
def force_at(q):
    return max(0.,float(np.polynomial.polynomial.polyval(q-q0,coeff)))

def observation(target,age):
    h=np.zeros((160,5),dtype=np.float32)
    h[:,:2]=np.asarray(history)
    h[1:,2]=.0025
    h[:,3]=np.arange(159,-1,-1)*.0025
    h[:,4]=1.
    force=float(h[-1,:2].mean())
    return Observation(h,np.array([target,target-force,q_ref-q,previous,.02,age,1.,.3975,1.,0.],dtype=np.float32))

def validate(actor):
    global q,q_ref,previous,history
    q=q_ref=q_start
    previous=0.
    history=deque([(5.,5.)]*160,maxlen=160)
    result=[]
    failed=None
    low_count=0
    with torch.no_grad():
        for segment,target in enumerate([1.,3.,5.,7.,10.]*3):
            forces=[]
            for tick in range(100):
                obs=observation(target,tick*.02)
                speed=learner.action_scale.denormalize(actor(collate([obs],learner.normalization,'cuda')).item())
                q_ref+=speed*.02
                previous=speed
                for _ in range(8):
                    q+=alpha*(q_ref-q)
                    force=force_at(q)
                    history.append((force,force))
                forces.append(force)
                low_count=low_count+1 if force<.1 else 0
                if low_count>=8 or force>=14.709975 or not -270<=q_ref<=0:
                    failed={'segment':segment,'force':force,'q_ref':q_ref}
                    break
            result.append({'target':target,'steady_force':float(np.mean(forces[-25:]))})
            if failed:
                break
    return {'failure':failed,'steady_MAE':float(np.mean([abs(v['target']-v['steady_force']) for v in result])),
            'last_cycle':result[-5:]}

# Only this isolated validation process creates virtual experience. It never connects hardware.
rng=random.Random(987)
noise=np.random.default_rng(123)
reward=RewardTracker(learner.reward_config)
checks=[]
faults=[]
targets=[1.,3.,5.,7.,10.]
training_q=training_ref=q_start
training_previous=0.
training_history=deque([(5.,5.)]*160,maxlen=160)
current_episode=0
training_low_count=0
start=time.monotonic()
for step in range(args.steps+1):
    if step%1000==0:
        outcome=validate(learner.actor)
        checks.append({'simulated_steps':step,'actor_updates':learner.actor_updates,
                       'elapsed_s':time.monotonic()-start,'validation':outcome})
        (ROOT/f'{args.name}.json').write_text(json.dumps({'checks':checks,'faults':faults,'utd':args.utd,
          'note':'Identified one-bottle simulation with 0.03 N independent channel noise; validation only, no hardware proof.'},indent=2),encoding='utf-8')
        save_policy(ROOT/f'SIMONLY_{args.name}_policy_{step}.pt',learner.actor,learner.normalization,learner.action_scale,
                    observation_contract={**contract,'simulation_only':True})
        checkpoint_path=ROOT/f'SIMONLY_{args.name}_latest.pt'
        learner.save(checkpoint_path,replay,observation_contract={**contract,'simulation_only':True},
                     progress={'simulation_only':True,'simulated_steps':step,'real_source_rows':20023,
                               'train_original_rows':int(.75*20023)})
        torch.save({'learner_checkpoint':str(checkpoint_path),'next_step':step,
                    'q':training_q,'q_ref':training_ref,'previous':training_previous,
                    'history':list(training_history),'reward':reward,'training_low_count':training_low_count,
                    'current_episode':current_episode,'rng':rng.getstate(),'noise':noise.bit_generator.state},
                    ROOT/f'SIMONLY_{args.name}_state.pt')
        print(json.dumps(checks[-1]),flush=True)
    if step==args.steps:
        break
    q,q_ref,previous,history=training_q,training_ref,training_previous,training_history
    tick=step%100
    target=targets[(step//100)%5]
    now=1_000_000_000+step*20_000_000
    if tick==0 or current_episode:
        current_force=float(sum(history[-1])/2)
        direction=int(target>current_force)-int(target<current_force)
        reward.start_segment(target,now,direction)
        current_episode=0
    obs=observation(target,tick*.02)
    generator=torch.Generator().manual_seed(learner.config.seed+step)
    with torch.no_grad():
        action,_=learner.actor.sample(collate([obs],learner.normalization,'cuda'),generator=generator)
    a=action.item()
    speed=learner.action_scale.denormalize(a)
    old_previous=previous
    q_ref+=speed*.02
    fault='original_position_range' if not -270<=q_ref<=0 else None
    points=[ForceObservation(*history[-1],now,now,step*8)]
    if not fault:
        for sub in range(8):
            q+=alpha*(q_ref-q)
            true_force=force_at(q)
            channels=tuple(true_force+noise.normal(0,.03,size=2))
            history.append(channels)
            stamp=now+(sub+1)*2_500_000
            points.append(ForceObservation(*channels,stamp,stamp,step*8+sub+1))
        if max(history[-1])>=14.709975:
            fault='original_force_limit'
        training_low_count=training_low_count+1 if sum(history[-1])/2<.1 else 0
        if not fault and training_low_count>=8:
            fault='original_contact_loss'
    previous=speed
    following=observation(targets[((step+1)//100)%5],((step+1)%100)*.02) if not fault else None
    end=now if fault=='original_position_range' else now+20_000_000
    score=reward.score(now,end,points,applied_action=None if fault=='original_position_range' else a,
      previous_action=learner.action_scale.normalize(old_previous),safety_intervened=False,
      fault_reason=fault,fault_timestamp_ns=end if fault else None,observation_available=following is not None)
    assert score.reward is not None
    row=Transition(observation=obs,action=a,reward=score.reward,next_observation=following,
                   object_id='SIMULATION_ONLY',reward_version=learner.reward_version,
                   terminated=bool(fault),fault_kind=fault,submitted_speed_deg_s=None if fault=='original_position_range' else speed)
    train.append(row)
    replay.append(row)
    for update in range(args.utd):
        learner._update_batch(rng.choices(train,k=256),update_actor=update==args.utd-1)
    if fault:
        faults.append({'step':step,'fault':fault,'reward':score.reward})
        q=q_ref=q_start
        previous=0.
        history=deque([(5.,5.)]*160,maxlen=160)
        reward.reset_episode()
        training_low_count=0
        current_episode=1
    training_q,training_ref,training_previous,training_history=q,q_ref,previous,history
