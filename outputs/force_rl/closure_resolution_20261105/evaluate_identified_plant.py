import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
import torch

from lerobot.force_rl.learner import load_policy
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation

ROOT=Path(__file__).parent
parser=argparse.ArgumentParser()
parser.add_argument('checkpoints',nargs='+')
parser.add_argument('--output',required=True)
parser.add_argument('--cycles',type=int,default=5)
parser.add_argument('--device',default='cuda')
args=parser.parse_args()
torch.set_num_threads(1)
model=json.loads((ROOT/'plant_identification.json').read_text(encoding='utf-8'))
coeff=np.array(model['force_polynomial'])
q0=model['reference_q_deg']
dt=.02
alpha_sub=1-(1-model['alpha_20ms'])**(1/8)
def force_at(q):
    return max(0.,float(np.polynomial.polynomial.polyval(q-q0,coeff)))
q_start=q0+next(r.real for r in np.roots([coeff[3],coeff[2],coeff[1],coeff[0]-5]) if abs(r.imag)<1e-6)
results={}
for path in args.checkpoints:
    actor,norm,scale,_=load_policy(path,args.device)
    q=q_ref=q_start
    previous=0.
    history=deque([5.]*160,maxlen=160)
    segments=[]
    failed=None
    low_count=0
    with torch.inference_mode():
        for segment,target in enumerate([1.,3.,5.,7.,10.]*args.cycles):
            values=[]
            for tick in range(100):
                current=history[-1]
                h=np.zeros((160,5),dtype=np.float32)
                h[:,:2]=np.array(history)[:,None]
                h[1:,2]=.0025
                h[:,3]=np.arange(159,-1,-1)*.0025
                h[:,4]=1.
                s=np.array([target,target-current,q_ref-q,previous,dt,tick*dt,1.,.3975,1.,0.],dtype=np.float32)
                observation=Observation(h,s)
                a=actor(collate([observation],norm,args.device)).item()
                speed=scale.denormalize(a)
                q_ref += speed*dt
                # Same pre-existing physical software range; no new action clipping.
                if not -270<=q_ref<=0:
                    failed='original_position_range'
                    break
                previous=speed
                for _ in range(8):
                    q+=alpha_sub*(q_ref-q)
                    history.append(force_at(q))
                values.append(history[-1])
                low_count=low_count+1 if history[-1]<.1 else 0
                if history[-1]>=14.709975 or low_count>=8:
                    failed='original_force_limit' if history[-1]>=14.709975 else 'original_contact_loss'
                    break
            segments.append({'segment':segment,'cycle':segment//5,'target':target,
                             'steady_force':float(np.mean(values[-25:])) if values else None,
                             'max_force':max(values) if values else None,
                             'final_speed':previous})
            if failed:
                break
    errors=[abs(s['steady_force']-s['target']) for s in segments if s['steady_force'] is not None]
    result={'failure':failed,'segments':segments,'steady_MAE':float(np.mean(errors)),
            'peak_force':max(s['max_force'] or 0 for s in segments),'cycles_requested':args.cycles,
            'note':'Identified one-bottle approximation; offline diagnostic, not independent hardware acceptance.'}
    results[str(path)]=result
    Path(args.output).write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps({'checkpoint':path,'failure':failed,'steady_MAE':result['steady_MAE'],
                      'peak_force':result['peak_force'],'final_cycle':segments[-5:]}),flush=True)
