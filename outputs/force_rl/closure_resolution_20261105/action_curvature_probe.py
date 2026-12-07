import copy
import json
from pathlib import Path

import torch
from torch import nn

from lerobot.force_rl.learner import SACLearner
from lerobot.force_rl.model import collate

torch.set_num_threads(1)
root=Path(__file__).parent
learner,replay,_,_=SACLearner.load(root/'ablation_weight_5.0.pt','cuda')
observation=replay._rows[0].observation
with torch.no_grad():
    feature=learner.critic.encoder(collate([observation],learner.normalization,'cuda')).detach()
heads={gain:copy.deepcopy(learner.critic.heads) for gain in [1.,50.,1000.]}
optimizers={gain:torch.optim.Adam(head.parameters(),lr=3e-4) for gain,head in heads.items()}
with torch.no_grad():
    for gain,head in heads.items():
        for q in head:
            q[0][0].weight[:,-1]/=gain

def values(head,gain,speeds):
    x=torch.cat((feature.expand(len(speeds),-1),speeds[:,None]*gain/3000),-1)
    return torch.stack([q(x).squeeze(-1) for q in head])

generator=torch.Generator().manual_seed(42)
grid=torch.linspace(-6,18,241,device='cuda')
checks=[]
for step in range(4001):
    if step%500==0:
        variants={}
        for gain,head in heads.items():
            with torch.no_grad():
                q=values(head,gain,grid).min(0).values
                fit=((q+.5*((grid+3)/3)**2).square().mean()).item()
                optimum=grid[q.argmax()].item()
            speed=torch.tensor([6.],device='cuda',requires_grad=True)
            gradient=torch.autograd.grad(values(head,gain,speed).min(0).values.sum(),speed)[0].item()
            variants[gain]={'argmax_speed':optimum,'gradient_at_6':gradient,'heldout_MSE':fit}
        checks.append({'updates':step,'variants':variants})
        (root/'action_curvature_probe.json').write_text(json.dumps({'true_optimum':-3.,'checks':checks},indent=2),encoding='utf-8')
        print(json.dumps(checks[-1]),flush=True)
    if step<4000:
        speeds=(6+3*torch.randn(256,generator=generator)).to('cuda')
        target=(-.5*((speeds+3)/3)**2).clamp_min(-20)
        for gain,head in heads.items():
            loss=(values(head,gain,speeds)-target).square().mean()
            optimizers[gain].zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(),1.)
            optimizers[gain].step()
