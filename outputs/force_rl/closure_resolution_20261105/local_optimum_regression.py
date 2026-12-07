import json
from pathlib import Path

import torch
from torch import nn

torch.set_num_threads(1)
torch.manual_seed(42)
features=torch.randn(1,12)
def network(normalized):
    torch.manual_seed(42)
    return nn.Sequential(nn.Linear(13,32),
        *( [nn.LayerNorm(32)] if normalized else []),nn.SiLU(),nn.Linear(32,32),
        *( [nn.LayerNorm(32)] if normalized else []),nn.SiLU(),nn.Linear(32,1))
models={name:network(normalized) for name,normalized in [('legacy',False),('normalized',True)]}
with torch.no_grad():
    models['normalized'][0].weight[:,-1] *= .001
optimizers={name:torch.optim.Adam(model.parameters(),lr=3e-4) for name,model in models.items()}
def q_values(name,speeds):
    gain=1000 if name=='normalized' else 1
    inputs=torch.cat((features.expand(len(speeds),-1),speeds[:,None]*gain/3000),-1)
    return models[name](inputs).squeeze(-1)
generator=torch.Generator().manual_seed(123)
for step in range(2500):
    speeds=torch.randn(128,generator=generator)*3
    target=-.5*((speeds+3)/3)**2
    for name in models:
        loss=(q_values(name,speeds)-target).square().mean()
        optimizers[name].zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(models[name].parameters(),1.)
        optimizers[name].step()
results={}
for name,model in models.items():
    model.requires_grad_(False)
    mean=nn.Parameter(torch.tensor(0.))
    optimizer=torch.optim.Adam([mean],lr=1e-5)
    trajectory=[]
    for step in range(2001):
        if step%200==0:
            trajectory.append({'updates':step,'speed_deg_s':(mean.tanh()*3000).item()})
        if step<2000:
            noise=torch.randn(128,generator=generator)*.001
            action=(mean+noise).tanh()*3000
            loss=-q_values(name,action).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    grid=torch.linspace(-9,9,361)
    with torch.no_grad():
        q=q_values(name,grid)
        optimum=grid[q.argmax()].item()
    results[name]={'q_argmax_speed':optimum,'actor_speed_trajectory':trajectory}
Path(__file__).with_suffix('.json').write_text(json.dumps({'true_optimum_deg_s':-3.,'physical_bounds':[-3000,3000],'results':results},indent=2),encoding='utf-8')
print(json.dumps(results),flush=True)
