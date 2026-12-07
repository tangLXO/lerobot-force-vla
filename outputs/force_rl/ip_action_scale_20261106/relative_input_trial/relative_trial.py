"""Offline-only relative-force input trial; artifacts deliberately use a nondeployment schema."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.data import prepare_data
from lerobot.force_rl.learner import train_bc, save_bc, load_policy
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
import paired_replay as peer

BASE=peer.REPO / 'outputs/force_rl/ip20_policy400_20261106/bc'
CK=OUT/'OFFLINE_ONLY_relative_bc.pt'
CONTRACT={'schema':'experimental_relative_force_native_v1','source':'offline_representation_trial',
          'features':'valid left/right force minus current target; state target fixed at 0. error and other channels unchanged.'}
ORIGINAL_OBSERVATION=peer.observation

def relative(obs):
    if obs is None:
        return None
    history=obs.history.copy()
    state=obs.state.copy()
    valid=history[:,-1] == 1
    history[valid,:2] -= state[0]
    state[0]=0.0
    return Observation(history=history,state=state)

def relative_sim_observation(*args):
    return relative(ORIGINAL_OBSERVATION(*args))

def write_json(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
    tmp.replace(path)

def prepare():
    cfg=RLConfig.load(BASE/'config.json')
    report=json.loads((BASE/'data_report.json').read_bytes())
    roots=list(dict.fromkeys(ep['root'] for ep in report['episodes']))
    prepared=prepare_data(roots,observation_config=cfg.observation,action_scale=cfg.action)
    assert [ep['episode_uid'] for ep in prepared.report['episodes']]==[ep['episode_uid'] for ep in report['episodes']]
    rows=[replace(t,observation=relative(t.observation)) for t in prepared.train]
    print('Training',len(rows),'ticks,',sum(x.speed_deg_s is not None for x in rows),'labels',flush=True)
    fit=train_bc(rows,[],action_scale=cfg.action,model_config=cfg.model,config=cfg.bc,device='cuda',
                 progress=lambda row:print(row,flush=True) if row['epoch']%10==0 else None)
    save_bc(CK,fit,cfg.action,observation_contract=CONTRACT)
    write_json(OUT/'bc_training.json',{'checkpoint':CK.name,'schema':CONTRACT,'run_uids':[ep['run_uids'] for ep in report['episodes']],
        'config':cfg.document(),'epochs':fit.metrics,'best_epoch':fit.best_epoch,'labels':sum(x.speed_deg_s is not None for x in rows),
        'independent_validation':fit.independent_validation,'bc_sha256':peer.digest(CK)})

def evaluate_bc():
    actor,norm,scale,_=load_policy(CK,'cpu')
    learner=SimpleNamespace(actor=actor,normalization=norm,action_scale=scale,device=torch.device('cpu'))
    plant=json.loads(peer.PLANT.read_bytes())
    probes=[(target,e) for target in peer.TARGETS for e in (-1.,0.,1.) if target>e]
    with torch.inference_mode():
        states=[relative_sim_observation([t-e]*160,t,0.,0.,1.) for t,e in probes]
        speeds=(actor(collate(states,norm,'cpu'))*peer.M).tolist()
        peer.observation=relative_sim_observation
        try: sim=peer.closed_loop(learner,plant)
        finally: peer.observation=ORIGINAL_OBSERVATION
    report={'checkpoint':CK.name,'sha256':peer.digest(CK),'plant_sha256':peer.digest(peer.PLANT),
            'relative_contract':CONTRACT,'probes':[(t,e,v) for (t,e),v in zip(probes,speeds)],
            'closed_loop':sim}
    write_json(OUT/'bc_plant.json',report)
    print('BC sim',sim['failure'],[(x['target'],x['steady_force']) for x in sim['segments']],flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    prepare()
    evaluate_bc()

