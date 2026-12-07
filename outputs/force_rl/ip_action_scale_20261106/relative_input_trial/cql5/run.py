"""Production SACLearner.update on fixed historical Replay, using only the experimental adapter."""
from dataclasses import asdict, replace
import json
import random
import time
import torch
from lerobot.force_rl.learner import SACLearner,load_policy
from lerobot.force_rl.replay import ReplayBuffer
from lerobot.force_rl.model import collate
from relative_trial import CK,OUT,relative,relative_sim_observation,ORIGINAL_OBSERVATION,peer,write_json
import fresh_replay

OUT = OUT / 'cql5'


def compare_buckets(learner,rows):
    # Group by actual target/error from original logs; the policy sees only the transformed inputs.
    current=fresh_replay.collate
    fresh_replay.collate=lambda obs,norm,device:collate([relative(o) for o in obs],norm,device)
    try: return fresh_replay.tail_buckets(learner,rows)
    finally: fresh_replay.collate=current


def trial():
    torch.set_num_threads(1)
    old,replay,_,_=SACLearner.load(peer.REAL)
    split=int(.75*len(replay))
    tail=replay._rows[split+25:]
    held=random.Random(42).sample(tail,256)
    actor,norm,scale,contract=load_policy(CK)
    cfg=replace(old.config,actor_lr=1e-7,exploration_std=.15,conservative_weight=5.,whiten_actor=False,warmup_updates=3000,utd=1)
    l=SACLearner.from_bc(actor,norm,scale,cfg,old.reward_config,device="cuda")
    l._replay_rng.seed(456)
    assert l.critic_version==3 and not l.actor._mean_features_fitted and l.config.conservative_weight == 5.
    def transform(r):
        return replace(r,observation=relative(r.observation),next_observation=relative(r.next_observation))
    training=ReplayBuffer(capacity=replay.capacity,reward_version=replay.reward_version,balanced=replay.balanced)
    for r in replay._rows[:split]:training.append(transform(r))
    held=[transform(r) for r in held]
    plant=json.loads(peer.PLANT.read_bytes())
    report={'status':'running','checkpoint':CK.name,'bc_sha256':peer.digest(CK),'replay_sha256':peer.digest(peer.REAL),
            'learner_sha256':peer.digest(peer.REPO/'src/lerobot/force_rl/learner.py'),'model_sha256':peer.digest(peer.REPO/'src/lerobot/force_rl/model.py'),
            'representation':contract,'training_method':'unmodified production SACLearner.update','action':asdict(scale),'sac':asdict(cfg),
            'train_rows':len(training),'temporal_tail_rows':len(tail),'purge_ticks':25,'checks':[]}
    peer.observation=relative_sim_observation
    start=time.monotonic()
    try:
        for step in range(15001):
            if step in {0,3000,4000,6000,9000,12000,15000}:
                check=peer.measure(l,plant,held)
                check['temporal_tail_buckets']=compare_buckets(l,tail)
                check['elapsed_s']=time.monotonic()-start
                report['checks'].append(check)
                write_json(OUT/'sac_report.json',report)
                end=[s['steady_force'] for s in check['closed_loop']['segments'][-5:]]
                print(f"{step} Critic {l.actor_updates} Actor: sim {end} fault {check['closed_loop']['failure']}, elapsed {check['elapsed_s']:.1f}s",flush=True)
            if step<15000:l.update(training)
    finally:
        peer.observation=ORIGINAL_OBSERVATION
    l.save(OUT/'OFFLINE_ONLY_relative_sac.pt',training,observation_contract=contract,
           progress={'offline_representation_trial':True,'hardware_not_validated':True})
    report['status']='complete'
    write_json(OUT/'sac_report.json',report)

if __name__=='__main__':trial()

