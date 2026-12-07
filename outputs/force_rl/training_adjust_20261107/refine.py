"""Bounded offline refinement using production SAC updates and trace-backed Replay."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from lerobot.force_rl.learner import SACLearner, save_policy
from lerobot.force_rl.config import RLConfig
from q_probe import probe

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='migrated_replay.pt')
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--actor', action='store_true')
    parser.add_argument('--name', default='critic_2000')
    parser.add_argument('--actor-lr', type=float)
    parser.add_argument('--directory', default='.')
    args = parser.parse_args()
    output = ROOT / args.directory
    torch.set_num_threads(1)
    learner, replay, contract, progress = SACLearner.load(output / args.source, device='cuda')
    if args.actor_lr is not None:
        changes = learner.resume_optimization(replace(learner.config, actor_lr=args.actor_lr))
        progress['optimization_change'] = {'at_update': learner.updates, 'settings': changes}
    original_actor = {name: p.detach().clone() for name, p in learner.actor.state_dict().items()}
    started = time.monotonic()
    report = {'source': str(output / args.source), 'actor_enabled': args.actor, 'steps': args.steps,
              'before': probe(learner, replay), 'progress': []}
    report_path = output / (args.name + '.json')

    def write():
        report_path.write_text(json.dumps(report, allow_nan=False, indent=2), encoding='utf-8')

    print(json.dumps({'event': 'before', 'focus': report['before']['focus']}), flush=True)
    for i in range(args.steps):
        metrics = learner.update(replay, update_actor=args.actor)
        if (i + 1) % 100 == 0:
            record = {'steps': i + 1, 'elapsed_s': time.monotonic() - started, **metrics}
            report['progress'].append(record)
            write()
            print(json.dumps(record), flush=True)
    if not args.actor:
        assert all(torch.equal(original_actor[name], value) for name, value in learner.actor.state_dict().items())
    report['after'] = probe(learner, replay)
    report['elapsed_s'] = time.monotonic() - started
    report['actor_unchanged'] = all(torch.equal(original_actor[name], value) for name, value in learner.actor.state_dict().items())
    progress['pending_update_batches'] = max(0, progress.get('pending_update_batches', 0) - args.steps)
    progress['offline_refinement'] = {'source': args.source, 'steps': args.steps, 'actor_enabled': args.actor,
                                     'report': str(report_path), 'real_hardware_evaluated': False}
    learner.save(output / (args.name + '.pt'), replay, observation_contract=contract, progress=progress)
    replace(RLConfig.load(output / 'config.json'), sac=learner.config).save(output / (args.name + '_config.json'))
    save_policy(output / (args.name + '_policy.pt'), learner.actor, learner.normalization, learner.action_scale,
                observation_contract={**contract, 'sac_updates': learner.updates,
                                      'sac_actor_updates': learner.actor_updates,
                                      'warmup_updates': learner.config.warmup_updates})
    write()
    print(json.dumps({'event': 'complete', 'focus': report['after']['focus'],
                      'actor_unchanged': report['actor_unchanged'], 'elapsed_s': report['elapsed_s']}), flush=True)


if __name__ == '__main__':
    main()
