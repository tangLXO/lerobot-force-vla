"""One-run, trace-verified reward migration; no device I/O or source-file edits."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import SACLearner
from lerobot.force_rl.observations import Observation
from lerobot.force_rl.replay import ReplayBuffer, Transition
from lerobot.force_rl.report import _Raw, _read_rows
from lerobot.force_rl.reward import RewardTracker

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
ORIGINAL = REPO / 'outputs/force_teacher_tuning/fee05055e43b4c59a5446a8b2385fc84/run'
REPEAT = REPO / 'outputs/force_teacher_tuning/ec5ad5a5e4934fef8e0980716d9454d5/run'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rescore(run, old_config, new_config):
    stream = run / 'stream'
    manifest = json.loads((stream / 'manifest.json').read_text())
    assert manifest['complete']
    errors = []
    rows = list(_read_rows(stream, 'control.jsonl', manifest, errors))
    raw = _Raw(list(_read_rows(stream, 'raw_force.jsonl', manifest, errors)), manifest['metadata'])
    assert not errors and raw.rejected == 0, errors
    old_tracker, new_tracker = RewardTracker(old_config), RewardTracker(new_config)
    segment = epoch = None
    scored = {}
    checked = 0
    maximum_difference = 0.0
    for row in rows:
        if epoch != row.get('epoch'):
            old_tracker.reset_episode()
            new_tracker.reset_episode()
            segment, epoch = None, row.get('epoch')
        for saved in row.get('rl_reward', []):
            ev = saved['evidence']
            current_segment = (saved['target_n'], ev['segment_start_ns'], ev['direction'])
            if current_segment != segment:
                for tracker in (old_tracker, new_tracker):
                    tracker.start_segment(*current_segment)
                segment = current_segment
            points = raw.between(saved['start_ns'] - round(old_config.sample_max_age_s * 1e9), saved['end_ns'])
            kwargs = dict(applied_action=ev['applied_action'], previous_action=ev['previous_action'],
                          safety_intervened=ev['safety_intervened'], fault_reason=saved['fault_reason'],
                          fault_timestamp_ns=saved['fault_timestamp_ns'], truncated=saved['truncated'],
                          observation_available=ev['observation_available'], attributed=ev.get('attributed', True))
            old = old_tracker.score(saved['start_ns'], saved['end_ns'], points, **kwargs)
            new = new_tracker.score(saved['start_ns'], saved['end_ns'], points, **kwargs)
            assert old is not None and new is not None
            assert old.reward_version == saved['reward_version']
            if saved['reward'] is None:
                assert old.reward is None and new.reward is None
                continue
            difference = abs(old.reward - saved['reward'])
            maximum_difference = max(maximum_difference, difference)
            assert difference < 1e-7, (row['tick_id'], difference)
            assert new.terminated == old.terminated and new.bootstrap == old.bootstrap
            assert saved['start_ns'] not in scored
            scored[saved['start_ns']] = (new, row['tick_id'])
            checked += 1
    return rows, scored, {'run_uid': manifest['run_uid'], 'old_rewards_matched': checked,
                         'maximum_old_reward_difference': maximum_difference}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stationary', action='store_true')
    parser.add_argument('--negative-bound', type=float, default=20.0)
    args = parser.parse_args()
    output = ROOT / 'stationary' if args.stationary else ROOT
    output.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    source = ORIGINAL / 'rl/last.pt'
    learner, original_replay, contract, progress = SACLearner.load(source)
    old_config = RLConfig.load(ORIGINAL / 'rl/config.json')
    config = replace(old_config, reward=replace(old_config.reward, error_band_n=0.1, smoothness_weight=1125.0,
                                               normal_negative_bound=args.negative_bound),
                     session=replace(old_config.session, target_hold_s=30.0, evaluation_hold_s=15.0,
                                     evaluation_rounds=1))
    _, scores, old_audit = rescore(ORIGINAL, old_config.reward, config.reward)
    replay = ReplayBuffer(reward_version=config.reward.version, capacity=original_replay.capacity,
                          balanced=original_replay.balanced)
    for transition in original_replay._rows:
        result, _ = scores[transition.action_ns]
        assert result.terminated == transition.terminated and result.truncated == transition.truncated
        assert result.bootstrap == transition.bootstrap
        replay.append(replace(transition, reward=result.reward, reward_version=result.reward_version))
    records, repeat_scores, repeat_audit = rescore(REPEAT, old_config.reward, config.reward)
    cache_path = ROOT / 'repeat_observations.pt'
    cached = torch.load(cache_path, weights_only=True)
    repeat_manifest = json.loads((REPEAT / 'stream/manifest.json').read_text())
    assert cached['metadata']['run_uid'] == repeat_manifest['run_uid']
    for filename, key in [('control.jsonl', 'control_sha256'), ('raw_force.jsonl', 'raw_force_sha256')]:
        assert cached['metadata'][key] == repeat_manifest['files'][filename]['sha256']
    assert cached['metadata']['normalization_transform_applied'] is False
    assert cached['metadata']['window_sequence_mismatches'] == 0
    assert cached['metadata']['prediction_absolute_delta_deg_s']['max'] < 1e-4
    observations = {tick: Observation(values['history'].numpy(), values['state'].numpy())
                    for tick, values in cached['observations'].items()}
    added = 0
    for row in records:
        if (row.get('rl') or {}).get('stage') != 'deploy' or row.get('send_status') != 'submitted':
            continue
        assert row['candidate_source'] == 'deploy:9948d8697047'
        assert cached['metadata']['tick_anchors_ns'][row['tick_id']] == row['decision_anchor_ns']
        result, successor_tick = repeat_scores[row['send_start_ns']]
        observation = observations[row['tick_id']]
        successor = observations[successor_tick] if result.bootstrap else None
        speed = row['rl_prediction']['speed_deg_s']
        assert abs(row['u_label_deg_s'] - speed) < 0.01
        replay.append(Transition(observation=observation, action=config.action.normalize(speed),
                                 reward=result.reward, next_observation=successor, object_id=row['object_id'],
                                 reward_version=result.reward_version, terminated=result.terminated,
                                 truncated=result.truncated, submitted_speed_deg_s=row['u_label_deg_s'],
                                 action_ns=row['send_start_ns'], fault_kind=result.fault_reason))
        added += 1
    assert added == 12580
    learner.reward_config = config.reward
    learner.reward_version = config.reward.version
    if args.stationary:
        config = replace(config, model=replace(config.model, actor_target_age=False))
        learner.actor.config = config.model
        bc = torch.load(ORIGINAL / 'rl/bc.pt', map_location='cpu', weights_only=True)
        bc['model_config']['actor_target_age'] = False
        bc['adaptation'] = {'parent_sha256': digest(ORIGINAL / 'rl/bc.pt'),
                            'change': 'Actor ignores normalized target-age coordinate; Critic retains time.',
                            'retrained': False}
        torch.save(bc, output / 'bc.pt')
        progress['parent_bc_sha256'] = progress['bc_sha256']
        progress['bc_sha256'] = digest(output / 'bc.pt')
    provenance = {'original_checkpoint': str(source), 'original_sha256': digest(source),
                  'original_replay_rows': len(original_replay), 'added_real_deployment_rows': added,
                  'new_replay_rows': len(replay), 'old_reward_version': old_config.reward.version,
                  'new_reward_version': config.reward.version, 'old_run_audit': old_audit,
                  'repeat_run_audit': repeat_audit, 'observation_cache_sha256': digest(cache_path),
                  'observation_cache_metadata': {k: v for k, v in cached['metadata'].items()
                                                 if k != 'tick_anchors_ns'},
                  'actor_updates_before': learner.actor_updates, 'critic_updates_before': learner.updates,
                  'changes': {'reward.error_band_n': [0.2, 0.1], 'reward.smoothness_weight': [0.05, 1125.0],
                              'session.target_hold_s': [2.0, 30.0],
                              'reward.normal_negative_bound': [20.0, args.negative_bound],
                              'model.actor_target_age': [True, not args.stationary]},
                  'note': 'All old and added rewards rescored from verified native force. No new BC labels. '
                          'Actor weights, raw inputs, output range, optimizer state and physical limits unchanged. '
                          'Stationary option removes only Actor age dependence and pins a derived BC artifact. '
                          'This is a migration artifact, not yet accepted for hardware.'}
    progress['reward_migration'] = provenance
    learner.save(output / 'migrated_replay.pt', replay, observation_contract=contract, progress=progress)
    config.save(output / 'config.json')
    (output / 'migration_audit.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'original_rows': len(original_replay), 'added_rows': added, 'new_rows': len(replay),
                      'old_audit': old_audit, 'repeat_audit': repeat_audit}), flush=True)


if __name__ == '__main__':
    main()
