import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

root = Path('outputs/force_teacher_tuning/11698e2eb1f1426fb14fe93a7a48cebf/run')
stages = Counter()
evaluation = defaultdict(list)
timing = []
faults = Counter()
raw_left, raw_right = [], []
actor_counts = []
last_row = None
for line in (root / 'stream/control.jsonl').open(encoding='utf-8'):
    row = json.loads(line)
    rl = row.get('rl', {})
    stages[rl.get('stage')] += 1
    if row.get('failure_reason'):
        faults[row['failure_reason']] += 1
    if row.get('send_status') == 'submitted' and row.get('rl_prediction'):
        timing.append(row['rl_prediction']['inference_ns'] / 1e6)
    if rl.get('stage') == 'evaluate_sac' and row.get('force_mean_N') is not None:
        evaluation[rl['evaluation_index']].append(row)
    if rl.get('actor_updates_enabled'):
        actor_counts.append(rl.get('learner', {}).get('actor_updates', 0))
    last_row = row
for line in (root / 'stream/raw_force.jsonl').open(encoding='utf-8'):
    row = json.loads(line)
    values = row.get('values') or {}
    if 'left.normal_force' in values:
        raw_left.append(values['left.normal_force'])
        raw_right.append(values['right.normal_force'])
segments = []
for index, rows in sorted(evaluation.items()):
    tail = rows[-25:]
    target = rows[-1]['force_target_requested_N']
    force = statistics.mean(r['force_mean_N'] for r in tail)
    segments.append({'index': index, 'round': index // 11 + 1, 'target_N': target,
                     'rows': len(rows), 'last_half_second_mean_N': force,
                     'steady_error_N': force - target})
by_target = {}
for target in sorted({s['target_N'] for s in segments}):
    chosen = [s for s in segments if s['target_N'] == target]
    by_target[str(target)] = {'segments': len(chosen),
                             'steady_mean_N': statistics.mean(s['last_half_second_mean_N'] for s in chosen),
                             'steady_MAE_N': statistics.mean(abs(s['steady_error_N']) for s in chosen)}
result = json.loads((root / 'result.json').read_text(encoding='utf-8'))
timing.sort()
report = {'run': str(root.resolve()), 'stages': dict(stages), 'faults': dict(faults),
          'evaluation_segments': segments, 'evaluation_by_target': by_target,
          'evaluation_steady_MAE_N': statistics.mean(abs(s['steady_error_N']) for s in segments),
          'inference_ms': {'median': statistics.median(timing), 'p99': timing[int(.99 * (len(timing)-1))], 'max': max(timing)},
          'raw_samples': len(raw_left), 'raw_left_peak_N': max(raw_left), 'raw_right_peak_N': max(raw_right),
          'actor_update_start': min(actor_counts), 'actor_update_last_live': max(actor_counts),
          'errors': result['errors'], 'shutdown_evidence': result['shutdown_evidence'],
          'saved': result['rl_final']['rl']['saved'], 'sidecar': result['rl_final']['rl_sidecar']}
output = Path(__file__).with_name('hardware_analysis.json')
output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k not in ('evaluation_segments', 'shutdown_evidence', 'saved')}, indent=2))
