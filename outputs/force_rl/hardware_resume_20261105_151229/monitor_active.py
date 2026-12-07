import json
import time
from pathlib import Path

source = Path('outputs/force_teacher_tuning/11698e2eb1f1426fb14fe93a7a48cebf/run/stream/control.jsonl')
output = Path(__file__).with_name('active_monitor.jsonl')
deadline = time.monotonic() + 130
last_tick = -1
with output.open('a', encoding='utf-8') as log:
    while time.monotonic() < deadline:
        with source.open('rb') as f:
            f.seek(max(0, source.stat().st_size - 250000))
            lines = f.read().splitlines()
        rows = []
        for line in lines[1:-1]:
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if row.get('tick_id', -1) > last_tick:
                rows.append(row)
        if rows:
            row = rows[-1]
            last_tick = row['tick_id']
            learner = row.get('rl', {}).get('learner', {})
            summary = {'tick': last_tick, 'stage': row.get('rl', {}).get('stage'),
                       'contact_s': row.get('rl', {}).get('contact_s'),
                       'force': row.get('force_mean_N'), 'target': row.get('force_target_requested_N'),
                       'model': row.get('rl', {}).get('model'),
                       'updates': learner.get('updates'), 'actor_updates': learner.get('actor_updates'),
                       'replay': learner.get('replay_size'), 'pending': learner.get('pending_update_batches'),
                       'min_recent_force': min(r['force_mean_N'] for r in rows if r.get('force_mean_N') is not None),
                       'max_recent_force': max(r['force_mean_N'] for r in rows if r.get('force_mean_N') is not None),
                       'max_recent_inference_ms': max(r.get('rl_prediction', {}).get('inference_ns', 0) for r in rows) / 1e6,
                       'fault': row.get('failure_reason')}
            line = json.dumps(summary)
            print(line, flush=True)
            log.write(line + '\n')
            log.flush()
            if summary['fault']:
                break
        time.sleep(10)
