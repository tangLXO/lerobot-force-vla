"""Read sealed native logs; compare identical 8-second post-step windows."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
STREAM = ROOT / 'outputs/force_teacher_tuning/e40fd9399d394046ae2744bfb2ffa402/run/stream'
before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in STREAM.iterdir() if p.is_file()}
manifest = json.loads((STREAM / 'manifest.json').read_text(encoding='utf-8'))
assert manifest['complete']
control = []
events = []
target, tau = 5., 0.
for line, text in enumerate((STREAM / 'control.jsonl').open(encoding='utf-8'), 1):
    r = json.loads(text)
    if r.get('parameter_update'):
        cfg = r['parameter_update']['teacher']
        assert cfg['setpoint_weight'] == .1 and cfg['kp_deg_per_N'] == 2.5 and cfg['ki_deg_per_N_s'] == 12
        tau = cfg['p_force_filter_tau_s']
        new = cfg['force_target_N']
        if new != target:
            events.append({'line': line, 'tick': r['tick_id'], 't': r['decision_anchor_ns'],
                'from_N': target, 'to_N': new, 'tau_s': tau, 'delta_setpoint_deg': r['delta_setpoint_deg']})
        target = new
    control.append({k: r.get(k) for k in ['tick_id', 'decision_anchor_ns', 'force_mean_N',
        'force_target_effective_N', 'phase', 'failure_reason', 'q_sent_deg', 'u_label_deg_s',
        'p_filter_active', 'delta_setpoint_deg', 'p_force_N', 'send_start_ns', 'send_end_ns']})
raw = []
invalid_raw = 0
for text in (STREAM / 'raw_force.jsonl').open(encoding='utf-8'):
    r = json.loads(text)
    if not r['is_valid']:
        invalid_raw += 1
        continue
    v = r['values']
    raw.append((r['timestamp_ns'], (v['left.normal_force'] + v['right.normal_force']) / 2,
        v['left.normal_force'], v['right.normal_force'], r['sequence']))
raw = np.asarray(raw, dtype=np.float64)
assert np.all(np.diff(raw[:, 0]) > 0)
assert len(events) == 12
metrics = []
for i, e in enumerate(events):
    if i + 1 < len(events):
        assert events[i + 1]['t'] - e['t'] > 8e9
    mask = (raw[:, 0] >= e['t']) & (raw[:, 0] < e['t'] + 8e9)
    w = raw[mask]
    t = (w[:, 0] - e['t']) / 1e9
    y = w[:, 1]
    goal = e['to_N']
    sign = 1 if goal > e['from_N'] else -1
    in_band = np.abs(y - goal) <= .1
    start = None
    sustain = None
    for j, good in enumerate(in_band):
        if good:
            if start is None:
                start = j
            if t[j] - t[start] >= 1:
                sustain = float(t[start])
                break
        else:
            start = None
    outside = np.flatnonzero(~in_band)
    settle_index = 0 if not len(outside) else int(outside[-1]) + 1
    settled = float(t[settle_index]) if settle_index < len(t) and t[-1] - t[settle_index] >= 1 else None
    late = y[(t >= 6) & (t < 8)]
    cw = [r for r in control if e['t'] <= r['decision_anchor_ns'] < e['t'] + 8e9 and r['q_sent_deg'] is not None]
    ff = [r for r in cw if r['delta_setpoint_deg'] != 0]
    assert len(ff) == 1 and abs(ff[0]['delta_setpoint_deg'] - sign * .25) < 1e-10
    assert all(bool(r['p_filter_active']) == (e['tau_s'] > 0) for r in cw)
    assert all(r['force_target_effective_N'] == goal and r['phase'] == 'FORCE_TRACK' for r in cw)
    transient = y[t <= 2]
    err = np.abs(y - goal)
    item = {**e, 'raw_count': len(y), 'max_raw_gap_ms': float(np.max(np.diff(t)) * 1e3),
        'min_N': float(y.min()), 'max_N': float(y.max()),
        'directional_overshoot_N': float(max(0, (y - goal).max() if sign > 0 else (goal - y).max())),
        'first2s_directional_overshoot_N': float(max(0, (transient - goal).max() if sign > 0 else (goal - transient).max())),
        'first_sustained_1s_in_0p1N_band_s': sustain, 'settled_through_8s_s': settled,
        'mean_absolute_error_8s_N': float(err.mean()),
        'late6to8_mean_N': float(late.mean()), 'late6to8_mae_N': float(np.abs(late - goal).mean()),
        'late6to8_std_N': float(late.std()), 'late6to8_p95_p05_N': float(np.percentile(late, 95) - np.percentile(late, 5)),
        'late6to8_peak_to_peak_N': float(np.ptp(late)), 'target_term_nonzero_count': len(ff)}
    metrics.append(item)
groups = []
for tau in [0., .01]:
    for goal in [4., 5.]:
        group = [m for m in metrics if m['tau_s'] == tau and m['to_N'] == goal]
        assert len(group) == 3
        g = {'tau_s': tau, 'direction': '5->4' if goal == 4 else '4->5', 'n': 3}
        for key in ['directional_overshoot_N', 'first2s_directional_overshoot_N',
            'first_sustained_1s_in_0p1N_band_s', 'settled_through_8s_s',
            'mean_absolute_error_8s_N', 'late6to8_mae_N', 'late6to8_p95_p05_N']:
            vals = [m[key] for m in group if m[key] is not None]
            g[key] = {'median': float(np.median(vals)) if vals else None,
                'min': min(vals) if vals else None, 'max': max(vals) if vals else None, 'values': vals}
        groups.append(g)
after = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in STREAM.iterdir() if p.is_file()}
assert before == after
faults = [{k: r[k] for k in ['tick_id', 'failure_reason']} for r in control if r['phase'] == 'FAULT']
result = {'source': str(STREAM), 'schema': 'ip_filter_step_comparison_v1', 'window_s': 8,
    'late_window_s': [6, 8], 'beta': .1, 'kp': 2.5, 'ki': 12, 'events': metrics, 'groups': groups,
    'raw_invalid_rows': invalid_raw, 'faults': faults, 'source_mtime_size_unchanged': True,
    'manifest_sha256': hashlib.sha256((STREAM / 'manifest.json').read_bytes()).hexdigest(),
    'limitations': ['One object, one session, fixed unfiltered-then-filtered order; descriptive comparison only.',
        'Each step evaluated over the same first 8 seconds despite unequal UI operation intervals.',
        'Raw timestamps are host acquisition timestamps; no device-side execution timestamp.',
        'No beta=0 comparison; target weighting improvement itself not isolated.']}
(OUT / 'step_comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
for m in metrics:
    print(json.dumps({k: m[k] for k in ['tick','tau_s','from_N','to_N','directional_overshoot_N',
        'first_sustained_1s_in_0p1N_band_s','settled_through_8s_s','late6to8_p95_p05_N','late6to8_mae_N']}, ensure_ascii=False))
print('GROUPS', json.dumps(groups, ensure_ascii=False))
print('FAULTS', faults, 'invalid_raw', invalid_raw)
