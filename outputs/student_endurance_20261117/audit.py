"""Read-only acceptance of an explicitly supplied endurance run."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from lerobot.force_control.trace import validate_trace
from lerobot.force_student.causal_replay import replay_causal_trace

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
uid=sys.argv[1]
run=ROOT/'outputs/force_teacher_tuning'/uid/'run'
assert run.resolve().is_relative_to((ROOT/'outputs/force_teacher_tuning').resolve())
rows=[json.loads(s) for s in (run/'stream/control.jsonl').read_text().splitlines()]
sent=[r for r in rows if r.get('send_status')=='submitted']
pred=[r for r in rows if r.get('student_prediction')]
native=validate_trace(run/'stream')
report=dict(uid=uid,native_valid=native['valid'],native_errors=native['errors'],
            submitted=len(sent),predictions=len(pred),faults=[r.get('failure_reason') for r in rows if r.get('failure_reason')])
if sent:
    start=sent[0]['tick_start_ns']
    report['control_span_s']=(rows[-1]['tick_start_ns']-start)/1e9
    longest=0.;begin=last=None
    for r in rows:
        now=r['tick_start_ns']
        if r.get('send_status')=='submitted' and r.get('gripper_action_source')=='student':
            if begin is None or now-last>60_000_000:
                begin=now
            last=now
            longest=max(longest,(now-begin)/1e9)
        else:
            begin=last=None
    report['longest_continuous_student_s']=longest
    report['force_windows']=[]
    for lo,hi in ((10,60),(60,120),(120,180)):
        window=[r for r in sent if lo<=(r['tick_start_ns']-start)/1e9<hi and r.get('student_prediction')]
        if window:
            force=np.array([r['force_mean_N'] for r in window])
            error=np.abs(force-5.)
            report['force_windows'].append(dict(start_s=lo,end_s=hi,count=len(window),mean_N=float(force.mean()),
                mae_N=float(error.mean()),p95_abs_error_N=float(np.quantile(error,.95)),in_half_N_fraction=float((error<=.5).mean())))
        else:
            report['force_windows'].append(dict(start_s=lo,end_s=hi,count=0))
    report['max_send_ms']=max((r['send_end_ns']-r['send_start_ns'])/1e6 for r in sent)
if pred:
    report['max_model_ms']=max(r['student_prediction']['model_ms'] for r in pred)
    report['max_inference_ms']=max(r['student_prediction']['inference_ms'] for r in pred)
report['duration_and_faults_pass']=bool(native['valid'] and report.get('control_span_s',0)>=179.5
    and report.get('longest_continuous_student_s',0)>=170 and report['faults']
    and all(reason.startswith('user_stop') for reason in report['faults']))
if native['valid']:
    torch.set_num_threads(1)
    model=ROOT/'outputs/student_closed_loop_20261117/paired_finetune/force.pt'
    replay=replay_causal_trace(run/'stream/control.jsonl',model,OUT/(uid+'_replay'))
    report['replay_matched']=replay['matched']
    report['reproduced_predictions']=replay['reproduced_predictions']
(OUT/(uid+'_summary.json')).write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(report,indent=2,ensure_ascii=False))
