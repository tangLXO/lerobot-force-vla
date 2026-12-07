"""Verify a closed run and measure down-steps against its actual Raw/Control traces."""
import sys,json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'offline_freeze_20261110_01'))
from analyze import verified_lines,segment_metrics


def main(run_id):
    folder=OUT/run_id
    terminal=json.loads((folder/'terminal.json').read_bytes())
    if not terminal.get('result'):raise ValueError('No recorded result')
    run=Path(terminal['result']).parent
    result=json.loads((run/'result.json').read_bytes())
    manifest=json.loads((run/'stream/manifest.json').read_bytes())
    plan=json.loads((folder/'plan.json').read_bytes())
    rows=list(verified_lines(run/'stream/control.jsonl',manifest['files']['control.jsonl']))
    rr=list(verified_lines(run/'stream/raw_force.jsonl',manifest['files']['raw_force.jsonl']))
    raw={k:np.array([r[k] for r in rr],dtype=np.int64) for k in ('timestamp_ns','arrival_timestamp_ns','sequence')}
    raw['valid']=np.array([r['is_valid'] for r in rr],dtype=bool)
    raw['left']=np.array([r['values'].get('left.normal_force',np.nan) for r in rr]);raw['right']=np.array([r['values'].get('right.normal_force',np.nan) for r in rr]);raw['mean']=(raw['left']+raw['right'])/2
    stage='evaluate_ip' if plan['controller']=='ip' else 'evaluate_sac'
    ev=[r for r in rows if r.get('rl',{}).get('stage')==stage]
    blocks=[]
    for r in ev:
        target=r['force_target_effective_N']
        if not blocks or blocks[-1][0]!=target:blocks.append((target,[]))
        blocks[-1][1].append(r)
    measured=[];gates=[];arrays=[];counts=Counter()
    for ordinal,(target,block) in enumerate(blocks):
        while block and block[-1]['send_status']!='submitted':block=block[:-1]
        if not block:continue
        t0=block[0]['rl']['target_segment_ns'];duration=plan['plateaus'][ordinal][1]
        if target in (1,3):
            met,a=segment_metrics(block,raw,target,t0,duration)
            counts[target]+=1;met['ordinal']=ordinal;met['repeat']=counts[target]
            measured.append(met);arrays.append((met,a))
        pre=(raw['timestamp_ns']>=t0-3_000_000_000)&(raw['timestamp_ns']<t0)
        if ordinal and target<blocks[ordinal-1][0]:
            prev=blocks[ordinal-1][0]
            coverage=(raw['timestamp_ns'][pre][-1]-raw['timestamp_ns'][pre][0])/1e9 if pre.any() else 0
            gate=bool(pre.any() and raw['valid'][pre].all() and coverage>=2.99 and (abs(raw['mean'][pre]-prev)<=.1).all() and np.diff(raw['timestamp_ns'][pre]).max()<=25_000_000)
            gates.append(dict(ordinal=ordinal,from_N=prev,to_N=target,pass_gate=gate,coverage_s=coverage,min_N=float(raw['mean'][pre].min()),max_N=float(raw['mean'][pre].max())))
    five=[r for r in ev if r['force_target_effective_N']==5 and r['send_status']=='submitted' and r['force_valid']]
    if five:
        last=five[-1]['decision_anchor_ns'];tail=np.array([r['force_mean_N'] for r in five if r['decision_anchor_ns']>=last-5e9])
        hold5=dict(tail5_mae_N=float(np.mean(abs(tail-5))),tail5_sd_N=float(np.std(tail)),tail5_range_N=[float(tail.min()),float(tail.max())])
    else:hold5=None
    out=dict(run_id=run_id,plan=plan,run_path=str(run),complete=manifest['complete'],errors=result['errors'],
        shutdown=result['shutdown_evidence'],hold5=hold5,pre_step_gates=gates,down_steps=measured,
        total_deadline_misses=sum(bool(r.get('deadline_miss')) for r in rows),
        failure_reasons=dict(Counter(str(r['failure_reason']) for r in rows if r.get('failure_reason'))),
        models=sorted(set(str(r.get('rl',{}).get('model')) for r in ev)),
        actor_updates=sorted(set(r.get('rl',{}).get('learner',{}).get('actor_updates',0) for r in ev)))
    (folder/'metrics.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')
    if arrays:
        fig,axes=plt.subplots(3,len(arrays),figsize=(5*len(arrays),8),sharex='col',squeeze=False,layout='constrained')
        for col,(met,a) in enumerate(arrays):
            target=met['target_N'];t=a['t'];axes[0,col].set_title(f"{run_id} | target {target:g} N, #{met['repeat']}")
            axes[0,col].plot(a['raw_t'],a['raw_mean'],lw=.65,color='#32658b');axes[0,col].axhspan(target-.1,target+.1,color='#e5edf0');axes[0,col].set_ylim(target-.4,target+.4)
            axes[1,col].plot(a['send_t'],a['u_label_deg_s'],lw=.65,color='#b58c62')
            axes[2,col].plot(t,a['dt_control_s']*1000,lw=.6,color='#999');axes[2,col].plot(t,a['force_age_ns']/1e6,lw=.65,color='#32658b')
            for ax in axes[:,col]:
                ax.set_xlim(0,met['planned_duration_s']);ax.grid(alpha=.15)
                if met['raw_final_entry_s'] is not None:ax.axvline(met['raw_final_entry_s'],ls='--',color='#946f90')
            axes[2,col].set_xlabel('Time from effective step (s)')
        for ax,label in zip(axes[:,0],('Raw force (N)','Submitted command (deg/s)','Control period / force age (ms)')):ax.set_ylabel(label)
        fig.savefig(folder/'down_steps.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(run_id=run_id,complete=out['complete'],errors=out['errors'],hold5=hold5,gates=gates,
        steps=[{k:x[k] for k in ('target_N','first_entry_s','final_entry_s','raw_final_entry_s','low_N','raw_min_N','mae_N','raw_mae_N','tail5_mae_N','tail5_sd_N','first_entry_then_exit_count')} for x in measured],
        deadlines=out['total_deadline_misses'],failure_reasons=out['failure_reasons']),indent=2))


if __name__=='__main__':main(sys.argv[1])
