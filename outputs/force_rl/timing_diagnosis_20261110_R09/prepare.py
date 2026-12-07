"""Verify recorded timing and reconstruct causal inputs without device access."""
import json,hashlib,sys
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
BASE=OUT.parent/'matched_repeat_20261110_01'
FREEZE=OUT.parent/'offline_freeze_20261110_01'
sys.path.insert(0,str(FREEZE))
from analyze import verified_lines

def dump(name,v): (OUT/name).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def stats(values):
    a=np.asarray(values,dtype=float)
    return dict(n=len(a),min=float(a.min()),median=float(np.median(a)),p95=float(np.percentile(a,95)),p99=float(np.percentile(a,99)),max=float(a.max()),over20=int((a>20).sum()))

def main():
    assert (BASE/'STOP').exists()
    audit=[]
    for name in ('R01_balanced','R04_balanced','R05_balanced','R08_balanced','R09_balanced'):
        terminal=json.loads((BASE/name/'terminal.json').read_bytes());run=Path(terminal['result']).parent
        manifest=json.loads((run/'stream/manifest.json').read_bytes())
        rows=list(verified_lines(run/'stream/control.jsonl',manifest['files']['control.jsonl']))
        ev=[r for r in rows if r.get('rl',{}).get('stage')=='evaluate_sac' and r.get('rl_prediction')]
        phases={k:stats([getter(r) for r in ev]) for k,getter in {
            'inference_ms':lambda r:r['rl_prediction']['inference_ns']/1e6,
            'window_pack_ms':lambda r:r['rl_window']['pack_ns']/1e6,
            'control_dt_ms':lambda r:r['dt_control_s']*1000,
            'loop_elapsed_ms':lambda r:r['loop_elapsed_s']*1000,
            'native_window_rows':lambda r:r['rl_window']['count']}.items()}
        top=sorted(ev,key=lambda r:r['rl_prediction']['inference_ns'],reverse=True)[:10]
        audit.append(dict(run=name,source=str(run),control_manifest=manifest['files']['control.jsonl'],phases=phases,
            top=[{k:r.get(k) for k in ('tick_id','decision_anchor_ns','rl_prediction','rl_window','rl_cycle_ns','failure_reason','event','target_version','force_mean_N','dt_control_s','loop_elapsed_s')} for r in top]))
        print(name,phases['inference_ms'],flush=True)
        if name=='R09_balanced':
            rr=list(verified_lines(run/'stream/raw_force.jsonl',manifest['files']['raw_force.jsonl']))
            raw={k:np.array([r[k] for r in rr],dtype=np.int64) for k in ('timestamp_ns','arrival_timestamp_ns','sequence')}
            raw['valid']=np.array([r['is_valid'] for r in rr],bool)
            raw['force']=np.array([[r['values']['left.normal_force'],r['values']['right.normal_force']] for r in rr])
            previous={r['tick_id']:r.get('u_label_deg_s') for r in rows}
            histories=[];states=[];metas=[];offsets=[0]
            # target_age is disabled in the frozen actor. Keep actual latest target-event anchor when logged.
            changed=rows[0]['decision_anchor_ns'];last_target=None
            changed_by_tick={}
            for r in rows:
                if r.get('event')=='target' or r.get('force_target_effective_N')!=last_target:
                    changed=r['decision_anchor_ns'];last_target=r.get('force_target_effective_N')
                changed_by_tick[r['tick_id']]=changed
            for r in ev:
                w=r['rl_window'];now=r['decision_anchor_ns']
                ix=np.flatnonzero((raw['timestamp_ns']>w['start_ns'])&(raw['timestamp_ns']<=now)&(raw['arrival_timestamp_ns']<=now))
                seq=raw['sequence'][ix]
                assert (len(ix),int(seq.min()),int(seq.max()))==(w['count'],w['first_seq'],w['last_seq'])
                hist=np.zeros((len(ix),5),np.float32);hist[:,:2]=raw['force'][ix]
                hist[~raw['valid'][ix],:2]=0;hist[1:,2]=np.diff(raw['timestamp_ns'][ix])/1e9
                hist[:,3]=(now-raw['timestamp_ns'][ix])/1e9;hist[:,4]=raw['valid'][ix]
                assert abs(raw['force'][ix[-1]].mean()-r['force_mean_N'])<1e-10
                prev=previous[r['prev_successful_tick_id']];assert prev is not None
                state=np.array([r['force_target_effective_N'],r['force_target_effective_N']-r['force_mean_N'],
                    r['close_sign']*(r['q_prev_sent_deg']-r['q_measured_deg']),prev,r['dt_control_s'],
                    (now-changed_by_tick[r['tick_id']])/1e9,1,w['covered_s'],w['valid_fraction'],0],np.float32)
                histories.append(hist);states.append(state);offsets.append(offsets[-1]+len(hist))
                metas.append(dict(tick_id=r['tick_id'],logged_speed=r['rl_prediction']['speed_deg_s'],logged_inference_ms=r['rl_prediction']['inference_ns']/1e6,
                    window_rows=len(hist),fault=bool(r.get('failure_reason'))))
            np.savez_compressed(OUT/'R09_inputs.npz',history=np.concatenate(histories),state=np.stack(states),offsets=np.array(offsets),
                tick_ids=np.array([r['tick_id'] for r in metas]),speeds=np.array([r['logged_speed'] for r in metas]))
            dump('R09_input_index.json',metas)
            fault=next(r for r in ev if r.get('failure_reason'));dump('fault_row.json',fault)
            dump('fault_neighborhood.json',[r for r in rows if abs(r['decision_anchor_ns']-fault['decision_anchor_ns'])<1_000_000_000])
            dump('thread_workload_control_row.json',ev[-2]);dump('thread_workload_raw_rows.json',rr[-256:])
            audit[-1]['raw_manifest']=manifest['files']['raw_force.jsonl']
    dump('recorded_timing_audit.json',audit)
    index=json.loads((FREEZE/'frozen/source_index.json').read_bytes())
    names=('src/lerobot/force_rl/model.py','src/lerobot/force_rl/online.py','src/lerobot/force_rl/observations.py','src/lerobot/force_rl/process.py','src/lerobot/force_control/safety.py','src/lerobot/force_control/runtime.py')
    root=OUT.parents[2]
    hashes={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}
    for name,h in hashes.items():assert h==next(r['sha256'] for r in index if r['path']==name)
    dump('source_hashes.json',hashes)

if __name__=='__main__':main()
