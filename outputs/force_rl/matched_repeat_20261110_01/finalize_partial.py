"""Read-only evidence audit and partial-experiment report. Never imports device code."""
from __future__ import annotations

import hashlib
import html
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
FROZEN = OUT.parent / 'offline_freeze_20261110_01'
sys.path.insert(0, str(FROZEN))
from analyze import verified_lines, segment_metrics


def load(p):
    return json.loads(Path(p).read_bytes())


def dump(p, v):
    Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def n(v, digits=2):
    return '未稳定' if v is None else f'{v:.{digits}f}'


def save(fig, name):
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(OUT / 'figures' / f'{name}.{ext}', dpi=180)


def table(headers, rows):
    return '<table><thead><tr>' + ''.join(f'<th>{html.escape(str(v))}</th>' for v in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table>'


def audit_run(folder, pdf):
    m = load(folder/'metrics.json'); plan = m['plan']; run = Path(m['run_path'])
    manifest = load(run/'stream/manifest.json')
    rows = list(verified_lines(run/'stream/control.jsonl', manifest['files']['control.jsonl']))
    rr = list(verified_lines(run/'stream/raw_force.jsonl', manifest['files']['raw_force.jsonl']))
    raw = {k: np.array([r[k] for r in rr], dtype=np.int64) for k in ('timestamp_ns','arrival_timestamp_ns','sequence')}
    raw['valid'] = np.array([r['is_valid'] for r in rr], dtype=bool)
    for side in ('left','right'):
        raw[side] = np.array([r['values'].get(side+'.normal_force',np.nan) for r in rr])
    raw['mean'] = (raw['left']+raw['right'])/2
    del rr
    stage = 'evaluate_sac' if plan['controller']=='balanced' else 'evaluate_ip'
    ev = [r for r in rows if r.get('rl',{}).get('stage')==stage]
    submitted = [r for r in ev if r['send_status']=='submitted']
    groups = []
    for r in submitted:
        if not groups or r['force_target_effective_N']!=groups[-1][0]:
            groups.append((r['force_target_effective_N'], []))
        groups[-1][1].append(r)
    cfg = load(run.parent/'reviewed.json')['config']; ip = load(OUT/'final_ip.json')
    config_equal = {k: cfg[k]==ip[k] for k in ('teacher','safety','runtime','b601')}
    sensor_cfg = json.loads(json.dumps(cfg['sensors']))
    for v in sensor_cfg.values(): v.pop('type',None)
    config_equal['sensors'] = sensor_cfg == ip['sensors']
    assert all(config_equal.values()), (folder.name, config_equal)
    audit = dict(run_id=folder.name, original_complete=manifest['complete'],
        files_hash_verified=manifest['files'], control_rows=len(rows),raw_rows=len(raw['mean']),
        formal_runtime_equal_to_final=config_equal, model_ids=m['models'],
        actor_updates=sorted(set(r.get('rl',{}).get('learner',{}).get('actor_updates',0) for r in ev)),
        critic_updates=sorted(set(r.get('rl',{}).get('learner',{}).get('updates',0) for r in ev)),
        actor_updates_enabled_count=sum(bool(r.get('rl',{}).get('actor_updates_enabled')) for r in ev),
        clips=dict(Counter(flag for r in ev for flag in r['clip_flags'])),
        safety_overrides=sum(bool(r['safety_override']) for r in ev),
        deadline_misses=m['total_deadline_misses'],errors=m['errors'],
        failure_reasons=m['failure_reasons'],shutdown=m['shutdown'],
        raw_invalid_samples=int((~raw['valid']).sum()),
        initial_gate=m['pre_step_gates'])
    assert audit['actor_updates']==[0] and audit['critic_updates']==[0] and audit['actor_updates_enabled_count']==0
    audit['submitted_model_ids']=sorted(set(str(r['rl']['model']) for r in submitted))
    if plan['controller']=='balanced': assert audit['submitted_model_ids']==['deploy:5a521a196d84']
    starts=np.array([b[0]['rl']['target_segment_ns'] for _,b in groups], dtype=np.int64)
    targets=np.array([g[0] for g in groups])
    sel=(raw['timestamp_ns']>=starts[0])&(raw['timestamp_ns']<=submitted[-1]['decision_anchor_ns'])
    ts=raw['timestamp_ns'][sel]; fs=raw['mean'][sel]; good=raw['valid'][sel]
    dt=np.diff(ts,append=ts[-1])/1e9;dt=np.where(good&(dt<=.025),dt,0)
    target=targets[np.searchsorted(starts,ts,side='right')-1]
    audit['whole_evaluation']={'support_s':float(dt.sum()),'iae_Ns':float((abs(fs-target)*dt).sum()),
                               'mae_N':float((abs(fs-target)*dt).sum()/dt.sum()),'is_full_protocol':m['complete']}
    if not m['complete']:
        fault_rows=[r for r in rows if r.get('failure_reason')=='decision_expired']
        fault=fault_rows[0]; t0=fault['decision_anchor_ns']
        near=[r for r in rows if t0-1_500_000_000<=r['decision_anchor_ns']<=t0+100_000_000]
        t=np.array([(r['decision_anchor_ns']-t0)/1e9 for r in near])
        fig,axes=plt.subplots(3,1,figsize=(8,6.5),sharex=True,layout='constrained')
        axes[0].plot(t,[(r.get('rl_prediction') or {}).get('inference_ns',np.nan)/1e6 for r in near],'.-',color='#32658b',ms=3)
        axes[0].axhline(20,color='#b2654b',ls='--',label='Decision validity: 20 ms');axes[0].legend(loc='upper left')
        axes[0].set_ylabel('Inference wall time (ms)')
        axes[1].plot(t,[r['force_mean_N'] for r in near],'.-',color='#32658b',ms=3)
        axes[1].axhline(5,color='gray',ls=':');axes[1].set_ylim(4.9,5.1);axes[1].set_ylabel('Force (N)')
        axes[2].plot(t,[r.get('force_age_ns',np.nan)/1e6 for r in near],'.-',label='Force age',color='#32658b',ms=3)
        axes[2].plot(t,[r.get('loop_elapsed_s',np.nan)*1000 for r in near],'.-',label='Loop elapsed',color='#b58c62',ms=3)
        axes[2].axhline(40,color='gray',ls=':',label='Tick deadline: 40 ms');axes[2].set_ylabel('Time (ms)');axes[2].legend(loc='upper left')
        for ax in axes: ax.axvline(0,color='#b2654b',ls='--');ax.grid(alpha=.15)
        axes[-1].set_xlabel('Time from blocked decision (s)')
        fig.suptitle('R09 | decision expired; candidate was not sent',fontsize=12)
        save(fig,'R09_fault_timeline');plt.close(fig)
        return audit, []
    fig,axes=plt.subplots(5,4,figsize=(15,10.3),sharex='col',layout='constrained')
    fig.suptitle(f'{folder.name} | full down-step force, command, position and timing',fontsize=13)
    detail=[]
    for col,met in enumerate(m['down_steps']):
        block=groups[met['ordinal']][1]
        check,a=segment_metrics(block,raw,met['target_N'],met['t0_ns'],met['planned_duration_s'])
        for key in ('raw_final_entry_s','raw_mae_N','raw_iae_Ns'):
            assert check[key]==met[key], (folder.name,key)
        target=met['target_N']; rt=a['raw_t']; rf=a['raw_mean'];rv=a['raw_valid']
        first=met['raw_first_entry_s'];post=rt>=first; band=abs(rf-target)<=.1
        rd=np.diff(rt,append=rt[-1]);rd=np.where(rv&(rd<=.025),rd,0)
        tail=rt>=rt[-1]-5
        d={k:met[k] for k in ('target_N','repeat','ordinal','observed_duration_s','planned_duration_s','raw_first_entry_s','raw_first_dwell_0_5s','raw_final_entry_s','first_entry_s','final_entry_s','raw_mae_N','raw_iae_Ns','raw_support_s','raw_min_N','tail5_mae_N','tail5_sd_N','first_entry_then_exit_count','raw_max_gap_ms')}
        d.update(run_id=folder.name,controller=plan['controller'],initial_gate=m['pre_step_gates'][col]['pass_gate'],
            raw_undershoot_N=float(max(0,target-rf[rv].min())),raw_rebound_above_target_N=float(max(0,rf[post&rv].max()-target)),
            raw_post_first_outside_s=float(rd[post&~band].sum()),
            raw_exit_count=int(np.sum(band[:-1]&~band[1:]&rv[1:]&(np.diff(rt)<=.025))),
            raw_tail5_mae_N=float((abs(rf[tail]-target)*rd[tail]).sum()/rd[tail].sum()),
            raw_tail5_sd_N=float(np.std(rf[tail&rv])))
        detail.append(d)
        axes[0,col].set_title(f"{'5 to 3' if target==3 else '10 to 1'} N / #{met['repeat']}"+(' [gate failed]' if not d['initial_gate'] else ''))
        for k in (0,1):
            axes[k,col].plot(rt,rf,lw=.55,color='#32658b')
            axes[k,col].axhline(target,color='#555',ls=':',lw=.7)
            axes[k,col].axhspan(target-.1,target+.1,color='#e5edf0',zorder=-2)
        axes[0,col].set_ylim(target-.5,(5 if target==3 else 10)+.3)
        axes[1,col].set_ylim(target-.4,target+.4)
        axes[2,col].plot(a['send_t'],a['u_label_deg_s'],lw=.6,color='#b58c62')
        axes[3,col].plot(a['send_t'],a['q_sent_deg'],lw=.6,color='#b58c62',label='Reference')
        axes[3,col].plot(a['feedback_t'],a['q_measured_deg'],lw=.6,color='#32658b',label='Measured')
        axes[4,col].plot(a['t'],a['dt_control_s']*1000,lw=.6,color='#999',label='Control dt')
        axes[4,col].plot(a['t'],a['force_age_ns']/1e6,lw=.6,color='#32658b',label='Force age')
        for ax in axes[:,col]:
            ax.set_xlim(0,met['observed_duration_s']);ax.grid(alpha=.12)
            ax.axvline(first,color='#71877c',ls=':',lw=.7)
            if met['raw_final_entry_s'] is not None:ax.axvline(met['raw_final_entry_s'],color='#946f90',ls='--',lw=.8)
        axes[4,col].set_xlabel('Time from effective target change (s)')
        if folder.name=='R05_balanced' and met['repeat']==2 and target==1:
            gaps=np.flatnonzero(np.diff(a['t'])>.04)+1
            audit['control_raw_discrepancy']={'control_final_s':met['final_entry_s'],'raw_final_s':met['raw_final_entry_s'],
                'control_gaps_over_40ms':[{'time_s':float(a['t'][i]),'gap_ms':float((a['t'][i]-a['t'][i-1])*1000),'force_N':float(a['force_mean_N'][i])} for i in gaps],
                'interpretation':'Control continuity gate resets dwell even when Raw remains in band; not a late force excursion.'}
        np.savez_compressed(OUT/'source_data'/f"{folder.name}_{int(target)}_{met['repeat']}.npz",**a)
    for ax,label in zip(axes[:,0],('Force, full (N)','Force, zoom (N)','Command (deg/s)','Position (deg)','Timing (ms)')): ax.set_ylabel(label)
    axes[3,0].legend(fontsize=6);axes[4,0].legend(fontsize=6)
    fig.supxlabel('Dotted green: first Raw entry; dashed purple: final Raw entry. Raw maximum supported gap: 25 ms.',fontsize=8)
    pdf.savefig(fig);fig.savefig(OUT/'figures'/f'{folder.name}_aligned.png',dpi=150);fig.savefig(OUT/'figures'/f'{folder.name}_aligned.svg');plt.close(fig)
    return audit,detail


def main():
    assert (OUT/'STOP').exists(), 'This report only finalizes a stopped experiment'
    for d in ('figures','source_data'): (OUT/d).mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    registry=load(OUT/'formal_registry.json')
    assert registry['status']=='stopped_on_protection'
    runner_seal=load(OUT/'formal_runner_hashes.json')
    hash_audit={k:sha(OUT/k)==v for k,v in runner_seal.items()}
    hash_audit['balanced_deployment']=sha(FROZEN/'frozen/balanced/deployment.pt')==registry['balanced_sha256']
    hash_audit['frozen_ip']=sha(OUT/'final_ip.json')==registry['ip_final_config_sha256']
    assert all(hash_audit.values()),hash_audit
    source=load(FROZEN/'frozen/source_index.json')
    changed=[r['path'] for r in source if not (REPO/r['path']).exists() or sha(REPO/r['path'])!=r['sha256']]
    audits=[];detail=[]
    if '--render-only' in sys.argv:
        audits=load(OUT/'evidence_audit.json')['runs']
        detail=load(OUT/'comparison_table.json')
    else:
        with PdfPages(OUT/'figures/all_completed_runs_aligned.pdf') as pdf:
            for slot in registry['slots']:
                if slot['status'] not in ('complete','stopped'):continue
                folder=Path(slot['log_path']);print('Auditing '+folder.name,flush=True)
                a,d=audit_run(folder,pdf);audits.append(a);detail.extend(d)
    dump(OUT/'evidence_audit.json',{'hashes_unchanged':hash_audit,'source_files_checked':len(source),'source_files_changed':changed,'runs':audits})
    dump(OUT/'comparison_table.json',detail)
    resets=[]
    for folder in sorted(OUT.glob('reset_before_R*')):
        plan=load(folder/'plan.json');terminal=load(folder/'terminal.json');proof=load(folder/'contact_clear_proof.json')
        resets.append({'id':folder.name,'target_deg':plan['target_deg'],'speed_deg_s':plan['position_speed_deg_s'],
            'observed_position_deg':proof[-1]['q_measured_deg'],'observed_stable_s':(proof[-1]['decision_anchor_ns']-proof[0]['decision_anchor_ns'])/1e9,
            'max_abs_force_N':max(abs(r[k]) for r in proof for k in ('force_left_N','force_right_N')),
            'disabled_feedback_observed':terminal['disabled_feedback_observed'],'transport_closed':terminal['transport_closed'],
            'errors':terminal['errors'],'object_reseated':plan['object_reseated']})
    dump(OUT/'automatic_reset_summary.json',resets)
    summaries=[];pair_rows=[]
    for slot in registry['slots']:
        if slot['status']!='complete':continue
        ds=[d for d in detail if d['run_id'].startswith(slot['run_id']+'_')];ones=[d for d in ds if d['target_N']==1];three=ds[0]
        a=next(a for a in audits if a['run_id'].startswith(slot['run_id']+'_'))
        summaries.append({'run_id':slot['run_id'],'pair':slot['pair'],'controller':slot['controller'],'reset_method':slot['reset_method'],
            'three':three,'ones':ones,'mean_1N_mae_N':float(np.mean([d['raw_mae_N'] for d in ones])),
            'mean_1N_tail5_mae_N':float(np.mean([d['raw_tail5_mae_N'] for d in ones])),
            'min_1N_force_N':min(d['raw_min_N'] for d in ones),'settled_1N_count':sum(d['raw_final_entry_s'] is not None for d in ones),
            'all_initial_gates':all(d['initial_gate'] for d in ds),'whole_evaluation':a['whole_evaluation']})
    for pair in range(1,5):
        members=[r for r in summaries if r['pair']==pair];b=next(r for r in members if r['controller']=='balanced_B');ip=next(r for r in members if r['controller']=='I-P')
        pair_rows.append({'pair':pair,'reset_method':b['reset_method'],'all_initial_gates':b['all_initial_gates'] and ip['all_initial_gates'],
            'delta_mean_1N_mae_B_minus_IP_N':b['mean_1N_mae_N']-ip['mean_1N_mae_N'],
            'delta_3N_mae_B_minus_IP_N':b['three']['raw_mae_N']-ip['three']['raw_mae_N'],
            'delta_whole_evaluation_mae_B_minus_IP_N':b['whole_evaluation']['mae_N']-ip['whole_evaluation']['mae_N']})
    aggregate={}
    for ctrl in ('balanced_B','I-P'):
        ss=[r for r in summaries if r['controller']==ctrl]
        aggregate[ctrl]={'independent_sessions':len(ss),'same_bottle':True,'settled_1N':sum(r['settled_1N_count'] for r in ss),'attempted_1N':3*len(ss),
            'settled_3N':sum(r['three']['raw_final_entry_s'] is not None for r in ss),'attempted_3N':len(ss),
            'mean_run_1N_mae_N':float(np.mean([r['mean_1N_mae_N'] for r in ss])),
            'mean_run_3N_mae_N':float(np.mean([r['three']['raw_mae_N'] for r in ss])),
            'mean_run_whole_evaluation_mae_N':float(np.mean([r['whole_evaluation']['mae_N'] for r in ss]))}
    pilot=[]
    for folder in sorted(OUT.glob('P0*_*')):
        m=load(folder/'metrics.json');pilot.append({'run_id':folder.name,'kp':m['plan']['kp'],'ki':m['plan']['ki'],
            'steps':[{k:d[k] for k in ('target_N','repeat','raw_final_entry_s','raw_mae_N','raw_min_N')} for d in m['down_steps']],
            'complete':m['complete'],'errors':m['errors'],'excluded_from_formal':True})
    dump(OUT/'pilot_comparison_all.json',pilot)
    summary={'status':'stopped_on_protection','completed_pairs':4,'planned_pairs':6,'fully_gate_matched_pairs':3,
        'aggregate_descriptive_only_includes_failed_initial_gate':aggregate,'runs':summaries,'paired_differences':pair_rows,
        'analysis_limit':'Four completed pairs; two manual-reset and two fixed-angle contact-reset pairs. Three within-run drops are not independent runs. R05 drop3 initial gate failed and retained. No superiority or generalization claim.',
        'fault':load(OUT/'fault_audit.json'),'not_run':['R10','R11','R12']}
    dump(OUT/'partial_summary.json',summary)
    # Show every observed endpoint; unresolved windows are symbols at the boundary, not observed times.
    fig,axes=plt.subplots(1,2,figsize=(11,6.4),layout='constrained')
    for i,r in enumerate(summaries):
        color='#32658b' if r['controller']=='balanced_B' else '#b58c62'
        for j,d in enumerate(r['ones']):
            value=d['raw_final_entry_s'];axes[0].scatter(45 if value is None else value,i+(j-1)*.16,c=color,marker='>' if value is None else ('x' if not d['initial_gate'] else 'o'),s=32)
        d=r['three'];value=d['raw_final_entry_s'];axes[1].scatter(60 if value is None else value,i,c=color,marker='>' if value is None else 'o',s=32)
    for ax,lim,title in zip(axes,(45,60),('10 to 1 N | three drops per session','5 to 3 N | one drop per session')):
        ax.set_yticks(range(8),[r['run_id']+' '+('B' if r['controller']=='balanced_B' else 'I-P')+' / '+('manual' if r['reset_method']=='manual' else 'auto -255 deg') for r in summaries]);ax.invert_yaxis();ax.set_xlim(-1,lim+2)
        ax.set_title(title);ax.set_xlabel('Final Raw entry into +/-0.1 N (s)');ax.axvline(lim,color='gray',ls=':');ax.grid(axis='x',alpha=.15);ax.axhline(3.5,color='gray',lw=.6)
    fig.suptitle('Four completed pairs | >: not settled in window; x: initial gate failed',fontsize=12)
    save(fig,'partial_comparison');plt.close(fig)
    run_table=[]
    for r in summaries:
        run_table.append([r['run_id'],r['pair'],'B' if r['controller']=='balanced_B' else 'I-P','手动' if r['reset_method']=='manual' else '自动 −255°',n(r['three']['raw_final_entry_s']),'/'.join(n(d['raw_final_entry_s']) for d in r['ones']),n(r['mean_1N_mae_N'],4),n(r['min_1N_force_N'],3),n(r['mean_1N_tail5_mae_N'],4),'全通过' if r['all_initial_gates'] else '第3次10→1未通过'])
    for rid in ('R09','R10','R11','R12'):
        slot=next(s for s in registry['slots'] if s['run_id']==rid)
        run_table.append([rid,slot['pair'],slot['controller'],'自动 −255°' if rid=='R09' else '未执行','保护停止' if rid=='R09' else '未执行','—','—','—','—','无降力数据'])
    headers=['运行','对','控制器','重置','5→3持续入带 s','10→1持续入带 s（3次）','1 N全段MAE均值 N','1 N最低力 N','1 N末5s MAE均值 N','起始条件']
    detail_table=[]
    for d in detail:
        detail_table.append([d['run_id'],f"{int(d['target_N'])}N #{d['repeat']}",n(d['raw_first_entry_s']),n(d['raw_final_entry_s']),n(d['final_entry_s']),n(d['raw_mae_N'],4),n(d['raw_iae_Ns'],3),n(d['raw_undershoot_N'],3),n(d['raw_rebound_above_target_N'],3),n(d['raw_post_first_outside_s']),d['raw_exit_count'],n(d['raw_tail5_mae_N'],4),'通过' if d['initial_gate'] else '未通过'])
    paired_table=[[r['pair'],r['reset_method'],'通过' if r['all_initial_gates'] else '部分未通过',n(r['delta_mean_1N_mae_B_minus_IP_N'],4),n(r['delta_3N_mae_B_minus_IP_N'],4),n(r['delta_whole_evaluation_mae_B_minus_IP_N'],4)] for r in pair_rows]
    fault=summary['fault']
    figure_links=''.join(f'<details><summary>{r["run_id"]} 全程对齐曲线</summary><img src="figures/{next(s["run_id"] for s in audits if s["run_id"].startswith(r["run_id"]+"_"))}_aligned.png"></details>' for r in summaries)
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>11月10日 Force-VLA 实机部分结果</title>
<style>body{{font:15px/1.65 "Microsoft YaHei",sans-serif;color:#26313a;max-width:1400px;margin:32px auto;padding:0 24px}}h1{{font-size:26px}}h2{{font-size:19px;margin-top:30px}}table{{border-collapse:collapse;width:100%;font-size:12px}}th,td{{border-bottom:1px solid #dde3e8;padding:7px;text-align:left}}th{{background:#edf1f4}}img{{max-width:100%}}.stop{{border-left:5px solid #ac614b;background:#faf1eb;padding:16px}}.meta{{font-size:12px;color:#59636d}}code{{overflow-wrap:anywhere}}details{{margin:16px 0}}</style>
<h1>11 月 10 日 Force-VLA：4/6 对完成，R09 保护停止</h1>
<p class="stop">R09 在5 N保力 {fault['elapsed_evaluation_s']:.2f} s 触发 decision_expired。推理计时 {fault['inference_wall_ms']:.2f} ms 超过20 ms决策有效期，候选动作未发送。收到新鲜 status_code=0 失能反馈并关闭通信；未再执行自动张开或后续实验。机械静止和独立断电未由软件证实。</p>
<p>正式完成 R01–R08，共4对；R09失败留档，R10–R12未执行。3对全部满足各降力段起始条件。R05第三次10→1前3 s最低9.887 N，未达到9.9 N下界，保留并标注。6对目标未完成，不能宣称 balanced B 优于 I-P。</p>
<h2>冻结、预实验与重置</h2>
<p>I-P 分别试验原参数、Kp降至1.25、Ki降至6，随后以原参数完成独立7分钟定版复核。降Kp使1 N持续入带从预实验6.43 s延长到33.33 s；降Ki为10.95 s且全程误差更高。因此冻结 Kp=2.5、Ki=12、积分死区0.03 N。定版复核的三次1 N持续入带为4.63/8.26/19.84 s，仍有变异；不称为最优参数。四次预实验均不计入正式比较。</p>
<p>balanced B 权重从未更新。R01–R04手动重置；按用户授权，R05–R09前自动张开至−255°，沿用150°/s位置速度。五次均观测到位置约−255.038°、两指力绝对值&lt;0.1 N至少1 s，然后失能关闭。自动重置不重新放置物体；是同一只瓶子的重新接触，不是独立物体或独立摆位样本。每对重置方式一致，手动与自动分层解释。动作范围和安全限制未改。</p>
<p class="meta">balanced SHA256：<code>{registry['balanced_sha256']}</code><br>I-P final_ip.json SHA256：<code>{registry['ip_final_config_sha256']}</code><br>源码快照检查：{len(source)}个文件，变更{len(changed)}个；正式运行器3个封存哈希均一致。Actor/Critic更新均为0。来源、reviewed配置、控制/Raw文件哈希及终止证据见 <a href="evidence_audit.json">证据审计</a>。位置模式软件定向测试3项通过（63项未选）；实机自动张开另有5次独立验证，见 <a href="position_mode_verification.json">软件验证</a> 和 <a href="automatic_reset_summary.json">实机重置记录</a>。</p>
<h2>全部正式尝试</h2>{table(headers,run_table)}
<p class="meta">力为两指均值。主指标使用约400 Hz Raw；持续入带指最后一次进入±0.1 N后一直保持到观测段末，且至少0.5 s。未稳定：在1 N约45 s/3 N约60 s观察窗内未满足，不替换成45/60 s实测值。实际末端随控制周期有约数十毫秒偏移，逐段时长保存在JSON中。1 N的MAE均值为每次45 s全段MAE的运行内平均，包含起始9 N误差；末5 s均值与此分列。</p>
<img src="figures/partial_comparison.png">
<h2>逐对差值与安全事件</h2>{table(['对','重置方式','所有起始条件','1 N全段MAE差 B−I-P N','3 N全段MAE差 B−I-P N','整段7分钟MAE差 B−I-P N'],paired_table)}
<p>差值正值表示B误差更大，负值表示B更小。前两对为手动、后两对为自动，且第3对有一个起始条件失败，不合并为同质样本。每次内部的3次降力不可计为3次独立重置；本报告不做显著性或泛化判断。已完成8次无stale_force、无保护事件、无deadline miss、无动作限幅；R09有1次decision_expired保护事件（连续两行记录同一故障），无stale_force、无deadline miss。</p>
<h2>反复出带与时序复核</h2>
<p>本次B在10→1 N后仍出现反复出带；1 N最低力约0.803–0.882 N，持续入带跨越2.46–43.34 s，不能用最后5秒的小误差掩盖瞬态。5→3 N也从1.21 s到54.61 s，另一次在60 s窗内未稳定。先前离线回放已把主要动作脉冲定位到Actor的短窗标量力变化率输入，并观察到约2.7–3.1 Hz力/动作/位置耦合振荡；内环延迟、摩擦回差和物体形变贡献尚未拆分。详见 <a href="../offline_freeze_20261110_01/report.html">离线对齐与原因清单</a>。</p>
<p>R05第二次1 N段：Raw最终入带11.667 s，而50 Hz兼容指标为40.041 s。后者在40.041 s附近被略超40 ms的控制采样间隔打断，当时力仍在带内；这不是40 s时再次出带。Raw主指标和控制连续性指标必须分开。</p>
<p>R09故障时力4.977 N、力龄1.02 ms，反馈龄0.087 ms，候选速度+0.190°/s；此前推理最大8.867 ms，本次28.058 ms。循环耗时37.258 ms仍低于40 ms tick deadline，决策过期和deadline miss是不同门限。异常定位到predict_speed墙钟区间；计算与线程调度等待尚未区分。保持原20 ms门限，先离线复现时序并调查调度/推理，不据此直接放宽保护。</p>
<img src="figures/R09_fault_timeline.png"><p><a href="fault_audit.json">R09故障审计</a> · <a href="R09_balanced/terminal.json">终止记录</a> · <a href="STOP">停止锁</a></p>
<h2>逐段可追溯表与曲线</h2>{table(['运行','目标/重复','Raw首次 s','Raw持续 s','Control持续 s','Raw全段MAE N','Raw IAE N·s','最大欠冲 N','入带后上冲 N','入带后带外 s','Raw出带次数','Raw末5sMAE N','起始条件'],detail_table)}
<p class="meta">原始采样未平滑，Raw缺口&gt;25 ms和无效样本打断持续性；Control兼容指标还要求相邻tick连续且间隔≤40 ms。欠冲=max(目标−全段最小力,0)；入带后上冲=max(首次入带后最大力−目标,0)。曲线中力用采样时刻，动作使用发送时刻，反馈使用接收时刻，共用有效目标切换为零点。JSON保留完整精度，NPZ保留对齐源数据。</p>
{figure_links}<p><a href="figures/all_completed_runs_aligned.pdf">8次全程曲线PDF</a> · <a href="comparison_table.json">完整对照数据JSON</a> · <a href="partial_summary.json">分组汇总</a> · <a href="pilot_comparison_all.json">全部预实验</a></p>
<h2>论文证据边界与下一步</h2>
<p>已完成：冻结策略在单瓶台架控制、I-P单独预实验与定版、4对重复会话、自动固定角度重置验证、两种降力段Raw/动作/时序对齐和失败留档。尚未核实：本轮VLA整链路接入、跨物体/跨摆位测试、独立安全保护的实际触发验证；现场监护和独立保护到位属于操作者确认。当前结果不能替代上述证据。</p>
<p>策略决策：暂不选择最终赢家，也不修改balanced B或I-P冻结件。先处理R09推理时序波动；随后若重新授权实机，应保持原安全限制、确认现场条件、使用新的尝试ID，并保留R09失败及本次停止原因。力变化率平滑/约束只能作为另立版本的候选，经离线验证后再安排受监护实机，不能回写本组冻结对照。11月15日基线检查应明确：6对未完成、VLA/跨物体证据未补齐。</p>
<p class="meta">本报告生成于 {datetime.now().astimezone().isoformat(timespec='seconds')}；程序仅离线读取日志。<a href="figures/one_page_record.pdf">一页实验记录PDF</a></p></html>'''
    (OUT/'report.html').write_text(body,encoding='utf-8')
    # One-page Chinese record, with all eight completed runs and failure status.
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    fig=plt.figure(figsize=(8.27,11.69),facecolor='white')
    fig.text(.065,.955,'11 月 10 日 Force-VLA 实验记录',fontsize=18,weight='bold')
    fig.text(.065,.919,'4/6 对完成 · R09 decision_expired 后停止',fontsize=13,color='#a5533d',weight='bold')
    sections=[(.882,'冻结与方法',[
        'I-P：Kp=2.5，Ki=12，死区0.03 N；比较另两组参数后保留原参数。',
        'P01–P04 为独立预实验/定版复核，均排除于正式比较；balanced B 无更新。',
        '7分钟序列：5 N×180 s → 3 N×60 s → [10 N×15 s → 1 N×45 s] ×3。',
        '同一瓶子；R01–R04 手动，R05–R09 前自动张开−255°、150°/s。',
        '自动重置验证双指力绝对值<0.1 N持续≥1 s；未重新摆放，安全限制不变。']),
        (.687,'全部完成运行：Raw持续入带时间（秒）',[])]
    for y,title,lines in sections:
        fig.text(.065,y,title,fontsize=11,weight='bold')
        for i,line in enumerate(lines):fig.text(.065,y-.028*(i+1),line,fontsize=9)
    ax=fig.add_axes([.065,.445,.87,.22]);ax.axis('off')
    cells=[[r['run_id'],'B' if r['controller']=='balanced_B' else 'I-P',n(r['three']['raw_final_entry_s']),'/'.join(n(d['raw_final_entry_s']) for d in r['ones'])] for r in summaries]
    tt=ax.table(cellText=cells,colLabels=['运行','控制器','5→3 N','10→1 N（3次）'],loc='upper left',bbox=[0,0,1,1],colWidths=[.12,.13,.2,.55]);tt.auto_set_font_size(False);tt.set_fontsize(8.5)
    for (row,col),cell in tt.get_celld().items():
        cell.set_edgecolor('#dce2e5');cell.set_linewidth(.5)
        if row==0:cell.set_facecolor('#edf1f4')
    fig.text(.065,.419,'未稳定=观察窗内未满足持续入带；R05第三次1 N起始力条件失败并保留。',fontsize=8.5)
    fig.text(.065,.395,'Raw：±0.1 N保持到观测段末且≥0.5 s；1 N窗约45 s，3 N窗约60 s。',fontsize=8.5)
    fig.text(.065,.356,'停止证据与解释',fontsize=11,weight='bold')
    lines=['R09 在5 N保力52.34 s触发决策过期：推理28.06 ms > 有效期20 ms。',
        '力4.977 N，力龄1.02 ms；候选未发送；循环37.26 ms < deadline 40 ms。',
        '收到新鲜失能反馈status_code=0，通信关闭。未再张开；R10–R12未执行。',
        '尚未区分计算开销与线程等待；软件未独立证实机械静止或物理断电。']
    for i,line in enumerate(lines):fig.text(.065,.328-i*.025,line,fontsize=9)
    fig.text(.065,.211,'结论与11月15日缺口',fontsize=11,weight='bold')
    for i,line in enumerate(['首次入带后仍反复出带；5→3也有明显变异。4对中仅3对全过起始检查。',
        '保留全部结果，无优势/泛化宣称。先定位推理时序，不放宽安全门限。',
        'VLA整链路、跨物体、跨摆位及独立保护实触发：本轮均未核实。']):fig.text(.065,.183-i*.025,line,fontsize=9)
    fig.text(.065,.084,'B SHA256: '+registry['balanced_sha256'],fontsize=6.8)
    fig.text(.065,.066,'I-P SHA256: '+registry['ip_final_config_sha256'],fontsize=6.8)
    fig.text(.065,.043,'完整表、全程误差/欠冲/末段误差、8次对齐图、R09失败及来源：同目录 report.html',fontsize=8,color='#59636d')
    save(fig,'one_page_record');plt.close(fig)
    files=[]
    for p in sorted(OUT.rglob('*')):
        if p.is_file() and (p.parent==OUT or p.parent.name in ('figures','source_data')) and p.name!='delivery_manifest.json':
            files.append({'path':str(p.relative_to(OUT)),'bytes':p.stat().st_size,'sha256':sha(p)})
    dump(OUT/'delivery_manifest.json',{'status':'partial_stopped','generated_at':datetime.now().astimezone().isoformat(),'files':files})
    print(json.dumps({'summary':aggregate,'paired_differences':pair_rows,'source_changed':changed,'report':str(OUT/'report.html')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
