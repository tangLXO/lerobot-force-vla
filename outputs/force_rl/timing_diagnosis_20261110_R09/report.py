"""Render the bounded timing diagnosis from immutable recorded and replay evidence."""
import hashlib,html,json
from datetime import datetime
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
BASE=OUT.parent/'matched_repeat_20261110_01'
FREEZE=OUT.parent/'offline_freeze_20261110_01'
ROOT=OUT.parents[2]
def load(p):return json.loads(Path(p).read_bytes())
def dump(name,x):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def table(headers,rows):
    return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
def main():
    labels=[('baseline_phases','R09全部输入，无记录负载'),('fault_frame_paced','故障帧，50 Hz'),
        ('fault_frame_sidecar','故障帧 + 实际Sidecar/Fake'),('fault_frame_both_recorders','故障帧 + Sidecar与Trace/Fake'),
        ('both_recorders_core8','相同记录负载，推理固定核心8'),('both_recorders_core8_nohooks','固定核心8，去掉分阶段计时钩子'),
        ('json_positive_control','核心8 + 人工JSON线程竞争'),('json_switch1ms','同上，解释器切换间隔1 ms'),
        ('json_process_isolation','同样JSON负载移至独立进程')]
    runs=[load(OUT/(k+'.json')) for k,_ in labels]
    recorded=load(OUT/'recorded_timing_audit.json');arrival=load(OUT/'arrival_audit.json')
    topology={r['logical_processor']:r['efficiency_class'] for r in load(OUT/'cpu_topology.json')}
    baseline=[json.loads(l) for l in (OUT/'baseline_phases_calls.jsonl').read_text().splitlines()]
    core_groups=defaultdict(list)
    for r in baseline:
        if r['core_start']==r['core_end']:core_groups[topology[r['core_start']]].append(r['wall_ms'])
    core_summary={str(k):dict(n=len(v),median_ms=float(np.median(v)),p95_ms=float(np.percentile(v,95))) for k,v in core_groups.items()}
    nohooks=load(OUT/'both_recorders_core8_nohooks.json')
    nohooks_calls=[json.loads(l) for l in (OUT/'both_recorders_core8_nohooks_calls.jsonl').read_text().splitlines()]
    for r in runs:assert r['maximum_prediction_error_deg_s']<.002
    frozen_manifest=load(BASE/'formal_registry.json')
    invariants={p:sha(ROOT/p)==h for p,h in load(OUT/'source_hashes.json').items()}
    invariants['balanced_weights']=sha(FREEZE/'frozen/balanced/deployment.pt')==frozen_manifest['balanced_sha256']
    invariants['final_ip']=sha(BASE/'final_ip.json')==frozen_manifest['ip_final_config_sha256']
    invariants['stop_latch_present']=(BASE/'STOP').exists()
    assert all(invariants.values())
    methods={
        'physical_hardware_access':False,'fake_recording_scope':'Existing RLSidecarRecorder + BenchTrace + FakeForceSensor, 50 Hz completed-frame publication. No serial, no Modbus, no ForceRuntime actuation, no learner process. Actor inputs remain the saved R09 real observations, independent of the Fake sensor used to exercise recording.',
        'replay_windows':len(load(OUT/'R09_input_index.json')),'prediction_count':sum(r['summary']['wall_ms']['n'] for r in runs),
        'maximum_output_error_deg_s':max(r['maximum_prediction_error_deg_s'] for r in runs),
        'threads':'torch intra-op=1; inter-op=14; CPU actor, unchanged weights. Affinity/switch changes were diagnostic-process-only and restored or ended on process exit.',
        'clock_caveat':'QueryThreadCycleTime counts are not converted to elapsed time. Windows thread_time_ns was quantized at 15.625 ms here; per-call zeros do not mean zero CPU work.',
        'comparison_caveat':'Sequential, nonrandomized mechanism probes of different workloads; no statistical or production-reliability claim. Zero observed overruns in 1500/3000 calls do not establish zero failure risk.',
        'native_sampling_caveat':'FakeForceSensor is an in-process Python thread, while real X518 acquisition uses a child process. Real serial I/O, full Owner scheduling and learner are absent.',
        'source_invariants':invariants}
    summary={'conclusion':'Runtime waiting/preemption is a demonstrated source of >20 ms inference wall-time in offline replay. R09 is consistent with runtime latency variation, but its unique wait source is not proven.',
        'confirmed':['R09 decision-expiry guard rejected an unsent candidate; 160-point window valid, pack 0.4875ms, force age1.0174ms.',
            '2618 causal inputs replayed with identical speeds; fault input is not deterministically slow in isolation.',
            'Normal GRU CPU cost differs by Windows efficiency class; pinning the inference thread alone does not prevent long tails.',
            'With real recorder code and a Fake sensor, fixed-core replay reproduced 53.1441ms; removing phase hooks still reproduced 38.1367ms.',
            'The three no-hook >20ms calls had no overlapping GC or measured Raw Parquet flush; other locking, serialization and scheduling remain possible.',
            'Raw acquisition completion interval reached12.6109ms contemporaneously; parent delivery max2.0839ms in the +/-100ms neighborhood, not a large parent IPC backlog.'],
        'unresolved':['R09 lacks thread CPU cycles, core IDs, exact inference start/end, GC markers and CSwitch/ReadyThread trace.',
            'Cannot distinguish OS ready-queue preemption from GIL/native lock waits in historical R09.',
            'GC/Raw flush negative findings apply to observed offline outliers only; historical R09 did not record those markers.'],
        'wpr_attempt':{'command':'wpr -start CPU -filemode','exit_code':1,'error_code':'0xc5585011','message':'Failed to enable the policy to profile system performance.','current_token_administrator':False,'after_status':'WPR is not recording','next_capture_script':'capture_scheduler.ps1','profile_includes':['CSwitch','ReadyThread','SampledProfile','ThreadPriority']},
        'policy_decision':'Keep hardware stopped. Do not increase decision validity, deploy affinity/switch changes as a fix, or alter either frozen controller. Collect scheduler evidence first.',
        'methods':methods,'core_class_summary':core_summary,'probes':[{'name':label,'file':key+'.json','timing':r['summary']['wall_ms']} for (key,label),r in zip(labels,runs)],
        'sources':{'windows_cycles':'https://learn.microsoft.com/en-us/windows/win32/api/realtimeapiset/nf-realtimeapiset-querythreadcycletime','windows_cpu_classes':'https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-system_cpu_set_information','python_switch_interval':'https://docs.python.org/3.12/library/sys.html#sys.setswitchinterval'}}
    dump('diagnosis.json',summary)
    dump('methods.json',methods)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':9,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,6),layout='constrained',gridspec_kw={'width_ratios':[1.2,1]})
    short=['All R09 inputs','Fault input, 50 Hz','+ Sidecar / Fake','+ Sidecar + Trace / Fake','Recorders, core 8','Core 8, no phase hooks','JSON thread / core 8','JSON thread / switch 1 ms','JSON separate process']
    for i,r in enumerate(runs):
        s=r['summary']['wall_ms'];axes[0].plot([s['median'],s['p95']],[i,i],color='#32658b',lw=3)
        axes[0].scatter([s['median']],[i],color='#32658b',s=22)
        axes[0].scatter([s['max']],[i],marker='x',color='#b58c62',s=45)
        axes[0].text(59,i,f"{s['over20']}/{s['n']}",va='center',fontsize=8,ha='right')
    axes[0].set_yticks(range(len(runs)),short);axes[0].invert_yaxis();axes[0].set_xlim(0,60);axes[0].axvline(20,color='#a95d4c',ls='--',lw=1)
    axes[0].set_title('a  Offline latency probes\nline: median to p95; x: maximum; count: >20 ms',loc='left',fontsize=10)
    axes[0].set_xlabel('Inference wall time (ms)');axes[0].grid(axis='x',alpha=.15)
    wall=np.array([r['wall_ms'] for r in nohooks_calls]);cyc=np.array([r['thread_cycles']/1e6 for r in nohooks_calls]);long=wall>20
    axes[1].scatter(wall[~long],cyc[~long],s=9,alpha=.18,color='#32658b')
    axes[1].scatter(wall[long],cyc[long],s=48,marker='x',color='#b58c62',label='>20 ms, no GC overlap')
    axes[1].axvline(20,color='#a95d4c',ls='--',lw=1);axes[1].set_xlim(0,42)
    axes[1].set_xlabel('Inference wall time (ms)');axes[1].set_ylabel('Owner thread cycles (million; not milliseconds)')
    axes[1].set_title('b  Fixed core 8, no phase hooks\n3,000 calls with actual recorder code / Fake sensor',loc='left',fontsize=10)
    axes[1].legend(fontsize=8);axes[1].grid(alpha=.15)
    fig.suptitle('Runtime delays can exceed decision validity without proportional CPU work',fontsize=13)
    for ext in ('png','svg','pdf'):fig.savefig(OUT/f'timing_diagnosis.{ext}',dpi=180)
    plt.close(fig)
    # Retain the source/arrival timestamps around the original fault separately from replay evidence.
    fig,ax=plt.subplots(figsize=(9,2.8),layout='constrained')
    rr=arrival['rows'];measurement=np.array([r['measurement_ms'] for r in rr]);receipt=np.array([r['arrival_ms'] for r in rr])
    for x,y in zip(measurement,receipt):ax.plot([x,y],[0,1],color='#c8ced2',lw=.8)
    ax.scatter(measurement,np.zeros(len(rr)),s=16,color='#32658b',label='Acquisition complete in child')
    ax.scatter(receipt,np.ones(len(rr)),s=16,color='#b58c62',label='Published in parent')
    ax.axvline(0,color='#777',ls=':');ax.axvspan(0,28.0576,color='#edf1f4',zorder=-3)
    ax.set_yticks([0,1],['Child acquisition','Parent publication']);ax.set_xlim(-30,60);ax.set_xlabel('Time from R09 decision anchor (ms)')
    ax.set_title('Original R09 Raw timing | 12.61 ms acquisition gap; short parent delivery latency',loc='left',fontsize=11)
    fig.supxlabel('Shaded interval is approximate: exact inference start/end were not recorded.',fontsize=8)
    for ext in ('png','svg','pdf'):fig.savefig(OUT/f'R09_raw_arrival.{ext}',dpi=180)
    plt.close(fig)
    rows=[[label,r['summary']['wall_ms']['n'],f"{r['summary']['wall_ms']['median']:.2f}",f"{r['summary']['wall_ms']['p95']:.2f}",f"{r['summary']['wall_ms']['max']:.2f}",r['summary']['wall_ms']['over20']] for (_,label),r in zip(labels,runs)]
    historical=[[r['run'],r['phases']['inference_ms']['n'],f"{r['phases']['inference_ms']['median']:.2f}",f"{r['phases']['inference_ms']['p95']:.2f}",f"{r['phases']['inference_ms']['max']:.2f}",r['phases']['inference_ms']['over20']] for r in recorded]
    headers=['条件','推理次数','中位数 ms','p95 ms','最大 ms','超过20 ms次数']
    links=' · '.join(f'<a href="{key}.json">{label}</a>' for key,label in labels)
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>R09 离线时序定位</title>
<style>body{{font:15px/1.7 "Microsoft YaHei",sans-serif;max-width:1150px;margin:35px auto;padding:0 24px;color:#26313a}}h1{{font-size:26px}}h2{{font-size:19px;margin-top:28px}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:8px;border-bottom:1px solid #dce3e8;text-align:left}}th{{background:#edf1f4}}img{{max-width:100%}}.callout{{padding:16px;background:#edf2f5;border-left:5px solid #32658b}}.note{{font-size:12px;color:#59656e}}code{{overflow-wrap:anywhere}}</style>
<h1>R09：已定位到运行时延迟层，唯一根因尚未证实</h1>
<p class="callout">离线重放证明：同一真实输入、同一冻结模型可以因运行时等待而超过20 ms，分阶段钩子移除后仍出现38.14 ms峰值。R09本身缺少调度与线程执行量记录，无法把其28.06 ms唯一归因于Windows抢占、GIL或原生锁。实机停止锁保留，未修改安全门限、权重、I-P或生产源码。</p>
<h2>原始故障事实</h2>
<p>R09在5 N保力52.34 s触发decision_expired，候选未发送。推理28.0576 ms，历史窗打包0.4875 ms；160个有效点覆盖约0.3971 s，力4.9769 N，力龄1.0174 ms。循环37.2575 ms低于40 ms tick deadline，但决策有效期是20 ms，因此保护行为符合现有定义。它不是stale_force，也不是本次输入长度突然增加。</p>
{table(headers,historical)}
<p>已校验五次运行原始Control文件，以及R09 Raw文件的哈希。前四次共84,061次推理未超过20 ms；R09有一次越限。故障附近的采样完成间隔也达到12.6109 ms；父进程送达延迟在±100 ms范围内最大2.0839 ms。主进程仍接收到若干新样本，不能解释成整个进程连续冻结28 ms；采集完成变慢也可能包含网络/设备响应，不能凭此证明OS停顿。</p>
<img src="R09_raw_arrival.png"><p class="note">采样时间由子进程完成读取后打点；arrival由父进程发布时打点。推理精确起止未记录，阴影仅为近似决策区间。来源：<a href="arrival_audit.json">Raw到达审计</a>、<a href="fault_row.json">故障完整行</a>。</p>
<h2>离线重复与干预</h2>
<p>重建2,618个真实因果窗口，逐一检查序号、计数和最新力值。9组诊断共{methods['prediction_count']:,}次推理，输出相对记录的最大误差为0°/s。Actor输入始终来自真实R09；仅记录负载使用仓库FakeForceSensor，未连接夹爪或X518。所有预热与首个Raw落盘在计时前完成。各条件顺序执行，非随机重复比较，表中计数不能当作实机故障率或修复证明。</p>
{table(headers,rows)}<img src="timing_diagnosis.png">
<h2>已经缩小的范围</h2>
<ul><li><strong>不是可重复的特定输入慢路径：</strong>故障帧独立按50 Hz重放3,000次最大12.21 ms，全部输出一致；整个R09输入也能精确重放。</li>
<li><strong>常规耗时有核心类别影响：</strong>Windows CPU-set信息显示逻辑0–11为效率类别1，12–19为类别0。同起止核心的基线样本中位数分别约{core_summary['1']['median_ms']:.2f}/{core_summary['0']['median_ms']:.2f} ms。这解释了部分3/6 ms分布，不能解释28 ms尖峰。固定核心8后仍出现53.14 ms；去掉阶段钩子后仍38.14 ms，所以不能直接部署绑核作为解决方案。</li>
<li><strong>等待可显著放大墙钟耗时：</strong>无阶段钩子的34.55 ms调用仅约1,029万线程周期，接近该条件中位1,021万周期；没有同比增加的执行量。实际记录代码+Fake传感器的三次越20 ms调用，均无重叠GC或被测Raw Parquet flush；这只排除了这些离线峰值中的相应事件。</li>
<li><strong>GIL竞争是已复现机制，尚非R09定案：</strong>人工JSON线程负载产生31.01 ms和4次越限；改1 ms解释器切换间隔仍有26.85 ms。相同人工负载移到独立进程后该1,500次未越限，最大16.34 ms。这支持进程隔离值得进一步验证，但人工负载并不等于R09当时的记录线程调度。</li></ul>
<p class="note">线程周期仅用于比较执行量，不换算成毫秒。Windows thread_time_ns在本机呈15.625 ms量化，单次显示0不代表没执行。参见 <a href="https://learn.microsoft.com/en-us/windows/win32/api/realtimeapiset/nf-realtimeapiset-querythreadcycletime">Microsoft线程周期说明</a>、<a href="https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-system_cpu_set_information">CPU效率类别定义</a>。Python切换间隔不是强制实时期限，见 <a href="https://docs.python.org/3.12/library/sys.html#sys.setswitchinterval">官方文档</a>。</p>
<h2>尚缺的决定性证据与已准备的下一步</h2>
<p>需要同时记录Owner线程的CSwitch/ReadyThread、采样调用栈、PID/TID和推理起止，区分“Ready但未获CPU”和“主动等待GIL/原生锁”。已尝试 <code>wpr -start CPU -filemode</code>，返回0xc5585011：Failed to enable the policy to profile system performance；当前令牌非管理员，WPR最终状态为未录制。System日志13:20:30–13:22:00无匹配的严重/错误/警告记录，不能据此排除短暂调度停顿。</p>
<p>已准备 <a href="capture_scheduler.ps1">capture_scheduler.ps1</a>：在管理员PowerShell中运行，执行3分钟纯离线重放并保存ETL与每次推理日志。脚本检查现有WPR会话，保留实验STOP锁，只使用Fake传感器；不访问实机、不调整系统长期亲和性或优先级。脚本尚未执行，不能称调度追踪完成。</p>
<p>策略决策：保留当前冻结对照及R09失败；不放宽20 ms门限，不把绑核/缩短切换间隔/进程隔离直接当作已验证修复。先补调度证据，再选择最小实现变更与离线回归；现场条件重新确认且时序修复验证后，才讨论剩余实机对照。</p>
<h2>复核与文件</h2>
<p>生产源码6个关键文件、balanced权重及I-P冻结哈希均未改变；实机停止锁仍存在。此次是离线机制诊断，不是新增实机验证或pytest单元测试。现有正式结果仍为4/6对完成。</p>
<p><a href="diagnosis.json">结构化结论</a> · <a href="methods.json">方法与边界</a> · <a href="recorded_timing_audit.json">原始时序审计</a> · <a href="timing_diagnosis.pdf">诊断图PDF</a> · <a href="replay.py">可复现实验脚本</a> · <a href="../matched_repeat_20261110_01/report.html">正式对照报告</a></p>
<details><summary>各诊断完整结果</summary>{links}</details><p class="note">生成于 {datetime.now().astimezone().isoformat(timespec='seconds')}；原始日志和冻结件未覆盖。</p></html>'''
    (OUT/'diagnosis.html').write_text(body,encoding='utf-8')
    dump('wpr_attempt.json',summary['wpr_attempt'])
    print(json.dumps({'calls':methods['prediction_count'],'max_prediction_error':methods['maximum_output_error_deg_s'],'core_classes':core_summary,'all_invariants_unchanged':all(invariants.values()),'report':str(OUT/'diagnosis.html')},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
