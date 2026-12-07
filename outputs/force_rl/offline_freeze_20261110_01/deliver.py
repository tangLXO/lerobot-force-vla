"""Assemble offline evidence, diagnostic figures, and the unstarted repeat protocol."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import OUT, GROUPS, LABELS, dump, load, save, stats


def num(v, digits=3):
    return "未稳定" if v is None else f"{v:.{digits}f}"


def main():
    m=json.loads((OUT/"metrics.json").read_bytes())
    probe=json.loads((OUT/"actor_probe_summary.json").read_bytes())
    pr=json.loads((OUT/"source_data/actor_probe_rows.json").read_bytes())
    frozen=json.loads((OUT/"freeze_manifest.json").read_bytes())
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
        "svg.fonttype":"none","pdf.fonttype":42,"font.size":8,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(4,2,figsize=(10.7,8.4),sharex="col",layout="constrained")
    fig.suptitle("Large command pulses are dominated by the scalar force-rate input",fontsize=12)
    for col,(key,seg,lo,hi) in enumerate((("balanced_3_1",0,4.4,5.4),("balanced_1_1",1,7.4,8.4))):
        a=np.load(OUT/"source_data"/f"{key}_aligned.npz")
        rr=[r for r in pr if r["segment"]==seg and lo-.1<=r["t_s"]<=hi+.1]
        tt=np.array([r["t_s"] for r in rr])
        target=m[key]["target_N"]
        axes[0,col].set_title(f"{'5 to 3' if seg==0 else '10 to 1'} N | representative cycle")
        axes[0,col].plot(a["raw_t"],a["raw_mean"],c="#a7afb4",lw=1,label="Raw mean (measurement time)")
        axes[0,col].plot(a["t"],a["force_mean_N"],".-",c="#32658b",ms=2,lw=.7,label="Controller mean (anchor)")
        axes[0,col].axhspan(target-.1,target+.1,color="#e5edf0",zorder=-5)
        axes[0,col].set_ylim(target-.3,target+.28)
        axes[1,col].plot(tt,[r["force_rate_N_s"] for r in rr],".-",c="#826d91",ms=2,lw=.8)
        axes[2,col].plot(tt,[r["original"] for r in rr],c="#32658b",lw=1,label="Frozen Actor replay")
        axes[2,col].plot(a["send_t"],a["u_label_deg_s"],c="#b58c62",ls=":",lw=1,label="Submitted (send time)")
        axes[2,col].plot(tt,[r["zero_rate"] for r in rr],c="#71877c",ls="--",lw=1,label="Only scalar rate set to 0")
        axes[2,col].set_ylim((-21,21) if seg==0 else (-42,42))
        ref=a["q_measured_deg"][np.searchsorted(a["t"],lo)]
        axes[3,col].plot(a["send_t"],a["q_sent_deg"]-ref,c="#b58c62",lw=1,label="Sent reference")
        axes[3,col].plot(a["feedback_t"],a["q_measured_deg"]-ref,".-",c="#32658b",ms=2,lw=.8,label="Measured position")
        for ax in axes[:,col]: ax.set_xlim(lo,hi);ax.grid(axis="y",alpha=.13)
        mask=(a["t"]>=lo)&(a["t"]<=hi)
        q=np.r_[a["q_sent_deg"][mask]-ref,a["q_measured_deg"][mask]-ref]
        axes[3,col].set_ylim(q.min()-.12,q.max()+.12)
        axes[3,col].set_xlabel("Time from effective target change (s)")
    for ax,label in zip(axes[:,0],("Force (N)","Force rate (N/s)","Command (deg/s)","Relative position (deg)")):
        ax.set_ylabel(label)
    for row in (0,2,3):axes[row,0].legend(fontsize=6.4,loc="upper left")
    save(fig,"actor_rate_cycle_evidence")

    # Quantify the windows used in the interpretation; do not confuse whole-segment maxima with oscillation timing.
    timing=[]
    for key,v in m.items():
        if v["group"]!="balanced":continue
        a=np.load(OUT/"source_data"/f"{key}_aligned.npz")
        osc=(a["t"]>=2)&(a["t"]<=v["final_entry_s"])
        peak=int(np.argmax(a["dt_control_s"]))
        timing.append(dict(key=key,osc_control_dt_ms=stats(a["dt_control_s"][osc]*1000),
            osc_force_age_ms=stats(a["force_age_ns"][osc]/1e6),
            osc_decision_to_send_ms=stats((a["send_start_ns"][osc]-a["decision_anchor_ns"][osc])/1e6),
            whole_segment_max_dt_ms=float(a["dt_control_s"][peak]*1000),max_dt_at_s=float(a["t"][peak]),
            force_at_max_dt_N=float(a["force_mean_N"][peak]),command_at_max_dt_deg_s=float(a["u_label_deg_s"][peak])))
    dump(OUT/"timing_diagnosis.json",timing)

    schedule=[]
    for pair,order in enumerate(("AB","BA","AB","BA","AB","BA"),1):
        for label in order:
            schedule.append(dict(run_id=f"R{len(schedule)+1:02d}",pair=pair,controller="balanced_B" if label=="A" else "I-P",
                status="not_started",checkpoint_sha256=frozen["balanced_sha256"] if label=="A" else None,
                ip_final_config_sha256=None if label=="B" else "not_applicable",
                reset_id=None,actual_start=None,object_condition=None,initial_gate=None,
                log_path=None,stop_reason=None,disabled_feedback_observed=None))
    protocol=dict(schema="force_vla_matched_repeat_protocol_v1",date="2026-11-10",status="prepared_not_started",
        purpose="Frozen balanced B versus separately qualified I-P; no policy updates during formal evaluation",
        balanced_sha256=frozen["balanced_sha256"],ip_status="Historical Kp 2.5 / Ki 12 / deadband 0.03 N frozen as candidate. Separate pilot required before final I-P freeze.",
        pilot="Use the existing 5/3/10/1 N conditions under on-site monitoring; log any tuning separately, change one factor at a time, freeze final I-P before R01. Pilot data excluded from formal estimates.",
        plateaus_N_s=[[5,180],[3,60],[10,15],[1,45],[10,15],[1,45],[10,15],[1,45]],
        block_order=["AB","BA","AB","BA","AB","BA"],independent_runs_per_controller=6,
        within_run_repeats_10to1=3,statistical_unit="independent reset/run; do not treat 18 transitions as 18 independent resets",
        pure_runtime_min=84,estimated_wall_time="2-3 hours plus separate I-P pilot",
        preflight=["On-site supervisor and independent protection available", "Fresh disabled feedback before enabling",
                   "Supported object, placement and contact-reset procedure documented", "Same effective safety settings as frozen runtime",
                   "Force freshness, both channels and position feedback valid", "Weights hash matches; actor/critic updates and exploration off"],
        initial_step_gate="Before each down-step, last 3 s within starting target +/-0.1 N, valid raw support and fresh feedback; failure is retained and marked, no silent extension or exclusion.",
        endpoints=dict(primary=["native raw mean final entry +/-0.1 N through fixed window end, minimum 0.5 s", "time-weighted IAE and MAE over entire plateau"],
            compatibility=["50 Hz control first entry", "50 Hz first >=0.5 s dwell", "50 Hz final entry as in yesterday's report"],
            secondary=["raw/control undershoot and post-entry rebound", "out-of-band duration and true exits", "last 5 s MAE/SD", "5 N hold stability", "safety events and initial-condition failures"],
            invalid_data="Invalid samples or gaps interrupt dwell; raw maximum supported gap 25 ms; control requires consecutive ticks and gap <=40 ms. Report missing support separately.",
            censored="No final entry before end -> not settled in window, not an invented settling time"),
        stopping="stale_force, protection trip or abnormal action: stop via existing workflow, preserve failed logs, independently verify disable; new ID for any restarted attempt",
        ordinary_exit="End and save without appended motion; stop/close as appropriate",
        analysis="Show all runs and paired differences, medians/IQR/ranges, failures and safety counts. No superiority/generalization claim from today's historical audit.",
        slots=schedule)
    dump(OUT/"repeat_protocol.json",protocol)
    comparison=[]
    for key,v in m.items():
        comparison.append({k:v[k] for k in ("key","group","target_N","first_entry_s","first_dwell_0_5s","final_entry_s",
            "raw_final_entry_s","first_entry_then_exit_count","directional_outside_interval_count","post_first_under_s",
            "post_first_over_s","low_N","post_first_max_N","mae_N","iae_Ns","raw_mae_N","raw_iae_Ns","raw_support_s","tail5_mae_N","tail5_sd_N","deadline_misses")})
    dump(OUT/"comparison_table.json",comparison)
    causes=[
        dict(finding="已定位：Actor 的短窗标量力变化率输入产生主要动作脉冲",evidence="9758 个真实因果窗口重放最大误差 1.68e-5 deg/s；3-10 s 的动作标准差在仅置零标量力变化率后由 9.65-10.49 降至 1.75-1.82 deg/s（1 N），3 N 从 4.98 降至 1.03。",scope="这是同一真实状态上的单输入动作归因，不是删掉该输入后的闭环效果预测。"),
        dict(finding="已观察：约 2.7-3.1 Hz 的力、命令与位置振荡，执行位置落后于参考",evidence="1 N 第一段 7.64 s: F=0.810 N, dF/dt=-11.40 N/s, u=+36.11 deg/s；7.80 s: F=1.118 N, u=-24.93 deg/s。前者提交参考比当时反馈更闭合约0.55 deg，随后发生反向修正。",scope="支持采样力变化率反馈与机械/内环响应相互作用的解释；摩擦、回差、内环带宽、物体形变各自贡献未分离。"),
        dict(finding="不支持本轮主因是动作限幅、I-P积分死区或软件低通",evidence="这四个降力段无 clip/safety override；候选与安全后位置一致，策略到提交的差异低于0.001 deg/s；filter_id=none，RL 直接生成位置增量并将 I/P 项置零。",scope="不排除设备内部滤波/控制；0.4 s 因果历史窗不是固定0.4 s等待延迟。"),
        dict(finding="不支持当前振荡主要由 stale_force 或旧的直接周期输入放大触发",evidence="振荡阶段控制周期最大20.94 ms、力龄最大5.27 ms；无deadline miss；把归一化后的直接周期输入改到40 ms，Actor变化为0。第一段在已稳定的28.00 s确有40.02 ms周期，但动作仅+0.565 deg/s，未再次出带。",scope="实际周期仍参与力变化率构造；推理和发送有数毫秒延迟，未通过实机消融证明其贡献为零。"),
        dict(finding="统计修正：5→3 N 的短时出带被50 Hz采样遗漏",evidence="50 Hz 最终入带5.8407 s，约400 Hz Raw为7.8114 s。必须并列报告。",scope="Raw计算使用两指均值；无效样本或>25 ms间隔打断持续入带。")]
    dump(OUT/"cause_list.json",causes)
    rows_html=[]
    for r in comparison:
        rows_html.append("<tr>"+"".join(f"<td>{x}</td>" for x in [LABELS[r["group"]],r["key"].split("_")[-1],
            "10→1" if r["target_N"]==1 else "5→3",num(r["first_entry_s"],2),num(r["final_entry_s"],2),
            num(r["raw_final_entry_s"],2),r["first_entry_then_exit_count"],num(r["low_N"]),num(r["mae_N"]),num(r["tail5_mae_N"])])+"</tr>")
    body=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>11 月 10 日 Force-VLA 离线分析</title>
<style>body{{max-width:1120px;margin:30px auto;padding:0 25px;font:15px/1.65 'Microsoft YaHei',Arial;color:#22313d}}h1{{font-size:27px}}h2{{font-size:20px;margin-top:32px}}h3{{font-size:17px}}.lead{{background:#edf3f6;border-left:4px solid #32658b;padding:14px 18px}}.meta{{color:#5d6870;font-size:13px}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:7px;border-bottom:1px solid #d9e0e5;text-align:right}}th:first-child,td:first-child{{text-align:left}}th{{background:#edf3f6}}img{{width:100%;height:auto;margin:10px 0}}a{{color:#32658b}}code{{font-size:12px;overflow-wrap:anywhere}}.card{{border-top:1px solid #d9e0e5;padding:10px 0}}@media print{{body{{margin:0;font-size:10pt}}.appendix{{break-before:page}}img{{max-height:245mm;object-fit:contain}}.no-print{{display:none}}}}</style>
<h1>11 月 10 日 Force-VLA 版本冻结与降力分析</h1>
<p class="meta">2026-11-10 · 仅离线读取与重放，未连接设备、未训练、未修改控制参数 · 一次瓶子会话中的重复阶跃，非独立实验</p>
<div class="lead"><b>主要表现已定位：首次进带后仍存在周期性的正负动作脉冲。</b>短窗标量力变化率是脉冲的主要网络输入来源；实际位置滞后于目标位置，力在约 3 Hz 的开合循环中反复越界。该证据支持优先检查力变化率反馈与执行响应的匹配，尚不能仅凭离线置零结果确定新的实机策略。</div>
<h2>版本冻结</h2><p>balanced B SHA-256：<code>{frozen['balanced_sha256']}</code>。保存完整训练检查点、部署权重、BC、归一化及配置、三版 B 与历史 I-P 原始评估记录。当前代码快照包含 {frozen['source_count']} 个文件，HEAD 为 <code>{frozen['head']}</code>，保留未提交差异与未跟踪源码。</p>
<p>I-P 候选：Kp=2.5、Ki=12、积分死区0.03 N，与历史实际运行参数一致。其历史1 N段存在振荡，因此尚不能称为已完成今日调优的基线。正式试验前独立预实验调好并再次冻结。当前源码和标定副本是今日快照；历史记录未包含完整源码/标定内容哈希，不能倒推昨晚所有文件字节。</p>
<h2>balanced B 主要结果</h2><table><tr><th>段</th><th>首次入带 s</th><th>控制最终入带 s</th><th>Raw最终入带 s</th><th>再次出带次数</th><th>最低力 N</th><th>全程 MAE N</th></tr>
{"".join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in ['5→3' if v['target_N']==3 else '10→1 #'+k[-1],num(v['first_entry_s'],2),num(v['final_entry_s'],2),num(v['raw_final_entry_s'],2),v['first_entry_then_exit_count'],num(v['low_N']),num(v['mae_N'])])+'</tr>' for k,v in m.items() if v['group']=='balanced')}</table>
<p class="meta">±0.1 N；最终入带为保持至固定观察窗结束的最后连续区间起点，至少0.5 s。真“再次出带”按带内→带外计数，为73/65/58次；按上下方向拆分的越界区间是75/69/62段，不混用。Raw与控制采样分别计时，50 Hz会遗漏短暂峰谷。</p>
<h2>原因与证据边界</h2>{''.join('<div class="card"><b>'+c['finding']+'</b><p>'+c['evidence']+'</p><p class="meta">'+c['scope']+'</p></div>' for c in causes)}
<h2>接下来安排</h2><p>保持 balanced B 权重不变；先独立复核/调好 I-P，冻结最终参数后按 AB、BA、AB、BA、AB、BA 完成6对独立重置试验。每次固定5 N×180 s→3 N×60 s→[10 N×15 s→1 N×45 s]×3；纯运行84分钟。两种降力、5 N保力及所有失败均报告。</p>
<p>当前只准备试验顺序，没有启动实机。现场监护、独立安全保护和新鲜失能反馈到位后才进入执行。stale_force、保护触发或动作异常立即停止并保留日志；恢复另建编号。新策略先做单因素离线诊断，再单独申请/安排受监护实机验证，不覆盖当前对照版本。</p>
<p><a href="freeze_manifest.json">冻结清单</a> · <a href="repeat_protocol.json">12次试验安排与启动条件</a> · <a href="comparison_table.json">完整指标JSON</a> · <a href="actor_probe_summary.json">Actor归因结果</a></p>
<div class="appendix"><h2>动作脉冲来源与位置响应</h2><img src="figures/actor_rate_cycle_evidence.png"><p>虚线“仅力变化率置零”为保持其他输入不变的单帧动作反事实，不是新策略闭环曲线。该标量变化率来自约一个控制周期的力差；Actor直接周期输入已屏蔽，但实际周期仍用于构造该力变化率。</p>
<h2>全部10→1 N阶跃</h2><img src="figures/balanced_10to1_aligned.png"><h2>5→3 N阶跃</h2><img src="figures/balanced_5to3_aligned.png"><h2>首次进带后的细节</h2><img src="figures/balanced_post_entry_detail.png">
<p>各图使用同一单调时钟：原始力按测量时间，控制使用力和Actor提议按决策锚点，提交动作/位置按send_start，位置反馈按接收时间。命令deg/s是位置增量除以实际控制周期的标签，不是电机实测速度。未平滑原始曲线；近目标面板明确裁剪纵轴，完整力/动作另有全程图。阴影为控制采样的越界区间，绿色点线为首次入带，紫色虚线为控制最终入带。</p>
<h2>历史记录对照</h2><p>每个方法各为一个会话；三次10→1不等于三个独立重置。下表仅复核既有记录，不用于宣称优势或泛化。</p><table><tr><th>方法</th><th>序号</th><th>段 N</th><th>首次 s</th><th>控制最终 s</th><th>Raw最终 s</th><th>出带次数</th><th>最低 N</th><th>全程MAE N</th><th>尾5s MAE N</th></tr>{''.join(rows_html)}</table><img src="figures/historical_comparison.png">
<h2>复核与复现</h2><p>四个会话的原始文件哈希/行数校验通过，控制使用力逐行匹配Raw序号，未来样本引用为0；48项既有指标独立重算一致；9758个Actor窗口序号和因果边界匹配，重放最大误差{probe['prediction_error_abs_deg_s']['max']:.8f} deg/s。未运行硬件检查或新模型训练。</p>
<p><code>UV_PROJECT_ENVIRONMENT=outputs/force_student/.venv</code>；在PowerShell中用对应环境变量后执行 <code>uv run --offline --no-sync python outputs/force_rl/offline_freeze_20261110_01/analyze.py</code>、<code>probe_actor.py</code>、<code>deliver.py</code>。首次freeze脚本禁止覆盖已有冻结清单；后续分析使用冻结副本。</p>
<p class="meta">本报告未核实新的VLA整链路接入或跨物体结果；本次证据范围为瓶子台架控制和离线复现。</p></div></html>"""
    (OUT/"report.html").write_text(body,encoding="utf-8")
    # A compact standalone one-page record without requiring a web service or external assets.
    chinese_font="Microsoft YaHei"
    fig=plt.figure(figsize=(8.27,11.69),layout=None)
    fig.patch.set_facecolor("white")
    def txt(y,text,size=10,weight="normal",color="#22313d"):
        fig.text(.07,y,text,ha="left",va="top",fontsize=size,fontfamily=chinese_font,fontweight=weight,color=color,linespacing=1.65)
    txt(.95,"11 月 10 日 Force-VLA 离线实验记录",17,"bold")
    txt(.902,"范围：版本冻结、真实记录分析、冻结 Actor 回放；未启动实机。",10)
    txt(.858,"主要结论",12,"bold")
    txt(.823,"首次进带后仍有约 3 Hz 的力与正负动作脉冲耦合振荡。\n短窗标量力变化率是主要网络脉冲来源，位置跟随存在明显滞后。\n电机内环、摩擦/回差、接触形变的贡献仍待受控实机区分。",10)
    txt(.725,"balanced B 指标（±0.1 N）",12,"bold")
    ax=fig.add_axes([.07,.545,.86,.145]);ax.axis("off")
    table=ax.table(cellText=[["5→3" if v['target_N']==3 else "10→1 #"+k[-1],num(v['first_entry_s'],2),num(v['final_entry_s'],2),num(v['raw_final_entry_s'],2),str(v['first_entry_then_exit_count']),num(v['mae_N'])] for k,v in m.items() if v['group']=='balanced'],
        colLabels=["段","首次/s","控制最终/s","Raw最终/s","再次出带","全程MAE/N"],loc="center",cellLoc="center")
    table.auto_set_font_size(False);table.set_fontsize(8.2);table.scale(1,1.7)
    for (r,c),cell in table.get_celld().items():
        cell.get_text().set_fontfamily(chinese_font);cell.set_edgecolor("#d9e0e5")
        if r==0:cell.set_facecolor("#edf3f6")
    txt(.515,"直接证据与排查",12,"bold")
    txt(.48,"• 9,758 个真实窗口回放，最大输出误差 0.000017°/s。\n• 例：7.64 s，F=0.810 N、变化率−11.40 N/s，输出+36.11°/s；\n  仅将标量变化率置零，输出+2.81°/s。这不是闭环改进证明。\n• 四段无动作限幅/保护覆盖；控制周期约20 ms，力龄最大5.27 ms。\n• 5→3 的 Raw最终入带7.81 s，修正仅看50 Hz得到的5.84 s。",9.3)
    txt(.327,"冻结与下一步",12,"bold")
    txt(.292,"部署权重：5a521a196d84…；完整权重/配置/Raw/源码已归档。\nI-P历史候选：Kp=2.5、Ki=12、死区0.03 N；须单独调优后最终冻结。\n6对独立重置，顺序 AB / BA / AB / BA / AB / BA；共12次、纯运行84分钟。\n保持同物体、同安全参数、同目标序列；报告全部结果和失败。\n现场监护、独立保护及新鲜失能反馈到位后才开始；异常停止留日志。",9.3)
    txt(.14,"证据边界：各历史方法仅一个会话，不能据此宣称优于I-P或跨物体泛化。\n当前源码/标定是今日快照；不能倒推昨晚未保存的完整文件字节。\n详情与所有曲线：report.html；机器可读指标：metrics.json。",8.7,color="#5d6870")
    save(fig,"one_page_record")
    print("report.html, one_page_record, cause_list.json, repeat_protocol.json written",flush=True)


if __name__=="__main__":
    main()
