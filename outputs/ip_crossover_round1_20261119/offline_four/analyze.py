"""Run with uv run --no-sync --with matplotlib python <this file>."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
# First three windows are the field log's frozen annotations; the last is video-estimated.
TRIALS = [
    ("T01", "红盖瓶", "A", 568, 752),
    ("T02_retry1", "小玩偶", "B", 762, 886),
    ("T03", "红盖瓶", "B", 478, 715),
    ("T04_retry1", "小玩偶", "A", 600, 722),
]
plt.rcParams.update({"font.family":"Microsoft YaHei", "svg.fonttype":"none",
                     "axes.spines.top":False, "axes.spines.right":False,
                     "axes.unicode_minus":False, "font.size":10})
fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.4), sharex=True, sharey=True)
fig.subplots_adjust(left=.072, right=.98, top=.80, bottom=.105, hspace=.39, wspace=.15)
fig.suptitle("四次真实抓放中的夹持力", x=.07, y=.982, ha="left", fontsize=19, weight="bold")
fig.legend(handles=[
    Line2D([],[], color="#185880", lw=1.7, label="实测双指均力"),
    Line2D([],[], color="#4b4644", ls="--", label="目标力（保力期间）"),
    Line2D([],[], color="#6c688b", ls=":", label="接触 / 纯重置（同拍）"),
    Patch(color="#d6e9df", label="搬运（估计）"),
    Line2D([],[], color="#b76133", ls="-.", label="开始释放"),
], loc="upper left", bbox_to_anchor=(.064,.926), ncol=5, frameon=False,
   handlelength=2.1, columnspacing=1.1)
report = ["# 四条先导示范的夹持力", "", "每行对应一次人工标记成功的独立抓放。搬运窗用段内帧号表示，含起帧、止于末帧之前。", "",
          "| 试次 | 物体 / 增益 | 目标 N | 接触及纯重置 / 释放帧 | 搬运窗（估计） | 超调 N | 稳定时间 s | 搬运 MAE N | 搬运带内时间 % | 持物结果 |",
          "|---|---|---:|---|---|---:|---:|---:|---:|---|"]
for ax,(trial,obj,gain,lift,land) in zip(axes.flat,TRIALS,strict=True):
    root=ROOT/trial
    manifest,=(root/"meta/teacher_episodes").glob("*.json")
    m=json.loads(manifest.read_text(encoding="utf8"))
    assert m["complete"] and m["task_result"]=="success"
    with (root/m["files"]["frames"]["path"]).open(encoding="utf8") as s:
        frames=[json.loads(line) for line in s]
    assert len(frames)==m["frame_count"]
    indices={f["control_tick_id"]:i for i,f in enumerate(frames)}
    reset_events,release_events=[],[]
    with (root/m["files"]["control"]["path"]).open(encoding="utf8") as s:
        for line in s:
            c=json.loads(line)
            if c["tick_id"] not in indices:
                continue
            i=indices[c["tick_id"]]
            assert c["force_valid"] and c["send_status"]=="submitted"
            assert c["decision_anchor_ns"]==frames[i]["decision_anchor_ns"]
            if c["tracking_tag"]=="contact_reference_reset":
                assert c["hybrid_transition"]=="FOLLOW->FORCE_TRACK"
                assert c["delta_i_deg"]==c["delta_p_deg"]==0
                reset_events.append(i)
            if c["hybrid_transition"]=="FORCE_TRACK->FOLLOW_WAIT_CLEAR":
                release_events.append(i)
    reset,=reset_events
    release,=release_events
    assert reset<lift<land<release
    clock=np.array([f["decision_anchor_ns"] for f in frames], dtype=np.int64)
    time=(clock-clock[0])/1e9
    assert np.all(np.diff(time)>0)
    force=np.mean([f["tactile_N"] for f in frames],axis=1)
    targets=np.array([f["force_target_N"] for f in frames])
    target=float(targets[reset])
    assert np.all(targets==target)
    error=np.abs(force-targets)
    dwell_start=None
    stable=None
    for i in range(reset,release):
        if error[i]>.5:
            dwell_start=None
        elif dwell_start is None:
            dwell_start=i
        elif clock[i]-clock[dwell_start]>=500_000_000:
            stable=time[dwell_start]-time[reset]
            break
    overshoot=max(0., np.max(force[reset:release]-targets[reset:release]))
    weights=np.diff(clock[lift:land+1])
    mae=np.average(error[lift:land],weights=weights)
    in_band=100*np.average(error[lift:land]<=.5,weights=weights)
    stability="未稳定" if stable is None else f"{stable:.3f}"
    report.append(f"| [{trial}](../{trial}/) | {obj} / {gain} | {target:g} | {reset} / {release} | {lift}–{land} | {overshoot:.3f} | {stability} | {mae:.3f} | {in_band:.1f} | 搬运持住，放稳后松开 |")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e8e8e8",lw=.65)
    ax.axvspan(time[lift],time[land],color="#d6e9df",lw=0)
    ax.plot(time,force,color="#185880",lw=1.25)
    ax.hlines(target,time[reset],time[release],colors="#4b4644",linestyles="--",lw=1.25)
    ax.axvline(time[reset],color="#6c688b",ls=":",lw=1.65)
    ax.axvline(time[release],color="#b76133",ls="-.",lw=1.3)
    ax.set_title(f"{trial.split('_')[0]}   {obj}  ·  增益 {gain}  ·  {target:g} N",loc="left",fontsize=11,weight="bold")
    ax.set(xlim=(0,32),ylim=(-.25,5.55),xticks=np.arange(0,31,5),yticks=np.arange(6))
    ax.spines[["bottom","left"]].set_color("#909090")
for ax in axes[:,0]:
    ax.set_ylabel("夹持力（N）")
for ax in axes[1,:]:
    ax.set_xlabel("距录制开始（s）")
fig.savefig(OUT/"force.png",dpi=195)
fig.savefig(OUT/"force.svg")
report+=["", "实测力取 50 Hz 控制拍对齐的左右指法向力均值，横轴取连续主机决策锚点。图显示整条示范；目标虚线覆盖纯重置到退出保力。释放线标出开始开夹，之后可见实际卸力。", "",
         "超调取从纯重置到释放前的最大正向超额；稳定时间取纯重置到首次连续 0.5 s 落在目标 ±0.5 N 内的起点。搬运 MAE 为估计窗内的时间加权平均绝对误差，带内占比使用同一时间权重与力带。", "",
         "前三条沿用现场表的搬运估计窗。T04 重试结合双摄与臂姿变化，约第 600 帧进入明显搬移，第 722 帧降至落点并接近停稳。玩偶与桌面分离及重新接触的瞬间受遮挡，窗边界变化会影响误差。持物结果依据人工标注和双摄，四条均观察到物体随夹爪转移、松开后留在落点。", "",
         "四个力档各有一条记录，每个物体与力档组合只用过一套增益。数值用于逐条描述。原始文件、参数和双摄关键帧见[现场记录](../第一轮试次表.md)。"]
(OUT/"汇总.md").write_text("\n".join(report)+"\n",encoding="utf8")
print("\n".join(report[5:10]))
