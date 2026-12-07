"""Trace the two archived arm axes in the real synchronous queue (no smoothing)."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "b601-offline-batch1-20261201/arm"


def main():
    font_file = Path("C:/Windows/Fonts/msyh.ttc")
    if font_file.exists():
        font_manager.fontManager.addfont(font_file)
        family = font_manager.FontProperties(fname=font_file).get_name()
    else:
        family = "Noto Sans CJK SC"
    plt.rcParams.update({"font.family": family, "font.size": 10, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
                         "axes.labelcolor": "#253947", "xtick.color": "#384b56", "ytick.color": "#384b56"})
    with (OLD/"aligned_frames.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with (HERE/"references.csv").open(encoding="utf-8-sig") as f:
        refs = {(r["run"],r["scope"],r["axis"]):r for r in csv.DictReader(f)}
    ann = json.loads((OLD/"phase_protocol.json").read_text(encoding="utf-8"))
    means = json.loads((HERE/"audit.json").read_text(encoding="utf-8"))["action_mean_deg"]
    axes = [("shoulder_pan","肩水平旋转",0),("elbow_flex","肘屈伸",2)]
    # Each recording has its own native frame axis. Share limits only for the same joint.
    clips = [("7816e7b8",450,575), ("9d6d8602",505,610)]
    colors = dict(teacher="#243947", model="#007e9d", source_measured="#727c71", mean="#b16b26")
    labels = {"teacher":"Teacher 成功提交", "model":"π0 实际出队", "source_measured":"保持计划起点实测位置", "mean":"训练集均值"}
    styles = {"teacher":"-", "model":"-", "source_measured":(0,(5,3)), "mean":(0,(1.3,2.1))}
    fig, panels = plt.subplots(2,2,figsize=(10.8,6.9),sharey="row",sharex="col",
                               gridspec_kw={"left":.088,"right":.972,"bottom":.145,"top":.747,"wspace":.14,"hspace":.27})
    fig.text(.082,.958,"两次搬运中的肩水平旋转与肘屈伸",size=18,color="#142b3a",weight="bold")
    handles = [Line2D([0],[0],color=colors[k],ls=styles[k],lw=2.3 if k=="model" else 1.6,label=labels[k])
               for k in ("teacher","model","source_measured","mean")]
    handles.append(Line2D([0],[0],color="#87929a",ls=(0,(2,2)),lw=1,label="换计划帧"))
    fig.legend(handles=handles, loc="upper left",bbox_to_anchor=(.077,.933),ncol=5,frameon=False,
               columnspacing=1.65,handlelength=2.2,handletextpad=.55)
    for col,(uid,lo,hi) in enumerate(clips):
        data = [r for r in rows if r["run"]==uid and lo<=int(r["frame"])<=hi]
        ticks = np.array([int(r["frame"]) for r in data])
        np.testing.assert_array_equal(ticks,np.arange(lo,hi+1))
        local = ann[uid]
        ratio = 100*float(refs[uid,"transport","shoulder_pan"]["within_chunk_abs_excursion_ratio"])
        col_header = panels[0,col].get_position()
        fig.text(col_header.x0,.822,local["object"],size=14,weight="bold",color="#223744")
        fig.text(col_header.x0,.788,f"横移时肩水平转动幅度为示范的 {ratio:.1f}%",size=10,color="#405867")
        for row,(axis,label,idx) in enumerate(axes):
            ax=panels[row,col]
            for key,tint,phase in (("lift","#e9f0f5","抬起"),("transport","#f5f0e8","横移")):
                start,stop=local["windows"][key]
                ax.axvspan(start,stop,color=tint,lw=0,zorder=0)
                if row==0:
                    ax.text((start+stop)/2,.96,phase,fontsize=9,color="#5d6971",
                            ha="center",va="top",transform=ax.get_xaxis_transform())
            for boundary in range(((lo+49)//50)*50,hi+1,50):
                ax.axvline(boundary,color="#7b8993",lw=.85,ls=(0,(2,2)),alpha=.87,zorder=1)
            # Draw the constant training mean above the model so their overlap remains visible.
            for k in ("source_measured","teacher","model"):
                val=np.array([float(r[f"{axis}_{k}_deg"]) for r in data])
                ax.plot(ticks,val,color=colors[k],ls=styles[k],lw=2.35 if k=="model" else 1.65,
                        drawstyle="steps-post" if k=="source_measured" else "default",zorder=3)
            ax.axhline(means[idx],color=colors["mean"],ls=styles["mean"],lw=1.65,zorder=4)
            ax.set_xlim(lo,hi)
            if row==0: ax.set_ylim(-8.0,35.0)
            else: ax.set_ylim(-42.0,-12.0)
            ax.yaxis.set_major_locator(MultipleLocator(10 if row==0 else 5))
            ax.xaxis.set_major_locator(MultipleLocator(25))
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#d5dbdc",lw=.5)
            for spine in ax.spines.values(): spine.set_color("#abb4b8")
            ax.tick_params(length=3)
            if col==0: ax.set_ylabel(f"{label}（°）",labelpad=6)
            if row==1: ax.set_xlabel("示范帧（50 Hz）",labelpad=5)
    fig.text(.085,.031,"每列为一次真实示范回放。横移幅度比在该轴活动帧上计算，模型与 Teacher 分别从各自计划的首个目标量起。",
             size=9,color="#435968")
    fig.savefig(HERE/"arm_trajectories.png",dpi=190,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
