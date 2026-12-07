"""Plot paired high-motion diagnostics using the saved condition-level score table."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parent.parent

def draw():
    path=ROOT/"score/results/checkpoint_summary.csv"
    with path.open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    by_key={(r["condition"],r["updates"],r["denoise"],r["partition"]):r for r in rows if r["subset"]=="high_motion"}
    fonts=font_manager.fontManager.get_font_names()
    family=next((name for name in ("Microsoft YaHei","Noto Sans CJK SC","SimHei") if name in fonts),"DejaVu Sans")
    mpl.rcParams.update({"font.family":family,"font.size":10, "pdf.fonttype":42,"axes.spines.right":False,
                        "axes.spines.top":False,"axes.spines.left":False,"axes.edgecolor":"#77818b"})
    fig,axes=plt.subplots(1,2,figsize=(9.4,4.55),sharey=True)
    fig.subplots_adjust(left=.18,right=.97,bottom=.20,top=.76,wspace=.22)
    ys=[6.,5.,4.,2.6,1.6,.6]
    groups=[(condition,update,str(n)) for n in (2,10) for condition,update in (("old_force_vla","0"),("A6","500"),("A7","500"))]
    labels=[("旧模型" if cond=="old_force_vla" else cond)+"   "+n+" 步" for cond,_,n in groups]
    for i,axis in enumerate(axes):
        metric=("proximal_amplitude_ratio","proximal_shape_error_vs_static")[i]
        for y,(cond,up,n) in zip(ys,groups,strict=True):
            for part,offset,color,marker,label in (("dev_bottle",.10,"#14637c","o","瓶子"),("dev_plush",-.10,"#c26732","D","玩偶")):
                row=by_key[(cond,up,n,part)]
                assert int(row["origins"])==17
                x=float(row[metric])*(100 if i==0 else 1)
                axis.scatter(x,y+offset,c=color,marker=marker,s=43,linewidths=0,zorder=3,label=label if i==0 and y==ys[0] else None)
        axis.set_axisbelow(True)
        axis.grid(axis="x",color="#e4e7e9",linewidth=.7)
        axis.tick_params(axis="y",length=0,pad=9)
        axis.axhline(3.3,color="#e3e6e9",linewidth=.8)
        axis.axvline(100 if i==0 else 1,color="#747e85",linewidth=1.1,linestyle="--")
        axis.set_title(("近端三轴运动幅度","近端三轴轨迹形状误差")[i],loc="left",fontsize=13,pad=10)
        axis.set_xlabel(("示范幅度 = 100%","块内不动 = 1，越低越好")[i],labelpad=7)
        axis.set_ylim(.1,6.5)
    axes[0].set_xlim(0,106)
    axes[0].set_xticks([0,25,50,75,100])
    axes[0].set_yticks(ys,labels)
    axes[1].tick_params(labelleft=False)
    fig.text(.035,.94,"500 次更新后的高运动窗口",fontsize=18,weight="bold",color="#26343a")
    fig.text(.035,.868,"每条开发录像各 17 个完整窗口，同一源观察与同一份推理噪声",fontsize=10,color="#53616a")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.99,.98),ncol=2,frameon=False,columnspacing=.8)
    fig.text(.035,.035,"幅度与形状均相对各动作块首槽计算。两个点各代表一条录像，窗口之间可能相关。",fontsize=9,color="#53616a")
    fig.savefig(ROOT/"score/results/high_motion.png",dpi=150)
    fig.savefig(ROOT/"score/results/high_motion.pdf")
    plt.close(fig)

if __name__=="__main__":
    draw()

