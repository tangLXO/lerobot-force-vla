"""Draw the two independent CPU replays of the same plush approach."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = "9d6d8602"
BLUE, OCHRE, DARK = "#256580", "#a76024", "#313b45"


def select(path, conditions):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in conditions.items())
                and 445 <= int(r["frame"]) <= 525]


def values(rows, key):
    return np.array([float(r[key]) for r in rows])


def main():
    mode = select(HERE / "handoff/frames.csv", {"run": RUN, "entry": "jointly_requested",
                  "mode_schedule": "new_observation", "ttl": "ideal"})
    one_step = select(HERE / "gru/ticks.csv", {"run": RUN})
    f, g = values(mode, "frame"), values(one_step, "frame")
    assert np.array_equal(f, np.arange(445, 526)) and np.array_equal(g, np.arange(452, 526))
    contact = next(int(r["frame"]) for r in mode if r["contact"] == "True")
    stop = next(int(r["frame"]) for r in mode if r["fault"] != "")
    grant = next(int(r["frame"]) for r in mode if r["requested_hold"] == "True")
    assert (contact, stop, grant) == (451, 479, 492)
    opposed = (481 <= g) & (g <= 515)
    teach, model = values(one_step, "teacher_delta_deg"), values(one_step, "gru_delta_deg")
    assert opposed.sum() == 35 and np.all(teach[opposed] > .02) and np.all(model[opposed] < -.02)
    with plt.rc_context({"font.family": "Microsoft YaHei", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#83919a", "axes.labelcolor": DARK,
                         "xtick.color": DARK, "ytick.color": DARK, "legend.frameon": False,
                         "axes.unicode_minus": False}):
        fig, (a, b, c) = plt.subplots(3, 1, figsize=(8.25, 6.3), sharex=True,
                                       gridspec_kw={"height_ratios": [1, 1.25, 1.15]})
        fig.subplots_adjust(left=.112, right=.975, top=.856, bottom=.123, hspace=.58)
        fig.text(.055, .956, "5 N 玩偶的欠力纠偏与接管回放", fontsize=17, weight="bold", color=DARK)
        fig.text(.055, .910, "同一次成功示范，增益 B。实测力与位置始终取自录像。", fontsize=10, color="#55626e")
        for ax in (a,b,c):
            ax.grid(axis="y", color="#e2e7e9", lw=.65)
            ax.set_axisbelow(True)
            ax.set_xlim(445,525)
            ax.tick_params(length=3)
        a.set_title("a   Teacher 抓取时的实测双指均力", loc="left", fontsize=10, pad=6, weight="bold")
        a.axhline(5, ls="--", color=OCHRE, lw=1)
        a.plot(f, values(mode,"force_N"), color=DARK, lw=1.5)
        a.text(524.3,5.1,"目标 5 N",ha="right",color=OCHRE,fontsize=8)
        a.set_ylim(-.3,6.25)
        a.set_ylabel("力 (N)")
        b.set_title("b   固定 Teacher 每拍输入，比较当拍夹爪修正",loc="left",fontsize=10,pad=6,weight="bold")
        b.axvspan(480.5,515.5,color="#e5eef2")
        b.axhline(0,color="#85949d",lw=.8)
        b.plot(g,teach,color=DARK,lw=1.5,label="Teacher 已提交")
        b.plot(g,model,color=BLUE,lw=1.7,ls="--",label="GRU 建议")
        b.set_ylabel("修正 (°)\n正值表示闭合")
        b.legend(loc="lower left",ncol=2,fontsize=8,handlelength=2)
        b.set_ylim(min(-1.18,model.min()-.5),max(3.1,teach.max()+.5))
        b.text(498, b.get_ylim()[1]-.13,"连续 35 拍方向相反",color=BLUE,ha="center",va="top",fontsize=8.5)
        c.set_title("c   大脑授权接管回放，跟踪误差逐拍递推",loc="left",fontsize=10,pad=6,weight="bold")
        taken = f <= stop
        err = abs(values(mode,"previous_own_q")-values(mode,"measured_gripper"))
        c.plot(f[taken], err[taken], color=OCHRE,lw=1.8)
        c.axhline(100,color=OCHRE,lw=.9,ls=":")
        c.scatter([stop],[err[taken][-1]],s=21,color=OCHRE,zorder=3)
        c.axvline(contact,color="#74808a",lw=.9,ls="--")
        c.axvline(grant,color=BLUE,lw=1,ls="--")
        c.text(contact+.65,19,"451  接触",va="bottom",fontsize=8)
        c.text(stop-1.3,108,"479  触发 100° 保护",ha="right",va="bottom",fontsize=8,color=OCHRE)
        c.text(grant+1.1,65,"492  模型首次报保力\n此时回放已停止提交",va="center",fontsize=8,color=BLUE)
        c.set_ylim(0,133)
        c.set_ylabel("跟踪误差 (°)")
        c.set_xlabel("录像帧号（约 50 Hz）")
        fig.text(.055,.022,"b 使用录像中上次成功提交的目标。c 使用候选自身上一目标；首步模式按理想零延迟给出。",fontsize=8,color="#55626e")
        fig.savefig(HERE / "plush_diagnosis.png",dpi=170,facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()

