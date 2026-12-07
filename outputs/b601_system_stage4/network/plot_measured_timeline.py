"""Draw four complete real-network replays directly from workstation clocks and memory Owner receipts."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = [("7816e7b8", "瓶子"), ("9d6d8602", "玩偶")]
CONDITIONS = [("unified", "normal", "自主"), ("oracle", "server_block", "人工对照")]
STEP = 20_000_000
TTL = 200_000_000
SEC = 1_000_000_000
AXES = {"shoulder_pan.pos","shoulder_lift.pos","elbow_flex.pos","wrist_flex.pos","wrist_yaw.pos","wrist_roll.pos"}
COLORS = ["#547da0", "#1b4e72", "#228174", "#2b695b"]
LANES = ["该拍有计划步", "源观察年龄 ≤200 ms", "六轴成功提交", "GRU 成功提交"]


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_bytes())


def trace(root, mode, condition, uid):
    spec = read(root/"trial.json")
    check(spec["mode"] == mode and spec["condition"] == condition, "Unexpected mode or condition")
    check(spec["callback"] == "SystemConsumer", "Missing actual memory Owner")
    with (root/"ticks.csv").open(newline="", encoding="utf-8-sig") as fp:
        ticks = list(csv.DictReader(fp))
    with (root/"runtime/ticks.jsonl").open("rb") as fp:
        rt = list(map(json.loads, fp))
    check(len(rt) == len(ticks) == spec["local_ticks"] and int(ticks[-1]["frame"]) == spec["recorded_frames"]-1,
          "Partial source replay cannot enter the figure")
    req = {r["sequence"]:r for r in read(root/"requests.json")}
    orig = spec["start_ns"]
    data = {name:[] for name in ("slot","fresh","arm","gru")}
    end = 0
    active = None
    stop = None
    previous_ns = -1
    for t,r in zip(ticks,rt,strict=True):
        frame, now = int(t["frame"]), int(t["now_ns"])
        check(now >= orig and now > previous_ns and r["frame"] == frame and r["capture_ns"] == int(t["capture_ns"]), "Tick identity/clock mismatch")
        previous_ns = now
        end = max(end,int(t["done_ns"]))
        key=t["reply_sequence"]
        if key:
            seq = int(key)
            q = req[seq]
            check(q["run_uid"].startswith(uid) and q["consumer_ns"] == now and q["source_ns"] <= q["returned_ns"] <= q["decoded_ns"] <= now,
                  "Reply was not available at this tick")
            packet = read(root/q["reply_file"])
            check(packet["source_ns"] == q["source_ns"] and packet["sequence"] == seq and packet["attempt"]==q["attempt"]==spec["attempt"],
                  "Wrong source packet")
            steps = len(packet["delta_arm_deg"])
            check(steps == 50 and all(len(a)==6 for a in packet["delta_arm_deg"]),"Unexpected arm plan dimensions")
            if now-q["source_ns"] < steps*STEP:
                active = (q["source_ns"],steps)
        if active is not None:
            age = now-active[0]
            if 0 <= age < active[1]*STEP:
                data["slot"].append(now)
                if age <= TTL:
                    data["fresh"].append(now)
        if r.get("send_status")=="submitted":
            check(AXES <= r["submitted"].keys() and all(math.isfinite(r["submitted"][k]) for k in AXES),
                  "Incomplete submitted arm")
            check(now <= r["submit_ns"] <= int(t["done_ns"]), "Owner receipt clock mismatch")
            data["arm"].append(r["submit_ns"])
            if r.get("student_used") is True:
                check(r.get("feedback_stage")=="force_feedback" and "gripper.pos" in r["submitted"], "No submitted feedback correction")
                data["gru"].append(r["submit_ns"])
        if stop is None and r.get("stop"):
            stop = now
    blocks = [q for q in req.values() if q["inject_server_block_ms"]]
    check(len(blocks) == int(condition=="server_block"), "Controlled block absent or duplicated")
    block=None
    if blocks:
        b=blocks[0]
        sleep=b["server_block_ns"]
        check(b["inject_server_block_ms"]==800 and sleep >= 800_000_000, "Unexpected block duration")
        # Server absolute time is never subtracted from workstation time.
        # Start is at least send+unpack and at most returned-inference-sleep.
        earliest=b["send_ns"]+b["server_unpack_ns"]
        latest=b["returned_ns"]-b["server_inference_ns"]-sleep
        check(earliest<=latest,"Inconsistent timing bounds")
        lo,hi=latest,earliest+sleep
        block={"sent":b["send_ns"],"ack":b["ack_ns"],"returned":b["returned_ns"],"lo":lo,"hi":hi,
               "actual_server_sleep_ns":sleep,"proven_overlap":lo<hi,
               "gru_during_proven_sleep":sum(lo <= ts < hi for ts in data["gru"])}
    return {"origin":orig,"end":end,"stop":stop,"n":len(ticks),"data":data,"block":block}


def setup_font(font):
    if font is not None:
        fm.fontManager.addfont(font)
        family=fm.FontProperties(fname=font).get_name()
    else:
        for family in ("Microsoft YaHei","Noto Sans CJK SC","Noto Sans SC","SimHei","Source Han Sans SC"):
            if any(f.name==family for f in fm.fontManager.ttflist):
                break
        else:
            raise RuntimeError("Use --font with a local Chinese font.")
    plt.rcParams.update({"font.family":family,"font.size":9,"axes.unicode_minus":False,"pdf.fonttype":42,
                         "axes.edgecolor":"#9daab2","axes.labelcolor":"#33424a","text.color":"#243138",
                         "xtick.color":"#586770","ytick.color":"#33424a","axes.linewidth":.7})


def format_axis(ax, labels, upper):
    ax.set_yticks(range(len(labels)),labels)
    ax.set_ylim(len(labels)-.52,-.6)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#e5ebed",linewidth=.6)
    ax.spines[["left","top","right"]].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=5)
    ax.tick_params(axis="x",length=3,labelsize=8,pad=3)
    if upper:
        ax.xaxis.set_major_locator(MultipleLocator(5))


def overview(ax, rec, cap, xmax, panel):
    origin = rec["origin"]
    format_axis(ax,LANES, True)
    ax.set_xlim(0,xmax)
    ax.set_title(panel + "    " + cap,loc="left",fontsize=11,fontweight="bold",pad=9)
    ax.text(1.015,1.02,"拍数",transform=ax.transAxes,fontsize=8,color="#52616a",ha="left")
    for y,(key,c) in enumerate(zip(("slot","fresh","arm","gru"),COLORS,strict=True)):
        times=(np.asarray(rec["data"][key],dtype=np.int64)-origin)/SEC
        ax.hlines(y,0,(rec["end"]-origin)/SEC,color="#e4eaeb",linewidth=.75)
        ax.vlines(times,y-.22,y+.22,colors=c,linewidths=.63)
        ax.text(1.015,y,str(len(times)),transform=ax.get_yaxis_transform(),va="center",ha="left",fontsize=9)
    if rec["stop"] is not None:
        ax.plot([(rec["stop"]-origin)/SEC],[2],"x",c="#a04d33",markersize=6,markeredgewidth=1.5,zorder=5)
    if rec["block"]:
        b=rec["block"]
        ax.axvspan((b["sent"]-origin)/SEC,(b["returned"]-origin)/SEC,color="#ddb299",alpha=.20,zorder=0)


def zoom(ax, rec, cap, panel):
    b=rec["block"]
    origin=b["sent"]
    length=(b["returned"]-origin)/SEC
    format_axis(ax,["收到上传确认","收到回包","GRU 提交"],False)
    ax.set_xlim(-.055*length,1.055*length)
    ax.set_title(f"{panel}    {cap}的阻塞请求",loc="left",fontsize=10,fontweight="bold",pad=9)
    ax.xaxis.set_major_locator(MultipleLocator(.25 if length<2 else .5))
    ax.vlines((b["ack"]-origin)/SEC,-.22,.22,color=COLORS[0],linewidth=2)
    ax.vlines(length,.78,1.22,color=COLORS[1],linewidth=2)
    times=np.asarray([t for t in rec["data"]["gru"] if b["sent"] <= t <= b["returned"]])
    if len(times):
        ax.vlines((times-origin)/SEC,1.77,2.23,color=COLORS[-1],linewidth=1.05)
    if b["proven_overlap"]:
        ax.axvspan((b["lo"]-origin)/SEC,(b["hi"]-origin)/SEC,color="#e8c8af",alpha=.55,zorder=0)
        note=f"可确认阻塞区间内 {b['gru_during_proven_sleep']} 拍 GRU 提交"
    else:
        note="两机时钟未能界定阻塞重叠区间"
    ax.text(.02,.955,note,transform=ax.transAxes,ha="left",va="top",fontsize=8,
            bbox={"facecolor":"white","alpha":.85,"edgecolor":"none","pad":1})
    ax.set_xlabel("发出该请求后的时间（秒）",fontsize=8)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--font",type=Path)
    args=p.parse_args()
    keys=[(m,c,uid) for m,c,_ in CONDITIONS for uid,_ in RUNS]
    absent=[str(args.root/m/c/uid/"trial.json") for m,c,uid in keys if not (args.root/m/c/uid/"trial.json").is_file()]
    if absent:
        raise SystemExit("Awaiting completed network archives: "+", ".join(absent))
    records={key:trace(args.root.joinpath(*key),*key) for key in keys}
    setup_font(args.font)
    xmax=math.ceil(max((r["end"]-r["origin"])/SEC for r in records.values()))
    fig, axes=plt.subplots(3,2,figsize=(10.8,6.45),gridspec_kw={"height_ratios":[1.,1.,.85]})
    fig.subplots_adjust(left=.132,right=.952,top=.845,bottom=.17,wspace=.53,hspace=.88)
    fig.text(.04,.953,"校园网实传中的计划时效与本地提交",fontsize=16,fontweight="bold")
    fig.text(.04,.909,"每幅总览的前两行按已收到的远端计划逐拍复算，后两行读取本地软件 Owner 的成功发送回执。",fontsize=9)
    for row,(mode,cond,caption) in enumerate(CONDITIONS):
        for col,(uid,obj) in enumerate(RUNS):
            rec=records[mode,cond,uid]
            overview(axes[row,col],rec,f"{obj} · {caption}（{rec['n']} 个回调）",xmax,chr(97+row*2+col))
            if row==1:
                axes[row,col].set_xlabel("录像开始后的工作站时间（秒）",fontsize=8)
                zoom(axes[2,col],rec,obj,chr(101+col))
    fig.text(.04,.073,"× 标出本地首次停止。人工对照由示范驱动六轴与抓放许可，远端回包仅留作对照。",fontsize=8)
    fig.text(.04,.038,"浅色为阻塞请求的往返时段。局部图的深色阴影为根据工作站收发和服务器耗时可确认的阻塞时段。",fontsize=8)
    boundary={}
    directory=args.root.parent/"network_boundary"/"unified"/"normal"
    if all((directory/uid/"trial.json").is_file() for uid,_ in RUNS):
        for uid,obj in RUNS:
            run=trace(directory/uid,"unified","normal",uid)
            boundary[obj]={"six_axis_submissions":len(run["data"]["arm"]),
                           "callbacks":run["n"],"gru_submissions":len(run["data"]["gru"])}
        parts=[f"{k} {v['six_axis_submissions']}/{v['callbacks']} 拍" for k,v in boundary.items()]
        gru="、".join(str(v["gru_submissions"]) for v in boundary.values())
        fig.text(.04,.003,"另两次边界修复后的自主复验，六轴提交为"+"，".join(parts)+f"。对应 GRU 提交为 {gru} 拍。",fontsize=8)
    fig.savefig(args.root/"measured_timeline.pdf",bbox_inches="tight",pad_inches=.12)
    fig.savefig(args.root/"measured_timeline.png",dpi=190,bbox_inches="tight",pad_inches=.12)
    plt.close(fig)
    summary={"/".join(k):{"callbacks":v["n"],"counts":{c:len(a) for c,a in v["data"].items()},
                            "block":v["block"]} for k,v in records.items()}
    if boundary:
        summary["separate_boundary_repeats"]=boundary
    (args.root/"measured_timeline_counts.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
