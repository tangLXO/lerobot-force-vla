"""Reproduce the 2026-11-20 diagnostic figure from two frozen native traces."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
ROOT = OUT.parents[2]
NANOSECOND = 1e-9
CASES = {
    "slip": ("ae1c50eb846e4fb4a87a01f3dbbc6ab2", "00220e6992c08167008d76a0b33ef42266706bcc83d214ba13c850537f400056"),
    "retained": ("b4fad25e31a24327ab3b321be75694b4", "94cca6980164a539628ed8d90b26174a7c9edefdf51beb164675c40943d71125"),
}
PROFILE_HASHES = {
    "models/force_student/force_feedback_20261117/force.pt": "1a3fcc2e3de085c84886f5a4137a2a026814e8dcbb5c737cbedc4cf61646249d",
    "b601_student_default.json": "402ce464fd273c64051f492e54c3dae92f18683c38e34d12405350f131525431",
    "b601_student_parameters.json": "60a1136fcdf629bb56abc65696cc2e7da10f2e6b09fec70961f122b2f4ecd095",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def analyze(folder, manifest_hash):
    stream = ROOT / "outputs" / "force_teacher_tuning" / folder / "run" / "stream"
    assert digest(stream / "manifest.json") == manifest_hash
    manifest = json.loads((stream / "manifest.json").read_bytes())
    for name, details in manifest["files"].items():
        assert digest(stream / name) == details["sha256"]
    meta = manifest["metadata"]
    assert manifest["complete"] and manifest["clock"] == "host.perf_counter_ns"
    assert meta["student_checkpoint"]["sha256"] == next(iter(PROFILE_HASHES.values()))
    config = meta["config"]
    rows = []
    transitions = []
    sources = Counter()
    events = set()
    ref = None
    total_rows = 0
    for row in read_lines(stream / "control.jsonl"):
        total_rows += 1
        sent = row["send_status"] == "submitted"
        if ref is None and sent:
            ref = row["tick_start_ns"]
        if ref is None:
            continue
        t = (row["tick_start_ns"] - ref) * NANOSECOND
        sources[(row["send_status"], row.get("gripper_action_source"))] += 1
        if row.get("event_kind"):
            events.add(row["event_kind"])
        if row.get("hybrid_transition"):
            transitions.append({"tick": row["tick_id"], "tick_s": t, "change": row["hybrid_transition"],
                                "source": row["gripper_action_source"], "leader_deg": row["arm_intent"]["gripper.pos"]})
        # Include a margin so each plot can clip signals by its own host clock.
        if not 13.9 < t < 17.1:
            continue
        jaw = next(item for item in row["per_joint_results"] if item["name"] == "gripper")
        joint = next(item for item in row["joint_snapshot"]["joints"] if item["name"] == "gripper")
        assert row["candidate_source"] == "force_student" and row["action_sources"]["gripper.pos"] == "student"
        assert row["force_target_effective_N"] == 5 and row["close_sign"] == 1
        assert row["feedback_valid"] and joint["is_valid"] and row["q_measured_deg"] == joint["position_deg"]
        assert row["feedback_received_ns"] == joint["receive_timestamp_ns"]
        assert sent and len(row["per_joint_results"]) == len(row["submitted_action"]) == 7
        assert all(item["status"] == "success" for item in row["per_joint_results"])
        assert row["q_sent_deg"] == jaw["submitted_deg"] == row["submitted_action"]["gripper.pos"]
        assert row["student_prediction"]["candidate_deg"] == row["q_candidate_deg"]
        assert jaw["candidate_deg"] == row["q_after_safety_deg"]
        rows.append(dict(
            id=row["tick_id"], t=t, tj=(joint["receive_timestamp_ns"]-ref)*NANOSECOND,
            td=(row["decision_anchor_ns"]-ref)*NANOSECOND, ts=(jaw["send_end_ns"]-ref)*NANOSECOND,
            q=row["q_measured_deg"], prev=row["q_prev_sent_deg"], candidate=row["q_candidate_deg"],
            safe=row["q_after_safety_deg"], clipped=jaw["clipped_deg"], sent=row["q_sent_deg"],
            flags=row["clip_flags"], override=row["safety_override"], leader=row["arm_intent"]["gripper.pos"],
            fmean=row["force_mean_N"], ack=jaw["hardware_ack"], receipt_status=jaw["status"],
        ))
    assert total_rows == manifest["files"]["control.jsonl"]["rows"]
    raw = []
    invalid_in_window = 0
    raw_count = 0
    for sample in read_lines(stream / "raw_force.jsonl"):
        raw_count += 1
        t = (sample["timestamp_ns"] - ref) * NANOSECOND
        if 14 <= t <= 17:
            if sample["is_valid"]:
                values = sample["values"]
                raw.append((t, values["left.normal_force"], values["right.normal_force"]))
            else:
                invalid_in_window += 1
    assert raw_count == manifest["files"]["raw_force.jsonl"]["rows"]
    raw = np.array(raw)
    selected = [row for row in rows if 14 <= row["t"] <= 17]
    left, right = (min(rows, key=lambda row: abs(row["t"]-x)) for x in (14.88, 16.38))
    between = [row for row in selected if left["id"] <= row["id"] <= right["id"]]
    mean_force = raw[:, 1:].mean(axis=1)
    below_band = np.flatnonzero(mean_force < 4.5)
    runs = np.split(below_band, np.flatnonzero(np.diff(below_band) > 1) + 1)
    longest = max(runs, key=len)
    receipt = dict(
        source=str(stream.relative_to(ROOT)), manifest_sha256=manifest_hash, run_uid=manifest["run_uid"],
        source_files=manifest["files"], clock=manifest["clock"], zero_tick_start_ns=ref,
        note="Zero is the start of the first control tick with all seven successful software submissions.",
        checkpoint=meta["student_checkpoint"], forward_backend=meta["student_forward_backend"],
        config_safety=config["safety"], control_host_config=config["runtime"],
        command_feedback_mode=config["b601"]["control"]["command_feedback_mode"],
        command_tx_gap_us=config["b601"]["control"]["command_tx_gap_us"],
        operator_calibration_sha256=config["b601"]["operator_teleoperation"]["calibration_sha256"],
        raw_14_17_samples=len(raw), raw_invalid_in_window=invalid_in_window,
        raw_max_sample_gap_s=float(np.diff(raw[:, 0]).max()), raw_min_mean_N=float(mean_force.min()),
        raw_max_mean_N=float(mean_force.max()), raw_min_at_s=float(raw[mean_force.argmin(),0]),
        longest_below_band_samples=len(longest),
        longest_below_band_first_last_s=raw[longest[[0,-1]],0].tolist() if len(longest) else [],
        window_14_17_ticks=len(selected), tick_ids=[selected[0]["id"], selected[-1]["id"]],
        submitted_ticks=len(selected), student_predicted_ticks=len(selected),
        max_abs_candidate_minus_after_safety_deg=max(abs(r["safe"]-r["candidate"]) for r in selected),
        max_abs_after_safety_minus_driver_clipped_deg=max(abs(r["safe"]-r["clipped"]) for r in selected),
        max_abs_after_safety_minus_submitted_deg=max(abs(r["safe"]-r["sent"]) for r in selected),
        flags=sorted({flag for r in selected for flag in r["flags"]}),
        safety_overrides=sum(r["override"] for r in selected), jaw_ack=sorted({r["ack"] for r in selected}),
        measured_range_deg=[min(r["q"] for r in selected),max(r["q"] for r in selected)],
        previous_goal_lead_max_deg=max(r["prev"]-r["q"] for r in selected),
        events_after_zero=sorted(events), mode_transitions=transitions,
        tick_counts_after_zero={f"{k[0]}/{k[1]}":v for k,v in sources.items()},
        key_interval=dict(first=left,last=right,ticks=len(between),measured_closure_deg=right["q"]-left["q"],
                          submitted_closure_deg=right["sent"]-left["sent"],
                          leader_values=sorted({r["leader"] for r in between})),
    )
    return raw, rows, receipt


def plot(data):
    plt.rcParams.update({
        "font.family": "Microsoft YaHei", "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9AA8AE", "axes.labelcolor": "#253841", "text.color": "#253841",
        "axes.unicode_minus": False, "xtick.color": "#52636B", "ytick.color": "#52636B",
        "font.size": 10, "legend.frameon": False, "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(3, 2, figsize=(12.2, 9.25), sharex="col", sharey="row",
                             gridspec_kw={"width_ratios":[1.8,1], "height_ratios":[1.26,1,0.9]})
    fig.subplots_adjust(left=.097, right=.97, top=.804, bottom=.277, wspace=.11, hspace=.37)
    fig.text(.046,.957,"掉瓶试次在低力段前后，夹爪实测净合拢 31.93°",fontsize=23,weight="bold")
    fig.text(.048,.917,"同一有力 GRU  ·  目标 5 N  ·  两次独立实物试次，各取 14–17 s；扰动与运动轨迹未经匹配",fontsize=11)
    failed = data["slip"][2]
    start, end = failed["longest_below_band_first_last_s"]
    titles = ["持续晃动　现场确认中途滑落","10:44 持瓶参照　现场确认全程持住"]
    colors = {"left":"#26788D","right":"#D78C3B","mean":"#263943","sent":"#126A7A",
              "measured":"#202F39","candidate":"#778CAD","safe":"#68534F"}
    for col,(key, (raw, rows, rec)) in enumerate(data.items()):
        ax_f, ax_q, ax_d = axes[:, col]
        ax_f.set_title(titles[col],loc="left",fontsize=13.5,weight="bold",pad=12)
        ax_f.axhspan(4.5,5.5,color="#E4EEE8",alpha=.9,zorder=0)
        ax_f.axhline(5,color="#789285",lw=.8,ls=(0,(4,3)))
        for values, label, color, lw in ((raw[:,1],"左指",colors["left"],1.25),
                   (raw[:,2],"右指",colors["right"],1.2),(raw[:,1:].mean(axis=1),"双指均值",colors["mean"],1.2)):
            ax_f.plot(raw[:,0], values, label=label,color=color,lw=lw)
        ax_f.set_ylim(-.24,6.05)
        ax_f.set_yticks([0,2,4,5,6])
        val = lambda field: np.array([r[field] for r in rows])
        previous = val("prev")
        ax_q.plot(val("ts"),val("sent"),ls="--",lw=1.5,color=colors["sent"],label="实交目标",zorder=3)
        ax_q.plot(val("tj"),val("q"),lw=1.9,color=colors["measured"],label="夹爪实测")
        ax_q.set_ylim(-229,-187)
        ax_q.set_yticks([-225,-215,-205,-195])
        ax_d.axhline(0,lw=.65,color="#77878E")
        ax_d.plot(val("td"),val("candidate")-previous,lw=2.6,color=colors["candidate"],label="GRU 候选")
        ax_d.plot(val("td"),val("safe")-previous,lw=1.0,ls=(0,(3.5,2)),color=colors["safe"],label="保护后")
        ax_d.scatter(val("ts"),val("sent")-previous,s=7,color=colors["sent"],label="成功提交",zorder=3)
        ax_d.set_ylim(-.8,2.25)
        ax_d.set_yticks([-.5,0,1,2])
        ax_d.set_xlabel("距本次首个完整提交拍起点（s）",labelpad=5)
        for ax in axes[:,col]:
            ax.set_xlim(14,17)
            ax.set_xticks(np.arange(14,17.01,.5 if col==0 else 1))
            ax.grid(axis="y",color="#DAE1E3",lw=.65,zorder=0)
            ax.tick_params(length=2.5,pad=3,labelsize=9)
            if key=="slip":
                for x in [start,end]:
                    ax.axvline(x,color="#9B7160",ls=(0,(2.5,3)),lw=.8,alpha=.8)
        if key=="slip":
            ax_f.annotate("均力最低 0.295 N",xy=(rec["raw_min_at_s"],rec["raw_min_mean_N"]),
                          xytext=(15.53,3.55),ha="left",fontsize=9,color=colors["mean"],
                          arrowprops=dict(arrowstyle="-",lw=.8,color=colors["mean"]))
            for ax, loc in zip(axes[:,col], ("lower left", "upper left", "upper right"), strict=True):
                ax.legend(loc=loc,ncol=3,fontsize=8.6,handlelength=2,
                          columnspacing=1,handletextpad=.45,borderaxespad=.35)
        else:
            ax_f.text(.04,.18,"该窗原始均力 4.981–4.995 N",transform=ax_f.transAxes,fontsize=10)
            ax_q.text(.04,.50,"实测读数恒为 −225.596°",transform=ax_q.transAxes,fontsize=10)
            ax_d.text(.04,.72,"该窗 150 / 150 拍完整提交",transform=ax_d.transAxes,fontsize=10)
    axes[0,0].set_ylabel("双指法向力（N）")
    axes[1,0].set_ylabel("夹爪角度（°）")
    axes[2,0].set_ylabel("单拍目标修正（°）")
    fig.text(.048,.202,"可排除",fontsize=13.5,weight="bold",color="#0B6972")
    fig.text(.048,.179,"14–17 s 的 150 拍均由 Student 完整提交，夹爪裁剪为 0 拍。",fontsize=10)
    fig.text(.048,.157,"14.88–16.38 s 主端夹爪意图恒定，提交目标净闭合 31.34°。",fontsize=10)
    fig.text(.56,.202,"仍缺证据",fontsize=13.5,weight="bold",color="#8F5D42")
    fig.text(.56,.179,"缺少对时瓶身画面、施扰与撤扰时刻，以及逐令硬件确认。",fontsize=10)
    fig.text(.56,.157,"滑落瞬间、力回带时的接触物和当时动作是否足够均未知。",fontsize=10)
    fig.add_artist(plt.Line2D([.048,.97],[.138,.138],transform=fig.transFigure,lw=.8,color="#C9D2D4"))
    fig.text(.048,.111,"竖虚线为原始均力连续低于 4.5 N 的首末样本（14.890–16.360 s）。绿带为均力参考带 5 ± 0.5 N；主端在 19.000 s 才退出保力。",fontsize=9)
    fig.text(.048,.087,"单拍修正均相对上次成功提交，正值为闭合。同一拍的候选与保护后值在决策锚点绘制，两者重合；实交点按夹爪软件回执结束时刻绘制。",fontsize=9)
    fig.text(.048,.063,"力与夹爪实测各按主机接收时间绘制。实测闭合量取第 745、820 拍的反馈，接收时间为 14.866、16.365 s。",fontsize=9)
    fig.text(.048,.039,"来源：2026-11-18 原生 X518 力流及 B601 控制日志  ·  掉瓶 ae1c50eb  /  持瓶 b4fad25e  ·  每个窗分别有 1199 / 1200 个有效力样本",fontsize=8.6,color="#63737B")
    fig.savefig(OUT / "掉瓶诊断.png",dpi=185)
    plt.close(fig)


def main():
    for filename, sha in PROFILE_HASHES.items():
        assert digest(ROOT / filename) == sha
    data = {key: analyze(*case) for key, case in CASES.items()}
    receipt = {"current_files_sha256":PROFILE_HASHES, "runs":{key: entry[2] for key,entry in data.items()}}
    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    plot(data)


if __name__ == "__main__":
    main()
