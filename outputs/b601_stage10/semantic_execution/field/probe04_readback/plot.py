"""Rebuild the registered real probe_04 triptych, checking the raw and exported source fingerprints."""

import ast
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from audit import audit_hold, contrasts
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "runs/probe_04"
DATA = RUN / "report"
SRC = RUN / "stream"
MS = 1_000_000
NAMES = {"hold": "保持", "open": "开向", "close": "闭向"}
COLORS = {"written": "#445469", "encoder": "#8A3C77", "L": "#12716E", "R": "#B66025"}


def sha(p):
    """Fingerprint the exact input or output."""
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load():
    """Confirm the on-disk chain and reject unmatched clock or position identities."""
    manifest = json.loads((SRC / "manifest.json").read_bytes())
    session = json.loads((RUN / "session.json").read_bytes())
    assert (
        session["backend"] == "b601"
        and manifest["complete"]
        and manifest["metadata"]["config"]["backend"] == "b601"
    )
    table = DATA / "tables" / manifest["run_uid"]
    export = json.loads((table / "export.json").read_bytes())
    for key, path, raw_key in [
        ("control_sha256", SRC / "control.jsonl", "control.jsonl"),
        ("raw_sha256", SRC / "raw_force.jsonl", "raw_force.jsonl"),
    ]:
        assert export[key] == manifest["files"][raw_key]["sha256"] == sha(path)
    for key, filename in [("ticks_sha256", "ticks.parquet"), ("native_force_sha256", "native_force.parquet")]:
        assert export[key] == sha(table / filename)
    ticks = pd.read_parquet(table / "ticks.parquet")
    raw = pd.read_parquet(table / "native_force.parquet")
    assert set(ticks.run_uid) == set(raw.run_uid) == {manifest["run_uid"]}
    force = raw[raw.is_valid].sort_values("timestamp_ns")
    angle = ticks[ticks.feedback_valid].drop_duplicates("grip_rx_seq").sort_values("grip_rx_ns")
    command = ticks[ticks.submission_complete].sort_values("grip_write_completed_ns")
    attempts = pd.read_csv(DATA / "attempts.csv", float_precision="round_trip")
    align = pd.read_csv(DATA / "time_alignment.csv")
    requests = {
        r["request_id"]: r for r in map(json.loads, (RUN / "probe_requests.jsonl").read_text().splitlines())
    }
    assert len(attempts) == len(requests) == 3 and set(attempts.action) == set(NAMES)
    points = {}
    for a in attempts.itertuples():
        req = requests[a.request_id]
        assert (
            req["action"] == a.action
            and a.held_reference_verified
            and a.recovered
            and a.status == "completed"
        )
        t = int(a.decision_ns)
        command0 = command[command.tick_id == a.tick_id].iloc[0]
        assert (
            command0.grip_write_completed_ns == a.write_completed_ns
            and command0.q_sent_deg == a.submitted_deg
        )
        lab = align[(align.request_id == a.request_id) & (align.horizon_ms == 100)].squeeze()
        assert lab.status == "valid" and lab.decision_ns == t
        f100 = force[force.timestamp_ns == lab.force_source_ns].squeeze()
        q100 = angle[angle.grip_rx_ns == lab.position_source_ns].squeeze()
        fb = force[force.timestamp_ns.between(t - 100 * MS, t - 1) & (force.arrival_timestamp_ns < t)]
        qb = angle[angle.grip_rx_ns.between(t - 100 * MS, t - 1) & (angle.decision_anchor_ns <= t)]
        baselines = [
            float(v)
            for v in (qb.q_measured_deg.median(), fb.force_left_N.median(), fb.force_right_N.median())
        ]
        end = [float(v) for v in (q100.q_measured_deg, f100.force_left_N, f100.force_right_N)]
        points[a.action] = {
            "request": a.request_id,
            "decision_ns": t,
            "planned_step_deg": a.candidate_delta_deg,
            "written_deg": a.submitted_deg,
            "base_deg": req["q_base_deg"],
            "start_state": ast.literal_eval(a.start_state),
            "local_median_angle_L_R": baselines,
            "source_100ms_angle_L_R": end,
            "delta_100ms_angle_L_R": list(np.subtract(end, baselines)),
            "baseline_count_angle_force": [len(qb), len(fb)],
            "write_ms": (int(a.write_completed_ns) - t) / MS,
            "receipt_ms": (int(a.receipt_end_ns) - t) / MS,
            "owner_receipt_ms": (int(a.owner_receipt_end_ns) - t) / MS,
            "force_source_ms": (int(lab.force_source_ns) - t) / MS,
            "force_arrival_ms": (int(lab.force_arrival_ns) - t) / MS,
            "angle_rx_ms": (int(lab.position_source_ns) - t) / MS,
            "angle_observed_ms": (int(lab.position_observed_ns) - t) / MS,
            **audit_hold(a, ticks, force, angle, fb, qb, session["profile"], DATA),
        }
    limits = session["profile"]["match_max_span"]
    starts = {
        k: {
            "span": max(p["start_state"][k] for p in points.values())
            - min(p["start_state"][k] for p in points.values()),
            "max_allowed": v,
        }
        for k, v in limits.items()
    }
    sources = [
        RUN / "session.json",
        RUN / "probe_requests.jsonl",
        SRC / "manifest.json",
        SRC / "control.jsonl",
        SRC / "raw_force.jsonl",
        DATA / "attempts.csv",
        DATA / "time_alignment.csv",
        DATA / "paired_responses.csv",
        DATA / "responses.csv",
        table / "export.json",
        table / "ticks.parquet",
        table / "native_force.parquet",
    ]
    assert all(s["span"] <= s["max_allowed"] for s in starts.values())
    return command, angle, force, points, starts, sources, session["profile"]


def plot():
    """Render each separately aligned action, its baseline and the different measurement clocks."""
    command, angle, force, points, starts, sources, profile = load()
    for font in ("msyh.ttc", "msyhbd.ttc"):
        font_manager.fontManager.addfont(Path("C:/Windows/Fonts") / font)
    mpl.rcParams.update(
        {
            "font.family": "Microsoft YaHei",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#8A969B",
        }
    )
    fig = plt.figure(figsize=(13.8, 8.05), facecolor="white")
    grid = fig.add_gridspec(
        3,
        3,
        left=0.082,
        right=0.975,
        bottom=0.155,
        top=0.795,
        hspace=0.31,
        wspace=0.105,
        height_ratios=[1.06, 1.12, 0.63],
    )
    fig.text(
        0.082, 0.946, "起始接触匹配后，实角在 100 ms 之后才换码", size=22, weight="bold", color="#172B33"
    )
    fig.text(
        0.082,
        0.902,
        "承托瓶 · probe_04     横轴为相对本动作决策的时间（ms），阴影为该动作的前 100 ms 局部基线。",
        size=12.4,
        color="#47616A",
    )
    legends = [
        Line2D([], [], color=COLORS[s], lw=2, marker=mark, ms=3, label=name, ls=style)
        for s, mark, name, style in [
            ("written", None, "成功写入的参考角", "--"),
            ("encoder", "o", "独立实角回包", "-"),
            ("L", None, "左指原生力", "-"),
            ("R", None, "右指原生力", "-"),
        ]
    ]
    fig.legend(
        handles=legends,
        ncol=4,
        loc="upper right",
        bbox_to_anchor=(0.984, 0.894),
        frameon=False,
        columnspacing=1.6,
        fontsize=10.4,
    )
    axes = [[], []]
    end_points = [[], []]
    for col, (action, name) in enumerate(NAMES.items()):
        p = points[action]
        t = p["decision_ns"]
        bounds = (t - 105 * MS, t + 425 * MS)
        cr = command[command.grip_write_completed_ns.between(*bounds)]
        ar = angle[angle.grip_rx_ns.between(*bounds)]
        fr = force[force.timestamp_ns.between(*bounds)]
        a = fig.add_subplot(grid[0, col])
        b = fig.add_subplot(grid[1, col])
        c = fig.add_subplot(grid[2, col])
        c.axis("off")
        axes[0].append(a)
        axes[1].append(b)
        for ax in (a, b):
            ax.axvspan(-100, 0, color="#E7EDF1", alpha=0.72, lw=0)
            ax.axvline(0, color="#74848C", lw=0.95)
            ax.axvline(100, color="#99A6AB", lw=0.9, ls=(0, (3, 3)))
            ax.axvspan(p["restore_send_start_ms"], 420, color="#F2EBD9", alpha=0.75, lw=0)
            ax.grid(axis="y", lw=0.55, color="#DCE2E5")
            ax.set_axisbelow(True)
            ax.set_xlim(-100, 420)
            ax.set_xticks([-100, 0, 100, 200, 300, 400])
            ax.tick_params(length=3)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.ticklabel_format(useOffset=False)
        a.set_title(
            f"{name}    {p['planned_step_deg']:+.2f}°" if p["planned_step_deg"] else "保持    0.00°",
            loc="left",
            fontsize=14.8,
            weight="bold",
            pad=11,
        )
        a.step(
            (cr.grip_write_completed_ns - t) / MS,
            cr.q_sent_deg,
            where="post",
            ls="--",
            color=COLORS["written"],
            lw=1.7,
        )
        a.plot((ar.grip_rx_ns - t) / MS, ar.q_measured_deg, "o-", ms=3, color=COLORS["encoder"], lw=1.25)
        a.scatter(
            p["angle_rx_ms"],
            p["source_100ms_angle_L_R"][0],
            s=46,
            color=COLORS["encoder"],
            edgecolor="white",
            zorder=4,
        )
        end_points[0].extend([*ar.q_measured_deg, *cr.q_sent_deg])
        for k, feat, at in [("L", "force_left_N", 1), ("R", "force_right_N", 2)]:
            b.plot((fr.timestamp_ns - t) / MS, fr[feat], color=COLORS[k], lw=1.35)
            b.scatter(
                p["force_source_ms"],
                p["source_100ms_angle_L_R"][at],
                color=COLORS[k],
                edgecolor="white",
                s=42,
                zorder=4,
            )
            end_points[1].extend(fr[feat])
        a.tick_params(labelbottom=False)

        if not col:
            a.set_ylabel("夹角（°）")
            b.set_ylabel("法向力（N）")
        else:
            a.tick_params(labelleft=False)
            b.tick_params(labelleft=False)
        a.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        b.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        first = p["angle_first_changed"]
        if first:
            a.scatter(
                first["decision_relative_ms"],
                first["angle_deg"],
                marker="D",
                s=53,
                facecolor="white",
                edgecolor=COLORS["encoder"],
                linewidth=1.6,
                zorder=5,
            )
        q, left, right = p["delta_100ms_angle_L_R"]
        c.text(
            0,
            0.91,
            "约 100 ms 相对本列基线",
            size=10.8,
            weight="bold",
            color="#283F48",
            transform=c.transAxes,
        )
        c.text(
            0,
            0.62,
            f"实角 {q:+.4f}°    左 {left:+.4f} N    右 {right:+.4f} N",
            size=10.1,
            transform=c.transAxes,
        )
        c.text(
            0,
            0.33,
            (f"首个变码 {first['decision_relative_ms']:.1f} ms" if first else "固定窗未换码")
            + f"    最大位移 {p['angle_max_abs_signed_deg']:+.4f}°",
            size=9.9,
            color="#526770",
            transform=c.transAxes,
        )
        c.text(
            0,
            0.04,
            f"写入 {p['write_ms']:.2f} ms    恢复开始 {p['restore_send_start_ms']:.1f} ms",
            size=9.9,
            color="#526770",
            transform=c.transAxes,
        )
    for group, values in zip(axes, end_points, strict=True):
        lo, hi = min(values), max(values)
        pad = (hi - lo) * 0.13
        for ax in group:
            ax.set_ylim(lo - pad, hi + pad)
    fig.text(
        0.082,
        0.084,
        "每个方向 1 次，同属 1 抓。起始左／右力跨度 {:.3f}／{:.3f} N，均在预定 0.040 N 内，20、100、200 ms 共 9 个标签有效。".format(
            starts["left_N"]["span"], starts["right_N"]["span"]
        ),
        fontsize=11.4,
        color="#253D48",
        weight="bold",
    )
    fig.text(
        0.082,
        0.044,
        "圆点标出约 100 ms 的实测样本，菱形标出首次变码；浅黄色为开始恢复后的区间。角度为主机接收时刻，离散步长 {:.5f}°。".format(
            profile["angle_resolution_deg"]
        ),
        fontsize=10.4,
        color="#526770",
    )
    fig.savefig(HERE / "probe04.png", dpi=175)
    fig.savefig(HERE / "probe04.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    summary = {
        "schema": "probe04.original.readback/1",
        "run_uid": "fe0f7dfd-9f53-43b0-9f6f-b7e47bcc3b08",
        "reference_clock": "host.perf_counter_ns; zero at own decision",
        "baseline": "median of valid visible samples in [-100, 0) ms; angle counts unique encoder sequence, force requires arrival before decision",
        "independent_grasps": 1,
        "registered_attempts": 3,
        "matched_triplets": 1,
        "verified_contrasts": contrasts(points, DATA),
        "match_spans": starts,
        "events": points,
        "sha256": {str(x.relative_to(RUN)): sha(x) for x in sources},
        "artifact_sha256": {
            x.name: sha(x)
            for x in (Path(__file__), HERE / "audit.py", HERE / "probe04.png", HERE / "probe04.pdf")
        },
    }
    (HERE / "measurements.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"spans": starts, "outputs": summary["artifact_sha256"]}, indent=2))


if __name__ == "__main__":
    plot()
