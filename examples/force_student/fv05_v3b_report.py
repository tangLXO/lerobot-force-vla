"""Build a portable, dependency-free, Chinese evidence report from local v3b receipts."""

from __future__ import annotations

import argparse
import csv
from html import escape
from pathlib import Path
from statistics import mean, median

from lerobot.force_rl.fv05_v3b.common import LEVELS, S0, bound, paths, read, save, sha, table

ROOT = Path(__file__).resolve().parents[2]
COLORS = ("#00776b", "#c95519", "#4555a5")
ROLE = {"train": "训练", "dev": "开发", "test": "时间复核"}
PHASE = {"contact": "首触", "up": "升力", "down": "降力", "hold": "稳态"}


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def number(x, digits=4):
    return "缺测" if x is None or x == "" else f"{float(x):.{digits}f}"


def fraction(p, n):
    return "无可评对" if p is None or not n else f"{round(p * n)}/{n}"


def curve(rows, best, keys, title, unit):
    series = [(label, [float(r[k]) for r in rows]) for k, label in keys]
    yvalues = [v for _, seq in series for v in seq]
    small, large = min(yvalues), max(yvalues)
    margin = max(1e-6, 0.08 * (large - small))
    small, large = small - margin, large + margin

    def x(i):
        return 66 + 488 * (i - 1) / max(1, len(rows) - 1)

    def y(v):
        return 196 - 153 * (v - small) / (large - small)

    bits = [
        f'<figure><figcaption>{escape(title)}</figcaption><svg role="img" aria-label="{escape(title)}" viewBox="0 0 574 226"><title>{escape(title)}</title>'
    ]
    for i in range(4):
        value = small + (large - small) * i / 3
        bits.append(
            f'<path d="M66 {y(value):.2f}H554" stroke="#d7e1e3"/><text x="58" y="{y(value) + 4:.2f}" text-anchor="end">{value:.4f}</text>'
        )
    for i in sorted({1, len(rows), best, max(1, len(rows) // 2)}):
        bits.append(f'<text x="{x(i)}" y="215" text-anchor="middle">{i}</text>')
    bits.append(
        f'<path d="M{x(best)} 40V197" stroke="#60767e" stroke-dasharray="3 3"/><text x="8" y="215">轮</text>'
    )
    for j, (label, seq) in enumerate(series):
        points = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(seq, 1))
        c = COLORS[j]
        xx = 66 + 155 * j
        bits.append(
            f'<path d="M{xx} 16h18" stroke="{c}" stroke-width="3"/><text x="{xx + 24}" y="20">{escape(label)}</text><polyline points="{points}" fill="none" stroke="{c}" stroke-width="2.4" stroke-linejoin="round"/>'
        )
        for i, v in enumerate(seq, 1):
            r = "4" if i == best else "2"
            bits.append(
                f'<circle cx="{x(i):.2f}" cy="{y(v):.2f}" r="{r}" fill="{c}" opacity="{1 if i == best else 0.35}"><title>第 {i} 轮 {label} {v:.6f}{unit}</title></circle>'
            )
    return "".join(bits) + "</svg></figure>"


class Report:
    def __init__(self, title, subtitle):
        self.markdown = [f"# {title}", subtitle]
        self.html = [
            f'<header><div class="tag">FORCE-VLA  /  FV05 · v3b</div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></header>'
        ]
        self.sections = 0

    def section(self, name):
        if self.sections:
            self.html.append("</section>")
        self.sections += 1
        self.markdown.append(f"## {name}")
        self.html.append(f"<section><h2><span>{self.sections:02}</span>{escape(name)}</h2>")

    def paragraph(self, body, *, important=False):
        self.markdown.append(("**" + body + "**") if important else body)
        self.html.append(f'<p class="{"note" if important else "text"}">{escape(body)}</p>')

    def grid(self, columns, rows):
        items = [list(map(str, r)) for r in rows]
        if not all(len(r) == len(columns) for r in items):
            raise ValueError(columns)

        def line(row):
            return "| " + " | ".join(row) + " |"

        self.markdown.append("\n".join([line(columns), line(["---"] * len(columns)), *map(line, items)]))
        self.html.append(
            '<div class="scroll"><table><thead><tr>'
            + "".join(f"<th>{escape(c)}</th>" for c in columns)
            + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{escape(t)}</td>" for t in row) + "</tr>" for row in items)
            + "</tbody></table></div>"
        )

    def links(self, items):
        self.html.append(
            '<div class="links">'
            + "".join(f'<a href="{escape(url)}">{escape(label)}</a>' for label, url in items)
            + "</div>"
        )
        self.markdown.append(" · ".join(f"[{label}]({url})" for label, url in items))

    def write(self, out):
        style = """
        *{box-sizing:border-box} body{margin:0;color:#173340;background:#f1f5f5;font:16px/1.78 "Segoe UI","Microsoft YaHei",sans-serif}
        main{max-width:1130px;margin:32px auto 48px;padding:0 20px}header,section{padding:28px 38px;background:white}
        header{border-radius:15px 15px 0 0;background:#103445;color:#f8ffff;padding-top:38px}
        .tag{letter-spacing:3px;color:#82d9c8;font-size:13px;font-weight:700}
        h1{font-size:clamp(27px,4vw,38px);line-height:1.3;margin:14px 0}header p{color:#e0edf0;max-width:850px}
        section{border-top:1px solid #d1dfe2}h2{font-size:24px;line-height:1.4;margin:0 0 17px}
        h2 span{display:inline-block;font-size:14px;color:#007568;background:#e5f5ef;padding:5px 9px;margin-right:14px;border-radius:5px;vertical-align:middle}
        p{line-height:1.86;margin:10px 0 16px;overflow-wrap:anywhere}.note{background:#eef8f5;padding:13px 17px;font-weight:600;border-left:4px solid #078373}
        .scroll{overflow:auto;margin:16px 0 18px}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.45;white-space:nowrap;font-variant-numeric:tabular-nums}
        th,td{padding:10px 12px;border-bottom:1px solid #e0e9eb;text-align:right}th{font-weight:600;color:#335469;background:#edf3f6}
        th:first-child,td:first-child{text-align:left}td:first-child{font-weight:600}tbody tr:nth-child(even){background:#fafcfc}tbody tr:hover{background:#eff9f6}
        figure{margin:0;padding:12px;border:1px solid #dce7e7;border-radius:8px}figcaption{font-weight:600;margin-left:5px;font-size:15px}
        .plots{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:16px 0}svg{width:100%;display:block}svg text{font:14px "Segoe UI","Microsoft YaHei",sans-serif;fill:#3c5b64}
        svg circle:hover{r:5;opacity:1}.links{display:flex;gap:8px 18px;flex-wrap:wrap;margin-top:14px}a{color:#00695e;font-weight:600;font-size:14px;text-decoration:underline;text-underline-offset:4px}
        section:last-child{border-radius:0 0 15px 15px}footer{font-size:13px;color:#55737c;padding:16px 4px}
        @media(max-width:780px){.plots{grid-template-columns:1fr}main{padding:0;margin:0}header,section{padding:22px 16px}h2{font-size:21px}p{font-size:15px}table{font-size:13px}}
        @media print{main{margin:0;padding:0}body{background:white;font-size:12px}header,section{padding:12px 0}header,header p,.tag{background:white;color:#153446}
        .links{display:none}table{font-size:10px}th,td{padding:5px 6px}h2{font-size:17px;break-after:avoid}figure,table,.note{break-inside:avoid}.scroll{overflow:visible}p{orphans:3;widows:3}}
        """
        contents = (
            "".join(self.html) + "</section><footer>仅限研究 · 所有模型、回执与原始记录均保存在本机</footer>"
        )
        doc = (
            '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FV05 v3b 单模型实验报告</title><style>'
            + style
            + "</style></head><body><main>"
            + contents
            + "</main></body></html>"
        )
        (out / "FV05_v3b.html").write_text(doc, encoding="utf8")
        (out / "RESULTS.md").write_text("\n\n".join(self.markdown) + "\n", encoding="utf8")


def summarize(out, previous):
    decision = read(out / "steady_decision.json")
    adopted = decision["adopt"]
    release = out / ("selected" if adopted else "release")
    earlier = out.parent / "joint_104_checked_20261217"
    anchor = read(earlier / "audit.json")
    if anchor["unique_uids"] != 104:
        raise ValueError("Missing pre-correction source identity")
    trained = out / ("steady" if adopted else "aligned")
    action = read(release / "candidate.json")
    selected = read(release / "selection.json")
    state = read(trained / "result.json")
    test = read(release / "test.json")
    replay = read(release / "reload.json")
    reviewed = read(release / "review.json")
    audit = read(out / "audit.json")
    details = read(release / "rehearsal.json")
    learning = release / "diagnostics" / "learning-check"
    after = read(learning / "summary.json")
    check = read(learning / "shadow.json")
    rollout = read(release / "all_ticks.json")
    curve_rows = records(trained / "train_metrics.csv")
    best = selected["epoch"]
    level = selected["level"]
    model_id = action["sha256"]
    bound(release / "candidate.pt", model_id)
    bound(release / "best.pt", state["best_sha256"])
    if (
        any(
            item != model_id
            for item in (
                replay["sha256"],
                test["sha256"],
                details["candidate_sha256"],
                after["parent"],
                check["parent"],
                rollout["sha256"],
                read(out / "FINAL.json")["sha256"],
            )
        )
        or not (state["best_epoch"] == best == action["origin"]["epoch"])
        or not (test["q"] == level == action["origin"]["q"])
        or not replay["ok"]
        or not details["ok"]
        or not check["rollback_exact"]
        or after["made_live"]
        or details["physical_count"]
    ):
        raise ValueError("Mixed or incomplete research receipts")
    ref = test["simulation"]["S0"]
    new = test["simulation"]["v3b"]
    scores = test["metrics"]
    pairs = reviewed["simulation"]

    def p(metric, contact="all"):
        return next(r for r in pairs if r["metric"] == metric and r["contact"] == contact)

    def delta(k):
        return new[k] - ref[k]

    def percent(k):
        return -100 * delta(k) / ref[k]

    if not (
        ref["n"] == new["n"] == 24
        and best == state["best_epoch"]
        and audit["denominators"][0]["eligible"] == 5297
    ):
        raise ValueError("The qualitative conclusions are specific to the locked 104-grasp study")
    book = Report(
        "新版小脑的控力表现与部署核验",
        "104 抓历史真机经验 · 冻结 S0 与单一 v3b · 离线训练及无设备复核。新真机筛选 0/24 抓，真实抓间更新 0 次。",
    )
    h, para, grid, links = book.section, book.paragraph, book.grid, book.links
    h("保留 S0，v3b 进入待筛选状态")

    def change(k):
        return ("下降 " if delta(k) < 0 else "上升 ") + f"{abs(percent(k)):.1f}%" if delta(k) else "相同"

    speed = (
        f"平均 T10 {'慢' if delta('cap_ms') > 0 else '快'} {abs(delta('cap_ms')):.3f} ms"
        if delta("cap_ms")
        else "平均 T10 相同"
    )
    para(
        f"未参与选择的 24 对仿真中，{speed}，末两秒 MAE {change('late_mae_N')}，峰值过冲{change('overshoot_N')}。平均提速不到一个采样间隔，6 个种子下的平均末窗误差和过冲均增加。建议保留 S0。",
        important=True,
    )
    grid(
        ["24 对仿真", "S0", "v3b", "v3b − S0", "更优 / 相同 / 更差"],
        [
            [
                label,
                number(ref[k] * scale, precision),
                number(new[k] * scale, precision),
                f"{delta(k) * scale:+.{precision}f}",
                f"{p(k)['lower' if scale == 1 else 'higher']} / {p(k)['equal']} / {p(k)['higher' if scale == 1 else 'lower']}",
            ]
            for k, label, scale, precision in [
                ("cap_ms", "T10（ms）", 1, 3),
                ("late_mae_N", "末两秒 MAE（N）", 1, 6),
                ("overshoot_N", "峰值过冲（N）", 1, 6),
                ("late_band03", "±0.03 N 带内率（%）", 100, 3),
            ]
        ],
    )
    para(
        f"6 个新随机种子，每个种子都模拟两档接触刚度、2 N 和 3 N。两模型在同一初始条件下分别闭环 3 s。失触或保护停止数为 S0 {ref['failed']}、v3b {new['failed']}，未确认 T10 为 S0 {ref['missing']}、v3b {new['missing']}。候选减 S0 的 T10 在偏硬 X 为 {p('cap_ms', 'X')['mean']:+.2f} ms，在偏软 Y 为 {p('cap_ms', 'Y')['mean']:+.2f} ms。按种子聚合，差值从 {p('cap_ms')['seed_min']:+.2f} 到 {p('cap_ms')['seed_max']:+.2f} ms。24 格共享种子，不能视作 24 次独立实物重摆。"
    )
    para(
        "T10 取双指法向力均值首次进入目标 ±0.10 N 并持续 400 ms 的确认时刻。仿真从接触初态计时，采样间隔 2.5 ms。未确认的 T10 以 3,000 ms 计入比较，末两秒不完整时单列缺测。带内率之差用百分点表示。实际价值仍需结合真机重复波动与任务容差判断。"
    )
    links(
        [
            ("候选权重", "release/candidate.pt"),
            ("可恢复的最佳状态", "release/best.pt"),
            ("逐对差值", "release/differences.csv"),
            ("全部模拟记录", "release/sim_sealed.csv"),
        ]
    )

    paired = records(release / "differences.csv")
    by_force = []
    for goal in (2.0, 3.0):
        sub = [r for r in paired if float(r["target_N"]) == goal]
        by_force.append(
            [
                f"{goal:g} N",
                len(sub),
                *[f"{mean(float(r[k]) for r in sub):+.6f}" for k in ("cap_ms", "late_mae_N", "overshoot_N")],
            ]
        )
    grid(["按目标拆分", "配对数", "T10 差 ms", "末窗 MAE 差 N", "过冲差 N"], by_force)
    para(
        "差值均为 v3b 减 S0。提速集中在 2 N，伴随稳态误差和过冲增加。3 N 的误差与过冲略降，速度略慢。不同目标力的改善方向不一致。"
    )
    h("104 抓如何进入训练和复核")
    rows = audit["denominators"]
    grid(
        ["分区", "整抓", "区组", "旧评分通过", "成功提交", "自然反馈", "主动探索", "恢复", "稳态子集"],
        [
            [
                ROLE[r["split"]],
                r["grasps"],
                r["groups"],
                r["passed"],
                *[f"{r[k]:,}" for k in ("accepted", "natural", "pulse", "recovery", "steady")],
            ]
            for r in rows
        ],
    )
    para(
        f"原始输入来自 v3a 主链 98 抓与 B23-04 的 F003–008。核对 {audit['sources_rechecked']} 个文件，重建 {audit['n_raw']:,} 个原生双指读数对、{audit['accepted']:,} 个成功提交动作和 {audit['clock']['stage_count']} 个目标段。自然、探索和干预后 400 ms 的恢复互斥。稳态子集另要求阶段已满 1 s 且均力误差在 ±0.03 N 内。"
    )
    para(
        "旧记录中 72 抓通过原评分，32 抓完成了窗口但没有通过。训练、开发、时间复核按整抓和配对区组隔离。保留原 A 或 A/R 可见性与单独的 v3b 复用用途。D 的 2,080 个输入只用于保持 S0 输出。未引入冻结评估、Q 批、F24 或 A100 权重。"
    )
    para(
        "原 F034 与 F099 中断单列。重采成功的 F034 在主链范围内。后来完成的 F099、F100 和 A100 只登记来源。开发 12 抓、时间复核 10 抓均未通过旧评分，且与训练中 43 抓共享同一摆位。历史尾部已在早期模型诊断中查看过，不能作为独立新物体盲测。"
    )
    para(
        f"每拍读取决策前已到达的力和角度，监督量取相邻成功提交角之差。闭向为正。首触与首次提交的时间差中位数 {audit['clock']['onset_to_write_median_ms']:.2f} ms。首段奖励从首次写入开始，T10 从接触开始。逐拍效用之和相对整段最大差 {audit['clock']['max_abs_utility_discrepancy']:.2e}。"
    )
    links(
        [
            ("来源清单", "manifest.json"),
            ("区组与划分", "splits.csv"),
            ("两种时钟", "two_clocks.csv"),
            ("完整目标段", "stages.csv"),
            ("交叉核验", "audit.json"),
        ]
    )

    h("相对动作效果能识别到什么程度")
    rank = read(out / "ranking.json")
    cov = records(out / "coverage.csv")

    def coverage(phase, k):
        return sum(int(r[k]) for r in cov if r["phase"] == phase and r["split"] == "train")

    grid(
        ["训练折外", "400 ms 锚点", "配对区组", "Q 方向", "打乱动作", "仅目标力", "u ≥ 0.75"],
        [
            [
                PHASE[key],
                f"{r['events']:,}",
                r["groups"],
                *[
                    fraction(r[k], r["matched"])
                    for k in ("direction", "shuffled_direction", "goal_direction")
                ],
                f"{coverage(key, 'high'):,}",
            ]
            for key, r in rank["train"].items()
        ],
    )
    para(
        "评分器在稳态 7 对中每次都选自然反馈，命中 6 对，和始终选自然反馈相同。唯一探索动作获胜的那对判错。证据可以支持保留常规反馈，不能证明它能判断何时应主动改变动作。",
        important=True,
    )
    para(
        "时间复核中，标签评分器只留下首触和稳态各 1 对，前者判错，后者选自然并命中。修正后，探索动作只有在独立训练组中同时提高相对默认选择的方向准确率与实测平均回报，才允许进入正条件分支。五个训练折无一达到。所有可归因的实际动作仍进入普通分支和适用的辅助任务。"
    )
    para(
        "相同目标力、控制阶段与模板下，先比较接触初始和触发前双指力、实角、跟随偏差、趋势与时钟。对照限同父权重、不同抓次和同一区组。以较晚的成功提交为共同起点，取下次计划干预、实际干预、换力或结束的最早边界。自然参照只作观察性比较。"
    )
    para(
        "窗口效用沿用 0.25 建力速度、0.20 过冲、0.40 稳态精度、0.15 平稳性。按训练区组五折交叉拟合含状态与选项交互的岭回归，内折判别排序能否超过打乱动作和仅目标力两项对照。记录 Q−V 和同状态下相对正常反馈的 ΔQ。减去相同 V 不会改变 Q 排序。"
    )
    para(
        "容差取 96 次训练区组重采样得到的动作差变化绝对值 90% 分位。局部秩按低于当前的候选加一半平局计算，含自身。探索动作需超过容差并排除实测反向。无支持的状态保留普通行为训练和合格的辅助监督。容差减半、原值、加倍时，高条件锚点分别为 3,353、2,683、1,346，数量对尺度敏感。"
    )
    natural = audit["natural"]
    para(
        f"自然单拍另按每个独立抓次一个最近邻复核。在 {natural['anchors']:,} 个可计分锚点中，{natural['with_neighbours']:,} 个有跨折近邻，同父近邻为 {natural['same_parent']}。按父版本整组留折，大多数同父记录本来就在同一折，不能据此推断组内也没有状态重叠。2 N、3 N 的首触训练锚点有 254 个，满足跨组近邻约束的为 0。未用父策略预测填补缺失的实测对照。"
    )
    turn = audit["reversal"][1]
    para(
        f"历史反例复核通过。G13P1 初始左指力相差 {audit['reversal'][0]['initial_abs_difference'][0]:.3f} N，超过 0.25 N，已剔除。G13P2 同父 A48，从相对起点 {turn['start_ms']:.4f} ms 开始，负向减正向的 400 ms 实测回报差 {turn['delta400']:+.6f}，延长到 980 ms 后为 {turn['delta_full']:+.6f}。两者不能合并为稳定赢家。"
    )
    para(
        "另一个关键反例出现在 3.9 N 稳态。第 2,231 拍的正向探索，单点 ΔQ 为 +0.003337，超过容差 0.002891，但 400 ms 和共同全窗相对自然反馈分别落后 0.005462、0.003420。早期版只检查两状态平均预测是否与实测反向，漏掉了这条实际落败记录。修正版直接排除任何可比时窗中的实测输家，方向反转时两者都不获取正条件信用。"
    )
    links(
        [
            ("相对自然反馈原表", "relative_to_normal.csv"),
            ("局部实测回报", "events.csv"),
            ("折外 Q、V 与动作秩", "oof_scores.csv"),
            ("实测对照", "observed_pairs.csv"),
            ("支持与拒绝", "coverage.csv"),
            ("自然动作与角响应", "natural_summary.csv"),
            ("逐条自然反馈", "natural_actions.csv"),
        ]
    )

    h("未来力预测利用了动作信息")
    force = records(release / "force_test.csv")
    aggregate = []
    for ms in (50, 100, 200):
        subset = [r for r in force if int(r["horizon_ms"]) == ms]

        def avg(mode, subset=subset):
            return number(mean(float(r[mode]) for r in subset), 5)

        aggregate.append(
            [
                ms,
                subset[0]["count"],
                f"{100 * float(subset[0]['coverage']):.1f}%",
                number(subset[0]["full"], 5),
                number(subset[1]["full"], 5),
                avg("full"),
                avg("shuffled"),
                avg("zero"),
                avg("constant"),
            ]
        )
    grid(["时距 ms", "有效拍", "覆盖", "左指", "右指", "双指平均", "打乱动作", "动作置中", "恒力"], aggregate)
    para(
        "表内误差均为 N，先算每指 MAE 再取均值。预测从成功写入计时，取达到相应时距后第一对有效读数。延迟超过 5 ms、漏帧、再次外部干预或跨目标段会使该时距失效。预测对象为双指各自相对决策输入的力变化。"
    )
    verified = reviewed["lower_force_mae_than_within_grasp_shuffle"]
    para(
        f"主表在相同目标、阶段和粗误差范围内打乱已提交动作。进一步限制为每抓内部打乱时，三个时距分别有 {verified['50']}/10、{verified['100']}/10、{verified['200']}/10 抓从真动作获益。动作置中指把同一已训练头的动作输入换成标准化零值。结果包含后续闭环反馈，不能当作改变动作后的单拍因果效果。"
    )
    para(
        f"联合价值头在 {sum(r['anchors'] for r in reviewed['scores_by_phase']):,} 个时间复核锚点上，V 的回报 MAE 为 {scores['v_mae']:.6f}，Q 为 {scores['q_mae']:.6f}。{('Q 整体误差高于 V。' if scores['q_mae'] >= scores['v_mae'] else 'Q 整体误差低于 V，但方向证据不足。')}联合网络的动作价值头在仅剩的两对上方向均正确，样本量无法支持可靠排序的结论。两个头均向共享层提供了梯度。本轮未单独移除预测头或价值头重训，无法把控制变化独立归因给它们。"
    )
    links(
        [
            ("逐指预测", "release/force_test.csv"),
            ("逐抓扰动检查", "release/force_by_grasp.csv"),
            ("时距与有效率", "time_alignment.csv"),
            ("联合价值头", "release/value_test.csv"),
        ]
    )

    h(f"连续请求与候选选择，部署 q={level:g}")
    dev = read(release / "sim_development.json")
    grid(
        ["q", "高分自然事件 MAE °", "相对 q=0 变化 °", "开发 T10 ms", "开发末窗 MAE N", "开发过冲 N"],
        [
            [
                str(q),
                *[number(scores[f"q{round(q * 100):02}_{k}"], 6) for k in ("event_mae", "from_zero")],
                *[
                    number(dev[f"joint-{q:g}"][k], 2 if k == "cap_ms" else 5)
                    for k in ("cap_ms", "late_mae_N", "overshoot_N")
                ],
            ]
            for q in LEVELS
        ],
    )
    para(
        f"前两列误差与变化来自历史时间复核，最后三列来自开发仿真。q 是事先请求的分位阈值。时间复核只有 {scores['high_count']} 个高分自然窗口，q=0.75 相对 q=0 的平均动作差为 {scores['q75_from_zero']:.6f}°。没有合格高分探索窗口，无法评价对这类动作的学习。"
    )
    para(
        "训练区中，5,297 个合格正条件窗口全部是稳态自然反馈，其中 2,683 个满足 q≥0.75。来自 60 抓，每个 9 拍，合计 47,673 拍次，去重后只有 9,093 个动作。旧 B23 的 5 拍模板没有符合正条件准入的记录。自然反馈只是相对有扰动选项更受支持，并未证明优于 S0。"
    )
    para(
        "冲突过滤只用于回顾性样本选择，决定当拍动作时看不到后续结果。每个合格动作参加普通分支。另行抽取连续正阈值，其中约三分之一固定为 0.75。只在满足证据要求、达到分位阈值的真实窗口上训练正条件分支，先在事件内平均，再平衡区组和目标力。正条件与普通行为损失各占一半。"
    )
    para(
        "选择时先比较失触和停止、缺尾窗与 T10 未确认数量，优先选择三项均不劣于 S0 的最快请求。若没有同时占优的请求，则比较 T10 秒数、末窗 MAE 除以 0.10 N 与过冲除以 0.25 N 的和。该规则只选择筛选权重。部署采用训练过的三个线性层，推理不读取未来、价值或额外策略。"
    )
    a = records(release / "actions_test.csv")
    names = {
        "all": "全部",
        "natural": "自然反馈",
        "pulse": "探索",
        "recovery": "恢复",
        "steady": "稳态子集",
        "natural_contact": "首触自然段",
    }
    grid(
        ["历史动作复核", "拍数", "S0 MAE °", "候选 MAE °", "候选减 S0 均值 °", "更开 / 更闭"],
        [
            [
                names[r["kind"]],
                r["count"],
                number(r["s0_action_mae_deg"], 6),
                number(r["joint_action_mae_deg"], 6),
                number(r["mean_delta_deg"], 6),
                r["more_opening"] + " / " + r["more_closing"],
            ]
            for r in a
        ],
    )
    steady = next(r for r in a if r["kind"] == "steady")
    para(
        f"这些 MAE 衡量与历史实发参考角增量的一致性。在 {int(steady['count']):,} 拍稳态子集中，角度修正更偏开的有 {int(steady['more_opening']):,} 拍，更偏闭的有 {int(steady['more_closing']):,} 拍。绝对差不超过 0.00001° 的记录不计入方向数。旧控制在时间复核区的任务评分未通过，动作拟合更接近不代表控力更好。"
    )
    links(
        [
            ("q 响应明细", "release/q_response.csv"),
            ("动作复核", "release/actions_test.csv"),
            ("选择依据", "release/selection.json"),
        ]
    )

    h("实际训练轨迹与失败保留")
    para(
        f"最终版以 S0 的深复制初始化，初始动作对四个 q 完全一致。每轮普通分支遍历 195,270 个训练动作，每轮 382 次 Adam 更新。最终完成 {state['epochs']} 轮、{state['steps']:,} 步，连续 10 轮未创开发最优后停止。选择第 {best} 轮的第 {selected['steps']:,} 步。末轮只作训练记录。固定种子 42，没有跨种子训练稳定性结论。",
        important=True,
    )
    book.html.append(
        '<div class="plots">'
        + "".join(
            curve(curve_rows, best, keys, title, unit)
            for keys, title, unit in (
                ([("total", "加权总损失")], "训练损失", ""),
                ([("dev_objective", "开发综合指标")], "检查点选择指标，越低越好", ""),
                (
                    [("mae_50_left", "50 ms"), ("mae_100_left", "100 ms"), ("mae_200_left", "200 ms")],
                    "开发集左指预测 MAE（N）",
                    " N",
                ),
                (
                    [("mae_50_right", "50 ms"), ("mae_100_right", "100 ms"), ("mae_200_right", "200 ms")],
                    "开发集右指预测 MAE（N）",
                    " N",
                ),
                ([("v_mae", "状态 V"), ("q_mae", "动作 Q")], "开发集价值 MAE", ""),
                ([("q00_event_mae", "q = 0"), ("q75_event_mae", "q = 0.75")], "高质量事件动作 MAE（°）", "°"),
            )
        )
        + "</div>"
    )
    para(
        "曲线竖线标出开发最佳轮。动作三层学习率 0.00001，条件参数和辅助头 0.0003，批大小 512。连续条件含零初始化偏置和随第一层激活变化的对角项。动作监督、相对修正、稳态保留权重各 1，D 保留 0.5、建力保留 0.85、时龄敏感度 0.5、无支持区条件一致性 2、稳态偏移惩罚 4、未来力与价值各 0.1。"
    )
    gradients = records(trained / "gradients.csv")
    terms = {
        "action": "动作",
        "force": "未来力",
        "value": "联合价值",
        "parent": "D 保留",
        "steady": "稳态保留",
        "relative": "相对动作",
        "bias": "偏移",
        "transient": "建力保留",
        "unsupported": "无支持区",
        "clock": "时龄",
    }
    grid(
        ["共享第一层", "梯度非零轮数", "加权范数中位数", "与动作梯度余弦中位数", "反向轮数"],
        [
            [
                terms[k],
                sum(float(r["norm"]) > 0 for r in subset),
                number(median(float(r["weighted_norm"]) for r in subset), 6),
                number(median(float(r["cosine_action"]) for r in subset), 3),
                sum(float(r["cosine_action"]) < 0 for r in subset),
            ]
            for k in terms
            if (subset := [r for r in gradients if r["loss"] == k])
        ],
    )
    para(
        "梯度统计按每轮首个小批、裁剪前的第一层权重和偏置计算。余弦小于零说明该批次两个损失在共享层的局部更新方向有冲突。57 个被屏蔽的输入列保持不变，三个原始线性层的权重与偏置均更新。下表按顺序保留同一学习器的开发记录，早期评分规则和数据窗曾有改动，不作可归因的独立消融。"
    )
    versions = []
    if previous and previous.exists():
        for name, label, note in [
            ("summary", "摘要初版", "开发 q=0 建力约 1,012 ms，慢于基线"),
            ("history", "有序历史增量", "两档请求均有 1/24 仿真失触，弃用"),
            ("preserve", "加强保留", "两档请求各有 5/24 未确认建力"),
            ("clock", "约束时龄敏感度", "早期新种子复核慢 9.79 ms，末窗变差"),
            ("relative", "条件偏移修正", "后续复核慢 1.88 ms，过冲略降"),
        ]:
            v = read(previous / name / "result.json")
            versions.append([label, v["epochs"], f"{v['steps']:,}", v["best_epoch"], note])
    for folder, name, label, note in [
        (earlier, "joint", "修正初态和干预截断", "普通单拍对整段探索存在粒度差异"),
        (earlier, "aligned", "等长观察窗", "3.9 N 实测落败的探索曾误获正标签"),
        (out, "aligned", "修正探索准入", "按全部目标合算稳态偏移"),
        (out, "steady", "按目标分别计偏移", "采用" if adopted else "未通过既定判据，保留合算版"),
    ]:
        v = read(folder / name / "result.json")
        versions.append([label, v["epochs"], f"{v['steps']:,}", v["best_epoch"], note])
    grid(["开发记录", "轮数", "更新次数", "最佳轮", "结果"], versions)
    grid(
        ["稳态修正复核", "2 N 偏移 °", "3 N 偏移 °", "2 N 开发代价", "3 N 开发代价", "候选 q"],
        [
            [
                label,
                number(d["drift_deg"]["2.0"], 6),
                number(d["drift_deg"]["3.0"], 6),
                number(d["cost_by_goal"]["2.0"], 5),
                number(d["cost_by_goal"]["3.0"], 5),
                d["q"],
            ]
            for label, d in (("合算", decision["pooled"]), ("按目标分开", decision["separate"]))
        ],
    )
    para(
        "修正探索准入后，训练区 2 N 的稳态偏移偏闭，3 N 偏开，合算会相互抵消。此版在新种子上 T10 快 2.40 ms，末两秒 MAE 增加 8.0%，过冲增加 2.3%。进一步只改变稳态偏移损失的分组，按训练中所有实际目标和请求分开再求均值。只有最大绝对偏移、平均和较差目标的开发代价都下降，且没有新增停止和缺测，才采用该修正。虽然偏移和平均代价均下降，较差目标 3 N 的代价从 1.08709 升至 1.09131，故未采用。"
    )
    links([("预先登记的采用条件", "predecision.json"), ("分目标复核", "steady_decision.json")])
    para(
        "早期版本的配对遗漏了初始状态检查。修正后重新从 104 抓原始数据生成 26,534 个有效回报锚点，减少 630 个。随后将正常和探索窗口改为同等长度，并约束无支持的首触区域。开发集首触区 q=0.75 与 q=0 的平均差从 0.01224° 降至 0.00253°。随后增加对始终选自然反馈的比较，剔除被反例否定的正条件标签。当前只保留修正准入后训练的候选。含误标旧版曾在另一组仿真中呈现末窗 MAE 降低 10.6% 的结果，不能移作当前候选收益。"
    )
    links(
        [
            ("逐轮指标", "aligned/train_metrics.csv"),
            ("梯度与样本数", "aligned/gradients.csv"),
            ("最佳参数变化", "aligned/dev.json"),
            ("最后一轮", "aligned/last.pt"),
            ("末轮摘要", "aligned/result.json"),
        ]
    )

    h("逐拍部署一致性与 20 ms 计时")
    prior = out / "prior"
    old = read(prior / "reload_reference_features.json")["wire"]
    broken = read(prior / "signed-zero" / "reload.json")["wire"]
    sampled = replay["wire"]
    conditions = [
        ("已退役 · 批量编码", old),
        ("已退役 · 快速编码初版", broken),
        ("已退役 · 修正符号零", read(prior / "reload.json")["wire"]),
        ("当前候选 · 抽检", sampled),
        ("当前候选 · 全量", rollout),
    ]
    grid(
        ["独立 CPU 回放", "计时拍数", "p50 ms", "p95 ms", "p99 ms", "最大 ms", "超过 20 ms"],
        [
            [
                key,
                f"{data.get('warmed', data.get('timing_n')):,}",
                *[number(data["wall_ms"]["total"][k], 3) for k in ("p50", "p95", "p99", "max")],
                data["over20ms"],
            ]
            for key, data in conditions
        ],
    )
    para(
        f"部署文件沿用 79 维输入、22 个启用列和 26,881 个参数，冻结 S0 哈希已复核。独立 CPU 进程对 q=0、0.25、0.5、0.75 各做 250,240 拍折叠核验，最大动作差为零。全量回放 {rollout['n']:,} 拍逐字节核对特征，比较模型折叠前后经过独立 Safety、闭向正号与 FORCE_POS 编码的字节，不一致 {rollout['wire_mismatch']} 条。没有把日志中原策略命令当成新版命令。"
    )
    para(
        "第一版快速编码器在零位置时龄处产生正零，参考实现为负零。两者数值相同，字节摘要不同。首批 24 条无设备演练均被拒绝，失败留档。修复仅用于 v3b 的单拍入口，保持原有验证强度。异常输入检查覆盖非数、维度错误、过期及未来观测、单指边界、开闭符号和极端命令。"
    )
    grid(
        ["全量分段耗时", "p50 ms", "p95 ms", "p99 ms", "最大 ms"],
        [
            [label, *[number(rollout["wall_ms"][key][k], 4) for k in ("p50", "p95", "p99", "max")]]
            for key, label in (
                ("feature", "特征"),
                ("model", "小脑前向"),
                ("safety_encode", "Safety 与指令编码"),
            )
        ],
    )
    para(
        f"每抓前 32 拍仅预热。时钟覆盖已组装因果历史到提交字节，不含原始文件解析、历史容器装配、设备读写、USB 传输和电机响应。使用低优先级离线进程。{rollout['over20ms']} 拍超过 20 ms，其中 {rollout['gc_on_slow_ticks']} 拍观察到 Python 垃圾回收。Windows 线程计时存在量化误差，无法据此唯一归因。不能据 p99 或零编码差异承诺每个实机周期均能按时完成。",
        important=True,
    )
    revisit = read(release / "repeat_slow.json")
    if revisit["original"]:
        walls = [r["second"]["wall_ns"] / 1e6 for r in revisit["original"]]
        para(
            f"原先超期的 {len(walls)} 个输入按完整抓次复测，同拍耗时为 {min(walls):.3f}–{max(walls):.3f} ms。复测 {revisit['repeated']['timing_n']:,} 拍，超过 20 ms 的有 {revisit['repeated']['over20ms']} 拍。原始超期保留。"
        )
    para(
        "前三行属于已退役权重的排错过程。该版本另有一次全量回放，246,912 拍计时中 5 拍超期，最长 80.38 ms，按原抓复测时没有稳定复现。记录回放按日志状态核对编码，连续运行的 Owner 状态机另由下节夹具验证。"
    )
    links(
        [
            ("当前慢拍复测", "release/repeat_slow.json"),
            ("独立重载", "release/reload.json"),
            ("全量计时及超期明细", "release/all_ticks.json"),
            ("已退役全量计时", "prior/all_ticks.json"),
            ("早期慢拍复测", "prior/repeat_slow.json"),
            ("符号零失败记录", "prior/signed-zero/mock_trials.csv"),
        ]
    )
    h("无设备演练与抓间更新")
    mock = records(release / "mock_trials.csv")
    by_cell = []
    for slot in "AB":
        for goal in (2, 3):
            row = [slot, f"{goal} N"]
            for method in ("S0", "v3b"):
                sub = [
                    r for r in mock if r["slot"] == slot and float(r["goal"]) == goal and r["model"] == method
                ]
                if len(sub) != 3 or any(
                    r["accepted"] != r["replay_equal"] or r["window"] != "True" for r in sub
                ):
                    raise ValueError("Incomplete Owner fixture")
                row += [
                    number(mean(float(r["t10_ms"]) for r in sub), 2),
                    number(mean(float(r["late_mae_N"]) for r in sub), 6),
                ]
            by_cell.append(row)
    grid(["固定夹具", "目标", "S0 T10 ms", "S0 末窗 MAE N", "候选 T10 ms", "候选末窗 MAE N"], by_cell)
    accepted = sum(r["accepted"] for r in details["models"].values())
    para(
        f"原 Owner 状态机使用虚拟时钟与假驱动完成 24/24 个 5 s 窗口，共 {accepted:,} 拍。每一笔提交均核对了指定策略、目标力、时钟和实发命令，反馈期没有 I-P 接管。离线重放全部一致。每格的三次执行来自同一确定性夹具，不能当成独立重复。当前候选在四个确定性夹具条件的末窗 MAE 均高于 S0，3 N 的趋势与随机仿真相反。真实试验必须逐抓重摆。"
    )
    para(
        f"筛选记录 24/24 被训练入口拒绝。另一条独立模拟训练记录提供 {after['rows']} 拍，混入等量历史训练动作，执行 {after['updates']} 次优化更新。独立进程在完整回放之间切换临时版本，{check['changed_ticks']} 拍有变化，最大 {check['max_abs_delta_deg']:.7f}°。回滚逐拍相同，实机导出被拒绝，父模型不变。"
    )
    para(
        f"新增模拟记录后重算标签的开发损失为 {after['dev']['dev_objective']:.6f}。固定原始开发样本、相同分位标签和尺度复核，损失从 {check['fixed_before']:.6f} 变为 {check['fixed_after']:.6f}。该演练只检验链路，没有写入候选。真实新增经验为零。"
    )
    links(
        [
            ("24 抓冻结顺序", "release/field_plan.csv"),
            ("无设备演练", "release/mock_trials.csv"),
            ("增量记录", "release/diagnostics/learning-check/summary.json"),
            ("回滚核对", "release/diagnostics/learning-check/shadow.json"),
            ("固定开发集", "release/diagnostics/learning-check/fixed_dev.json"),
        ]
    )

    h("现场边界与下一步")
    para(
        "本次没有启动设备、发出电机命令或切换现场权重。已结束的 v3a 许可不覆盖 v3b。现有工位协议未登记 v3b 的逐抓授权与回开收尾，当前交付为可重载研究候选及无设备验证。工位未确认收尾、存在 STOP 或没有在场许可时不能运行。",
        important=True,
    )
    para(
        "首轮只安排 A、B 两种开发物体，2 N 与 3 N 单目标保持 5 s。S0 和 v3b 各 12 抓，每格各 3 抓，12 对中两种先后顺序各 6 对。逐抓独立重摆、冻结权重、关闭额外探索，评价数据不回灌。保留所有未确认、保护停机、失触、单指峰值、稳态波动与回开缺测。"
    )
    para(
        "替代门槛尚未冻结。应先取得本轮真实 S0 的重复波动，结合任务允许的提速幅度、末窗误差和过冲上限，在正式评价候选之前登记。不能用仿真差值代替任务要求。偏软接触和 3 N 是本轮最需要交叉验证的条件。"
    )
    para(
        "随后只能将采集前已登记为 v3b 学习、身份一致、完成且确认卸载的新交互送入抓间更新。新版本应先完成同口径开发核对与单独重载，保留父版本、真实结果和回滚能力。优先补足首触状态下的真实动作差异，不把筛选记录变成训练数据。"
    )
    h("文件身份与复核入口")
    para(
        f"唯一候选为 release/candidate.pt，SHA-256 为 {model_id}。冻结 S0 为 {S0}。检查点包含联合头、未折叠原策略、Adam、随机状态、分组与输入摘要。"
    )
    tests_file = out / "verification.json"
    if tests_file.exists():
        tests = read(tests_file)
        para(
            f"定向回归 {tests['passed']} 项通过，失败 {tests['failed']} 项，跳过 {tests['skipped']} 项。跳过的四项是依赖 Matplotlib 的通用导出测试。v3b 的 {tests['v3b']} 项专项测试全部通过。覆盖采样、时序、共同窗口、梯度、断点、隔离、Owner 与安全编码。未执行全仓或设备测试。"
        )
    links(
        [
            ("使用说明", "README.md"),
            ("论文和开源核对", "references.md"),
            ("结果文字版", "RESULTS.md"),
            ("运行回执", "commands.jsonl"),
        ]
    )
    if adopted:
        book.html = [
            s.replace('href="release/', 'href="selected/').replace('href="aligned/', 'href="steady/')
            for s in book.html
        ]
        book.markdown = [
            s.replace("](release/", "](selected/")
            .replace("](aligned/", "](steady/")
            .replace("release/candidate.pt", "selected/candidate.pt")
            for s in book.markdown
        ]
        book.html = [s.replace("release/candidate.pt", "selected/candidate.pt") for s in book.html]
    book.write(out)
    table(
        out / "development.csv",
        [
            dict(zip(("stage", "epochs", "updates", "best_epoch", "observed"), r, strict=True))
            for r in versions
        ],
    )
    save(
        out / "outcome.json",
        {
            "candidate": model_id,
            "epoch": best,
            "level": level,
            "actual_hardware_screen": 0,
            "new_physical_training": 0,
            "baseline_replaced": False,
            "simulation_only": test["simulation"],
            "wall": rollout["wall_ms"]["total"],
            "overruns": rollout["over20ms"],
            "tested": rollout["warmed"],
            "rollback": check["rollback_exact"],
            "lower_after_mock": check["fixed_after"] < check["fixed_before"],
            "html_sha256": sha(out / "FV05_v3b.html"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/fv05_v3b/checked.json")
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    output = paths(read(args.config))[-1]
    summarize(output, args.previous or output.parent / "joint_104_20261217")
    print(output / "FV05_v3b.html")
