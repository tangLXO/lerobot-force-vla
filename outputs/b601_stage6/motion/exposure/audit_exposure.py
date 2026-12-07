"""Join actual A6 update records to legal source windows and the six fit cases."""

import argparse
import csv
import hashlib
import json
from bisect import bisect_right
from collections import Counter
from itertools import product
from pathlib import Path

STAGES = ("approach", "contact_to_air", "confirmed_air", "air_to_release", "after_release")
CN = ("接近", "接触至悬空", "确认悬空", "悬空结束至松手", "松手后")
LENGTH = 50
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def check(ok, why):
    """Stop if an input or a measured invariant disagrees with the data contract."""
    if not ok:
        raise ValueError(why)


def csv_rows(path):
    """Read a frozen table that may have a Windows UTF-8 BOM."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def jsonl(paths, key):
    """Merge per-segment logs, rejecting repeated update identifiers."""
    rows = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            row = json.loads(line)
            n = row[key]
            check(n not in rows, f"duplicate {key} {n} in {path}")
            rows[n] = row
    return rows


def write_csv(name, rows):
    """Export a typed tally as a spreadsheet-readable UTF-8 table."""
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Compute distinct source and target coverage for both training segments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path.home() / "work/force-vla/runs/pi0-b601-history-learning-20261201/annotations.csv",
    )
    args = parser.parse_args()
    out = ROOT / "outputs"
    windows = out / "b601_stage5_native/data/windows.csv"
    fit = out / "b601_stage6/train/fit_protocol.json"
    paired = out / "b601_stage5_paired500/training/A6"
    extend = out / "b601_stage6/training/extend/diagnostics"
    paired_steps = sorted((paired / "paired_receipts").glob("steps_*.jsonl"))
    native_steps = sorted(paired.glob("teacher_steps_from_*.jsonl"))
    extend_steps = sorted(extend.glob("training_from_*.jsonl"))
    final = extend / "final.json"
    receipts = [windows, args.annotations, fit, *paired_steps, *native_steps, *extend_steps, final]

    annotations = {r["run_uid"]: r for r in csv_rows(args.annotations)}
    train = {}
    dev_count = 0
    for r in csv_rows(windows):
        uid, start = r["run_uid"], int(r["frame_index"])
        if r["split"] == "dev":
            dev_count += 1
            continue
        check(r["split"] == "train" and (uid, start) not in train, "invalid split or repeated source")
        check(
            annotations[uid]["split"] == "train"
            and 0
            <= start
            < start + LENGTH
            == int(r["frame_stop_exclusive"])
            <= int(annotations[uid]["frames"]),
            "invalid interval",
        )
        check(r["high_motion"] in ("0", "1"), "invalid motion flag")
        train[uid, start] = r["phase"], int(r["high_motion"])
    uids = sorted({u for u, _ in train})
    frame_phase = {}
    for uid in uids:
        a = annotations[uid]
        bounds = [
            int(a[k])
            for k in ("teacher_hold_on", "air_start", "air_stop_exclusive", "teacher_effective_open")
        ]
        check(sorted(bounds) == bounds, "annotation boundary order")
        frame_phase[uid] = [STAGES[bisect_right(bounds, i)] for i in range(int(a["frames"]))]
    check(all(frame_phase[u][i] == p for (u, i), (p, _) in train.items()), "source phase disagreement")

    base = jsonl(paired_steps, "step")
    counters = jsonl(native_steps, "optimizer_updates")
    check(sorted(base) == sorted(counters) == list(range(1, 501)), "original update coverage")
    for n, row in counters.items():
        check(
            row["update_applied"]
            and row["batch_samples"] == 2
            and row["samples_seen"] == 2 * n
            and row["micro_batch_steps"] == row["scheduler_steps"] == n,
            f"native update counters {n}",
        )
    extension = jsonl(extend_steps, "step")
    terminal = json.loads(final.read_text(encoding="utf-8-sig"))
    last = terminal["actual_updates"]
    check(
        last == terminal["step"] == terminal["scheduler_position"]
        and terminal["cumulative_windows"] == last * 2,
        "extension counter",
    )
    check(sorted(extension) == list(range(501, last + 1)), "extension update coverage")
    all_steps = base | extension
    draws = []
    for n in sorted(all_steps):
        batch = all_steps[n]["windows"]
        check(len(batch) == 2 and all(tuple(x) in train for x in batch), f"invalid sampled windows at {n}")
        draws.extend((n, b, uid, start) for b, (uid, start) in enumerate(batch))
    cases = json.loads(fit.read_text(encoding="utf-8-sig"))["windows"]
    check(len(cases) == len({(t["uid"], t["frame"]) for t in cases}) == 6, "fit case set")
    for t in cases:
        check(train[t["uid"], t["frame"]][0] == t["phase"], "fit phase or source mismatch")

    def cube(key):
        uid, _ = key
        p, high = train[key]
        yield from product((uid, "*"), (p, "*"), (str(high), "*"))

    pool = Counter(cell for key in train for cell in cube(key))
    periods = [(1, 500), (501, last), (1, last)]
    groups, fits, neighbors, slot_rows = [], [], [], []
    for lo, hi in periods:
        part = [(n, b, u, f) for n, b, u, f in draws if lo <= n <= hi]
        starts = Counter((u, f) for _, _, u, f in part)
        counts = Counter()
        unique = Counter()
        for key, count in starts.items():
            for cell in cube(key):
                counts[cell] += count
                unique[cell] += 1
        period = f"{lo}-{hi}"
        for cell in product(["*", *uids], ["*", *STAGES], ["*", "0", "1"]):
            pop, seen, distinct = pool[cell], counts[cell], unique[cell]
            groups.append(
                {
                    "updates": period,
                    "run_uid": cell[0],
                    "source_phase": cell[1],
                    "high_motion": cell[2],
                    "legal_windows": pop,
                    "exposures": seen,
                    "unique_origins": distinct,
                    "pool_share": pop / len(train),
                    "draw_share": seen / len(part),
                    "fraction_origins_seen": distinct / pop if pop else None,
                }
            )
        for t in cases:
            uid, start = t["uid"], t["frame"]
            matches = []
            union = set()
            for n, b, u, f in part:
                slots = LENGTH - abs(f - start)
                if u != uid or slots <= 0:
                    continue
                union.update(range(max(f, start), min(f, start) + LENGTH))
                matches.append((f, slots))
                neighbors.append(
                    {
                        "updates": period,
                        "role": t["role"],
                        "run_uid": uid,
                        "fit_frame": start,
                        "optimizer_update": n,
                        "batch_index": b,
                        "sampled_frame": f,
                        "source_phase": train[u, f][0],
                        "overlap_slots": slots,
                    }
                )
            fits.append(
                {
                    "updates": period,
                    "role": t["role"],
                    "run_uid": uid,
                    "source_frame": start,
                    "source_phase": t["phase"],
                    "high_motion": train[uid, start][1],
                    "exact_exposures": sum(f == start for f, k in matches),
                    "overlap_exposures_including_exact": len(matches),
                    "overlap_unique_origins": len({f for f, k in matches}),
                    "overlap_at_least_25": sum(k >= 25 for f, k in matches),
                    "best_overlap_slots": max((k for f, k in matches), default=0),
                    "all_overlapping_slots": sum(k for f, k in matches),
                    "distinct_fit_slots_covered": len(union),
                    "fit_slots_in_source_phase": sum(
                        p == t["phase"] for p in frame_phase[uid][start : start + LENGTH]
                    ),
                }
            )
        for uid in uids:
            stages = frame_phase[uid]
            for label, origin_counts in (("legal_pool_once", None), ("observed", starts)):
                delta = [0] * (len(stages) + 1)
                for u, f in train:
                    if u == uid:
                        weight = 1 if origin_counts is None else origin_counts[u, f]
                        delta[f] += weight
                        delta[f + LENGTH] -= weight
                weight, hits, distinct = 0, Counter(), Counter()
                for f, p in enumerate(stages):
                    weight += delta[f]
                    hits[p] += weight
                    distinct[p] += weight > 0
                check(
                    sum(hits.values())
                    == LENGTH
                    * (
                        sum(u == uid for u, _ in train)
                        if origin_counts is None
                        else sum(v for (u, _), v in starts.items() if u == uid)
                    ),
                    "target slot count",
                )
                slot_rows.extend(
                    {
                        "updates": period,
                        "run_uid": uid,
                        "kind": label,
                        "target_phase": p,
                        "supervised_slots": hits[p],
                        "distinct_target_frames": distinct[p],
                    }
                    for p in STAGES
                )

    write_csv("coverage.csv", groups)
    write_csv("fit_windows.csv", fits)
    write_csv("fit_neighbor_draws.csv", neighbors)
    write_csv("target_slot_exposure.csv", slot_rows)
    receipt = {
        "legal_train_windows": len(train),
        "legal_dev_windows_excluded": dev_count,
        "train_run_count": len(uids),
        "periods": periods,
        "actual_updates": last,
        "effective_batch_size": 2,
        "phase_source_check": True,
        "all_origins_verified": True,
        "full_pool_vs_observed_slot_count_check": True,
        "extension_stopped": terminal["stop"],
        "inputs": {
            str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in receipts
        },
    }
    (HERE / "receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    def data(p, phase="*", high="*", uid="*"):
        return next(
            r
            for r in groups
            if (r["updates"], r["run_uid"], r["source_phase"], r["high_motion"]) == (p, uid, phase, high)
        )

    p1, p2, p3 = [f"{lo}-{hi}" for lo, hi in periods]
    lines = [
        "# A6 均匀训练实际看到了哪些窗口",
        "",
        f"八条训练录像有 {len(train):,} 个合法 50 拍起点。首段 500 次真实更新用了 {data(p1)['exposures']:,} 个窗口，覆盖 {data(p1)['unique_origins']:,} 个不同起点。续训 {p2} 又用 {data(p2)['exposures']:,} 个窗口。两段合计覆盖 {data(p3)['unique_origins']:,} 个不同起点。两条开发录像的 {dev_count:,} 个合法窗口全部排除。",
        "",
        "## 已核实的抽样分布",
        "",
        "下表按源观察时刻归类。合法列为高运动数/全部数，后三列为各段实际高运动曝光数/全部曝光数。窗口内任一近端轴相对第 0 拍位移绝对值的第 90 百分位达到 3° 即标为高运动。",
        "",
        f"| 源阶段 | 合法高/全部 | {p1} | {p2} | {p3} |",
        "|---|---:|---:|---:|---:|",
    ]
    for phase, zh in zip([*STAGES, "*"], [*CN, "全部"], strict=True):
        cols = [f"{data(p1, phase, '1')['legal_windows']}/{data(p1, phase)['legal_windows']}"] + [
            f"{data(p, phase, '1')['exposures']}/{data(p, phase)['exposures']}" for p in (p1, p2, p3)
        ]
        lines.append("| " + " | ".join([zh, *cols]) + " |")
    lines += [
        "",
        "接近及松手后两段占训练合法窗口的 {:.1%}，前 500 次实占 {:.1%}。前 500 次也使用了 {} 个高运动起点，其中 {} 个来自已确认悬空段。阶段长度、动作种类和录像关联，共同限制了对独立悬空动作的覆盖。".format(
            (data(p1, STAGES[0])["legal_windows"] + data(p1, STAGES[-1])["legal_windows"]) / len(train),
            (data(p1, STAGES[0])["exposures"] + data(p1, STAGES[-1])["exposures"]) / data(p1)["exposures"],
            data(p1, high="1")["exposures"],
            data(p1, "confirmed_air", "1")["exposures"],
        ),
        "",
        "| 训练录像 | 合法起点 | 前500曝光/不同 | 后续曝光/不同 | 累计曝光/不同 |",
        "|---|---:|---:|---:|---:|",
    ]
    for uid in uids:
        cols = [f"{data(p, uid=uid)['exposures']}/{data(p, uid=uid)['unique_origins']}" for p in (p1, p2, p3)]
        lines.append("| " + " | ".join([uid[:8], str(data(p1, uid=uid)["legal_windows"]), *cols]) + " |")
    lines += [
        "",
        "## 六个典型窗口",
        "",
        "完全曝光要求同一录像、同一起点。部分重合要求两窗至少共享一个目标控制拍。共用目标拍时，两次输入的画面、锚点和动作槽编号仍可不同。表中合计槽数允许同一拍多计，覆盖拍数取并集，上限 50。",
        "",
        "| 动作 | 录像/起点 | 前500 完全/重合 | 其中 ≥25 拍 | 最长重合 | 合计槽/覆盖拍 | 后续 完全/重合 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for a, b in zip(
        [f for f in fits if f["updates"] == p1], [f for f in fits if f["updates"] == p2], strict=True
    ):
        lines.append(
            f"| {a['role']} | {a['run_uid'][:8]}/{a['source_frame']} | {a['exact_exposures']}/{a['overlap_exposures_including_exact']} | {a['overlap_at_least_25']} | {a['best_overlap_slots']} | {a['all_overlapping_slots']}/{a['distinct_fit_slots_covered']} | {b['exact_exposures']}/{b['overlap_exposures_including_exact']} |"
        )
    lower = next(f for f in fits if f["updates"] == p1 and f["role"] == "lowering")
    lines += [
        "",
        f"例如 lowering 从确认悬空阶段起步，50 拍中只有 {lower['fit_slots_in_source_phase']} 拍属于该段。target_slot_exposure.csv 逐录像按每个目标拍自身的阶段重算监督槽，以及对应的不同真实目标帧数。重叠窗口共享大量相同动作帧，不能当成新增独立抓取。",
        "",
        "## 对采样解释的约束",
        "",
        "实际曝光量说明哪些区域被看到及重复多少。六个诊断窗口来自定向挑选。相邻训练窗口可以提供动作标签，但条件输入和相对动作参考不同。抽样计数不能估计六轴幅度偏小有多少来自阶段分布，也不能判断增加悬空曝光是否会改善开发表现。",
        "",
        "若另获训练预算，可只改阶段采样。对两个实验固定初始化、录像顺序、每批录像 ID、真实更新数、每批窗口数、LR 曲线、归一化、损失、推理噪声和开发评测。对照组保留原始起点，实验组在每个已选录像内对可用源阶段均衡抽样，再在各阶段内均匀选合法窗。两组报告重复起点、不同起点、实际高运动比例及跨阶段槽数。两条开发录像分别报告悬空与全程的运动幅度、形状、方向和六轴误差。样本量和调度相等，阶段组成改变可能连带改变速度和动作种类，结论限于这种采样策略的净影响。",
        "",
        "## 复算",
        "",
        "在项目根执行 `uv run --no-sync python outputs/b601_stage6/motion/exposure/audit_exposure.py`。可用 `--annotations PATH` 指定冻结的阶段标注。receipt.json 保存输入 SHA256。coverage.csv 为每段更新、录像、源阶段和高/非高运动的完整交叉表，星号表示合计；fit_neighbor_draws.csv 列出每次相交的更新及起点。",
        "",
    ]

    def distinct_frames(period, kind, phase=None):
        return sum(
            r["distinct_target_frames"]
            for r in slot_rows
            if r["updates"] == period and r["kind"] == kind and phase in (r["target_phase"], None)
        )

    total_frames = distinct_frames(p1, "legal_pool_once")
    first_frames = distinct_frames(p1, "observed")
    available_air = distinct_frames(p1, "legal_pool_once", "confirmed_air")
    seen_air = distinct_frames(p1, "observed", "confirmed_air")
    seen_air_end = distinct_frames(p3, "observed", "confirmed_air")
    where = lines.index("## 对采样解释的约束")
    lines[where:where] = [
        f"在整批训练录像上，前 500 次更新的 50,000 个监督槽覆盖 {first_frames:,}/{total_frames:,} 个不同目标拍（{first_frames / total_frames:.1%}）。其中悬空目标拍覆盖 {seen_air}/{available_air}，到第 {last} 次更新覆盖 {seen_air_end}/{available_air}。训练可能稀少的是同一动作在不同源观察时刻的完整条件轨迹。",
        "",
    ]
    (HERE / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("actual_updates", "legal_train_windows", "periods")}))


if __name__ == "__main__":
    main()
