"""Generate a local, disconnected, printable Chinese report from the committed evidence tables."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
from pathlib import Path
from string import Template
from urllib.parse import quote

from fv04_d_bundle import LOCAL_VIEWER, TASK, check


def rows(path):
    with (TASK / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def image(key, alt):
    data = (TASK / "figures" / (key + ".png")).read_bytes()
    uri = "data:image/png;base64," + base64.b64encode(data).decode()
    return (
        f'<button class="picture" aria-label="放大{alt}"><img alt="{alt}" width="2176" src="{uri}"></button>'
    )


def table(headers, values):
    parts = ['<div class="scroll"><table><thead><tr>']
    parts.extend('<th scope="col">' + html.escape(c) + "</th>" for c in headers)
    parts.append("</tr></thead><tbody>")
    for line in values:
        cells = [
            f'<th scope="row">{html.escape(line[0])}</th>',
            *(f"<td>{html.escape(str(s))}</td>" for s in line[1:]),
        ]
        parts.append("<tr>" + "".join(cells) + "</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


def reports():
    names = {"fixed": "固定 I-P", "adaptive": "自适应 I-P"}
    field = {r["group"]: r for r in rows("teacher/field/overall.csv")}
    order = [*names, "MLP-Summary", "MLP-History"]
    if sum(int(field[k]["accepted"]) for k in order) != 7141 or field["I-P 2/25"]["passed"] != "19":
        raise ValueError("Invalid comparison set")
    field_table = []
    for role in order:
        r = field[role]
        field_table.append(
            [
                names.get(role, role),
                r["passed"] + "/12",
                f"{float(r['band']):.2%}",
                f"{float(r['mae_N']):.3f}",
                f"{float(r['settled_ms']):,.0f}",
                f"{max(float(r['peak_left']), float(r['peak_right'])):.3f}",
            ]
        )
    a = table(["V 批反馈器", "跟踪通过", "带内时间", "MAE / N", "确认 / ms", "单指峰值 / N"], field_table)
    fits = rows("teacher/fits/results_5.csv")
    extra = rows("teacher/diff/performance.csv")
    methods = ["MLP-Current", "MLP-Delta", "MLP-Summary", "MLP-History", "GRU-Early", "GRU-Late"]
    lines = []
    for model in methods:
        line = [model]
        for mode in ("actual", "balanced"):
            if model == "MLP-Delta":
                v = next(
                    r
                    for r in extra
                    if r["method"] == model
                    and r["sampling"] == mode
                    and r["phase"] == "ALL"
                    and r["predictor"] == "best"
                )
                mae = v["mae"]
                direction = v["sign_above001"]
            else:
                v = next(r for r in fits if r["method"] == model and r["experiment"] == mode)
                mae = v["best_dev_grasp_mae_deg_mean"]
                direction = v["sign_above001_mean"]
            line.extend([f"{float(mae):.6f}", f"{float(direction):.2%}"])
        lines.append(line)
    b = table(["动作模型", "自然采样 MAE", "方向正确", "阶段均衡 MAE", "方向正确"], lines)
    sims = {
        r["method"]: r
        for r in rows("tables/means.csv")
        if r["suite"] == "sealed" and r["variant"] == "best" and r["group"] in ("classics/none", "main/sim")
    }
    sim_table = []
    for k in [*names, *[m for m in methods if m != "MLP-Delta"]]:
        r = sims[k]
        sim_table.append(
            [
                names.get(k, k),
                r["complete"] + "/" + r["trials"],
                r["protection"],
                f"{float(r['planned_mae_N']):.5f}",
                f"{float(r['band_fraction']):.2%}",
            ]
        )
    c = table(["仿真主组", "完整 / 总数", "保护停止", "计划 MAE / N", "带内时间"], sim_table)
    return a, b, c


def build(viewer, out):
    check(TASK)
    catalog = json.loads((TASK / "teacher/index.json").read_bytes())
    proof = catalog["viewer_local_only"]
    if (
        viewer.name != LOCAL_VIEWER
        or out.parent.resolve() != viewer.parent.resolve()
        or hashlib.sha256(viewer.read_bytes()).hexdigest() != proof["sha256"]
    ):
        raise ValueError("Expected the original 69-trace offline viewer alongside this file")
    field, fits, locked = reports()
    args = {"viewer": quote(viewer.name), "field": field, "fits": fits, "locked": locked}
    for key, alt in (
        ("four_methods", "V 批四方法实测"),
        ("d20_cut", "D20 计分与停后读回"),
        ("d_exposure", "B 瓶加载顺序"),
        ("d_learning", "新实录训练与开发曲线"),
        ("d_steps", "同等更新量"),
        ("d_crossed", "交叉示范选择"),
        ("d_difference", "去掉上一拍力差"),
        ("matched", "同条件封存仿真"),
    ):
        args[key] = image(key, alt)
    text = Template(Path(__file__).with_suffix(".html").read_text(encoding="utf8")).substitute(args)
    with out.open("x", encoding="utf-8", newline="\n") as sink:
        sink.write(text)
    print(out.name, out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--viewer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    build(**vars(p.parse_args()))
