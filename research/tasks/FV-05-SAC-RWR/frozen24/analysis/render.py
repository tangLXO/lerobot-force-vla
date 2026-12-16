"""Build an offline view exclusively from verified, same-block physical observations."""

import csv
import json
from pathlib import Path

here = Path(__file__).resolve().parent
doc = json.loads((here / "visible.json").read_bytes())
A = "A_real_20_all"
R = "R_real_200_all"
n = len(doc["rows"])
assert n in (6, 12, 18, 24)
assert n < 24 or doc["complete"]
v = {m["version"]: m for m in doc["versions"]}
pairs = {(m["policy"], m["control"]): m for m in doc["effects"]}
assert all(x["n"] == n // 6 for x in v.values())
assert all(
    r["complete"] and r["disabled"] and r["unloaded"] and not r["probe_labels"] and not r["visible"]
    for r in doc["rows"]
)
assert all(
    len(c["nt"]) == len(c["raw"])
    and len(c["t"]) == len(c["q"]) == len(c["force"]) == len(c["a"]) == len(c["s"])
    for c in doc["curves"]
)
assert len(doc["parts"]) == 3 * n and len(doc["contrasts"]) == 10 * (n // 6)
wins = sum(r["pass_all"] for r in doc["rows"])
doc["summary"] = f"{n} 抓全部完成，{wins} 抓三段均达标"
if n < 24:
    doc["summary"] = "阶段核验 · " + doc["summary"]
doc["overview"] = (
    f"按每抓三段末两秒的平均绝对误差，纠偏 SAC 在 {pairs[A, 'T']['better_mae']} 组中优于同组 I-P，"
    f"纠偏 RWR 在 {pairs[R, 'T']['better_mae']} 组中优于同组 I-P。"
    f"共 {n // 6} 个完整区组，同一组里每种控制器各有一次独立开合。"
)
doc["quality"] = (
    f"SAC 纠偏前后，稳态偏差由 {v['A6']['late_bias_N']:+.4f} N 变为 {v[A]['late_bias_N']:+.4f} N，波动 σ 由 {v['A6']['late_sd_N']:.4f} N 变为 {v[A]['late_sd_N']:.4f} N。"
    f"RWR 的稳态偏差由 {v['R6']['late_bias_N']:+.4f} N 变为 {v[R]['late_bias_N']:+.4f} N，波动 σ 由 {v['R6']['late_sd_N']:.4f} N 变为 {v[R]['late_sd_N']:.4f} N。"
)
doc["readback"] = []
if n == 24:
    assert pairs[A, "A6"]["better_mae"] == 4 and pairs[R, "R6"]["better_mae"] == 3
    assert pairs[A, "T"]["better_mae"] == 0 and pairs[R, "T"]["better_mae"] == 2
    doc["overview"] = (
        f"纠偏 SAC 的稳态 MAE 下降 {1 - v[A]['late_mae_N'] / v['A6']['late_mae_N']:.1%}，四组都改善。"
        f"纠偏 RWR 下降 {1 - v[R]['late_mae_N'] / v['R6']['late_mae_N']:.1%}，第三组反而升高。"
        f"两种纠偏控制器均通过全部四抓，但每组的平均绝对误差都高于同组 S0。"
        f"初始学生 S0 的稳态误差最低，平均 {v['S0']['late_mae_N']:.5f} N。"
    )
    doc["quality"] += (
        "纠偏 SAC 的初触 t90 较快，首三秒宽带时间比 I-P 多 1.48 ms，差值小于一个 400 Hz 采样周期。"
        "纠偏 RWR 在 3→2→3 N 的两组中 MAE 都低于同组 I-P，在 2→3→2 N 的两组中都更高。"
        "每种顺序只有两组，顺序与两档力所占段数也同时变化，无法从本批分离其影响。"
    )
    with (here / "same_input.csv").open(encoding="utf-8-sig") as handle:
        audit = list(csv.DictReader(handle))
    with (here / "error_breakdown.csv").open(encoding="utf-8-sig") as handle:
        errors = {e["policy"]: e for e in csv.DictReader(handle) if e["condition"] == "all"}
    with (here / "leave_one_block.csv").open(encoding="utf-8-sig") as handle:
        omitted = list(csv.DictReader(handle))
    for key in ["A6", A, "R6", R]:
        by_goal = []
        for force in (2, 3):
            values = [
                float(z["median_deg"]) for z in audit if z["policy"] == key and float(z["goal_N"]) == force
            ]
            assert len(values) == 4
            by_goal.append(sum(values) / 4)
        e = errors[key]
        doc["readback"].append(
            {
                "version": key,
                "residual": by_goal,
                "bias": float(e["bias_mse_share"]),
                "tight": int(e["precise_confirmed"]),
                "sigma": float(e["rms_sd_N"]),
            }
        )
    doc["omitted"] = []
    for x, y in [(A, "A6"), (R, "R6"), (A, "T"), (R, "T")]:
        diffs = [float(z["delta_mae_N"]) for z in omitted if z["policy"] == x and z["control"] == y]
        assert len(diffs) == 4
        doc["omitted"].append({"treatment": x, "control": y, "min": min(diffs), "max": max(diffs)})
template = (here / "report.template.html").read_text(encoding="utf8")
assert template.count("__DATA__") == 1
html = template.replace(
    "__DATA__",
    json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/"),
)
path = here / ("Force-VLA_24抓纠偏真机复测.html" if n == 24 else "preview.html")
path.write_text(html, encoding="utf8")
print(doc["overview"])
print(path.name, path.stat().st_size)
