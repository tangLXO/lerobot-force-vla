"""Summarize completed stages and retain the limits of this single-bottle pilot."""
import hashlib
import json
from pathlib import Path

from analyze import analyze
from lerobot.force_control.trace import validate_trace

OUT = Path(__file__).resolve().parent


def main():
    comparison = json.loads((OUT / "comparison_results.json").read_text())
    assert comparison["complete"] and len(comparison["results"]) == 6
    stages = sorted(p for p in OUT.iterdir() if (p / "replay/report.json").exists())
    assert len(stages) == 8
    metrics = [analyze(stage) for stage in stages]
    protocols = [json.loads((stage / "protocol.json").read_text()) for stage in stages]
    assert all(p["teacher"] == protocols[0]["teacher"] and p["safety"] == protocols[0]["safety"] for p in protocols)
    production_names = ("runtime.py", "teacher.py", "safety.py", "causal.py", "data.py", "causal_replay.py", "lerobot_force_teacher.py")
    original = protocols[0]["input_sha256"]
    for path, digest in original.items():
        if Path(path).name in production_names or Path(path).suffix in (".json", ".pt"):
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
            assert all(p["input_sha256"].get(path, digest) == digest for p in protocols)
    for stage, row in zip(stages, metrics, strict=True):
        validation = validate_trace(stage / "run/stream")
        assert validation["valid"], validation["errors"]
        replay = json.loads((stage / "replay/report.json").read_text())
        assert replay["matched"] and replay["max_abs_rate_difference_deg_s"] == replay["max_abs_candidate_difference_deg"] == 0
        assert row["post_disabled"] and not row["student_errors"] and row["clipped_ticks"] == 0
        assert all(f in ("user_stop", "user_stop_before_send") for f in row["faults"])
    labels = json.loads((OUT / "training_label_audit.json").read_text())
    total = sum(r["predictions"] for r in metrics)
    lines = ["# 下一拍接管与三组短时闭环验证", "", "2026-11-17。用户确认同一软层支撑瓶子、手离开、急停可用，限定先做无外部扰动短时测试。", "",
        "## 接管和训练标签", "",
        "纯参考重置拍由固定控制逻辑执行，网络只记录观察；成功提交后的下一有效拍由 Student 输出修正，之后不叠加 I-P。真实 Teacher+Shadow、旧 GRU 闭环及后续三组比较均按这一流程完成。此为同一瓶子的短时验证，不是所有对象和起点的适配证明。", "",
        f"训练标签共{labels['training_labels']}个，验证标签共{labels['validation_labels']}个；重置拍标签、接触前动作标签及非零接触重置量标签均为零。候选增量逐拍等于 I+P，最大数值差约1.11e-16°；实际发送标签与 I+P 最大差约1.36e-5°，来自驱动量化。这批固定5 N数据没有设定值增量或Safety截断。历史仍保留接触前和重置拍的观察，观察不等同动作监督。", "",
        "## 模型和配对微调", "",
        "先完成旧 run006 causal GRU seed42 的真实 Shadow 记录和直接 Student 接管。旧 GRU 的2–5秒平均力4.959 N、MAE0.085 N；前一段Teacher平均力4.992 N、MAE0.040 N。这两段是顺序进行的先导检查，不能单独作性能差异的因果结论。", "",
        "随后从同一旧 checkpoint 做有力/无力两组固定预算微调：seed42、20 epochs、AdamW、lr=1e-4、batch128、相同611个训练动作、相同原归一化。最终固定第20轮，无验证集选轮。训练为先前4段next_tick夹瓶记录；独立留下本次Teacher+Shadow段作验证。同瓶同日，不能称为独立物体/会话泛化。原权重未覆盖，候选保存在 paired_finetune/。", "",
        "无力组在训练时对所有历史行屏蔽 force_left_N、force_right_N、force_mean_N、force_error_N、force_age_s、contact_estimate；保留目标力、参考超前、dt和有效位。训练后将对应GRU输入权重列置零，生产加载器使用相同结构即可执行相同屏蔽语义；实际保存权重的扰动不变性检查通过。不是仅在推理时删除力而不训练的对照。日志仍记录真实力用于共同交接、Safety、回放和评价；不能将该条件解释成整个系统完全没有力信息。", "",
        "## 三组真实闭环结果", "",
        "固定目标5 N，每段重置后记录5秒，共两组顺序相反的比较：无力→Teacher→有力，然后有力→Teacher→无力。每段独立开夹准备、保存和失能。同一瓶子、同一天，试验段是重复单位，400 Hz样本不是独立重复。结果只描述此先导条件，不作显著性或泛化结论。", "",
        "|试验段|2–5秒平均力 N|2–5秒 MAE N|0–5秒双指平均力峰值 N|0–5秒单指峰值 N|", "|---|---:|---:|---:|---:|"]
    for row in metrics[2:]:
        hold, whole = row["hold_2to5s"], row["whole_0to5s"]
        lines.append(f"|{row['stage']}|{hold['mean_N']:.4f}|{hold['mae_N']:.4f}|{whole['peak_mean_N']:.4f}|{whole['peak_single_N']:.4f}|")
    lines += ["", "## 软件、现场和保存证据", "",
        f"- 因果接管与回放专项153 passed；未运行全仓回归。窗口隔离及训练标签另有显式断言检查。",
        f"- 8段接触试验共{total}次记录预测全部通过原生日志验证及零容差回放；在线窗口摘要、速率与候选位置一致，重置拍不预测，下一tick开始预测。未将段间开夹准备计入接触试验。",
        "- 各段无推理错误，无限幅，唯一FAULT为既定结束时的user_stop或user_stop_before_send；Student反馈拍I/P/设定值执行分量均为零。",
        "- 每段结束后的七轴只读查询均确认失能，Owner资源关闭；协议ACK仍unknown，不把失能反馈称为协议ACK。结束没有附加释放动作；段间开夹另存opening目录。",
        "- Teacher、Safety、校准、原权重、日常参数与生产源码在本轮保持一致。运行脚本为本轮新增独立编排，不修改生产控制。未更新日常默认模型。",
        "- 保存的是原生control/raw/manifest与回放结果，未做视频Dataset录制或保存/恢复验收。", "",
        "## 尚未完成与解释限制", "",
        "按用户本轮限制没有施加外部扰动，扰动后恢复指标仍待执行，不能用启动后回到5 N替代扰动恢复。只有单一对象、5 N目标和短时段；未验证目标切换、接触丢失/再接触或长期稳定性。无力结果仅代表本轮同初始化、同预算的微调候选，不证明所有无力模型都无法完成任务。", "",
        "## 文件与方法来源", "",
        "comparison_protocol.json保留执行前的顺序、窗口与指标；comparison_results.json及各段metrics.json保留逐段结果；paired_finetune/保留训练协议和两个权重；training_label_audit.json核对监督内容；各段replay/保留实际在线历史的逐帧复算。", "",
        "实验安排参考本机 experimental-design 技能关于重复单位、顺序和共同条件的流程；来源：Timothy Kassis, Vinayak Agarwal, Yuhuan He, Darshil Patel, Aubrey M. Brueckner (2026), Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents, https://doi.org/10.48550/arXiv.2609.00065 。2026-11-17核对arXiv条目，当前v2。此工具流程来源不作为机器人性能证据。", "",
        "本报告由AI整理；论文引用前应逐项核对原始记录。"]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "final_verification.json").write_text(json.dumps({"complete_no_disturbance_pilot": True,
        "physical_contact_trials": 8, "comparison_trials": 6, "replayed_predictions": total,
        "production_and_original_inputs_unchanged": True, "all_axes_disabled_after_every_trial": True,
        "disturbance_recovery_tested": False}, indent=2), encoding="utf-8")
    print(json.dumps({"trials": len(metrics), "predictions": total, "report": str(OUT / "REPORT.md")}))


if __name__ == "__main__":
    main()
