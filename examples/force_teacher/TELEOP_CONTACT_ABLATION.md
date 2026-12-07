# 首次突变与精确接触采样最小对照

用户确认的四组实验由 `lerobot.force_student.contact_ablation` 实现，固定双层128、5帧、位置偏移输出，三折×三种子，共36次训练。A原输入原采样；B仅将力趋势替换为两点变化率；C仅将每批接触32条改为精确8条＋其他24条；D两项同时改变。

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
uv run --no-project --python outputs/force_student/.venv/Scripts/python.exe python -B -m lerobot.force_student.contact_ablation --prepared outputs/teleop_contract_20261115/prepared_final --output outputs/teleop_contact_ablation_NEW
```

新权重使用 `teleop_contact_ablation_v3`，保存力趋势算法，不能混用原checkpoint；没有接入在线Owner。数据准备复用原因果历史，并通过显式history_factory实验参数构造两点力趋势。原默认路径保持不变。训练新增可选batch_sampler，只替换指定接触槽位，默认仍为原规则。

2026-11-16执行结果：36次全部完成。D组指定事件三个种子都转为开向，但收回仅约1～2°，误差只下降约12%～13%，未达减半；保力两个种子退化超过5%，接触前部分指标退化，松开通过既定门槛。因此没有完整通过的修复，不自动部署。

报告：`outputs/teleop_contact_ablation_20261116/FINDINGS.md`；逐组表：同目录 `REPORT.md`；逐种子门槛：`summary.json`；完整配置和权重：`report.json`。186项相关测试通过，36份产物独立核验通过，A组九个模型的留出预测与前轮基线完全一致。原始文件保持不变，无硬件操作。
