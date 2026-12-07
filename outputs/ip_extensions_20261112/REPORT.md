# I-P 目标加权与 P 项滤波软件验收

日期：2026-11-12。工作区：`C:\Users\BEAR\Desktop\lerobot-force-vla`。

## 交付行为

- 新增 `setpoint_weight`，范围 `[0,1]`，默认 `0`；新增 `p_force_filter_tau_s`，有限非负秒数，默认 `0`。旧配置加载后两项关闭，当前用户参数文件和模型权重未改写。
- 正常 Teacher 保力阶段使用目标变化增量 `β Kp (r - r_prev)`；P 项可使用按实际控制周期计算的一阶低通。I 项继续使用原始平均力误差和既有死区。
- 接近、首次接触、尚未完成的闭合领先对齐使用原始力 P 制动，不产生目标加权。自由跟随、定位和释放不叠加这两项。
- 多次 propose 不推进历史；成功提交后才 commit。重复目标不产生加权增量，Safety/驱动裁掉的量不补发。限位或停滞方向阻断独立作用于目标项，保留解除约束方向的修正。
- 增益/权重/滤波热更新、启动、恢复和 Teacher 重获执行权时重置相应基准。Student、RL、直接 TELEOP 替换候选时清零新增 Teacher 动作和诊断；Student 因果历史与 Shadow 接管规则未改。
- 共享参数定义接入 Tk/Qt；已应用状态显示包含 β 和滤波时间常数。参数文件版本 11，旧版只读补零迁移；新字段缺失或非法值拒绝。
- 日志新增 `delta_setpoint_deg`、`setpoint_reference_N`、`p_force_N`、`p_filter_active`。原始力、接触判定、峰值保护、Sensor Sidecar 及模型数据合同不变。

没有实现上一拍位置增量负反馈、积分暂停、目标力爬升或新接触状态。

## 验证证据

| 类别 | 结果 | 证据 |
| --- | --- | --- |
| 本次专项 | 42 passed，0 skipped，0 failed | [targeted_final.xml](targeted_final.xml) |
| force_control + force_rl 模块回归 | 2432 passed，5 skipped，0 failed，3 warnings | [regression.xml](regression.xml)、[控制台](regression_console.txt) |
| 受影响文件 pre-commit | 全部适用检查通过；Ruff、Mypy、Bandit、格式、拼写和密钥检查通过 | [检查输出](precommit_console.txt) |
| 历史数值兼容 | 51 次接触、1326 个力控拍，修改前后差异 0，日志中 I/P/接触分量和候选位置差异 0 | [比较结果](legacy_contact_replay.json)、[脚本](replay_legacy.py) |
| 两项启用的模拟 owner | 34 条控制记录，31 拍标记滤波启用；目标 1→1.5 N 的目标项只出现一次，增量 0.02°；runner 和原生 trace 验证通过 | [结果](fake_enabled_summary.json)、[模拟日志](fake_enabled/run/control.jsonl) |

42 项专项全部属于上述模块回归，不能相加为新的通过总数。5 项跳过分别是 4 项缺少 matplotlib 的训练绘图测试，以及 1 项 CUDA 不可用的 learner 测试。3 个 warning 是既有测试使用 `record_property` 与 JUnit xunit2 格式的兼容提示。

早期运行中的配置版本断言和新增测试夹具问题已修正。子进程曾因找不到本地 lerobot 包失败；最终测试通过显式 `PYTHONPATH=src` 运行，未放宽断言或增加重试掩盖失败。早期 XML 留档，不作为最终验收结果。

专项覆盖：目标升降/净变化/重复目标/裁剪无补发、滤波解析值/变周期/重复样本、接触和多拍对齐/主手退出再接触、恢复和失败提交、热更新、限位和停滞方向阻断、原始力保护、Student/RL/Shadow、Qt 字段可见及实时编辑、旧版只读迁移和新版本往返、模拟 runner 原生日志验证。

## 复现与边界

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
uv run --no-sync pytest tests/force_control tests/force_rl -q
uv run --no-sync python outputs/ip_extensions_20261112/replay_legacy.py
```

`before/` 保存本轮修改前受影响文件快照，包含当时已有的并行修改。历史比较使用此前只读审计导出的真实力/位置/最终发送值，逐段重建接触和保力计算；主手输入采用固定占位值来抑制与该比较无关的退出事件。因此它是控制计算与状态的局部一致性核查，不是整份原始会话的全流程重放。与日志候选位置比较的绝对容差为 `1e-10`，修改前后计算逐项精确相同。输入审计文件的 SHA256/mtime 核查未改变。

本轮没有运行全仓测试或实时性能 benchmark，没有连接机器人、主臂、相机或力传感器。启用新参数后的真机响应、震荡和接触峰值改善均未验证。滤波增加相位滞后，目标加权也可能增大动作突变，两者仍须在后续独立现场调参中评价。

## Ducktor 审查记录

按用户确定的范围和默认关闭选择实施。关键判断是将首次接触制动与正常保力滤波分开，并通过独立动作分量追踪 Safety 和模型接管，避免改变已验证的接触语义。依据为当前源码、用户批准计划及历史兼容性结果，属于实现判断，不作为新实验证据。

采用笔记本 11-12 的原则：回放一致不能替代控制响应验收。已追加项目决策记录；未改写论文研究结论或用户偏好记忆。

## 2026-11-12 后续现场修正与验证

用户随后授权真机调参。现场发现 Runtime 的 `parameters` 命令实时字段白名单遗漏两个新参数；此前直接更新配置的测试未覆盖这一入口。已在停止状态修复白名单，并加入命令入口三种参数组合回归。修正后的专项检查为 193 passed（`live_parameter_fix.xml`），受影响两个文件的适用 pre-commit 检查通过；未重跑上述完整模块回归，不能把之前的 2432 项称为此修正后的结果。

随后完成 β=0.1、τ=0 与 0.01 s 各三轮 5→4→5 N 的单夹爪测试，已失能并关闭串口。[现场报告](../ip_extensions_hardware_20261112/REPORT.md)记录结果及限制：滤波未显示一致改善，未验证首次接触峰值。上文“没有连接硬件”保留为最初软件交付阶段的历史范围。
