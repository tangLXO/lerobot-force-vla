# 语言目标到 GRU / Owner 七轴的离线接线验收

日期：2026-11-16。仅工程接线基线，不是真机放行、π0 数值理解、任务成功率或控制性能证据。

## 已执行与结果

- 新入口：`examples/force_teacher/verify_language_owner.py`。仅构造 FakeGripper，复用实际 OwnerService 命令邮箱、OwnerPolicyBridge.consume、ForceRuntime、GRU 推理和 Safety。单线程手动推进 Owner tick，不启动实际 Owner 后台调度或远程客户端。
- 真实已有权重：`C:/Users/BEAR/Desktop/force-vla-cerebellum-offline-20261111/run_006_causal_history/regression_causal_seed42.pt`，SHA256 `b2dce30dcd3944517a3676122f413f337c24f256624b5ff239614a348cc3fdd9`。20 帧 causal GRU；没有重训或选用其他并行实验的新候选。
- 同一 `task_id`，revision 1 / 2 分别输入“以 3 N 的目标力抓取并放回瓶子”“以 5 N 的目标力抓取并放回瓶子”。严格模板解析器给出小脑目标，明确记录 `explicit_template_parser_v1_engineering_baseline`。只接受此模板和 3 / 5 N，其他输入明确拒绝，没有默认目标或静默猜测。
- [最终摘要](final/summary.json)：54 ticks，3 N / 5 N 分别 25 / 26 次 Student 提交。每次实际 GRU 输入目标与语言解析值一致；夹爪候选等于 Student 预测，最终七轴提交逐关节回执成功；六轴来源为 `policy`，具体 checkpoint 标明 `scripted_policy_stub_not_pi0`。六轴固定 0.2°，策略夹爪占位为 0.8°，实际夹爪由 Student 候选经原 Safety 得出。
- [原始日志](final/stream/control.jsonl)保留 task_id、task_revision、language_instruction、target_source、target_command_version、parsed_target_N、Owner tick/epoch、GRU checkpoint SHA、输入窗口 SHA、候选、限幅后位置及七轴提交回执。目标命令与新任务意图在同一逻辑 tick 前提交，检查该 tick 的目标生效证据。这不是并发实时系统的原子任务切换实现。
- 原生 `validate_trace` 通过；[零容差回放](final_replay/report.json) 51 个窗口、51 个预测全部一致，速率和候选最大差均为 0。
- [专项测试](targeted.xml)：115 passed，包括新入口、既有桥接与因果 Student。新增反例覆盖任务身份/版本错配、虚假目标来源、控制目标或模型输入错配、Teacher 夹爪、六轴错源、缺轴、篡改候选/提交值和失败回执。串口、网络连接和 B601 工厂在测试中禁止。两份新增 Python 文件 pre-commit 全部适用检查通过。未跑全仓测试。

## 限制与调试记录

力输入恒定为合成双指各 0.7 N；逻辑时钟每步 20 ms。因此原生统计中的 50 Hz 不是实际实时性能，力误差也不是模型保力性能。全部 51 个 Student 候选触发既有运动限幅，不能把提交值称为未经修改的网络输出。I/P/设定值增量执行分量为零，没有 Teacher 任务兜底。末尾唯一 FAULT 为主动 user_stop；没有附加释放动作。

脚本显式采用假硬件 target_max_N=5、双侧硬限 10 N，其余 fake 默认保护保留。未修改任何真机配置、生产控制、权重、传感器格式或正在运行的会话。首接触、现场保护、物理抓取与放回均未验证，尚不上机。

启动调试中先补 PYTHONPATH；run01/02 缺假配置的接触阈值/跟随速度；run03/04 的 5 N 请求超出通用 fake 默认目标范围，原控制器正确拒绝。此前对请求字段时序的猜测不是这一失败的根因。run05 为 Windows 默认 GBK 读 UTF-8 失败，run06/07 为验收器字段路径问题，随后修正。run08 和 verified 是开发验证；正式证据仅用 final / final_replay，未删除失败记录。

## 复现

在项目根目录 PowerShell 中使用新的输出路径：

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
uv run --no-sync python examples/force_teacher/verify_language_owner.py --checkpoint C:/Users/BEAR/Desktop/force-vla-cerebellum-offline-20261111/run_006_causal_history/regression_causal_seed42.pt --output outputs/language_owner_recheck
```

本目录被 Git 忽略；共享证据需显式携带日志、摘要和回放文件。
