# 新因果合同离线回放入口验收

日期：2026-11-12。开始前已读取 `RESEARCH_PLAN.md`、当前 AGENTS.md 和 Git 状态。本轮限定离线接口与证据重现；保留已有工作，没有连接机器人、真实传感器、主臂或相机，没有改动权重、在线 owner/Safety、RL 或恢复实现。

## 入口

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
uv run --no-sync python -m lerobot.force_student.replay --history-contract causal_contact_observation_v1 --control "C:\path\stream\control.jsonl" --checkpoint "C:\path\regression.pt" --output "C:\path\new-replay" --export-windows
```

默认合同仍为 legacy。新合同要求 `control.jsonl`、原 `manifest.json`、原 `raw_force.jsonl` 及匹配的 checkpoint，输出目录新建于输入目录之外。API：`lerobot.force_student.causal_replay.replay_causal_trace`。

源码改动：新增 `src/lerobot/force_student/causal_replay.py`，在既有 `replay.py` 增加显式分发与参数。legacy 绘图/准备数据依赖延迟到其原分支导入，新入口无需 matplotlib 或硬件模块。新增 `tests/force_control/test_causal_replay.py`；同步接口说明及 RESEARCH_PLAN 交接。没有更改当前已验收的历史继承/冷启动代码。

## 原始证据与结果

三个场景均由实际 ForceRuntime、模拟夹爪、手动发布的模拟力、确定性时钟和 BenchTrace 生成。测试使用固定种子的合成 GRU 权重，只验证实现；不评价模型质量。

每份输入先通过原 `validate_trace`，包含 Raw 与控制行完整性检查。回放同时检查原窗口 SHA、历史计数和重置原因；导出的完整窗口还与运行时真正传入模型的数组逐项比较。

| 场景 | 控制帧 | 有效观察窗口 | 对齐窗口 | 保留历史的接管 | 重现预测 | 最大速率差 deg/s | 最大候选差 deg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 接触对齐 | 29 | 27 | 1 | 0 | 26 | 0 | 0 |
| Shadow → Student | 30 | 28 | 1 | 1 | 27 | 0 | 0 |
| 直接冷启动 | 29 | 27 | 0 | 0 | 27 | 0 | 0 |

接触对齐帧进入窗口但不伪造预测。继承场景保留接管前的窗口。直接冷启动的第一条预测只含一帧有效输入，前 19 行全零且有效位为 0。各场景还含目标变化、接触力变化与显式 episode 重置。

这些测试最后通过显式 `disable` 命令走既有 FAULT 停止路径，输入日志的 `source_terminal_state` 均为 FAULT；完整、匹配的回放报告不把它改写成一次物理任务成功，也不隐去源状态。

可打开的原始回放结果：

- [接触对齐报告](checks/test_replay_cli_reproduces_act0/replay/report.json)、[窗口](checks/test_replay_cli_reproduces_act0/replay/windows.jsonl)、[逐帧结果](checks/test_replay_cli_reproduces_act0/replay/predictions.csv)。对应输入在同测试目录的 `alignment/stream/`。
- [历史继承报告](checks/test_replay_cli_reproduces_act1/replay/report.json)、[窗口](checks/test_replay_cli_reproduces_act1/replay/windows.jsonl)、[逐帧结果](checks/test_replay_cli_reproduces_act1/replay/predictions.csv)。对应输入在 `handoff/stream/`。
- [直接冷启动报告](checks/test_replay_cli_reproduces_act2/replay/report.json)、[窗口](checks/test_replay_cli_reproduces_act2/replay/windows.jsonl)、[逐帧结果](checks/test_replay_cli_reproduces_act2/replay/predictions.csv)。对应输入在 `cold/stream/`。

这些目录保存在本机被 Git 忽略的 outputs 内，不代表其他 clone 已获得证据。测试目录不得当作训练数据或实机成功样本。

## 拒绝行为逐项说明

以下检查仅位于离线审计入口，没有增加在线保护门槛或隐藏兜底：

1. 先用原验证器拒绝未完成、损坏、哈希/行数不符、Raw 关联或现有因果证据不合法的日志。本轮未修改验证器，也未绕过研究计划提到的历史验证失败。
2. 要求新合同声明、相同 checkpoint SHA、明确上下文及必要预决策字段；拒绝 legacy 缓存/日志混用和跨合同重解释。
3. 要求同一 tick 的快照、显式模式、窗口哈希、计数与重置原因一致；缺少对齐观察、应有预测或中间 tick 时拒绝。不存在插值、补帧、复制历史或猜测模式继承。
4. 默认速率和候选容差均为 0；调用方可显式传入非负有限的 `--rate-atol`（deg/s）或 `--candidate-atol`（deg），报告同时记录阈值和实际差异。窗口/历史比较不放宽，也不自动调大容差。
5. 拒绝覆盖源目录、已有输出，拒绝回放过程中 control/manifest 改变，以及没有成功预测可验证的记录。重建失败后的部分输出保持 `complete: false`、`matched: false`，记录失败 tick，CLI 非零退出。

原日志已记录的 Student/Shadow 错误行被保留并计数，只比较原本成功记录的预测；不会用一次离线重算伪造当时没有产生的动作。最终相位和发送结果在当前预测重建后才影响后续历史。

旧因果日志若缺少后续新增的 before/after 模式字段，按其原有模式重置语义重现。若一份实际继承历史的新日志被删去该证据，窗口对不上会失败，不能伪装成旧语义通过。

## 验证范围

- 回放专项：38 passed，全部包含在下面的针对性回归中，不重复相加。
- 针对性回归：364 passed、4 skipped、0 failures/errors，见 [targeted.xml](targeted.xml)。覆盖新旧 Student、因果历史、trace 原验证器、runtime、hybrid、runner 和 RL online。
- 4 个跳过项是缺少 matplotlib 的训练/导出测试，未计作通过。
- 完整的命令行子进程已测试。另一个隔离子进程禁止网络连接和导入 matplotlib、robot、sensor、serial，回放仍通过。
- 测试比较输入目录文件内容与 mtime，并检查 checkpoint 内容与 mtime，确认回放未修改源证据和权重；重复输出目录不会覆盖已有结果。
- 本轮代码、测试及接口说明的最终 pre-commit 检查通过，包括 Ruff、mypy、Bandit、typos、pyupgrade、机密扫描和适用格式检查；最终 `git diff --check` 通过。RESEARCH_PLAN 的更新限于本轮交接，未整份重排用户研究计划。

保留一次测试准备阶段错误记录 [targeted_setup_error.xml](targeted_setup_error.xml)：自定义 pytest 临时目录的父目录当时不存在，4 项 setup error 尚未进入业务代码。创建父目录后复验通过，没有改断言掩盖失败。另有两项初始 Ruff 风格问题已修正。

本轮没有重跑整仓或所有 force_control + force_rl 测试，没有做实时性能、真机闭环或现场坐标核验。历史 2353 passed 是前一轮模块回归，不能冒充本轮完整模块结果。当前 regression/GRU、CPU 的接口限制保留；GRU / Flow 比较、大脑力输入和论文创新判断仍是研究计划中的独立工作。
