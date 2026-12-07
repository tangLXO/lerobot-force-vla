# 因果历史接口离线集成验收记录

日期：2026-11-12。工作目录：`C:\Users\BEAR\Desktop\lerobot-force-vla`。分支：`codex/force-student-and-control-improvements`。

状态：本轮离线软件集成与测试已完成。只做源码审查、CPU 模型加载和模拟设备测试，没有启动或连接机器人、真实力传感器、相机或主臂。现场检查和真实闭环验收未进行，不能据此直接上真机。

## 工作区与范围

开始前检查了 Git 状态、AGENTS.md、传感器框架说明、使用说明、相关测试及 CI。工作区已有 RL、恢复逻辑、桌面会话和测试修改，均保留；没有 reset、checkout、stash、提交或撤销已有工作。

本机当前 `%TEMP%\causal-integration-baseline-20261112` 不存在，不能用它辨认上一轮修改的边界。本轮在编辑前将四个待审文件另存到 `%TEMP%\causal-integration-review-20261112`，用来核对本轮增量；这不是用户所述的修改前 baseline。

本轮源码增量涉及四个指定文件，以及桌面会话的部署字段传递。新建 `tests/force_control/test_causal_student.py` 和 `examples/force_teacher/CAUSAL_STUDENT.md`，扩展已有桌面会话测试的三种配置分支。没有改动 RL 算法、恢复实现、Safety 阈值、现场配置、数据或权重。

## 四处审查结论

| 文件 | 结论与本轮处理 |
| --- | --- |
| `force_student/causal.py` | 保留观察、预测、结果收尾分离。修复启动时未观察帧覆盖历史重置原因后，外部重置证据仍旧的问题；使用参数更新后生效的时效限制；整数历史长度明确校验；完善模型身份元数据和说明。 |
| `force_student/inference.py` | 保留旧 checkpoint 的原特征及 `step` 历史语义。保留拒绝新合同误入旧加载器的改动，增加 `load_inference` 显式分发及无设备 CPU 检查 CLI。 |
| `force_control/runtime.py` | 接触对齐帧只观察，保力帧预测，仍经原 Safety/owner 发送。RL 分支和恢复流程保留。补充未知模型合同和缺少接触力阈值的挂载拒绝。已有的本轮待审 `finish` 错误路径经故障注入验证。 |
| `scripts/lerobot_force_teacher.py` | 模型加载、预热及上下文绑定保持在连接前。统一调用加载入口，明确拒绝错误坐标标识和不能表示为正纳秒数的间隔。配置及 checkpoint 身份写入 trace metadata。 |

当前 checkout 的 `student_mode` 命令仍重置历史，包括 Shadow → Student；没有迁入其他 worktree 的跨模式保留例外。有效接触对齐帧的角色标签变化不会单独重置新合同历史。没有强制历史暖机或候选替代。

## 校验及错误行为

详细接口说明位于 `examples/force_teacher/CAUSAL_STUDENT.md`，其中逐项列出本次集成涉及的拒绝条件和错误行为：合同与 checkpoint 匹配、CPU 限制、归一化与整数历史、明确上下文、连接前挂载、接触阈值、同 tick 生命周期、Student FAULT 与 Shadow 错误锁存。没有新增隐藏兜底、动作剪裁或平滑。`finish` 发生在发送之后，其失败不会擦除已发生的发送证据。

## 测试证据

- 修改前现有相关测试：149 passed、4 skipped。
- 新合同专项及桌面配置传递：78 passed，见 `contract.xml`。
- force_control + force_rl 首轮模块回归：2312 passed、6 skipped、2 failed。两个失败均为子进程未找到未安装的源码包 `lerobot`。没有修改测试来忽略错误，改为测试进程显式设置 `PYTHONPATH=src` 后复验。
- 最终 force_control + force_rl 模块复验：2322 passed、5 skipped、0 failed，用时 267.57 秒，见 `regression_final.xml`。前述两个子进程导入测试均已通过。另有 3 个既有 JUnit `record_property` 格式兼容警告，不影响测试执行。
- 所有本轮源码、测试及接口说明的 pre-commit 检查通过，包括 Ruff、mypy、Bandit、typos、pyupgrade、机密扫描和适用的格式检查。`git diff --check` 通过。

最终跳过项：4 项依赖 matplotlib 的训练/导出测试，本机环境缺包；1 项 CUDA 测试不可用。首轮因显示条件跳过的 Tk 测试在最终轮通过。没有将跳过项目计作通过。未运行整个仓库全量测试；未运行实际实时调度性能基准。

## 真实 checkpoint 数值核对

`checkpoint_audit.json` 记录路径、SHA256 和比较结果，脚本为同目录 `audit_checkpoints.py`。

- 独立实验的 causal regression seed42、43、44，每个模型 32 个不同有效历史长度的合成窗口，与实验原 `cerebellum.Regression` 的速率输出差异均为 0。
- 4 个已有 legacy checkpoint：MLP、完整特征 GRU、去绝对位置 GRU、再去反馈年龄 GRU。每个比较 25 个 tick，包含角色切换、epoch 和 episode 边界。本轮入口与编辑前保存的 `StudentInference` 速率、候选和历史计数/重置完全一致。
- 所有上述权重的读取前后 SHA256 与 mtime 均未改变。真实 Flow checkpoint 明确被新回归入口拒绝。

这些比较证明所测输入上的软件数值兼容，不证明闭环性能、控制改进或真机安全。合成测试的坐标标识不作为现场坐标验证证据。

## 使用范围与未做事项

新模型可经显式配置/API 和纯 CPU 检查入口加载；桌面会话能保留并传递新合同字段。现有桌面页面仍发送 legacy 请求，本轮未新增页面控件。旧训练缓存和 `force_student.replay` 仍为 legacy，本轮没有交付通用新合同回放 CLI；逐帧窗口和预测重现由专项测试验证。

未做真实设备读取、FOLLOW、接触控制、真实录制或 save/resume 验收。后续仍需现场核对坐标/校准、合同参数及原安全配置，并取得明确实机授权。本轮授权仅限离线集成与检查。

## 2026-11-12 后续变更

本文记录首次集成时的状态。此后按用户要求，新因果合同的 Shadow → Student 改为继承连续有效历史，替代上文对该切换“仍重置”的描述；legacy 及实际历史中断/故障重置不变。直接冷启动继续使用左侧补零和有效位，不新增暖机门槛。首次集成的测试文件与数字保留，后续变更的测试证据另存于 `outputs/causal_handoff_20261112/`，以其中 REPORT.md 为本次变更记录。
