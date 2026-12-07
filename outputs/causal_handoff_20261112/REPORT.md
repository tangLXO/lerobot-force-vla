# Shadow → Student 历史继承与直接冷启动

日期：2026-11-12。范围：新因果合同 `causal_contact_observation_v1`，仅离线修改和测试。没有启动或连接机器人、真实传感器、主臂或相机。

## 本轮改动

- `src/lerobot/force_control/runtime.py`：新因果模型从 Shadow 切到 Student 时，不再执行模式命令本身的 `reset`。其他模式请求和 legacy 模型保留原行为。
- `src/lerobot/force_student/causal.py`：观察器仅对明确记录的 Shadow → Student 模式事件豁免事件重置；实际参考重置、身份变化、时间断点、无效输入和故障处理不变。
- 每个控制帧记录 `student_mode_before`；观察包同时记录处理命令后的 `student_mode`。原始 `event=student_mode` 不删除。重现窗口时使用两个模式字段识别这次例外，旧日志缺少这些字段时按原重置规则解释。
- 更新 `tests/force_control/test_causal_student.py` 与接口说明。此前验收报告、learn/why 报告通过追加说明记录版本变化，原证据不删除。

没有修改权重、特征、归一化、Safety 配置、RL、恢复实现或实际硬件配置，没有新增模式准入、历史长度门槛、动作混合或备用控制器。保留已有未提交工作，没有提交或撤销工作区。

本轮编辑前快照：`C:\Users\BEAR\AppData\Local\Temp\causal-handoff-before-af9b4cc5dfaa40538b2e382d23183c7c`，包含 runtime、causal、专项测试和接口说明。

## 继承行为

正常接管时，新帧追加到 Shadow 已有窗口，保留最近最多 20 帧。测试分别在 1、7、20 帧历史下接管，核对完整归一化窗口、预测速率、物理候选和下一帧继续增长；同时验证七轴模拟控制中只有夹爪改用 Student，手臂仍遥操，手动释放仍有效。

继承例外只消除“切换权限本身”的重置，不覆盖既有异常边界：校准/epoch 等身份变化、缺帧、超间隔、时钟倒退、真正参考重置、无效/未来输入、退出保力域和最终故障仍按原逻辑处理。

已清空的历史不会被找回。例如 Shadow 推理失败后，在操作者明确切换到 Student 且输入有效时，从新的一帧开始；故障没有消失时仍走原故障路径。重复请求同一模式、Teacher → Student、Student → Shadow、episode 重置和 legacy 路径仍清空历史。

## 直接冷启动

无需先启动 Shadow。窗口为空时保留“历史不存在”的信息：首帧输入为 19 行零/无效位及 1 行真实归一化观测/有效位，随后按实际观测增长到 20 帧。不复制首帧、不加载旧运行历史、不等待固定数量的帧。

模型加载时的全零 CPU 预热输出不进入历史、不发送动作。在线没有有效观测时不使用全零窗口猜动作，沿用既有错误处理。

如果直接进入 FORCE_TRACK 且原控制条件满足，首个有效帧即可产生 Student 候选。若从 FOLLOW/APPROACH 开始，原接触/对齐流程仍适用；符合条件的对齐帧可积累，之后首个允许预测的保力帧可使用这些观测。这属于原控制生命周期，不是新增 Teacher 暖机兜底。

候选位置继续由真实前一参考换算：`q_prev_sent_deg + close_sign * rate_deg_s * dt_control_s`。测试用非零初始模拟位置确认不会把补零位置当作真实起点，并检查有效位从 1 帧增长到 20 帧。

本轮没有为冷启动新加防御逻辑；使用既有输入有效性、阶段约束、模型有限值检查和 Safety。软件允许短历史预测，不等于短历史的真实闭环质量已经验收。

## 验证

命令均通过 `uv run --no-sync` 执行，测试进程显式设置 `PYTHONPATH` 为当前仓库 `src`。

- 针对性回归：`test_causal_student`、`test_force_student`、`test_hybrid`、`test_runtime`、`test_runner` 及 RL `test_online`，263 passed、4 skipped，见 `targeted.xml`。跳过的 4 项依赖本机未安装的 matplotlib。
- 完整 force_control + force_rl 模块回归：2353 passed、5 skipped、0 failed，用时 270.47 秒，见 `regression.xml`。跳过项为 4 个 matplotlib 相关测试和 1 个 CUDA 测试；另有 3 个既有 JUnit record_property 格式兼容警告。
- 本轮源码、测试和接口说明的 pre-commit 检查全部通过，包括 Ruff、mypy、Bandit、typos、pyupgrade、机密扫描及适用格式检查。`git diff --check` 通过。

新增及修改的专项覆盖包括：接管窗口与数值一致性、逐帧重现、旧日志行为、legacy 兼容、其他模式重置、异常边界、直接冷启动、缺少有效输入、七轴接触/释放和 Shadow 错误后重新开始。

首轮一个冷启动用例只修改模拟位置而未修改模拟目标，模拟下一步把位置移回目标，导致非零参考断言失败。修正了测试设置中的模拟目标，控制实现没有增加补偿代码。

本次没有运行整个仓库全量测试或真实实时性能基准，没有做真机闭环、现场坐标核验或真实保存/续录检查。不得用离线结果替代现场验收。
