# 夹爪力控 MLP／GRU 离线初训

工作台的“学生训练”页复用下面的命令。默认选中本机瓶子 3 N、5 N 各三条示范用于训练。
验证可留空，已有六条的曲线属于训练集诊断。完成后选择结果并把 checkpoint 带入“学生部署”。

部署页顶部显示设备状态、已生效的模式和夹爪实际动作来源。「下一步」根据只读连接、机械确认及接触状态给出提示。
「拟启动模式」只用于下一次启动。运行中选择「切换至」后，点击「应用所选模式」，并等待「当前模式」更新。
离线回放、示范录制和部署报告可从页面下方各自展开。

部署页先运行离线回放，再启动 Shadow 检查动作来源和耗时。进入学生保力后，六轴仍按主端遥操；
夹爪沿用接触对齐流程，对齐后的保力候选由学生产生。接触丢失记入日志，学生继续纠偏。
需要人工接管时点击「切回 Teacher」。「结束并保存」沿用录制操作。「停止 / 失能」结束控制。

每个部署会话的 `run/result.json` 汇总各模式的前向、推理和完整控制耗时，以及保力误差和事件。
`run/stream/manifest.json` 保存模型身份，`run/stream/control.jsonl` 保存逐周期建议、实际下发和动作来源。
回放从同一条录制的真实下发位置重算学生候选，可用以下命令复现：

```powershell
& $studentPython -m lerobot.force_student.replay --checkpoint <last.pt或best.pt> --prepared <prepared目录> --output <新目录>
```

要重算 Shadow 日志里的建议，将 `--prepared <prepared目录>` 换成 `--control <stream/control.jsonl>`。
使用相同 checkpoint 时，报告包含与原 Shadow 建议的逐帧差值。

在仓库根目录运行。Windows 5070 的独立训练环境放在 `outputs/force_student/.venv`。

```powershell
uv venv --python 3.12 outputs/force_student/.venv
$studentPython = ".\outputs\force_student\.venv\Scripts\python.exe"
uv pip install --python $studentPython --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision==0.26.0
uv pip install --python $studentPython -e ".[dataset,matplotlib-dep]"
& $studentPython -m lerobot.force_student.check_environment --device cuda
```

仅用已有训练示范初训时，两个入口各生成 `last.pt`、训练配置、归一化参数，以及标记为 `train` 的序列诊断。

```powershell
& $studentPython -m lerobot.force_student.prepare --train-root outputs/teacher_demonstrations --output outputs/force_student/prepared
& $studentPython -m lerobot.force_student.train_mlp --prepared outputs/force_student/prepared --output outputs/force_student/mlp --device cuda
& $studentPython -m lerobot.force_student.train_gru --prepared outputs/force_student/prepared --output outputs/force_student/gru --device cuda
```

## 加入独立验证会话

需要独立验证时，从不同采集会话选择示范，并用现有分段标记记录实际发生的恢复事件。训练与验证按采集日志的 `run_uid` 核验独立性。仅复制数据目录不会形成独立会话。

`prepare` 支持重复传入 `--train-root` 和 `--val-root`，也支持用 `--manifest` 指定数据。清单中 `episodes` 的每项包含 `split`（`train` 或 `val`）、`root`、`episode_uid`。相对根路径以清单所在目录为基准。可选的 `validation` 对象接受 `contact_condition_id`、`targets_N`（三个实际目标力）及 `repeats`（3）。输出报告列出各目标覆盖、记录状态、样本排除原因及恢复事件覆盖。输出目录需要是数据根之外的新目录。

带验证数据重新训练时，程序以验证集 MAE 选择 `best.pt`，并为每条验证序列导出 CSV 和 PNG。实际力曲线来自 Teacher 录制。恢复指标使用已有事件标记，缺少事件时显示 `uncovered`。没有监督标签的区间保留在 CSV 和图中，误差留空。

两个训练入口都接受可选 `--config` JSON，可传入 `{"epochs": 20, "batch_size": 128}` 覆盖默认设置。生成的 `train_config.json` 可以直接传回相应入口重跑，训练设置位于其中的 `training` 对象。初训使用 `--device cuda`。

做夹爪绝对角度消融时，在训练配置中设置 `"use_absolute_position": false`。模型保留位置差，原始 prepared 数据和实际下发角度基准沿用原格式。回放和部署按 checkpoint 中的输入列表加载。
另可设置 `"use_feedback_age": false`，从模型输入中移除关节反馈年龄。观测新鲜度检查仍使用真实时间戳。

```powershell
& $studentPython -m lerobot.force_student.evaluate --checkpoint outputs/force_student/mlp/last.pt --prepared outputs/force_student/prepared --split train --output outputs/force_student/mlp_replay --device cuda
```
