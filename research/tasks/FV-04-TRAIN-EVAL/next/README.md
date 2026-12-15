# 现场进展与采集安排

截至 2026-12-15，原瓶 A 和密封装水扁瓶 B 的共同目标已经核定为 2、3 N。每次固定一个目标。实际有 6 次[静臂接入](../field/README.md)、3 次[独立标定接入](BOTTLES.md)、4 次人工卸载版重抓和 48 次[固定摆位对照](../field/COMPARISON.md)。另有 D 批示范 22 份执行回执。各批分开计数。**现场已暂停，最后报告仍有夹持，不能依据原始计划表或既往授权恢复。**

## 固定 I-P 2/25 静臂示范

[采集方案](TEACHER.md)与[预排表](teacher.csv)已冻结。每个物体各用一个训练摆位和一个新开发摆位。组内交替使用两个力值，各自保持原表相对顺序。四组依次为 A 训练 8 次、B 训练 8 次、A 开发 4 次、B 开发 4 次。每组开始需要现场确认，换瓶停机。组内固定摆位循环，不能增算为独立重摆。

程序 [9e7abd4c](https://github.com/tangLXO/lerobot-force-vla/tree/9e7abd4c72cd5d468b4d41e4434e149523560e72) 已通过 4 个控制配置与 6 个起点的无电机回位核验。实际共 21 次闭环反馈，20 个完整窗，19 次通过。D14 未启动 Owner，D03 性能失败，D20 计分下穿，停后未回开。D21 在启动前发现仍受力，电机命令为零。D22 未启动。最后一次记录确认七轴失能，操作者已更正未卸载，后续没有设备操作。V 批的 7,141 次反馈均不进训练集。[实物分母和故障](../field/TEACHER_RESULTS.md) · [闭环原件索引](../teacher/field/teacher_windows.csv) · [实录训练](../teacher/README.md) · [复现和版本](../REPRODUCE.md)

## 实物开发对照与下一步

- [48 个原表位置](evaluation.csv)分三轮，每轮四个物体与力值区组。种子 20261215，区组内交错四个方法。按后续现场安排先 B 再 A，使用固定摆位重复循环。最终 38/48 通过力窗，37/48 同时通过力窗与回位。两物体抓点外宽略有差异，缺少独立实测宽度。详见[原冻结说明](REGRASP.md)与[实际顺序及回执](../pair/fixed_position_attempts.csv)。
- B 瓶的三次摆位均在首次 3 N 出现快速双指掉力。现有两种学习策略都未在这一位置受测。若将来恢复，应先处理现场余力和停机状态，再独立设计新批。优先让三个方法在多个独立摆位或匹配实例上分别承担首次较高加载。保留前一项实际力值、外宽、初角、接触点、液体状态、是否重置和人工观察。不能在同一摆位连续加载后声称有多个首次暴露。
- 另做独立重摆时，需在新版本中预先固定方法、权重、运动范围、顺序和计分，并按同批次记录失败和保护。当前结果不能替代独立重摆与未见物体测试。
- 完整抓放还需核准的同一条六轴轨迹、起提和放置证据、有效释放许可及现场授权。再以相同 π0 输入比较 M10 和 M11。保留原句、对象、模型原始输出、实际目标和提交、持物与最终结局。

## 完整抓放录制的离线准备

以下用于带相机的整段录制。由 [c7324366](https://github.com/tangLXO/lerobot-force-vla/tree/c7324366103fb4f30707d6087a68dce40141be22) 生成的[配置回读](allocation.json)核对了本机参数格式、前视与腕部双摄各 640×480、50 fps 和单段保存字段。未用这份配置接入设备、取图或验证视频编码。静臂 D 批有单独的数据入口。

在工作树根目录，依[复现说明](../REPRODUCE.md)设置环境。把 [site.template.json](site.template.json) 复制到本机忽略目录填写，两个实例的外宽和加载响应须有实证。F1、F2 取两者均已核准的共同目标。空位、历史 5 N 和仿真阈值不给现场赋值。脚本只写新目录，保护本机原件。

```powershell
uv run --no-sync python examples/force_student/fv04_field_plan.py --desktop "$desk" --site "$out/site.json" --out "$out/prepared-local"
```

每项生成一份 settings.json 及 teacher_record.json，两者使用相同物体和触点。录制表只预填，目标力来自前者的 values.target_N。实际原句要在现场核对。按已有工作台授权与规程完成抓次，逐抓填写 pending.json 的真实主机标识、首尾拍和事件。与[最小记录示例](record.template.json)保持相同结构。保留原始全台账并将独立核实的成功记录汇入同级 eligible.json。不得伪造未发生的事件。

```powershell
uv run --no-sync python examples/force_student/fv04_recordings.py --manifest "$out/prepared-local/eligible.json" --output "$out/data/new"
uv run --no-sync python examples/force_student/fv04.py fit-check --source new --normalization fv04.shared_angle_scale/2
uv run --no-sync python examples/force_student/fv04.py train --source new --experiment shared --seeds 42 43 44 --jobs 4 --normalization fv04.shared_angle_scale/2
```

首次调用文件名或空目录冲突须另开版本。驱动、上电、自动重试均不在这些命令中。
