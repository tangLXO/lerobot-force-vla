# B601 Force-VLA 工作台

从根目录运行 [run_force_student.bat](../../run_force_student.bat) 或 [run_force_pos_teacher.bat](../../run_force_pos_teacher.bat)，Student 入口加载固定的有力 GRU 和部署参数。Teacher 入口及桌面采集快捷方式打开“遥操与录制”，使用本机采集参数。连接设备和开始运动分别由操作者在界面中启动。[工作台操作说明](DESKTOP_UI.md)

| 工作内容 | 代码和资料 |
| --- | --- |
| 真实示教、调参、保存与续录 | [控制与采集代码](../../src/lerobot/force_control/) · [示范录制与数据契约](DEMONSTRATION_RECORDING.md) · [调参面板](TUNING.md) |
| 50 Hz 力控小脑 | [Student 训练与推理](../../src/lerobot/force_student/) · [接触交接与训练标签](CAUSAL_STUDENT.md) · [默认权重配置](../../b601_student_default.json) |
| π0 / π0.5 大脑 | [π0.5 模型](../../src/lerobot/policies/pi05/) · [异步推理](../../src/lerobot/async_inference/) · [大小脑接口](PI0_CEREBELLUM_INTERFACE.md) |
| 强化学习实验 | [力控 RL 代码](../../src/lerobot/force_rl/) · [RL 测试](../../tests/force_rl/) |
| 研究证据与当前计划 | [研究总纲](../../RESEARCH_CHARTER.md) · [研究计划](../../RESEARCH_PLAN.md)。其中的 `outputs/` 链接指向本机实验文件。 |

## Teacher 50 Hz 采集

`force-vla` 主线已交付六轴遥操与夹爪 Teacher 的双摄、动作及高频力采集、后台保存、续录和只读核验。2026 年 10 月的开发基线为 `d82f5d52`。[交付记录](DELIVERY_SCOPE.md)

需要原 Tk 面板时，在启动脚本后添加 `--legacy-ui`。需要打开 Qt 采集配置时使用 `--no-deployment-defaults`。[启动选项](DESKTOP_UI.md)

Qt 和 Tk 日常七轴入口默认使用 `cached` 异步反馈读取、50 Hz 控制和官方参考的 **120 µs（0.12 ms）最小发送间隔**。实际发送间隔还包含串口与调度耗时。2026-10-31 的 5 段实机录制共 32,664 帧，完整存储与双摄解码核验通过，录制中未发现通信硬超时或发送失败；本次仍观察到保力波动、腕部画质和长等待段问题，文件完整不等于示范质量全部合格，详见 [交付记录](DELIVERY_SCOPE.md)。

显式传入 `--command-tx-gap-us` 时使用命令行的值。日常 Qt 学生入口随后取部署配置中的间隔。使用 `--no-deployment-defaults` 或 `--legacy-ui` 时，依次取环境变量 `MOTORBRIDGE_TX_GAP_US` 和默认值 120 µs。首页和启动输出显示生效值及来源。非法、负数或非有限值会在连接前报错，显式 `0` 表示不额外限速。单夹爪定位使用 sequential 通信。

已有数据根会校验通信策略：原来以 1000 µs 建立的目录，需显式指定 `--command-tx-gap-us 1000` 才能按原策略续录；采用 120 µs 时请使用新目录。普通结束仍使用“结束并保存”，保存不追加运动。

同一界面支持独立调参、Teacher 主从夹爪与六臂 MIT 遥操。低力时跟随 102 主爪，接触后保持目标力，主爪张开越界后接回。采集预设来自本机的 `b601_capture_parameters.json`，默认学生部署使用 `b601_student_parameters.json`。

夹爪使用 B601 ID7 的 FORCE_POS 位置执行方式，外环使用 X518 双侧当前力均值进行增量 I-P 控制：

`delta = Ki * dt * (target_N - mean_N) - Kp * (mean_N - previous_mean_N)`。

Teacher 仅产生候选；Safety 限制候选；唯一 owner 完成硬件下发，成功后才提交控制历史。左右原始力分别进行超力保护。软件提交不代表硬件 ACK 或实际到位。

## 离线验证

```powershell
uv run --no-sync python -m lerobot.scripts.lerobot_force_teacher --config_path examples/force_teacher/fake_teacher.yaml
uv run --no-sync python -m lerobot.scripts.lerobot_force_teacher --config_path examples/force_teacher/fake_hybrid.yaml
uv run --no-sync pytest tests/force_control -q
```

`fake_teacher.yaml` 的数值仅用于仿真。`b601_teacher.template.yaml` 为禁止运动的硬件模板。正常全臂遥操使用工作台的显式启动操作及本机参数、校准和现场确认，软件测试不替代实机验收。
