# 真实设备采集流程验证（2026-09-07）

结论：真实设备的只读数据采集、重录、落盘、续录、视频回读及力数据对齐均通过。没有执行机械臂运动，因此不包括运动执行、跟随质量及运动中通信/安全验收。

## 设备

- 主臂 COM24，id=my_leader；从臂 COM13，id=my_follower。六个电机均可读，现有校准文件与电机设置匹配。
- 两臂检查时 Torque_Enable 均为 0。测试不写电机寄存器、不改变扭矩、不下发 Goal_Position。
- X518 192.0.2.1:502，unit_id=1；设备单位 kg、小数位 4、采样设置 200 Hz、无字交换；仓库驱动输出转换为 N。
- 相机 0/1，DirectShow，640×480、请求 30 FPS；临时命名 wrist/front。相机 0 画面可见夹爪，相机 1 画面主要被使用者手臂遮挡。
- 传感器实例 gripper_force，通道 1/2 分配 left.normal_force / right.normal_force；实际左右接线和力标定没有通过按压/砝码验证。
- 录制配置 expected_sample_rate_hz=200，max_age_ms=100，默认队列容量据此计算。

## 实测结果

每种编码模式：先短录一段并丢弃，再重录保存，退出后续录一段。每段录制 3 秒。

| 模式 | 保存段数 | 主数据/Sync | Raw 力样本 | 每段 anchor 频率 | 最大力样本年龄 |
|---|---:|---:|---:|---|---:|
| 普通编码 | 2 | 180 / 180 行 | 1200 | 29.988 / 29.990 Hz | 3.502 ms |
| 流式编码 | 2 | 180 / 180 行 | 1190 | 29.907 / 29.881 Hz | 3.189 ms |

四段均无 invalid acquisition、framework sequence gap 或 recorder queue overflow。这里的“无序号缺口”是框架发布序号连续，不证明设备内部每个 ADC 样本都被读取。200 Hz 是设备设置；Windows 主机轮询的样本总数可能略低于理论值。

每种模式均有 2 个 COMMITTED 和 1 个 ABORTED 事务。重录没有混入已提交数据。全部 360 个主数据帧对应的 720 张双路视频图像均经 PyAV 解码成功。状态为 6 关节 + 2 力值，action 为 6 维。每一帧的两路力值与按 Sync anchor 从 Raw 重建的因果选样一致，Sidecar full 验证通过。

相机读缓存且没有逐相机曝光时间戳，上表是主机 observation anchor 频率，不等于独立曝光帧率或硬件同步精度。每个 episode 的主循环工作耗时均未超过 33.3 ms 预算，但测试跳过了电机运动写入，不能作为真实遥操作负载的完整性能证明。

## 实现与范围

新增 examples/x518/x518_collection_hardware_smoke_test.py。使用真实 record 入口、SO101 总线读取、主臂 get_action、双摄像头、X518 驱动、SensorizedRobot、Recorder 和 Dataset。

脚本用只读子类跳过 connect 中的电机配置写入及 send_action 中的运动；记录的是主臂目标，但从臂没有执行。任务名称和仓库名均明确标注诊断用途。重录通过注入对应事件触发；Windows listener 曾成功初始化，但未由用户实际按键验证。

所有数据只保存在本地，没有上传。数据集不可作为模仿学习示范。

修复了原 X518 smoke test 的旧 tactile.* 特征名，原名会被当前配置校验拒绝。修复后真实只读采样 20 个连续有效样本通过。相关 X518 单测 58 项通过，examples/x518 的 Ruff 和格式检查通过。

此前发现的生产采集问题仍存在：限幅后的动作标签不一致、保存收尾异常可能跳过硬件断开、相机部分连接失败未回滚。新脚本具有自身的只读资源清理，不代表生产路径已经修复。

## 复查

普通编码数据：outputs/validation/real-readonly-regular。

流式编码数据：outputs/validation/real-readonly-streaming。

各数据集内 hardware_validation.json 保存机器可读结果；录制日志在同级 .log 文件。已有数据的回验使用：

```powershell
uv run --no-sync python examples/x518/x518_collection_hardware_smoke_test.py --root outputs/validation/real-readonly-regular --verify-only
uv run --no-sync python examples/x518/x518_collection_hardware_smoke_test.py --root outputs/validation/real-readonly-streaming --streaming --verify-only
```

需要重新录制时，使用一个不存在的 --root 目录并去掉 --verify-only。脚本固定当前串口、id、IP、相机编号；更换设备需相应修改。执行环境曾限制局域网、相机和部分视频文件访问，放开这些访问后检查通过；这类权限报错不是已确认的数据损坏，不应因此盲目执行事务恢复。
