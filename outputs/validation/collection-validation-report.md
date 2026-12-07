# X518 + SO101 主从臂 + 双摄像头采集验证

日期：2026-09-07。结论：软件正常采集路径通过合成验证，但当前环境及异常路径有问题，不能据此宣称真机全流程通过。

本次没有连接或驱动真实机械臂，没有向 Hub 上传，没有改动生产代码。诊断脚本、合成数据集和日志位于本目录。

## 已验证

| 验证 | 结果 |
|---|---|
| sensors、SensorizedRobot、策略兼容性及 sensor dataset 相关现有测试 | 1278 passed, 1 skipped，204.21 秒 |
| tests/test_control_robot.py | 6 passed |
| 双图像输入 + 6 关节 + 2 力值，普通视频编码 | 3 episodes / 36 frames / 36 Sync rows，通过 |
| 同一组合，流式视频编码 | 3 episodes / 36 frames / 36 Sync rows，通过 |
| 两种模式下退出后续录 | 均通过：先录 2 个 episode，再恢复录 1 个 |
| 两路视频的每帧回读 | PyAV 全部解码成功；两路图像内容区分正确 |
| 数据维度及力值 | observation.state 为 8 维，action 为 6 维；力值 1.25 / 2.5 与输入一致 |
| Sensor Sidecar full 校验 | 两种模式均通过 |

合成验证调用真实 record 入口、SensorizedRobot、Recorder、Dataset Writer、视频编码器及 Reader；替换了机器人、遥操作器、传感器和键盘输入。图像为 64×64 合成图，不能代表双路真实分辨率下的性能。X518 协议由现有无硬件单测覆盖，未执行真实网络读取。

证据：`sensors-tests.log`、`control-tests.log`、`synthetic-results.json`、`verify_collection.py`。

## 已复现的问题

### 1. 动作限幅后，记录标签与实际下发动作不一致

位置：`src/lerobot/scripts/lerobot_record.py:364` 和 `:369`。

`send_action()` 返回的实际动作被放入 `_sent_action` 后未使用，Dataset 保存的是 `action_values`。SOFollower 的 `max_relative_target` 会在 send_action 内限幅，因此启用并触发限幅时，训练标签与实际执行目标不一致。

无硬件复现：输入目标 50，send_action 返回实际目标 5，Dataset 中仍记录 50。默认未设置限幅且使用默认恒等处理器时，此复现条件不成立；自定义动作处理器也需审查标签语义。

### 2. 保存收尾报错会跳过硬件断开

位置：`src/lerobot/scripts/lerobot_record.py:595–606`。

finally 中依次调用 recorder.close、dataset.finalize 和硬件 disconnect。前两项抛异常时，后面的硬件断开不再执行。

无硬件复现：正常保存一个短 episode 后令 finalize 抛出异常，record 返回异常时，主臂、从臂对象都仍处于连接状态。诊断脚本随后手动清理。Recorder.close 同样处于这条异常传播路径，但本次直接注入的是 finalize 异常。

### 3. 第二路摄像头连接失败时，已打开的资源没有回滚

位置：`src/lerobot/robots/so_follower/so_follower.py:88–109`、`:233`；以及 record 中对 aggregate is_connected 的清理判断。

connect 先打开总线，再逐个打开摄像头，没有失败回滚。is_connected 要求总线和所有摄像头都连接，第二路失败后整体返回 False，外围清理判断会漏掉已打开总线和第一路摄像头。

无硬件复现：第二路 connect 抛异常后，总线和第一路相机仍连接、整体 is_connected=False，bus.disconnect 未调用。

三个问题均记录于 `issues-results.json`，复现脚本为 `reproduce_issues.py`。这些是尚未修复的生产代码问题。

## 当前环境阻塞与配置要求

- 当前仓库 `.venv` 未安装 `pyserial`、`feetech-servo-sdk`，不能据此环境连接 SO101。
- 未安装 `pynput`。Windows 无 POSIX terminal 回退，下一条/重录/退出快捷键无法正常依赖该监听流程；计时录制仍可运行。
- 本地依赖定义中，SO101 所需组合为 `feetech` 和 `hardware` extras。可在实际采集环境使用 `uv sync --locked --extra feetech --extra hardware`，并保留你原先使用的其他 extras。本次未安装或变更环境依赖。
- TorchCodec 动态库无法加载；仓库自动退回 PyAV。PyAV 的合成双视频编码/回读已成功，因此该告警本身不意味着视频采集失败。
- X518 示例的 host/channels 最小配置只够驱动层使用。接入 observation.state 还需 max_age_ms 或静态 expected_sample_rate_hz/sample_rate_hz；录制队列需显式容量或静态采样率。只填 IP 和通道会在采集准备时失败。
- X518 expected_unit 默认 kg，需要与设备实际单位相符；输出语义力值会转为 N。左右通道对应关系、零点及实际标定必须由真机核验。
- 双摄像头当前读取各自缓存中的最新帧，没有共同曝光触发或持久化的逐相机曝光时间戳。Sync anchor 记录的是主机取得整组 observation 之后的时刻，不能解读为双相机与力传感器硬同步。相机默认最大缓存年龄 500 ms，因而逻辑 30 FPS 不等于每路都有 30 个不同曝光帧。

## 尚需真机验收

缺少实际采集命令/配置、主从臂 COM 口与 calibration id、两路相机编号/分辨率/FPS、X518 地址和单位。尚未执行：

1. X518 只读 smoke test：读取设备设置、两路值、序号、时序及错误率，确认左右映射和标定。
2. 同时打开腕部和第三人称相机：确认画面身份、方向、清晰度、实际更新率及 USB 带宽。
3. 使用已有校准完成主从臂小幅遥操作，观察限幅设置和通信重试。
4. 实际短录、下一条、重录、正常结束、续录；核对视频、关节、动作、力值、Raw、Sync 和 COMMITTED 状态。
5. 检查真实采集 cadence、力样本年龄和丢包/无效计数。正式采集前应处理上面的异常清理和动作标签问题。

Hub 子集/闭包由模拟测试覆盖，本次没有验证实际账号权限或上传下载。
