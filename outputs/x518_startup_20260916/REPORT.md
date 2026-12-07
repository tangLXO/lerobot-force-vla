# X518 streaming 启动延迟修复验收

日期：2026-09-16。Windows 本机，SO101 只读诊断，X518 process 模式 400 Hz，双相机 640×480 / 30 Hz；主数据分别 25/50 Hz；AV1 preset 12、GOP 2、CRF 30、encoder_threads=2。每次独立进程录制 10 秒，无运动指令、无电机寄存器写入、无 Hub 上传。

## 结论

编码器预初始化 + Sensor episode 前主动全代垃圾回收后，25 Hz 与 50 Hz 各 3 次独立启动全部通过。六次采集无超过 10 ms 的发布延迟样本。原有 streaming 编码保留，自动 GC 保持启用，视频中没有预热帧。

## 原因与修复

首次创建编码器确有启动开销，但单独调用 start_encoding() 不足以消除尖峰：prepared_25_1 的首秒 P99 仍为 68.43 ms。进一步的 GC 时间线显示，第 2 代 GC 在 episode 318.23–389.38 ms 暂停 71.15 ms，最大 publication latency 为 71.34 ms。两个编码线程同时停顿，不能将它们这段墙钟耗时解释成各自 AV1 工作量。

最终顺序：每个视频线程打开正式容器和 codec → 所有 codec ready → 主动 gc.collect() → Sensor recorder start_episode / X518 有序订阅屏障 → required Sensor ready → 正式帧循环。初始化与 GC 的耗时分别记日志。旧 add_frame() 懒启动仍兼容。

失败与超时阻止录制；取消必须确认所有线程退出后才移除文件。未退出的线程及其路径保留，阻止复用；Dataset 清理失败也会执行硬件断开。

证据：[GC 追踪](prepared_gc_trace/acquisition_runtime.json)、[仅编码器准备](prepared_25_1/hardware_validation.json)、[编码线程阶段追踪](prepared_trace/acquisition_runtime.json)。

## 独立启动对照

baseline 使用当前诊断脚本的 --skip-encoder-preparation，跳过编码器准备和主动 GC，以复现原来的懒启动时序；不是另外切换 checkout。final_25_1 保留了临时编码阶段追踪，其余 final 已去掉该追踪。所有实验保持原编码参数，串行运行，不与 pytest 负载并行。

| 运行 | 首秒 P99 ms | 全程 P99 ms | 最大 ms | >10 ms 数量 | 采集响应 Hz | 通过 |
|---|---:|---:|---:|---:|---:|---|
| [baseline_25_1](baseline_25_1/hardware_validation.json) | 66.349 | 15.619 | 75.218 | 45 | 399.602 | 否 |
| [baseline_25_2](baseline_25_2/hardware_validation.json) | 65.428 | 13.975 | 74.034 | 46 | 399.806 | 否 |
| [baseline_25_3](baseline_25_3/hardware_validation.json) | 64.219 | 14.861 | 73.182 | 46 | 399.595 | 否 |
| [baseline_50_1](baseline_50_1/hardware_validation.json) | 67.574 | 14.715 | 74.861 | 46 | 399.706 | 否 |
| [baseline_50_2](baseline_50_2/hardware_validation.json) | 67.899 | 15.587 | 75.532 | 47 | 399.592 | 否 |
| [baseline_50_3](baseline_50_3/hardware_validation.json) | 67.542 | 15.565 | 75.176 | 46 | 399.890 | 否 |
| [final_25_1](final_25_1/hardware_validation.json) | 2.459 | 0.684 | 8.101 | 0 | 399.606 | 是 |
| [final_25_2](final_25_2/hardware_validation.json) | 1.979 | 0.660 | 8.835 | 0 | 399.593 | 是 |
| [final_25_3](final_25_3/hardware_validation.json) | 1.795 | 1.040 | 9.653 | 0 | 399.795 | 是 |
| [final_50_1](final_50_1/hardware_validation.json) | 2.406 | 1.034 | 9.927 | 0 | 399.722 | 是 |
| [final_50_2](final_50_2/hardware_validation.json) | 1.876 | 1.147 | 8.596 | 0 | 399.902 | 是 |
| [final_50_3](final_50_3/hardware_validation.json) | 2.440 | 0.995 | 8.911 | 0 | 399.712 | 是 |

baseline 每组第一秒有 44–46 个超过 10 ms 的样本，另 baseline_25_2 收尾有 2 个、baseline_50_2 第 5 秒有 1 个。final 六次的采集响应率为 399.59–399.90 Hz；零断序、零队列/IPC 溢出、零无效样本。全部视频逐帧解码、PTS/帧数、主帧/Sync、tactile/Raw 引用和完整事务验证通过。

所有分段使用完整 Raw 数据。首秒以 Raw timestamp_ns - episode_time_ns 推导的 Sensor episode 起点为基准；全程包含开始等待和收尾 Raw，不以首末主帧裁剪，也不使用运行时最近 4096 样本窗口。publication latency = arrival_timestamp_ns - timestamp_ns，是主机采集响应至框架可用的延迟，不是传感器内部转换延迟。

## 连续录制、重录与续录

[生命周期报告](lifecycle_25/hardware_validation.json)：每个 session 连续录制 2 个 episode，首次先丢弃重录，随后 resume 再录制 2 个 episode。每段 10 秒、25 Hz，共保存 1000 主帧、2000 视频帧，4 个 COMMITTED 与 1 个 ABORTED。

| Episode | 首秒 P99 ms | 全程 P99 ms | 最大 ms | >10 ms 样本所在秒/数量 |
|---|---:|---:|---:|---|
| 0 | 1.797 | 0.975 | 13.728 | {'10': 2} |
| 1 | 1.774 | 1.293 | 8.921 | {} |
| 2 | 1.670 | 0.986 | 9.511 | {} |
| 3 | 1.878 | 0.857 | 14.147 | {'10': 2} |

生命周期四段首秒及全程 P99 均通过；全部首秒 >10 ms 计数为零。两个 episode 的收尾（第 10 秒）各出现 2 个 >10 ms 样本，最大 14.15 ms，完整保留在全程统计中。这不是“所有时刻延迟绝对小于 10 ms”的保证。触觉选择年龄满足 100 ms，资源已释放，未修改持久化格式。静态只读诊断数据不是训练演示。

## 复现

每次使用新目录；主 fps 不改变相机的 30 Hz 配置。

```powershell
uv run --no-sync python examples/x518/x518_collection_hardware_smoke_test.py --root outputs/x518_startup_new/final_25_1 --streaming --rate-check --duration-s 10 --fps 25
# 基线：同命令加 --skip-encoder-preparation；50 Hz：改 --fps 50。
uv run --no-sync python examples/x518/x518_collection_hardware_smoke_test.py --root outputs/x518_startup_new/lifecycle_25 --streaming --episodes 2 --duration-s 10 --fps 25
```

## 软件检查

受影响文件 pre-commit（Ruff、Mypy、Bandit 等）通过；文档签名、配置文档和 doctest 列表检查通过。文档导入跳过了未安装的 onnxruntime / unitree_sdk2py；文档覆盖率 54.4%，高于 52% 门槛。使用 uv --no-sync 保持现有环境；interrogate 通过隔离的 uvx 运行。

定向与跨模块回归：[JUnit](tests.xml)，总计 318，失败 0，错误 0，跳过 5。涵盖 codec ready、失败/超时/取消、RGB/depth 编解码、Writer、控制入口、Sensor 事务/只读验证和 Windows acquisition subprocess。未运行无关策略训练全套。
