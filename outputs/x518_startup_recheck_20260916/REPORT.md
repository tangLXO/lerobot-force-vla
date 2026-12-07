# 启动延迟归因复核与回退判断

2026-09-16。结论：不整体回退启动修复。排除 Windows 进程表扫描后，原始代码仍在 25 Hz 和 30 Hz 各三次有效独立启动中失败。此前将初始延迟直接归为 AV1 过于笼统；至少存在初始化工作与全代 GC 停顿，扫描不能解释全部启动延迟。

## 对照方法

通过 git archive 导出 HEAD 708b2ee904f5ea560d72ce8de815255f358288b5 的完整 src 到 original/src。run_original.py 把它放在 sys.path 首位，日志记录实际导入路径。使用当前已修复进程扫描的只读诊断脚本；原始官方录制入口没有 prepare_episode_recording 调用，原始编码器和诊断实现均未修改。不是只关闭 ready barrier 的近似模拟。原报告 encoder_preparation 字段在此旧代码接入方式下不适用于原始组，应以源码路径与入口为准。

SO101 只读，不发运动指令、改扭矩或上传 Hub。X518 process 400 Hz，双相机 640×480/30 Hz，streaming AV1，配置 preset=12/GOP=2/CRF=30/encoder_threads=2；SVT 日志显示 preset=10，原始与当前组一致。每次录制固定 10 秒，串行运行，无 pytest 并行负载。使用完整 Raw，包括启动等待和尾部。

| 运行 | 首秒 P99 ms | 全程 P99 ms | 全程最大 ms | >10 ms | 通过 |
|---|---:|---:|---:|---:|---|
| [current_25](current_25/hardware_validation.json) | 1.456 | 1.036 | 5.437 | 0 | True |
| [current_30](current_30/hardware_validation.json) | 1.454 | 0.995 | 5.335 | 0 | True |
| [original_25_1](original_25_1/hardware_validation.json) | 38.681 | 18.963 | 74.230 | 48 | False |
| [original_25_2_retry](original_25_2_retry/hardware_validation.json) | 63.643 | 12.942 | 71.938 | 43 | False |
| [original_25_3](original_25_3/hardware_validation.json) | 65.520 | 15.413 | 73.439 | 46 | False |
| [original_30_1](original_30_1/hardware_validation.json) | 63.536 | 13.254 | 71.948 | 43 | False |
| [original_30_2](original_30_2/hardware_validation.json) | 68.465 | 16.202 | 78.408 | 45 | False |
| [original_30_3](original_30_3/hardware_validation.json) | 66.693 | 13.912 | 74.912 | 44 | False |

## 时间线与证据边界

原始 30 Hz 三次的第 2 代 GC 开始于 Sensor episode 后约 361/387/363 ms，分别持续约 73/78/75 ms。25 Hz 首次 GC 位于第 2.815 秒、持续 76 ms，首秒另有 47 ms 最大延迟；另外两次 GC 发生在首秒。这支持“扫描之外仍有真实停顿”，但未分别隔离 GC 和预初始化的收益，不能据此断言两个单项都不可替代。最早约 11 ms 的历史样本没有同期扫描追踪，无法逐条追溯唯一原因。

本次针对用户条件“原代码没问题才恢复”运行真实旧版，六次有效测试均不满足首秒及全程 P99<=10 ms，故不满足整体回退条件；保留现有已验证方案。未改动生产源码。

original_25_2 在录制前 COM24 电机握手未发现 ID 6，无有效录制数据，不计为延迟测试；original_25_2_retry 成功采集替代。全部八份有效报告都完成视频、Raw/Sync/tactile、事务及资源释放检查，旧版本因延迟门槛失败而返回非零。本次没有新增代码，未重跑软件单元测试。

summary.json 保留全部迟到按秒分布与 GC 时间线。旧 25/30 Hz 的大停顿足以否定整体回退；本机短期通过不等于硬实时保证。
