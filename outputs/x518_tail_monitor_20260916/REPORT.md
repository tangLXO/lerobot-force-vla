# X518 收尾延迟：监控干扰修复与数据影响

2026-09-16，Windows 本机，SO101 只读，双相机 640×480 / 30 FPS，X518 process 400 Hz，streaming AV1 与原编码参数。每组连续两段、重录和续录，共四个保存 episode，每段 10 秒。实验串行，不与软件测试并行。

## 数据影响

原 30 Hz lifecycle episode 2：迟到 sequence=4070，measurement=10051.5583 ms，arrival=10061.7233 ms；最后主帧 anchor=10019.9202 ms。该样本未被任何 Sync 引用，最后帧 tactile 所选样本年龄为 1.0013 ms。它完整存在 Raw 中，但在最后一帧之后才采集，不能进入此前帧的因果历史窗口；因此未改变现有主帧的动作、tactile 或 sensor_windows，不需要删除或重新录制这份诊断数据。

这不意味着任意迟到都无影响：若迟到发生在录制中，因果选择可能使用更旧的力数据，增大年龄；框架必须保留真实 arrival 时间，不能回填为 measurement 时间。Raw 分析若忽略 availability 约束，仍可能造成未来信息泄漏。

## 复现来源

诊断脚本内存监控每 5 秒调用 psutil.Process.children()，Windows 实现扫描进程表。基线追踪显示扫描耗时约 8.6–11.5 ms；其中一段收尾扫描在 10051.10–10061.29 ms，而迟到样本 measurement=10051.4396 ms、publication latency=10.3722 ms。另一段扫描 10051.99–10062.16 ms，与 10.1343 ms 迟到重合。第 5 秒也出现同类干扰。此周期扫描来自诊断工具，正式 lerobot-record 没有这段内存监控。

修改 examples/x518/x518_collection_hardware_smoke_test.py：使用 multiprocessing.active_children() 的已知受管工作进程创建句柄，周期监控只调用这些句柄的 memory_info()。保留父进程及受管子进程 RSS，报告明确 memory_scope 与 PID；不扫描全系统进程表，不改停止边界、不移除尾部 Raw、不修改时间戳或放宽 10 ms 阈值。

## 同流程对照

| 运行/episode | 全程 P99 ms | 全程最大 ms | 尾部 P99 ms | 尾部最大 ms | 尾部 >10 ms | 录制内进程表扫描 |
|---|---:|---:|---:|---:|---:|---:|
| [baseline/0](baseline/hardware_validation.json) | 0.741 | 8.949 | 0.633 | 0.943 | 0 | 2 |
| [baseline/1](baseline/hardware_validation.json) | 0.814 | 10.372 | 2.013 | 10.372 | 1 | 3 |
| [baseline/2](baseline/hardware_validation.json) | 0.745 | 10.323 | 0.901 | 8.979 | 0 | 3 |
| [baseline/3](baseline/hardware_validation.json) | 0.910 | 10.134 | 1.372 | 10.134 | 1 | 3 |
| [fixed_30_1/0](fixed_30_1/hardware_validation.json) | 0.786 | 2.994 | 0.627 | 0.885 | 0 | 0 |
| [fixed_30_1/1](fixed_30_1/hardware_validation.json) | 0.868 | 2.052 | 0.768 | 0.944 | 0 | 0 |
| [fixed_30_1/2](fixed_30_1/hardware_validation.json) | 0.841 | 3.491 | 0.692 | 0.958 | 0 | 0 |
| [fixed_30_1/3](fixed_30_1/hardware_validation.json) | 0.863 | 2.149 | 0.852 | 1.249 | 0 | 0 |
| [fixed_30_2/0](fixed_30_2/hardware_validation.json) | 0.704 | 2.070 | 0.531 | 0.824 | 0 | 0 |
| [fixed_30_2/1](fixed_30_2/hardware_validation.json) | 0.635 | 1.696 | 0.777 | 1.656 | 0 | 0 |
| [fixed_30_2/2](fixed_30_2/hardware_validation.json) | 1.017 | 7.702 | 0.894 | 1.171 | 0 | 0 |
| [fixed_30_2/3](fixed_30_2/hardware_validation.json) | 0.799 | 3.811 | 0.627 | 0.759 | 0 | 0 |
| [fixed_25/0](fixed_25/hardware_validation.json) | 0.772 | 1.942 | 0.378 | 0.843 | 0 | 0 |
| [fixed_25/1](fixed_25/hardware_validation.json) | 0.758 | 2.199 | 0.866 | 1.263 | 0 | 0 |
| [fixed_25/2](fixed_25/hardware_validation.json) | 0.992 | 3.405 | 1.151 | 1.839 | 0 | 0 |
| [fixed_25/3](fixed_25/hardware_validation.json) | 1.051 | 4.244 | 1.137 | 1.360 | 0 | 0 |

尾部为第 9 秒起直到取消订阅前最后 Raw 样本，全程也不截剪。summary.json 包含每个迟到样本是否被 Sync 引用的审计。monitor_timing.json 保留扫描、内存读取、主循环和 unsubscribe 时间线。

各组原验收报告检查全部视频帧解码及 PTS、主帧/Sync/Raw/tactile 对齐、事务、零断序/无效/溢出与资源释放。测试为静态只读诊断，不是训练示范；短期通过不能给出操作系统硬实时保证。

## 验证结论

修复后 30 Hz 两轮、8 个保存 episode，共 2400 主帧；25 Hz 一轮、4 个保存 episode，共 1000 主帧。各轮还执行一次重录丢弃，并覆盖同进程连续 episode 与续录。所有保存 episode 的第一秒及全程 P99 均低于 10 ms，完整 Raw 的 >10 ms 样本为零。

30 Hz：全程 P99 范围 0.636–1.017 ms，第一秒 P99 最大 2.137 ms，全程最大 7.7025 ms，尾部最大 1.6556 ms。25 Hz：全程 P99 范围 0.758–1.051 ms，第一秒 P99 最大 1.604 ms，全程最大 4.2441 ms，尾部最大 1.8385 ms。

实测响应率 399.502–399.895 Hz；零断序、零无效、零 IPC/Raw/Sync 溢出。最大 tactile 选择年龄 4.2042 ms，低于现有 100 ms 限制。全部双相机视频解码、PTS、主帧/Sync 数量及 tactile 引用一致，事务提交和资源释放检查通过。

此前 25 Hz 的四条 11.853–14.1467 ms 尾部迟到样本也都在最后主帧之后 38.449–42.908 ms 才采集，未被 Sync 引用，因果窗口不受影响。与原 30 Hz 样本一起记录于 previous_data_audit.json。

本次新增监控测试与 X518 并发诊断回归：4 passed（tests.log、tests.xml）。覆盖仅访问给定进程句柄（禁止 children()）、已退出/权限拒绝的监控对象，以及诊断计算不阻塞发布锁。受影响脚本和测试的 pre-commit 检查全部通过，git diff --check 通过；质量输出见 quality.log。
