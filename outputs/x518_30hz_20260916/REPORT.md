# 30 Hz 真机验收（2026-09-16）

当前工作区代码（HEAD 708b2ee904f5ea560d72ce8de815255f358288b5 + 未提交的启动/诊断锁修复；关键文件 SHA256 见 summary.json）。

SO101 只读双相机 640×480 / 30 FPS，主录制 30 Hz，X518 process 模式 400 Hz；streaming AV1 preset 12、CRF 30、GOP 2、encoder_threads=2。无动作指令、电机寄存器写入或 Hub 上传。测试串行执行，未并行运行 pytest。

3 次独立进程启动各录制 10 秒；生命周期额外执行连续两个 episode、丢弃重录和 resume 再录两个 episode，每段 10 秒。

完成：True；全部原定验收项通过：True。

| 运行/episode | 帧数 | 实际主循环 Hz | X518 响应 Hz | 首秒 P99 ms | 全程 P99 ms | 最大 ms | >10 ms 数量 | 尾部最大 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [start_1/0](start_1/hardware_validation.json) | 300 | 29.967 | 399.716 | 1.515 | 0.882 | 9.537 | 0 | 9.537 |
| [start_2/0](start_2/hardware_validation.json) | 300 | 29.963 | 399.607 | 3.207 | 0.911 | 9.930 | 0 | 8.782 |
| [start_3/0](start_3/hardware_validation.json) | 300 | 29.968 | 399.908 | 1.559 | 0.825 | 9.309 | 0 | 9.309 |
| [lifecycle/0](lifecycle/hardware_validation.json) | 300 | 29.967 | 399.901 | 1.908 | 0.804 | 8.867 | 0 | 8.774 |
| [lifecycle/1](lifecycle/hardware_validation.json) | 300 | 29.969 | 399.805 | 1.914 | 0.830 | 8.624 | 0 | 8.542 |
| [lifecycle/2](lifecycle/hardware_validation.json) | 300 | 29.969 | 399.899 | 1.494 | 0.847 | 10.165 | 1 | 10.165 |
| [lifecycle/3](lifecycle/hardware_validation.json) | 300 | 29.969 | 399.699 | 2.041 | 0.892 | 9.912 | 0 | 0.881 |

统计包含全部 Raw 数据，首秒基于 Sensor episode 起点；尾部为第 9 秒到取消订阅前的最后一个样本，不丢弃超阈值数据。P99 ≤10 ms 不等于每个样本 ≤10 ms。

共 2100 个保存主帧、4200 个解码视频帧；资源释放：True。

每份原始报告包含逐帧视频解码与 PTS、Raw/Sync/tactile 引用、事务、无效样本、断序、subscriber/IPC 溢出及首秒/全程 P99 检查。静态只读诊断数据不是训练演示；本报告不代表长时间实操或硬实时上界。

超过 10 ms 的样本分布：
- start_1/0：{}
- start_2/0：{}
- start_3/0：{}
- lifecycle/0：{}
- lifecycle/1：{}
- lifecycle/2：{'10': 1}
- lifecycle/3：{}

复现命令（每次使用新 root）：

```powershell
uv run --no-sync python examples/x518/x518_collection_hardware_smoke_test.py --root outputs/new_30hz/start_1 --streaming --rate-check --duration-s 10 --fps 30
uv run --no-sync python examples/x518/x518_collection_hardware_smoke_test.py --root outputs/new_30hz/lifecycle --streaming --episodes 2 --duration-s 10 --fps 30
```
