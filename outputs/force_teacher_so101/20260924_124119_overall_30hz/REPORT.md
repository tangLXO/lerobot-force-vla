# SO101 主从臂 + X518：30Hz 整体只读复测

2026-09-24。**本轮60秒静态只读同步采集、数据落盘和独立回读通过；未再出现舵机电压错误。** 这个结论不扩大到相机、运动、负载、长期稳定性或Teacher闭环。

沿用用户此前确认的主臂5V供电；本轮未独立测量电源。COM24主臂序列号5B42137843，COM13从臂序列号5AE7044115；X518地址192.0.2.1:502本轮连接成功。仓库仍为force-vla，HEAD c241b29da6fa12148d2b4af55b75631241dec8f3，已有修改全部保留，本轮未改生产代码。

## 实际命令

仓库根目录：

```powershell
uv run --no-sync python outputs/force_teacher_so101/20260924_124119_overall_30hz/retest.py
uv run --no-sync python examples/x518/x518_collection_hardware_smoke_test.py --verify-only --rate-check --no-cameras --duration-s 60 --fps 30 --root outputs/force_teacher_so101/20260924_124119_overall_30hz/sync_60s
```

两条命令退出码均为0。第二条不连接硬件；运行前后逐文件比较，数据目录13个文件的路径、大小、mtime及SHA256完全一致。另执行git分支/状态检查、文件哈希、pyserial设备枚举，并以 `uv run --no-sync python -` 完成落盘Raw尾段时序统计、事务核验和汇总。没有重跑软件全套测试。

wrapper与前次同步诊断字节相同，SHA256：
`a237844673830b0a7016fdb4c7fd26b24d024b4f4b3d666f81fef4e7606f1a1f`。

## 实机及数据结果

| 项目 | 结果 |
|---|---|
| 主采集目标 | 30Hz、60秒、无相机 |
| 主数据集 / Sync / 关节trace | 各1800帧 |
| 主帧实际频率 | 29.991464Hz |
| 主臂有效反馈批次 / 实测频率 | 1800 / 29.992225Hz |
| 从臂有效反馈批次 / 实测频率 | 1800 / 29.991465Hz |
| 全部关节位置读取 | 21600次，全部有效 |
| 电压告警 | 本轮未出现 |
| X518设备报告 / 配置采样率 | 400Hz / 400Hz |
| 已存Raw样本 / 实测主机响应频率 | 24022 / 399.949106Hz |
| Raw无效样本 / 序号缺口 | 0 / 0 |
| Raw和Sync队列溢出 / IPC溢出 / 传输缺口 | 均0 |
| 力样本发布延迟P99 / 最大 | 0.504479ms / 1.8282ms（已存episode） |
| 主帧选择的力样本年龄P99 / 最大 | 2.756573ms / 3.5437ms |
| 数据事务 | 1个COMMITTED，主Dataset 1800帧 |
| 落盘和独立回读 | 均通过 |

X518首秒发布延迟P99/最大为0.407162/0.5611ms；末秒为0.620133/0.7289ms。已存Raw中发布延迟超过10ms的样本为0；响应间隔超过4.5ms有3次，最大响应间隔6.0401ms。因此通过既有采集门限不表示每次采样都严格按2.5ms完成。

**全生命周期边界：** 关闭前最终滚动诊断的发布延迟P99为8.969805ms、最大37.3621ms。该统计包含录制窗口外的采集样本；这些较大值不在已存episode的Raw中（其最大为1.8282ms）。不能把本轮“已存数据采集通过”宣称为“全生命周期发布延迟均低于10ms”或硬实时通过；精确定位该尾部延迟需另做生命周期诊断。

## 只读审计和训练边界

- 主臂11250包、从臂10890包，共22140包，全为READ 0x02。逐包头、长度、校验和、寄存器参数及完整8字节写出均通过独立校验，与运行时guard计数一致。
- 两臂各36项审计寄存器前后一致。扭矩使能前后均为0；主臂期间60轮检查也均为0。
- 两份校准文件的前、后及离线复核SHA256一致；所有串口与Sensor资源已释放，cleanup_errors为空。
- 所有位置序号连续，逐读时刻与对应实际请求包相符；失败没有被缓存或零值替换。
- Sidecar v2保留：state六维机器人状态，tactile双侧当前语义力N，历史仅在sensor_windows。回读验证主帧、Sync引用、Raw及历史窗口一致。
- 本次两臂12维位置全程各只有一个值，属于静态诊断。action保存的是主臂读取位置，未执行；label_valid、training_mask、teacher_training_mask全为false。不是遥操作任务示范或Teacher训练标签。
- 发送日志是本进程软件边界证据，不是外部总线分析仪采样或连续实测扭矩。

## 本轮新增文件

全部位于当前outputs目录，历史证据未覆盖：

- run_context.json：范围、目标与时间。
- retest.py：原同步诊断wrapper副本，测试逻辑未变。
- retest.log、packet_audit.json、transmitted_queries.jsonl：命令、使能/校准审计及逐包证据。
- sync_60s/：已提交主Dataset、Sidecar v2 Raw/Sync、关节trace、事务及验证报告，共13个文件。
- sync_60s.startup-probes/：原入口生成的本地零行Parquet启动探针，不是真实样本。
- verify_only.log、readonly_verification.json：独立回读和文件不变性证据。
- overall_summary.json：机器可读汇总。
- REPORT.md：本报告。

本轮未测试相机、带动作遥操作、Teacher闭环、B601或学生训练；未上传Hub，未做长期稳定性验收。当前结论是“这一次60秒双臂+X518静态只读链路通过”，不是电源或舵机永久修复的证明。
