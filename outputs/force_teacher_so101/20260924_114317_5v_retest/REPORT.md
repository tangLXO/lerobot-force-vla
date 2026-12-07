# 5V 主臂：30Hz 只读复测（2026-09-24）

**未通过持续采集。主臂夹爪 ID6 在约 6.903 秒后再次报告 Input voltage error；同步采集另受 X518 TCP 连接超时阻塞。**

用户已在本轮明确确认主臂为 5V 电源。这是用户提供的供电规格，未用独立电压表核验。主从串口仍为 COM24 / COM13，设备序列号与此前一致。分支 force-vla，HEAD c241b29da6fa12148d2b4af55b75631241dec8f3；保留已有未提交修改。本轮没有改生产代码，没有使能电机、提交动作或调整参数。

## 实际执行命令

从仓库根目录执行：

```powershell
uv run --no-sync python outputs/force_teacher_so101/20260924_114317_5v_retest/retest.py
uv run --no-sync python outputs/force_teacher_so101/20260924_114317_5v_retest/leader_30hz_retest.py
```

两条命令均退出码 1，分别是连接超时和故障检测失败；完整输出在同目录 retest.log、leader_30hz_retest.log。
另通过 `uv run --no-sync python -` 执行了：新诊断脚本生成及 compile 检查、仅 TCP connect 的网络探针、逐 tick 有效性/序号/时间/训练 mask 校验及结果汇总。主臂脚本复用此前 watch_gripper_30hz.py 和已有 ReadonlySO101Bus，新增六关节位置快照、周期使能读取、发送包审计和校准哈希，不另写机器人驱动。

## 1. 双臂 + X518 同步采集尝试

目标为 60 秒、30Hz、无相机。两臂连接、校准只读比对及前后寄存器读取均完成，但采集前出现 TimeoutError。完成 action 读取 0 次，主数据集 0 帧，未进入 episode 采集，不能宣称 Raw/Sync 或 30Hz 同步通过。

独立 TCP 探针连接 192.0.2.1:502 也在约 2.007 秒超时，仅尝试连接，未发送应用协议指令。可确认当前端口连接不可用，尚未确定是 X518 供电、网线还是网络配置原因。

COM24 / COM13 各 90 条 READ，合计 180 条。每臂 36 项审计寄存器前后相等，六关节 Torque_Enable 前后均为 0，校准文件哈希不变，两个串口已关闭。

## 2. 不依赖 X518 的主臂单独诊断

目标 60 秒、30Hz。每 tick 读取六关节位置，另外读取夹爪位置、电压与状态，每 30 tick 读取全部主臂 Torque_Enable。所有 I/O 在同一执行线程串行完成。

| 项目 | 实际结果 |
|---|---|
| 持续时间（首 tick 开始至末 tick 结束） | 6.9032936 秒 |
| 实测 tick 频率 | 29.9989435Hz |
| tick 数 | 208；其中前 207 个完整无告警 |
| 六关节位置快照 | 208 个有效快照 |
| 报错位置 | 第 208 tick 的夹爪补充读取，ID6 |
| 错误 | Present_Position、Present_Voltage、Status 均返回 error byte 1，Input voltage error |
| 其他关节 | 本次位置读取未发现错误；不代表间歇故障永久排除 |
| 有效夹爪电压原始值 | 41–49；204 次为 49，其余 46、48、41 各一次 |
| 故障电压原始载荷 | 38，is_valid=false，不作为有效反馈或独立电压测量 |
| 发送请求 | 2004 条 READ，0 条运动/配置写指令 |
| 主臂使能读取 | 前、后及期间 7 次检查，六关节均为 0 |
| 审计寄存器及校准文件 | 前后相等 / SHA256 不变 |
| 串口资源 | 已关闭 |

最后一次六关节批次读取仍成功，随后同 tick 的夹爪补充读取触发告警，因此“208 个有效位置快照”不等于“208 个健康 tick”。诊断补读的有效序号停留在 207，故障响应时间为 null，没有使用缓存或零填充。出现告警后退出循环；没有重启运动或恢复录制。结束前后寄存器检查成功也不能否定已捕获的瞬时故障。

本次比原同步录制多了每 tick 三条夹爪诊断读取，实测节拍单独报告，不把该负载等同于原双臂 + X518 采集。

## 验证与边界

- 已检查逐 tick 原生位置单位、有效性、主机请求/返回时刻、序号递增及故障时不推进、训练 mask 恒为 false。
- 已核验发送包日志和运行时查询计数；属于本进程发送边界的软件证据，不是外部总线分析仪抓包，也不是连续硬件扭矩测量。
- 未执行软件全套测试、相机采集、带动作的遥操作、Teacher 闭环、B601 实机或学生训练。
- 未生成可用于 Teacher 训练的示范；这些文件只用于诊断。
- 现在仍不能宣称供电问题已修复；建议断电检查供电插头、公共线束及夹爪连接线，并用同电压/同极性的已知正常 5V 电源对比。不要升至 12V 或降低保护阈值。

## 本轮新增文件

全部位于当前 outputs 目录，未覆盖历史证据：

- run_context.json：用户本轮确认的 5V、测试目标与时间。
- retest.py：逐包审计的原 30Hz 同步采集 wrapper 副本。
- retest.log、packet_audit.json、transmitted_queries.jsonl：同步尝试日志与查询证据。
- sync_60s/：未开始 episode 的数据集元数据及 acquisition_runtime.json。
- network_check.json：X518 TCP 连接超时证据。
- leader_30hz_retest.py：本轮主臂独立诊断脚本。
- leader_30hz_retest.log、leader_30hz_diagnostic.json、leader_30hz_diagnostic.jsonl、leader_transmitted_queries.jsonl：主臂诊断、故障样本、逐包记录。
- retest_summary.json：机器可读汇总。
- REPORT.md：本报告。
