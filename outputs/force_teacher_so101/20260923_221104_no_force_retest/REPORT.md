# 30 Hz 无施力复测：主臂只读（2026-09-23）

**没有向主臂发送力、扭矩、位置目标或使能命令。本次复测以逐条发送包及扭矩使能读回提供软件侧证据；30 Hz 同步采集仍因主臂夹爪电压错误中止。**

用户确认主臂只用于遥操作意图输入，外部电源为 5 V / 3 A。本轮不运行 Teacher、不测试 50 Hz；沿用此前只读范围，两臂都不执行动作。没有接入 B601。

## 实际命令与改动

```powershell
uv run --no-sync python outputs/force_teacher_so101/20260923_221104_no_force_retest/retest.py
```

退出码 1。该脚本调用既有 `x518_collection_hardware_smoke_test.py`，参数为 COM13 从臂、COM24 主臂、X518 `192.0.2.1`，`--no-cameras --rate-check --duration-s 60 --fps 30`。

没有修改生产代码。仅在本输出目录新增：

- `retest.py`：复用原只读入口，在已存在的只读 guard 内侧追加有界（最多 40,000 条）原始发送包记录；每 30 次主臂读取前额外只读检查全部主臂电机 `Torque_Enable`。非零值或读取异常立即停止，不写值纠正。
- `transmitted_queries.jsonl`：逐条串口发送请求的时间、端口、原始十六进制包、指令字节、请求参数和软件写出字节数。
- `packet_audit.json`：指令统计、主臂使能检查、校准文件 SHA256 前后比较、资源状态及采集异常。
- `sync_60s/`：原 recorder 的失败事务和诊断，`retest.log` 保存命令输出；本报告不覆盖既有测试数据。

## 本次实机证据

| 检查 | 结果 |
|---|---|
| COM24 主臂发送 | 798 个包，全部指令 `0x02 READ` |
| COM13 从臂发送 | 774 个包，全部指令 `0x02 READ` |
| 电机 WRITE / REG_WRITE / SYNC_WRITE 等 | 0 |
| 主臂开始时扭矩使能 | 6 个关节均为 0 |
| 运行中使能读回 | action index 0、30、60、90，各次 6 个关节均为 0 |
| 主臂结束时扭矩使能 | 6 个关节均为 0 |
| 两臂目标、模式、偏移、范围等 | 每臂 36 项前后相等 |
| 校准文件 | 两份 SHA256 前后不变 |
| 资源 | 两个串口及 X518 均释放，清理异常为空 |

全部 1,572 个发送包通过独立的 header/length/checksum、READ 指令和完整写出字节数核对。上述是本进程串口发送边界的软件证据，不是外部逻辑分析仪采样，也不表示主臂没有被动机械阻力。

只读主臂入口不调用普通 `SO101Leader.connect/configure`：先安装查询指令 guard，再 `bus.connect(handshake=False)`，读取校准和状态；退出使用 `bus.disconnect(disable_torque=False)`。
日志中的通用 recorder `send` 计时不代表施力：本模式的 `ReadOnlyFollower.send_action()` 只返回动作字典，没有硬件发送；主臂只调用 `get_action()` 读取。SO101 路径没有调用主臂力反馈。

## 采集结果与边界

计划 60 秒，实际约 3.8 秒、113 个完成帧后，在下一批主臂夹爪（ID 6）位置读取中收到：

```text
Failed to read 'Present_Position' on id_=6 after 1 tries. [RxPacketError] Input voltage error!
```

失败样本保留 `value=null, response_completed_ns=null`，本关节序号仍为 113。没有把缓存或原始故障负载当作新有效反馈，没有自动恢复。
事务 **ABORTED**，提交的主 Dataset 为 **0 帧、0 episode**；113 条 motor/Sync 诊断及 Raw spool 计数 1,518 不是成功录制数据集。训练标签仍禁用。

本轮没有复测软件全套测试；核验的是实际发送包、使能读回、失败快照、事务和清理。它证明本测试程序未对主臂施力，同时说明目前仅作位置读取的主臂仍会报告电压异常。具体供电故障原因尚未确诊，不能把它归因于 Teacher 控制或宣称 30 Hz 持续采集通过。
