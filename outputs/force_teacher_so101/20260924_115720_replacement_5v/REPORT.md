# 更换 5V 电源后的主臂只读复测

2026-09-24。用户确认已更换新的 5V 电源。**本轮仍未通过：先在 ID5 腕部旋转关节出现电压错误，结束检查又在 ID6 夹爪出现电压错误。**

## 实际命令

从 C:/Users/BEAR/Desktop/lerobot-force-vla 执行：

```powershell
uv run --no-sync python outputs/force_teacher_so101/20260924_115720_replacement_5v/leader_30hz_retest.py
```

退出码 1，完整输出在 leader_30hz_retest.log。另实际执行了 git branch/status、pyserial 串口枚举及 `uv run --no-sync python -` 离线 trace/序号/有效性校验与汇总；独立审阅核验了全部发送包。没有运行软件全套测试。

保持 force-vla 分支，保留已有未提交改动。当前 COM24 序列号 5B42137843 对应主臂。诊断脚本直接复制上一轮，字节相同，SHA256：
`7fabde716f5be9403403dc67d1a54700dbe4b7777d5f8c6ce0ebef1ace4c3dc0`。

## 结果

| 项目 | 实测 |
|---|---|
| 目标 | 30Hz、60秒；仅主臂，无 X518 和相机 |
| 实测 tick 频率 | 29.9985454519Hz |
| 首 tick 开始至末 tick 完成 | 7.8701426秒 |
| tick 数 | 237；其中完整有效六关节位置快照236个 |
| 首次错误 | 最后一个 tick，ID5 wrist_roll 的 Present_Position：Input voltage error |
| 后续错误 | 结束寄存器检查，ID6 gripper 的 Min_Position_Limit：Input voltage error |
| 发送包 | 2269条，全部 READ 0x02；没有运动、使能或配置写指令 |
| 扭矩使能读回 | 初始及期间8轮，六关节均为0 |
| 校准文件 | 测试前、后及离线复核 SHA256 一致 |
| 串口 | 已关闭 |
| 训练mask | 全false |

第237个tick中，ID5失败反馈的 value 和 response_completed_ns 为 null，成功序号仍为236，没有缓存或零填充。其余五关节该批次位置读取成功。

单独的夹爪附加位置/电压/状态查询共711次均有效，但这不排除其稍后的错误：结束检查在夹爪 Min_Position_Limit 读取时也报告输入电压错误。这个报错表示响应携带电压状态异常，不表示行程参数被改坏。

本轮夹爪有效电压原始值主要为46（235次），另有41和48各1次；这是舵机寄存器反馈，不是适配器端或各供电节点的独立电压测量，也没有取得ID5告警瞬间的电压值。

**结束寄存器检查未完成，没有完整 registers_after；不能宣称硬件寄存器前后完全一致或末尾六关节使能已完整核验。** 程序捕获错误后仍关闭了串口，没有恢复循环。

## 与上一轮比较

| 项目 | 原5V电源 | 用户更换的新5V电源 |
|---|---|---|
| 相同脚本、相同30Hz目标 | 是 | 是 |
| 故障前观测总跨度 | 6.9033秒 | 7.8701秒 |
| 错误关节 | ID6夹爪 | ID5腕部旋转；结束审计ID6夹爪 |
| 是否完成60秒 | 否 | 否 |

不能把约一秒的差异视为改善，也不能仅凭更换电源后复现就确定电源本体、控制板、线束或舵机中的哪一件损坏。多个关节出现电压异常，支持下一步优先检查公共供电路径、控制板供电接头及串接线；需要同条件换线或负载下的节点电压测量进一步定位。

## 本轮新增文件与未执行项

本轮仅在本 outputs 目录新增：

- run_context.json：用户报告的电源更换、目标与时间。
- leader_30hz_retest.py：上一轮诊断脚本副本，未改变测试逻辑。
- leader_30hz_retest.log：命令输出。
- leader_30hz_diagnostic.json / .jsonl：诊断汇总和逐 tick 反馈。
- leader_transmitted_queries.jsonl：逐包发送证据。
- retest_summary.json：离线校验及机器可读汇总。
- REPORT.md：本报告。

没有修改生产代码，没有校准、写入配置或发送动作。日志核验的是本进程的软件发送边界，不是外部总线分析仪采样。主臂先行复测失败，因此没有继续双臂/X518同步采集；上轮X518连接超时状态未在本轮重新验证。未测试相机、带动作遥操作、Teacher闭环、B601或学生训练。这些文件不是训练示范数据。
