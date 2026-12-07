# 2026-10-29 停止标志修复后的空载复测

本报告为既有证据的离线分析，未启动硬件。运行目录为 `outputs/force_teacher_tuning/838b5cb285ee4bbc9cc46f1b94e8e3bc/run/`；其 `result.json` 与 `stream/control.jsonl` 是原始证据。本轮无双摄或录制负载，不是采集验证。

## 故障时间线

空载 FOLLOW 的首末提交相隔 25.4811 s，日志包含 1275 次提交。第 1275 组从 `send_start_ns` 算起的原始截止时间为 20 ms：

| 事件 | 相对组起点 |
| --- | ---: |
| shoulder_pan 进入 / 完成主机写 | 0.884 / 5.907 ms |
| gripper 进入 / 完成主机写 | 17.375 / 17.447 ms |
| 末次接收服务开始 | 19.4391 ms |
| 该次服务观察到驱动队列有 16 字节 | 19.8810 ms |
| 末次接收服务结束 | 20.0575 ms |

末次失败为 `intertick_io: TimeoutError: B601 response arrived after deadline`。队列长度只表示该时刻排队字节数，既没有设备发出时间，也不证明这些字节已构成夹爪反馈。故障清理独立取得七轴新的失能反馈，结果记录 `fresh_disabled_verification_complete=true`、`transport_closed=true`。

## 写入长尾与归因边界

去重每组 generation 后，`control.jsonl` 中有 1275 组、8925 条同时具有写入开始和结束时间的轴命令。各轴写入墙钟平均 0.0943 ms，最近秩 P99 0.2574 ms，15 次超过 1 ms，最大 5.0233 ms 为故障组首轴。其他轴亦有 2–4 ms 以上的样本。写入时间包含 `serial.write()` 和两侧很短的 Python 记账，不包含调用前的校准与安全检查。

本轮未启用原生 API 边界或内核跟踪。PySerial Windows 写入调用 `WriteFile` 并等待 `GetOverlappedResult`，其 Python 墙钟同时可能包含内核完成等待、OS 调度与 ctypes 返回时重新取得 GIL；仅凭本轮数据不能确定 5.0233 ms 中各部分所占时间。先前只读实验出现原生完成等待与 WDF/网络 DPC 时间相关，但不是本轮同一次调用，不能直接套用。

停止标志改动移除了热路径 `multiprocessing.Event.is_set()` 的信号量调用，保留原 20 ms、单 Owner、逐次安全和校准检查。复测仍超时，说明它不是充分修复；也不能据此证明它没有降低相应检查成本。同步串口、减少检查、忽略未完成写入、接受迟到反馈或延长期限均未被本轮证据证明可安全解决问题。

当前需要同一次长写的原生 `WriteFile`、`GetOverlappedResult` 与 Python 进出边界，加上同次线程状态和完成事件，才能区分主要等待层；也需要对候选方案在真实设备上验证。用户要求解决后再进行实机验证，现有离线证据无法补出该次缺失事件，因而目前没有经过验证的完整修复。
