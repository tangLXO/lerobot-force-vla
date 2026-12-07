# Owner / Recorder 锁与最终 fence 只读复核

2026-10-25。生产源码保持冻结；本轮没有运行新测试、负载或硬件操作。
下列测试名称指已有回归证据，本轮没有重跑。未将静态可能性当作既有暂停的根因。

## 已核对的常态锁链

| 路径 | 代码位置 | 结论与已有证据 |
| --- | --- | --- |
| Owner condition → 订阅队列 mutex | `src/lerobot/force_control/owner.py:39`、`:229`、`:237`、`:263` | 入队为 `put_nowait`；出队先释放队列 mutex，再深拷贝。公开快照读取也在释放 Owner condition 后拷贝（`:510`–`:516`）。已有 `tests/force_control/test_owner_publication.py:45`、`:87` 的 Event/barrier 回归覆盖慢拷贝不持这些锁。 |
| 图像冻结与订阅 | `src/lerobot/force_control/demonstration_process.py:214`、`:325`；`owner.py:357`–`:378` | 录制准备订阅时存在 image lock → Owner condition 顺序，但 Owner 图像冻结只尝试非阻塞获取 image lock，且 Runtime 在 Owner condition 外执行，未发现阻塞反向边。已有 `tests/force_control/test_owner_process_integration.py:285` 覆盖争锁立即返回旧引用。 |
| 提交锁与 mailbox | `owner.py:483`–`:505`；`src/lerobot/force_control/runtime.py:116`–`:221` | 提交锁保护版本与 intent 构造，mailbox 锁只读写固定槽。Owner 读取 mailbox 不需要反向获得提交锁；没有看到常态持锁 I/O 或闭环锁序。 |
| 审计入口与磁盘写入 | `src/lerobot/force_control/trace.py:293`、`:297`、`:307`–`:340` | Owner 仍同步深拷贝普通审计行，再进入有界队列；正常行的 JSON 和磁盘写在 worker。队列满明确失败，不转为 Owner 等待。GIL 消耗存在，但不能从正常大小行及 wall span 推出 60 ms CPU 工作。 |
| Recorder 像素池与消费 | `src/lerobot/force_control/recorder_protocol.py:18`、`:46`–`:104`、`:123`–`:141`；`recorder_process.py:488`–`:508` | 像素复制与引用管理在 Recorder 的本地 RLock 内；先 pin 选中引用，再释放旧引用。像素锁不跨进程共享给 Owner；控制交付只传描述符。编码背压和池争用可能延迟 Recorder，但没有直接形成 Owner 的跨进程持锁等待。 |
| 保存/排空/退出 | `demonstration_process.py:349`–`:380`、`:383`–`:416`；`recorder_process.py:918`–`:969` | 封口、停止接收线程、Raw 排空及进程 join 在协调线程；没有把这些等待放进 Owner condition。接收退出不确定时保留资源，进程真正退出码必须为整数 0。 |

## 最后 fence 的实际边界

`owner.py:301`–`:321` 在 `_publish` 外层返回并重新获得 Owner condition 后采样
`full_owner_completed_ns`，同时保留较早的 `completed_ns` / `duration_s` 含义。
已有 `test_seal_waits_for_outer_publication_receipt_and_detects_late_tail`
（`tests/force_control/test_owner_publication.py:162`）证明封口等待外层返回，且能记录该边界的截止超时。

这个采样点之后仍有 `_seal_locked`、通知等待者以及调度循环收尾。
因此它是明确的测量 fence，不能证明 fence 之后再也不会被 OS 抢占；向采样点之后任意注入停顿，
只能证明所有离散计时都有尾部边界，不能证明当前代码存在真实的 60 ms 阻塞链。
本轮没有以此为理由更改时间字段、封口、保护期限或算法。

## 独立条件性待办：Sensor 发布锁内同步告警

`src/lerobot/sensors/sensor.py:215`–`:242` 在 publication condition 内调用
`subscription.diagnostics.observe`（`:238`）；
`src/lerobot/sensors/diagnostics.py:27`–`:35` 只在队列超过 75% 时同步调用 `logger.warning`。
若日志 handler 确实阻塞，就可能持住 Sensor 发布锁，使 Owner 的
`read_latest_before`（`sensor.py:411`）等待该锁。

可独立证明的方法是用假订阅和 Event 控制的慢 handler，验证因果读在 handler 释放前拿不到锁。
但当前没有队列超过 75% 或慢 handler 的故障证据；这种锁等待也不能直接解释既有两个进程同时
Ready 的签名。按根代理要求，仅记录独立健壮性待办；没有运行该 barrier 测试或修改源码。

## 证据结论

没有从现有常态锁序发现可解释既有约 60 ms 暂停的闭环锁链。
尤其不能通过静态 Python 代码推断两个独立进程同时 Ready、却未取得预期执行进展的原因。
两轮跟踪长测结果与后续无跟踪对照必须按各自严格验收记录解释；不能为得到通过结果而猜测性改写 Python。
