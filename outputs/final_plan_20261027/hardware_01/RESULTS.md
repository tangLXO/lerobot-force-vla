# 实机验收结果 — 2026-10-27

**当前整体验收未通过。** 已完成短时无接触和一轮移动/接触；相机准备负载阶段出现新的反馈超期。
没有开始正式录制，没有完成三条 60 秒、跨保存 FORCE_TRACK、累计 600 秒或 pilot。

| 试验 | 结果 |
| --- | --- |
| 无接触短测 | 44.878 秒，2243 拍，49.9565 Hz；Owner P99 13.912 ms，最大 16.711 ms；全部短测工程门通过 |
| 第一轮移动/开合/接触 | 124.013 秒，6197 正常拍，49.9621 Hz；Owner P99 14.180 ms；工程时序通过，退出完整 |
| 第一轮力品质 | FORCE_TRACK 总约 8.43 秒，MAE 0.6444 N，Raw 峰值左 11.0325 N、右 11.0138 N；操作者确认为已知接触过冲，未判为物理品质通过 |
| 第二轮，相机已准备、不录制 | 约 147.82 秒正常区间后 tick 7343 反馈超期；完整 Owner 895.701 ms；整体验收失败 |

第二轮故障发生在本拍正常动作提交前。反馈阶段约 865.547 ms；期间 Raw 父进程仍发布 346 个
有效样本，最大 arrival 间隔约 4.003 ms，Raw 中继继续工作，没有同窗口 GC 事件记录。
不能据此断言是 GIL、磁盘或驱动；现有事件还缺少查询前 guard/stat/锁/串口准备的完整分段。

七轴故障后均返回 `LOST_COMM`（13）。失能命令已发送、串口已关闭，但未观察到 `DISABLED`。
只读复核也未通过。操作者确认现场已停稳、支撑正常；控制相关子进程已退出，未自动重启。

当前工作台加载用户原有 `b601_parameters.json`（2 N/50 Hz、Kp 1.7、Ki 12、死区 0.05 N）。
所有限值、期限、校准与数据契约未变；源码仍为 `d8e274f0`，没有为此次失败修改代码或保护。

## 证据

- `short_no_contact_review.json`
- `teleop_round1_review.json`、`teleop_round1_motion_force.json`
- `camera_prepared_failure_review.json`
- `camera_prepared_fault_rows.jsonl`、`camera_prepared_fault_analysis.json`
- `fault_peer_progress.json`、`readonly_fault_snapshot.json`
- 完整会话：`outputs/force_teacher_tuning/cdd12f47aeb146ceb46101892a34b08c/run/`
- 现场操作与后续测量边界：`STATUS.md`

下一次复测前需要定位新的反馈前长停顿并按原恢复流程取得新鲜 DISABLED 证据。
不能以故障前的正常拍 P99 或先前合成测试把本轮改判为通过。
