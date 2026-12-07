**RL 接触丢失运行审计 · 2026-11-05**

本次运行因 `rl_contact_lost` 结束。保存的完整 SAC checkpoint 可以恢复，Replay 保留一次 −2030 的故障终止转移，Sidecar 已提交故障前的实际发送记录。原始运行目录为 [2c42cf30d63c41d79d8905256b5f89d2/run](/C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/force_teacher_tuning/2c42cf30d63c41d79d8905256b5f89d2/run)，机器可读证据见 [result.json](/C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/force_rl/contact_loss_audit_20261105/result.json)。

[last.pt](/C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/force_teacher_tuning/2c42cf30d63c41d79d8905256b5f89d2/run/rl/last.pt) 为 12,060,412 字节的完整 SAC checkpoint，CPU 加载恢复了 Actor、Critic、Target、三个优化器、归一化、输入与动作契约、随机状态及 1,564 行瓶子 Replay。实际完成 1,016 次更新，其中 1,000 次为 Critic 预热，随后完成 16 次 Actor 阶段更新。界面最后收到的状态是 1,010 次，后台状态按十次更新的间隔发布，最终 checkpoint 记录了之后完成的六次更新。保存时还有四个待处理更新批次。

对恢复后的内存副本执行一次 CPU 更新成功，计数由 1,016 增至 1,017。该探针没有写回 checkpoint，源文件大小和修改时间保持一致。

Replay 中只有一个 `rl_contact_lost` 故障终止样本。其动作来自 tick 10697，动作开始时间为 99721280310700 ns，故障由 tick 10698 在 99721294825700 ns 记录。最终奖励为 −2030，`terminated=true`、`truncated=false`、下一观测为空、`bootstrap=false`。对该真实终止行计算 Critic 目标时，临时将 Actor 采样及 Target 推理替换为会抛错的内存检查函数，计算仍成功返回精确的 −2030，自举行数为零。

[Sidecar 数据集](/C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/force_teacher_tuning/2c42cf30d63c41d79d8905256b5f89d2/run/rl/evidence) 的 episode UID 为 `8c840208-e243-4457-b6bd-5351718783ca`，事务为 `COMMITTED`，记录器终态为 `saved`。使用 `SensorStreamReader(episode_index=0, verify="full", cache_mb=0)` 全量验证通过。

| 项目 | 实际证据 |
|---|---|
| 主数据与 Sync | 各 10,695 行，覆盖 tick 3 至 10697，锚点跨度 213.899826 秒 |
| 原生 Raw | 85,614 行，sequence 139 至 85752，约 399.966835 Hz |
| Raw 质量 | 无无效行、序号缺口或订阅溢出 |
| 对齐检查 | 全部 tactile 与 Raw 精确一致，全部状态和实际发送动作与 Owner 记录的 float32 值一致，Sync 引用均满足采集及发布时间因果性 |
| 单侧 Raw 峰值 | 左 5.061212 N，右 5.038657 N |
| 关闭情况 | writer lock、active transaction pointer 均不存在，staging 为空 |

读取前后比较了 Sidecar 全部文件路径、大小及修改时间，结果一致。BenchTrace 的 `control.jsonl` 和 `raw_force.jsonl` 文件大小及 SHA-256 均与 manifest 相符。BenchTrace 共保留 10,700 行控制证据，其 manifest 按本次故障结局标记 `complete=false`、`terminal_state=FAULT`。故障诊断保留在 BenchTrace，已提交的 Sidecar 主帧截止于故障前最后一次实际发送。

| 本次观察阶段 | 原生力证据 |
|---|---|
| 5 N BC 接管 | 545 个控制点，跨度 10.880282 秒，4,352 条 Raw，平均力 MAE 为 0.038699 N，全部 Raw 平均力处于 5 ± 0.2 N |
| 确定性 BC 控制下的 Critic 预热 | 1,002 个控制点，跨度 20.019868 秒，8,007 条 Raw，平均力 MAE 为 0.014872 N，全部 Raw 平均力处于 5 ± 0.2 N |
| SAC 探索执行 | Owner 执行 `sac:1000` 的 16 个随机动作，期间目标由 5 N 切换到 1 N，实际速度范围为 −662.714 至 +469.695°/s，随后触发接触丢失 |

Checkpoint 已记录 16 次后续策略更新，Owner 本次实际使用的随机策略版本仍为 `sac:1000`。尚未执行这些后续更新产生的新权重，也未完成自动冻结评估。本次可用结果是 5 N 确定性 BC 保持、完整 Critic 预热、SAC 更新及故障保存链路证据，完整 1–10 N 闭环性能仍未得到验证。

![SAC 阶段进入后的原生力、目标和实际发送速度](/C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/force_rl/contact_loss_audit_20261105/transition.png)

图中时间零点为首个随机 SAC 动作 tick 10682；SAC 阶段状态提前一个周期、于 tick 10681 切换。

关闭证据记录了串口传输已关闭、夹爪失能指令已提交，并观测到 disabled feedback。日志中的 `hardware_ack` 仍为 `unknown`、`hardware_stop_confirmed=false`，本审计只读取磁盘证据。审计文件为本目录下的 `result.json`、`REPORT.md` 与 `transition.png`。
