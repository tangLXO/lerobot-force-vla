# 人工张开参考交接与主臂 50 Hz 转发修复

本轮只处理这两个问题。所有验证均离线或使用纯模拟设备，没有打开真实机械臂、主臂、相机或 X518，也没有运行模型训练。实际硬件仍由操作者启动验收。

## 改动

人工张开从 FORCE_TRACK 转入 FOLLOW_WAIT_CLEAR 时，先从候选参考中移除旧目标相对新鲜实测位置的闭合领先，再沿用原跟随速度生成目标。`q_prev_sent_deg` 仍是上一拍真实提交值；新增 `delta_manual_open_deg` 记录这部分修正，实际命令增量和提交标签不被改写。

总增量继续经过原 Safety 限制。若原有限幅使目标仍落在实测位置的闭合侧，发送前转入故障处置；若驱动回执又将目标裁到闭合侧，则保留实际回执并触发故障，不确认交接成功。已有打开方向领先不会被拉回。普通 FOLLOW、后续 FOLLOW_WAIT_CLEAR、接触接管、I-P 控制、主动 RELEASE、人工结果和保存语义保持。

主臂每次有效采样完成后，由采样线程直接发布到 Owner 的有界输入邮箱，普通协调循环只检查健康状态。显示、预览和保存协调中的 `Event.wait` 不再决定主臂转发频率。采样采用 50 Hz 绝对期限，超期跳过已过的采样槽，不补读。启动发布与采样发布串行去重，保留原请求/响应时间、源序号、TTL 和 epoch；启动前仍重新检查源有效性，停止、故障和正常释放关闭时停止转发。

硬件命令仍只由 Owner 发出，采样线程的发布不调用电机接口。回调失败会终止并标记该源失效；关闭失败仍保留资源责任。

## 原录制输入的离线重算

以下只恢复记录中的接触状态、前一主臂输入与当前输入，计算新候选并经过原 Safety；没有发送命令，也没有预测真实力峰值。

| 原失败点 | 实测角度 | 原提交目标 | 修复后的 Safety 目标 |
| --- | --- | --- | --- |
| `e985ffb7`，tick 2744 | -27.6162° | -22.4006°（偏闭合） | **-29.6415°（张开侧）** |
| `da63a040`，tick 908 | -28.4468° | -20.3146°（偏闭合） | **-30.4951°（张开侧）** |

三条录制中的 5 个人工张开切换点均重算通过，保留真实上一拍提交值；实际参数下没有放宽限幅。方向镜像、已有打开方向领先、保护限幅冲突、伪造修正量、未知提交以及驱动异常裁剪均有回归覆盖。

## 纯模拟面板路径与 Recorder 验证

使用实际 `lerobot_force_teacher.run(live=...)`，模拟七轴、约 4 ms 的主臂读取、400 Hz 力和两路 640×480 / 50 Hz 图像，经过真实 Recorder、编码、落盘与核验。不是只测一个独立计时循环。

| 场景 | 主臂转发 | 间隔 P99 / 最大 | 响应完成到发布 P99 | 录制帧数 |
| --- | --- | --- | --- | --- |
| 正常面板状态处理 | **49.9977 Hz** | 21.06 / 21.42 ms | 0.22 ms | 613 |
| 每次状态处理人为阻塞 80 ms | **49.9983 Hz** | 21.09 / 21.62 ms | 0.29 ms | 614 |

两场景均无有效源样本漏转发，源序号有序且不重复、原始采集时间未刷新；七轴 Owner 约 50 Hz，录制与现有时序门槛通过。上述数值仅为本机纯模拟结果，不能替代新版本的真实 B601/102 验收。

## 回归与保留项

- 最终完整相关模块回归：**1978 passed / 1 skipped / 0 failed**，277.08 秒。日志和 JUnit 见同目录 `regression_final.log` 与 `regression_final.xml`。
- 适用 Ruff、格式、typos、pyupgrade、Bandit、gitleaks、mypy 检查通过。
- Kp/Ki、目标力、接触阈值、跟随速度、硬力限、其他保护参数没有修改；五份原个人参数、相机绑定和校准文件的 SHA-256 与本轮备份一致。
- 旧录制和原始故障证据未修改。新增诊断字段不改变主表和 Sidecar 的版本、维度与既有字段语义。

备份位于 `C:/Users/BEAR/Desktop/lerobot-force-vla-backups/handover_forward50_20261024_db1c134e/`，171 个文件已逐项回读校验。当前工作区的原有改动保留，本轮没有提交或推送。

## 实机边界与下一步

下次实机前，请先停止并断开旧会话，关闭旧面板，再从 [原启动器](<C:/Users/BEAR/Desktop/lerobot-force-vla/run_force_pos_teacher.bat>) 重新打开，以加载新代码。实机由操作者完成。

本轮不改变 5 N 重接触阶段的 I-P 参数。原记录中的重接触振荡是否改善、人工张开后的实际力峰值、执行延迟与手感，都需要新的实机录制确认；离线候选修正不证明物理瞬态已消失。实机仍按原硬力限和停止策略工作。

证据：[逐文件差异](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/handover_forward50_fix_20261024/changes.patch>) · [录制输入重算](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/handover_forward50_fix_20261024/recorded_handover_replay.json>) · [转发测试](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/handover_forward50_fix_20261024/benchmark_latest.json>) · [参数与校准哈希检查](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/handover_forward50_fix_20261024/protected_files.json>)。
