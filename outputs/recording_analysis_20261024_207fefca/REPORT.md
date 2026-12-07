# 实录分析：2 N 已保存样本与两次 5 N 超力停止

分析对象为 2026-10-24 最新三次录制。最后一条 UID 为 `207fefca-0765-4a44-844a-e2b6cf9d610e`，对应控制会话 `6626bc613b274b488add9b57aeecafd1`。本次只读分析，没有操作设备、运行训练、修改控制代码或调整参数。

**结论：最后一条 2 N 数据完整，Owner 与七轴提交时序合格；两次 5 N 记录暴露了人工张开接管的参考交接问题，以及重接触瞬态的明显振荡。此外，主臂源采样接近 50 Hz，但进入 Owner 的新输入约 32 Hz，面板转发循环存在额外限频。**

用户已确认：两次超力停止前正在手动张开主夹爪；front 相机被遮住尚未打开。黑色画面不作为设备故障或文件损坏判据。

## 三次记录分别是什么结果

| UID 前缀 | 目标力（左右均值） | 记录区间 | 已组帧数 | 状态 |
| --- | --- | --- | --- | --- |
| `e985ffb7` | 5 N | 22.72 s | 1136 | 左侧硬力限触发，episode 不完整 |
| `da63a040` | 5 N | 12.66 s | 633 | 左侧硬力限触发，episode 不完整 |
| `207fefca` | 2 N | 24.40 s | 1221 | 完整保存，人工结果为 success |

前两行是失败附件中已组装的帧，不能累计为已提交训练数据。主表实际只有 **1 个 episode、1221 帧**。失败证据保留，未删除或修复为“成功”。

## 最新 2 N 片段：数据和发送时序

| 检查项 | 结果 |
| --- | --- |
| 主帧 / 控制频率 | 50.00058 Hz |
| 七轴实际软件提交 | 各轴 49.99986–50.00078 Hz；1221 × 7 = 8547 条 success 回执 |
| 逐轴提交间隔 | 各轴 P99 最差 23.17 ms，最大 25.25 ms，满足 P99 ≤24 ms、最大 ≤40 ms |
| 决策间隔 | P99 21.35 ms，最大 22.04 ms |
| 完整 Owner 工作时间 | P99 12.02 ms，最大 14.12 ms |
| 录制区间 | 零漏槽、零末尾缺槽、零正常截止超时、无 unknown 动作提交 |
| X518 | 约 399.84 Hz；两个完整 10 秒窗口为 399.6 / 400.0 Hz；Raw 无序号缺口、无队列溢出 |
| 当前力年龄 | P99 3.75 ms，最大 6.20 ms |
| 前景相机实际捕获 | 50.065 Hz；221/1221 次因果选帧复用，约 18.10% |
| 腕部相机实际捕获 | 50.057 Hz；202/1221 次因果选帧复用，约 16.54% |
| 文件与引用 | 视频逐帧解码、主表、Teacher 附件、Raw/Sync 与当前力引用核验通过 |
| 维度 | Robot 状态 7 维、动作 7 维、当前力 2 维、独立目标力 1 维 |

这证明本片段的真实主机提交及采集链路工作正常，不等同于硬件逐命令 ACK、每步机械到位或所有物体工况均已通过验收。`hardware_ack=unknown` 保持原值。

本次主要运动在腕部和夹爪。实测位置范围约为：肩转 0.63°、肩抬 0°、肘 0.15°、腕屈 14.08°、腕偏 8.33°、腕转 7.41°、夹爪 171.99°。因此不能把本条当成前三个大臂关节的大范围跟随验收。

## 最新 2 N 片段：夹爪逻辑和标签

以第一条录制决策为 t=0：

- **0–12.46 s：FOLLOW**，普通跟随，左右力接近空载零点。
- **12.46 s：接触接管**，进入 FORCE_TRACK。继续闭合主夹爪时，从夹爪没有继续直接追主爪，而是保持目标力。
- **12.46–15.50 s：力控约 3.04 s**。单侧 Raw 峰值约 **2.486 N**，相对 2 N 目标超出约 0.486 N；包含接触瞬态的时间加权平均绝对误差为 **0.141 N**。力控最后 1 秒平均力为 **1.984 N**、平均绝对误差约 **0.016 N**，处于当前 0.05 N 积分死区内。
- **15.50 s：人工张开被识别**，进入 FOLLOW_WAIT_CLEAR；约 **80 ms** 后选中力样本低于 0.1 N 接触阈值。
- **15.66 s：恢复 FOLLOW**，随后为普通跟随与张开后的运动，末尾没有残留力控接管。

附件保存了 1061 拍普通跟随（`capture_stage=approach`）、1 拍接触转换、151 拍力控标签、8 拍人工张开等待清除。这里 `approach` 是现有标签对 FOLLOW 的归类，不意味着这些帧都在物理接近物体。

`normal_release_completed=false` 并不是保存错误：该字段描述主动 RELEASE 完成，本次按人工张开后保存。保存后控制会话继续了约 25.06 s，最终因 `user_stop` 结束；录制区间本身没有故障。最终记录有七轴新鲜 DISABLED 反馈及串口关闭证据。

![最新片段时序](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/recording_analysis_20261024_207fefca/latest_timeline.png>)

## 两次 5 N 为什么在人工张开时超力

**人工张开意图识别正确，问题出现在位置参考交接。** 当前跟随分支从上一拍已提交目标 `q_prev_sent_deg` 向主夹爪目标限速移动。进入人工张开时没有消除力控阶段遗留的“目标比实测位置更闭合”的差值。

以第二次失败为例，当前 `close_sign=+1`，角度增大表示更闭合：

| 切换瞬间的量 | 数值 |
| --- | --- |
| 主夹爪映射目标 | -32.40°，已经在实测位置的张开侧 |
| 从夹爪实测位置 | -28.45° |
| 上一拍力控提交目标 | -18.27°，领先实测约 10.18° |
| 以 100°/s 跟随限速回退一拍后的提交目标 | -20.31° |
| 新目标相对实测位置 | 仍在更闭合一侧约 **8.13°** |

因此，虽然目标数值已从 -18.27° 往张开方向减少，电机看到的 -20.31° 目标仍要求从当时的 -28.45° 继续闭合。随后的实测位置确实向更闭合侧移动，平均力从 **1.98 → 7.56 → 12.01 N** 上升，约 **59 ms** 后触发左侧 **14.71 N** 硬限。第一次失败的同类切换仍有 **5.22°** 闭合领先，约 **40 ms** 后触发硬限。

这五次人工张开切换的候选值，均能用当前源码公式和原始记录输入离线重算一致。关键实现位于 [teacher.py 的跟随候选分支](<C:/Users/BEAR/Desktop/lerobot-force-vla/src/lerobot/force_control/teacher.py:401>)。接触接管分支已有闭合领先消除，而人工张开交接尚未做同类处理。

故障附近的独立 Raw Trace 包含停机请求之后的短时响应：两次左侧峰值分别约 **16.46 N / 17.00 N**，右侧也升到相近水平。虚线 FAULT 表示软件故障事件，不表示机械力在该瞬间已经归零。两次都有后续七轴 DISABLED 反馈与串口关闭证据；硬件 ACK 仍为 unknown。

另外，**5 N 重接触时已经存在明显振荡**：力在接近 0 与约 12.5 N 间变化，位置候选单拍增量达到约 -12～+15°。第二次录制的开头曾稳定保持 5 N（约 4.995–5.002 N），重接触后才出现大幅波动。因此不能简单概括为“5 N 一定无法保持”；需要分别处理重接触瞬态和人工张开交接。2 N 片段切换前目标与实测只差约 0.015°，限速后的目标直接落到张开侧，力正常下降。

`teacher.py` 与 `safety.py` 的哈希仍与统一 50 Hz 清理前备份一致，相关公式不是此次清理新加入的分支。这不证明改变控制周期对动态响应完全没有影响；本组记录没有相同工况下的旧频率对照。

![人工张开前后对比](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/recording_analysis_20261024_207fefca/manual_open_comparison.png>)

## 主臂源采样与输入转发需要分开看

主臂源序号跨度及响应时间给出的采样率约 **49.21 Hz**。但是 1221 个控制拍只使用了 **785 个不同的主臂样本**，约 436 拍（35.7%）沿用了上一条输入，实际新输入更新约 **32.1 Hz**。输入响应年龄 P99 为 **46.19 ms**，最大 **50.59 ms**。

原因定位到面板运行路径：[_publish_leader 被放在协调循环中](<C:/Users/BEAR/Desktop/lerobot-force-vla/src/lerobot/scripts/lerobot_force_teacher.py:577>)，循环尾部使用 [live.stop.wait(20 ms)](<C:/Users/BEAR/Desktop/lerobot-force-vla/src/lerobot/scripts/lerobot_force_teacher.py:681>)。本机纯计时测试中，`multiprocessing.Event.wait(20 ms)` 的中位等待为 **31.51 ms**，与记录中的约 32 Hz 更新相符；同一测试 `time.sleep(20 ms)` 中位值约 20.50 ms。

Owner 的独立绝对时间槽仍按 50 Hz 提交，因此发送频率可以通过，同时主臂输入转发仍受到限频。现有自动质量门槛没有覆盖这一转发更新率；不能只凭 `timing_qualified=true` 推断所有输入链路都是每拍新样本。该情况也可能延迟人工张开意图到达，但它不能单独解释切换之后仍保留闭合目标的问题。

## 画面及数据使用边界

- front 全程抽查的平均像素亮度约 1.71–2.36 / 255，几乎全黑；用户已确认相机被遮住。wrist 可以看到夹爪。两路帧率和文件解码通过，不能替代视觉内容检查。
- 这条记录可作为 2 N 力控、状态切换及采集链路调试证据。收集正式双视角任务示范前，应解除 front 遮挡并重新录制。
- 任务描述、物体、接触条件目前都为 `1`，正式数据应填写有意义且与实际对应的内容。
- **只核验最新 UID 时通过；对整个目录核验时不通过**，因为目录中还保留两次不完整的失败尝试。这不表示最新一条损坏，也不能删除失败证据来伪装全根通过。后续读取/整理应显式选择合格 UID，或导出经过筛选的新数据集。
- 当前质量脚本退出码为 1，是因为尚未满足脚本规定的三次 ≥60 s 资格运行；这一条只有 24.4 s。该退出码与本条文件完整性通过并不矛盾。

例如下面仅构造已验证 UID 的只读数据视图，不启动训练：

```python
from lerobot.force_control.training import TeacherTrainingDataset

data = TeacherTrainingDataset(
    "outputs/teacher_demonstrations_50hz_v3",
    view="fast",
    episode_uids=["207fefca-0765-4a44-844a-e2b6cf9d610e"],
    decode_images=False,
)
```

![视频抽查：上排 front，下排 wrist](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/recording_analysis_20261024_207fefca/latest_contact_sheet.jpg>)

## 建议的后续顺序

1. 优先修复人工张开接管时的参考交接：消除遗留闭合领先，保留真实上一拍提交值与增量标签，继续经过现有 Safety 和提交回执；不能仅更改状态名称或伪造参考历史。
2. 将主臂新输入转发从协调/显示轮询节拍中分离，保留真实源序号和时间戳；维持 Stop 的及时响应。
3. 在上述问题修正并离线回归后，再由操作者复测 5 N 的重接触与人工张开。重接触瞬态的增益和位置变化率需要单独评估；本次未调整 Kp/Ki、跟随速度或硬力限。
4. 解除 front 遮挡、填写真实任务元数据，再收集更多完整示范。实际训练仍在服务器进行。

详细证据：[指标](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/recording_analysis_20261024_207fefca/analysis_metrics.json>)、[最新 UID 完整核验](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/recording_analysis_20261024_207fefca/quality_latest.json>)、[整个根目录核验](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/recording_analysis_20261024_207fefca/root_validation_without_repeat_video.json>)、[主臂与画面统计](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/recording_analysis_20261024_207fefca/supplemental.json>)、[纯计时复现](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/recording_analysis_20261024_207fefca/timer_probe.json>)。

分析前后复核了 180 个原始证据文件，大小、mtime 与 SHA-256 全部一致。详见 [只读复核](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/recording_analysis_20261024_207fefca/evidence_unchanged.json>)。
