本次官方录制对照与实现记录。**最终两轮无探针、完整预览、严格有效主区间各不低于 1800 秒的验收尚未开始，也未通过。** 所有输入均为模拟机械臂、合成力和图像，不能作为硬件或训练合格证明。

| 用例 | 本次证据 | 结论 |
| --- | --- | --- |
| A，固定官方 `d3793b7e36522321c1c455f0dc4826db3793dceb` | 120 秒入口检查；后续 1801 秒主段与两次续录，实际退出 0；663 个源码文件和已加载模块核验一致 | 共同图像、编码和保存指标通过；不是 Teacher 严格验收 |
| B，本地标准录制核心 | 重开首帧曾老化至约 110/133 ms；最小启动修复后，120 秒主段及两次续录实际退出 0，共同指标通过 | 修复仅针对准备完成后的首帧入场，不改变持续录制的默认帧龄 |
| C，Teacher，关闭可选预览 | 无额外探针/WPR 的 1801 秒尝试在约 294.07 秒实际录制后失败，外部退出 1；Control/Recorder 清理退出 0 | 原严格门槛正确拒绝，未进入最终验收 |

三组使用双路 640×480、配置 50 Hz、同种合成图像和 H.264 `veryfast/crf23/g2`、每路两编码线程、相同保存间隔和同一依赖环境。A/B 不承担 C 的 400 Hz 力、Owner、Raw/Sync/Sidecar 等职责，不能声称总负载相同。A/B 执行实际 `record_loop`、相机缓存、Dataset、编码、保存及恢复核心；A/B 的重开是同一合成源连接下重开 Dataset，C 另验证同一 Owner 下 Recorder PID 改变。

本轮新增公共对照入口与测试；既有生产文件仅增量修改了 [lerobot_record.py](C:/Users/BEAR/Desktop/lerobot-force-vla/src/lerobot/scripts/lerobot_record.py)：Dataset/Sensor 准备完成后，使用原共享 30 秒启动预算，等待真实已发布且捕获时间晚于准备完成点的 OpenCV 快照，再允许动作和主帧写入。它不重新标记旧图时间，也不消费旧 Event；不支持该原子快照协议的相机后端保持原行为。启动预算不是对已进入的 Dataset、Sensor 或锁操作的强制抢占。

为什么需要该修复：本地标准入口准备阶段显式完整 GC 的 72–113 ms 空档与首帧旧图重叠；保留 GC、等待真正新帧后，独立启动实验首帧年龄降至约 2.4–2.7 ms，后续 B120 对照通过。此修复不解释 Teacher 的力源或 Owner 停顿。既有 Windows 原生日志修复、因果 arm intent 冻结、严格失败返回修复均保留。

A1801 的实际录制循环合计 1801.435 秒、主段 90008 行。其名义 CFR 时长为 1800.16 秒，但逐段首末帧区间仅合计 1799.56 秒；主段平均约 49.965 帧/秒、循环间隔最大 88.76 ms、源捕获返回平均约 48.32/48.43 Hz。读取帧龄最大约 95.14 ms，编码报告丢帧为零，含续录的每路原有解码证据 91208 帧与 Parquet 行数一致。保存成功和名义时间戳不能替代实际时序。依赖版本的事后补读与独立运行时快照有区别，详见 [A 独立复核](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/official_recording_comparison_20261025_162539/independent_A1801_review.json)。

C1801 尝试保存四个完整文件区间合计 240.94 秒，只有两段通过原质量门禁，严格有效 120.46 秒；未封口尾段不计入，也不与其他历史运行拼接。实际终止是缺少 Owner slot18747。此前一拍完整 Owner 耗时 43.277 ms、超过其绝对截止点 31.145 ms，下一拍又耗时 23.996 ms；内层行的超时字段仍为零，外层完整收据正确暴露了问题。已保存段另有力龄、Raw 十秒采样率与完整 Owner 超期失败。GC 无重叠；源时间戳间确有约 28.63/28.50 ms 空档，因果选样正确；选中图像年龄约 43–44 ms。故障瞬间的池占用没有完整快照，不能套用更早的池耗尽原因。见 [C 独立复核](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/official_recording_comparison_20261025_162539/independent_C1801_review.json)。

两次已保存完整 Owner 超期的有限分解进一步排除了发送和末尾完成栅栏为主耗时：tick8592 完整 18.526 ms，原剩余预算 18.0862 ms；tick14499 实际 3.9438 ms，但入口已晚 15.199 ms，只剩 3.801 ms。发送约 0.024 ms，末栅栏约 1 µs。第一拍剩余的大段时间混含 Runtime 尾部、审计入队和 publication，现有字段不能继续唯一拆分，也不能把 wall time 当成 CPU 或 GIL 时间。见 [有界分解](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/official_recording_comparison_20261025_162539/diagnostic_1801_v1/02_C/full_owner_overrun_independent_review.json)。

更早的源阶段诊断另证明：原请求 2 ms 的等待括号曾达到 13.315 ms；另一次 Owner 约 125 ms 的间拍停顿期间，同进程力源仍真实发布了 46 个样本。它们不是本次 43 ms 的同型事件，不能统一归因。一次带 Owner numeric 和 WPR 的短测通过主段 120.04 秒及续录 23.96 秒，但没有复现目标故障。其停止观察器超时，采集最终按独立总时限停止；ETL 零丢失但可靠覆盖只有末尾约 32.84 秒，未拿它制造旧故障原因。

ETW 独立预检已准备精确 `0x80071068` 的原生枚举后备路径，17 项离线门禁与实际 ValidateOnly 通过；完整管理员只读枚举确认 43 会话，保留既有背景会话。已执行的那次 WPR 启动时 `logman` 直接返回 0，后备分支并未在真实错误下触发，不能声称修好了 WMI/provider 状态。

最新定点诊断已准备并通过 46 项有限 mock/ABI/生命周期测试及静态检查：只监测七个原函数码，复用原 Owner numeric，不给原合成力源加阶段探针；观察器 100 ms 轻读、只读新增慢事件，首次符合录制 active 范围的 Owner `trace.submit`/`owner.publish` 长跨度后保存首包并停止自有 WPR。既有文件与原函数体不变。

**该定点运行现已完成，严格结果仍为失败。** 用户明确选择继续 UAC，并说明上一弹窗未及时确认；提前提示后，fresh `control_span_600_v3` 的 UAC 成功。600 秒主录制及两次 12 秒重开均保存，第七个主片段 `1665335e-2a1b-4c24-a1e3-278137146d62` 因力龄最大 16.8446 ms 超过原 10 ms 门槛失败。主文件严格有效区间 539.64 秒，续录有效区间合计 23.96 秒；不拼接到其他运行。工作负载与外层启动器实际退出 1，Control 与两个 Recorder 清理退出均为 0，观察器退出 0，没有强制清理，源码前后一致。见 [本轮对照报告](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/official_recording_comparison_20261025_162539/control_span_600_v3/workload/comparison_report.json)。

本轮没有复现原 Owner 大停顿，Owner `owner.publish` 和 `trace.submit` 全程最大跨度分别约 1.53/2.93 ms，未命中不低于 10 ms 的目标。选中图像年龄最大约 47.15/42.61 ms，不能把此次失败解释为相机超龄。观察器因原 Owner 清理导出标记触发自有 StopFlag，WPR 按信号正常保存退出，未触发总时限。提权助手实际退出 0、owned stop/capture_complete 为 true、errors 为空；外部只读状态确认 `WPR is not recording`，已核查的任务 PID 均不存在。诊断证据有效与 Teacher 合格是两个独立结果。早先两次 Windows 取消启动的记录均保留，并未开始负载。

该力龄事件精确位于主段七 frame170 / tick23565：选中样本188443的源时间戳至到达间隔仅0.0306 ms，下一连续样本188444与它的源时间相隔17.9457 ms，下一样本在控制截止点之后1.1011 ms，因果选择正确。当拍完整 Owner 收据约0.9958 ms、没有超期或跳槽；双图帧龄约15.62/15.45 ms。故障附近±50 ms没有Control GC或已监测到的≥2 ms原函数事件。较长JSON调用发生在主录制之后，不能解释此事件；本轮未给力源插阶段探针，也不能把空档进一步断言为sleep、计算、发布、GIL或CPU调度。原Owner numeric仅保留固定容量尾段，不能声称覆盖本轮全部600秒。

本次ETL的四项离线只读摘要均实际退出0，读者错误文件为空，原ETL哈希不变，丢缓冲/事件均为0。但835.216秒会话仅保留末尾56.115秒事件，可靠范围只有末尾24.860秒，不覆盖上述主段力源事件。因此没有据它推断该事件的CPU/GIL原因，也没有执行无目标的深窗、符号或网络读取。见 [ETL归档摘要](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/official_recording_comparison_20261025_162539/control_span_600_v3_etl_summary/archive_summary.json) 与 [独立退出/探针复核](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/official_recording_comparison_20261025_162539/independent_control_span_600_v3_review.json)。本次诊断与离线导出均已结束，没有录制或WPR继续运行。

[原生质量与源间隔独立复核](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/official_recording_comparison_20261025_162539/control_span_600_v3/independent_native_review.json)已完成：原生大报告仅解析一次，Raw只对故障附近做有界定位读取，原报告及源码前后哈希不变。主段已保存首末帧区间合计599.86秒，唯一失败片段60.22秒整体排除后为539.64秒；未把未合格文件计作有效时间。

本轮未修改力控参数、控制/力源频率、TTL、帧龄/力龄/截止门槛、相机配置、系统服务、优先级、亲和性或电源策略，未补帧。Capture 拆进程仍是条件方案，尚未证实一个足以支持该改动的具体 Recorder 阻塞调用。已有失败记录、未封口数据、备份和全部成功记录保留；初始 178 项状态的范围审计确认只有预定既有生产文件发生本轮修改。公共使用说明见 [RECORDING_COMPARISON.md](C:/Users/BEAR/Desktop/lerobot-force-vla/examples/force_teacher/RECORDING_COMPARISON.md)。
