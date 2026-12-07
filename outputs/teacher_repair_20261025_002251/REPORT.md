# 编码原生异常与 Owner 时序修复

日期：2026-10-25（Asia/Shanghai）。最新状态：原生编码修复和回归通过；原两轮WPR分别通过1800.40／1800.32秒，之后无WPR及最小跟踪的失败全部保留。验收误报与arm-intent因果竞态已修，183专项／CI／短集成通过；修复后无WPR长测又因双路真实capture-return间隔约115ms触发原100ms帧龄拒绝，合格区间842.02秒。**最终完整验收尚未通过**。生产15文件保持冻结，正在准备仅ignored的源分段诊断及图像首超限标记，不修改等待参数／帧龄／控制保护。以下历史阶段结论保留，最新证据见文末。

## 备份与边界

修改前备份 `before/` 共 171 项文件状态，现存文件逐一校验复制前、备份、复制后的 SHA256，另保留删除状态、HEAD 和 binary diff。
本次增量以这份脏工作区快照为基准，不将之前已有工作计作本次新增。
当前修复涉及 13 个 Python 文件；160 个范围外既有文件与备份一致，原删除状态保留。
力控配置、控制频率、Runtime、保护表达式、相机配置、参数模板、已有 8 个界面／会话文件均保持原样。
没有操作真实设备，没有补帧、压缩槽位或更改时间戳来通过验收。

## 编码线程原生异常

查明两个独立触发路径：

1. 每个编码线程和视频信息探测函数曾将进程级 FFmpeg 回调切换为原生 stderr。普通文件描述符捕获轮换后，原生库可能继续使用无效句柄。
2. 捆绑的 SVT-AV1 v3.0.0 自带原生日志，不经过 FFmpeg 日志回调。单纯删除回调重置仍不足以解决 SVT 路径。

外部原生调试记录到 `WriteFile → msvcrt._write` 路径的 `0xC0000008`。
PyAV-only 最小复现排除了 LeRobot 队列、Owner 和传感器的必要性；保留回调的 H.264 100 轮通过，SVT 仍在描述符轮换时崩溃。
给 SVT 一个持续有效的日志文件并同步其旧 CRT 环境后，相同复现 100 轮正常退出，原生消息完整保留。

修复保留调用者的 PyAV 回调；显式 `log_level` 仅临时修改并恢复 Python logger。
Windows SVT 日志改为进程独占、生命周期内稳定的文件；已有调用者路径被尊重，自动路径由子进程重新分配，防止覆盖父进程日志。
Python 与旧 MSVCRT 环境表不同，适配器使用受支持的 `_putenv_s` 同步目标变量并验证，不静默丢日志。
错误仍通过异常和原结果队列传播，日志路径仅作为运行诊断，不写入稳定 Dataset／Sidecar 格式。
取消初始化后不再启动编码器；无法确认线程退出时继续保留原有资源与重用禁令。

最终视频相关回归：**115 passed、5 skipped，普通 FD 捕获，直接子进程退出 0**。
原始崩溃 B 组：**5 passed，直接子进程退出 0**。
详见 `encoder/ROOT_CAUSE.md`、`encoder/final_validation.json` 及对应 JUnit／原始日志。
所有初始崩溃、只修回调后的 SVT 失败、诊断失败和未成功生成 dump 的记录均保留，没有用 `-s`、跳过或强制退出制造成功。

## Owner 阻塞与完整截止收据

修复了可复现的锁内阻塞：公共快照和订阅复制在释放 Owner 条件锁、队列锁后执行。
内部发布的是不再修改的私有快照；外部始终取得独立副本，复制失败会锁存录制错误。
协调循环原来每 2 ms 都会因 eager default 求值复制整个状态，现改为有界的单个计数读取。

旧 `completed_ns/duration_s` 含义保留，增加发布返回及完成栅栏收据。
最终封口等待这些收据存在，再记录 `full_owner_completed_ns/full_duration_s/full_normal_deadline_overrun_ns`，使用同一个绝对截止点。
新验收同时要求原有 timing_qualified、全部完整收据和完整 Owner P99≤18 ms，未放宽原门槛。

针对性回归 **66 passed，进程退出 0**。
确定性测试覆盖慢复制竞争、复制错误、封口竞争，并证明旧核心计时 1 ms 时，外部发布超期仍会被检出。
此前 60 ms 停顿的唯一 OS／GIL 原因尚未被独立复现，不能将设计修复等同于唯一因果归因。

合成连接补齐了官方 `OpenCVCamera.connect()` 原有的 OpenCV 单工作线程初始化；相机 FPS／分辨率／控制频率不变。
CV20 与 CV1 各 30 秒满负载诊断均满足原有时序门槛，没有重现旧故障。
实际相机捕获返回频率分别约 49.92/49.92 Hz 和 49.90/49.90 Hz。
这证明测试路径与官方初始化对齐，不证明 20 个线程是之前停顿的唯一原因。

## 验收判据

正式负载：双路 640×480、50 Hz 合成图像，经真实后台缓存与描述符路径；50 Hz 模拟控制；400 Hz 合成力；现有双路 H.264 编码和预览。
只计成功保存、全部现有时序门槛通过、完整收据通过的 main episode 帧区间，保存等待与失败尝试不计入。
要求 main 有效录制至少 1800 秒；同一 Owner 不中断；完成后关闭／重开 Recorder，再录两段各 12 秒的短 episode。
12 秒可覆盖原有 10 秒力采样频率窗口，未放宽采样门槛。

正式命令采用 `--seconds 1801 --episode-seconds 60.1 --reopen-episodes 2 --reopen-episode-seconds 12`。
60.1 秒只是“约 60 秒保存一次”的保存间隔，避免最后额外生成不足 10 秒的一秒余段；不改变控制、传感器或相机采样频率。
另核验相机实际捕获返回频率、预览不同时间戳、Owner 身份连续、Recorder PID 变化、UID 唯一、文件哈希和源码前后指纹。

32 文件大回归：**555 passed、6 skipped**，pytest 耗时 603.18 秒，启动器总耗时 612.91 秒。
普通 FD 捕获与 faulthandler 均启用，直接测试子进程和启动器实际退出码均为 **0**，没有通过禁用捕获或强制退出绕过原生故障。
固定版本 scoped pre-commit、文档与覆盖率检查全部通过；随后补齐 Recorder 退出核验的最终 13 文件再次通过，检查前后没有源码变更，覆盖率 57.4% 高于 52% 门槛。

最后的退出核验修复要求 Recorder 子进程实际退出码为 0，不能仅凭 `CLOSED` 确认；未知／非零退出锁存失败并保留资源，重复关闭不能覆盖原失败。
相关 Recorder／清理回归 **57 passed，直接进程退出 0**；验收脚本／缓存／门禁最终针对性回归 **23 passed，退出 0**。
每次关闭观察均用独立时间戳文件保留，主控制进程退出也由外部监督者检查。
原 `short_readiness_clean` 记录了正常保存／续录，但没有完整子进程退出码证据，保留原报告且不将它作为最终准备完成证明；新一轮为 `short_readiness_clean_v2`。

最终短验收 `short_readiness_clean_v2` 通过全部门槛：合格主区间 12.04 秒，重开后合格区间 23.96 秒；控制进程和两个 Recorder 均实际退出 0，源码指纹一致。

首轮正式尝试 `final_soak_clean` 于 01:32:57 启动，至第 16 段失败。
15 段成功保存，严格合格主区间 **902.10 秒**；尝试录制墙钟 **952.606 秒**，保存等待未计入。
第一错误为 `Missing required Owner slot 64473 before recording seal`，Owner 从 slot 64472 跳到 64475，缺两槽。
上拍完整工作仅 1.2249 ms；其完成至下一次工作开始约 63.38 ms，力源同时出现约 56.14 ms 间隔。
随后一拍还出现截止超时，首错未被覆盖。记录到的最大 GC 暂停不足 1 ms，不能解释这次停顿。
图像接收间隔的 episode-wide 最大值不等于已证明相机发布持续运行，尚不能将原因归到单一 GIL 持有者或系统调度。
控制进程及 Recorder 最终均实际退出 0，故本轮是时序验收失败，而非再次原生崩溃。
原失败快照、失败段、事务与所有原始报告均保留；902.10 秒不用于替代后续完整合格尝试。

下一阶段使用离线本地调用区间与 Windows 线程状态采样，在真实停顿发生时留证。
WPR 已安装，但无法启用本机系统性能跟踪策略；py-spy 外部下载被自动审批以明确离线边界拒绝，没有改用其他渠道下载。
完整验收通过前，不宣称稳定性验收完成。

## 后续诊断与最终状态

全部采样均使用现有 Python、Windows API 和本地编译器，未下载依赖、未暂停或写入目标进程。
选定函数区间、精确 CPython GIL 读取和 NT 线程状态均通过带明确标签的模拟验证；这些诊断运行不计作正常验收。

- 普通优先级诊断捕获真实漏槽，Owner 与独立 Recorder 的 GIL 持有线程同时 Ready 且 CPU／上下文切换无进展，支持调度方向，但不足以确定唯一根因。
- HIGH／ABOVE_NORMAL 的 120 秒试验通过，较长试验仍在约 1090 秒失败；两进程均恢复原 NORMAL32，全部实际退出 0。该策略 **未采用为生产默认值**。
- 增加非 AppContainer 的独立时钟观察器后，真实故障仍捕获；内外原生采样阶段同时出现约 73–75 ms 区间，多种时钟变化一致。不能直接断言单一 QPC 跳变、单一容器、Python 计算或整机冻结；某些原生系统查询本身也可能阻塞。
- 30 秒逐 API 原生括号微测未重现罕见长暂停，不能据此排除系统问题。

最后又在 **普通优先级、非 AppContainer、无探针** 的正常桌面进程环境执行原定完整尝试：

| 项目 | 结果 |
| --- | --- |
| 目录 | `final_soak_outside_normal/` |
| 代码／采样／保护 | 与前述修复完全一致，无降频、放宽期限或补帧 |
| 尝试录制时间 | 1737.9515584 秒，保存等待不计入 |
| 健康保存 | 28 段，严格时序与完整性合格区间 **1684.10 秒** |
| 第一错误 | `Missing required Owner slot 117616 before recording seal` |
| 故障槽位 | 缺 117616、117617 两槽，附近 Owner 起点间隔约 61.9126 ms |
| 附近完整工作本体 | 约 0.69–2.77 ms，未证明存在慢算法计算 |
| 原生状态 | 控制进程与 Recorder 实际退出均为 0，未再原生崩溃 |
| 环境 | 实际 Control 与 Recorder 均 Token0／NORMAL32，有 self-reported 事实记录 |
| 重开续录 | 因第 29 段失败未执行；已完成的独立短验收两段续录记录保留 |
| 源码指纹 | 开始／结束／磁盘一致 |
| 完整验收 | **false** |

各次失败完整保留在 `attempt_evidence_inventory.json` 与各目录中，未将健康子段合并成连续 1800 秒，也未把失败资料晋升为合格数据。
**原生编码修复已通过本次验证；Owner 时序问题尚未完成修复，不能宣布任务整体成功。**
继续定位需管理员级本机 WPR CPU／CSwitch／ReadyThread／DPC／ISR 证据。普通与非 AppContainer 执行均被 Windows 返回 `0xc5585011`，没有尝试绕过权限或下载外部工具。
拟执行流程为工作区内可审阅的有限内存环形跟踪，尊重已有 WPR 会话，触发／超时／finally 均停止并保存本地 ETL；不联网、不操作设备、不改控制／频率／保护参数。管理员操作尚未启动。

## 证据位置

- `implementation.patch`、`implementation_manifest.json`：本次代码增量和范围外文件校验。
- `ci.summary.json`、`ci.protected.json`、`ci.guard-expressions.json`：固定版本检查、配置与时序表达式核验。
- `regression.log/xml`、`regression_process.json`：大回归断言与实际进程退出码。
- `owner_repair_summary.json`、`thread_diagnostic_comparison.json`：Owner 修复与诊断边界。
- `encoder/`：全部原生复现、调试、原生日志、修复前后结果。
- `launch_plan.json`：精确命令、环境和验收安排。

本次所有录制数据均为 synthetic。真实相机与物理控制仍待验，`training_eligible=false`、`formal_pipeline_qualified=false`。

## 管理员 WPR 完整负载：本轮通过，根因仍待捕获

用户明确允许管理员本地跟踪，并在首次 UAC 被 Windows 取消后明确要求重试。第二次确认成功，管理员 helper PID 40652、唯一实例 `TeacherScheduler_5496b4db66a74d55916e0706847f02cd` 的真实令牌、启动、状态及就绪标志全部通过核验后，才启动 `kernel_workload_normal/`。

生产源码与已完成回归的 13 文件版本一致。实际 Control 9356 与 Recorder 33160／40804 均为普通优先级 NORMAL32、非 AppContainer；管理员权限只用于内核跟踪。

完整双路 640×480／50 Hz 合成相机、50 Hz 模拟控制、400 Hz 合成力、既有双路 H.264 编码及预览均保持启用。主录制 30 段；同一 Owner PID 9356／TID 39556／epoch 0 连续运行，关闭 Recorder 后以新 PID 重开，另保存两段短 episode。

最终 `software_load_report.json` 与外部监督者实际退出证据确认：

- `software_load_pass=true`、`soak_30_minutes_completed=true`、`errors=[]`。
- 严格合格主录制帧区间 **1800.40 秒**；保存等待、历史尝试及续录区间不计入。
- 重开后两段区间共 **23.98 秒**，UID 独立。
- 控制进程与两个 Recorder 的真实退出码均为 **0**，资源关闭已确认。
- `kernel_workload_normal.exit.txt` 和根执行会话 87526 的实际退出码均为 **0**。

本轮全部原有时序门禁、完整 Owner 工作收据、视频／控制／Raw／Sync／引用与源码前后指纹的详细结果保留在原始报告，独立审阅另外生成收据，不覆盖原件。数据始终为 synthetic，不升级为训练合格实机数据。

独立审阅 `kernel_workload_normal_independent_review.json` 已实际退出 0：32 个事务均为 COMMITTED；核对 91251 控制行及完整外层 Owner 收据、733160 Raw、91251 Sync 和 182502 冻结图像引用。漏槽、未知提交、正常及完整截止超时、引用时序错误、缺失收据、封口尾部跳槽及 Raw 溢出计数均为 0。各段完整 Owner P99 的最大值为 2.053694 ms，全部完整工作最大值 7.3916 ms，未放宽原 P99≤18 ms 门槛。相机实际捕获返回为 49.9364–50.0456 Hz，每段每路均有实际不同预览帧。64 个视频头核对通过，完整解码采用本次已完成原 QC 的证据，不重复重解码。24 个运行源码起末及磁盘哈希一致；数据文件树 size／mtime 与原报告哈希在独立审阅前后不变。

管理员 helper 在 Owner 审计关闭后收到 4 Hz 元数据监测器的停止信号，完成唯一实例的正常停止和本地 ETL 保存，未用取消丢弃记录。跟踪约 2436.99 秒，128 MiB 环最终 ETL 137363456 字节；管理员停止前及离线解析均为零丢失事件／缓冲。所有采集和解析进程已退出。

**覆盖限制：** 环实际仅保留末尾 13.036 秒，可靠尾部 6.457 秒，不能称为完整 40 分钟内核记录。事件含 CSwitch、ReadyThread、DPC／ISR 与模块信息，但没有捕获故障窗口，不能据此归因此前约 60 ms 停顿。原生 xperf 五项只读摘要均退出 0、错误文件为空；一次导出脚本受现有 PowerShell 策略拒绝的日志也保留，未更改策略或请求网络符号。

为减少采样观察者效应，另准备独立 `admin_wpr_nosampling_v2/`，仅移除 SampledProfile 事件及栈，保留原 128 MiB／3000 秒边界及其余调度事件。该轮 UAC 返回“操作已被用户取消”，无管理员收据、无跟踪、无负载启动；等待用户决定是否再次显示 UAC。没有将本轮一次通过宣称为罕见 Owner 故障已解决。

用户随后明确选择“现在重试 UAC”。重试成功：helper 40292／实例 `TeacherSchedulerNoSampling_1c7f465d53544eca8d03742baa5710e9` 的管理员令牌、启动、状态、就绪和初始零丢失均通过核验后，启动 `kernel_workload_nosampling_v2/`（Control 39000、Recorder 34160、NORMAL32）。仍使用同一源码、1801 秒目标、约 60 秒保存及两段 12 秒重开续录；仅增加原有 4 Hz 元数据停止监测。结果待实际停止／保存／退出与最终验证，不预设对照因果。

### 较轻 WPR v2 最终结果

v2 最终报告与独立复核均通过：合格主区间 **1800.32 秒**、两段重开区间 **23.96 秒**，30 主段加两续录共 32 个 COMMITTED 事务，全部原有 QC 门禁通过。91246 控制／Sync 行与完整外层 Owner 收据、733209 Raw、182492 冻结图像引用及 64 个视频头一致。完整视频解码沿用本次原 QC，未为独立审阅重复解码。验收计数全 0；各段 Owner P99 最大 2.02617 ms，全部完整工作最大 16.0769 ms。源捕获返回 49.9320–50.0111 Hz，所有段两路预览均有真实不同帧。

实际 Owner 为 PID 39000／TID 37848／epoch 0，贯穿 Recorder 34160→42732；Control、两个 Recorder 及根会话 98963 均实际退出 0，关闭成功且无资源清理错误。24 个运行源码哈希起末与当前一致，数据树 size／mtime 和原报告 SHA256 在复核前后不变。收据为 `kernel_workload_nosampling_v2_independent_review.json`。

v2 管理员正常停止、保存 149946368 字节 ETL，零事件／缓冲丢失。五项原生只读摘要均退出 0、错误文件为空，无 SampledProfile 数据符合配置。环实际保留 11.294714 秒、可靠尾部 6.456447 秒，不能以约 2460.35 秒的总采集时间代替保留范围；只有末尾正常窗口，没有捕获漏槽因果证据。详见 `diagnostics/admin_wpr_nosampling_v2/v2_etl_readonly_review.json`。

补记两次只读 `NtQueryTimerResolution`：v2 停采前与确认停止后，系统当前值均为 1 ms。没有设置或更改 timer；两个离散读取本身不证明全部调度机制相同。

### 无 WPR 完整对照已启动

为检查跟踪观察者效应，原样启动 `final_soak_untraced_after_wpr/`：仍为 1801／60.1 秒和 2×12 秒重开参数，Control 29656／Recorder 15288／NORMAL32，根会话 30518。启动前 13 个修复文件哈希再次全部一致，原生 `logman query -ets` 确认不存在本任务的活动 Teacher WPR collector，所有分析进程均已结束。没有额外元数据监测器／采样器；全程仍为合成图像、模拟力和模拟机械臂。结果待原有全量验证及真实退出，不与前两轮合并计时。

### 无 WPR 对照最终失败及证据边界

完整保存区间 1800.18 秒，但 episode 22（UID `9a9a197c-631b-4441-916a-3cf1e884fb59`）未通过 `force_age_p99_le_5_max_le_10_ms`：P99 2.006485 ms、最大 17.603 ms，故严格合格主区间只有 **1740.08 秒**，`soak_30_minutes_completed=false`。重开区间 23.96 秒单独记录，不用于补足主区间。该失败段仍保留 COMMITTED 文件完整性和质量失败证据，不予剔除或晋升为训练合格数据。

漏槽、未知提交、正常及完整截止超时、Raw 溢出、引用错误均为 0。各段完整 Owner P99 最大 1.555831 ms，全程完整工作最大 6.6607 ms。Control 29656 与 Recorder 15288／31944 实际均退出 0。文件、64 个视频头及原 QC 完整解码均通过；24 个当次运行源码哈希一致，独立审阅前后原报告及数据文件树未变。独立审阅明确 `strict_acceptance_pass=false`，见 `final_soak_untraced_after_wpr_independent_review.json`。

原始对齐核证：frame 1689／tick 87717 的 cutoff 为 151849253578600 ns，选中 force sequence 701533，源时间戳 151849235975600 ns，到达时间 151849236008800 ns。下一真实源样本 701534 的时间戳 151849254315300 ns，源间隔 **18.3397 ms**，在 cutoff 后 **0.7367 ms** 才产生，不能改选未来样本。该拍 Owner 晚醒 3.8324 ms、完整工作 0.8614 ms，未超过原截止。窗口内无保留范围内的 GC 事件。Raw、Sync、控制和主表保留一致的 17.603 ms 年龄。

阶段审阅确认 Fake400Hz 使用绝对 2.5 ms deadline 与 `time.sleep(min(0.002, remaining_s))`；时间戳在原 plant.forces() 返回后采样，arrival 在原 schema 校验及 publication condition 获得后采样。两样本 timestamp→arrival 仅 33.2／49.3 µs，长间隔已在源时间戳之间形成。现有数据仍不能区分上一轮 fanout／返回、sleep 晚醒、GIL／OS 调度或下一轮 plant 调用等待。详见 `final_soak_untraced_force_age_alignment.json`、`final_soak_untraced_force_stage_evidence.json`，没有改源时间戳或因果选择。

### 验证入口真实性修复

上述旧报告曾出现 `software_load_pass=true`、`soak_30_minutes_completed=false` 且 CLI exit 0 的组合。原件保留，不回写。修改前重新完整备份当前 174 项状态：173 现存文件复制前／备份／复制后哈希一致，1 删除状态保留，含 staged／unstaged binary diff，目录 `before_strict_gate/`。

只修改 `teacher_50hz_software_smoke.py` 与对应 `test_camera_software_acceptance.py`：记录请求主时长，所有选中段既有质量／完整 Owner／相机门禁均进入软件结果，长测请求另要求严格有效主区间 ≥1800 秒；失败输出结构化原因，并由原 CLI／原包装器返回 1。正常短测仍可通过。没有改年龄、采样率、保护、等待、选样、时间字段或任何原始数据。

最终相关回归 **32 passed，实际 exit 0**；固定缓存版本 scoped pre-commit 全部适用项通过，前后源码哈希未变。对三份历史报告在内存中重放新判定：两轮 WPR 仍为通过／exit 0，无 WPR 失败明确为 false／exit 1；原报告 hash、mtime 未变。新判定只读回放首轮的脚本导入错误也保留，修正诊断脚本路径后退出 0。证据为 `pytest_strict_gate_frozen.*`、`ci.strict_gate.precommit.*`、`strict_gate_replay.json` 及原始失败日志。新交付差异仍为 13 个文件；旧差异另存 `implementation.pre_strict_gate.*`，既有范围外 160 文件保持原样。

### 下一捕获方案已准备、尚未启动

`admin_wpr_minimal_v3/` 关闭 SampledProfile 和全部栈，仅保留 CPU／进程／线程／Ready／CSwitch／DPC／ISR／优先级／Power 事件，仍为约 128 MiB 内存环及 3000 秒上限。`force_age_trigger.py`／`quality_trigger_harness.py` 为 ignored 诊断包装：实际录制发布范围内只读原 force_age_ns，首次 >10 ms 将原始身份与时间写入预触 4 KiB seqlock；普通 Owner 路径不读额外时钟、无锁／等待／文件 IO／日志。写入尾部计入既有完整 Owner 工作收据。源 native TID 只在原 connect 返回后登记一次，400 Hz 循环完全不包裹。独立 4 Hz 监测器只写 WPR stop flag，录制和原门禁继续原样运行。16 个确定性模拟测试及 Ruff 通过，并经独立静态复核；它们不替代完整负载或硬件验证。

最小跟踪首次 UAC 被 Windows 返回“操作已被用户取消”，无管理员就绪收据、无跟踪、无负载启动；等待用户决定是否重试，不绕过 UAC。Source 阶段探针仅方案，未实施。

用户明确选择重试后启动成功：helper 17792／实例 `TeacherSchedulerMinimal_2206dade2dc3498e8793aa893d1295a3`，真实管理员、owned start、状态和就绪及初始零丢失均通过核验后，启动 `kernel_workload_minimal_v3/`，根会话 79045／唯一质量监测器 78967。实际 Control 37468、初次 Recorder 38788、源采样线程 40044；后者仅 connect 返回后登记一次。原 1801／60.1／2×12 参数不变，新验收代码已冻结为 `ci.strict_gate.source-after.json`；结果仍待原始质量检查与实际退出。

### 最小 v3 捕获真实故障

本轮严格失败：原首错 `arm_intent_ttl_expired` 位于 tick 88013，后续 88019 是重复 FAULT 快照。成功保存 22 段、严格合格区间 1324.24 秒，尝试录制 1333.860521 秒；失败尾段保留，没有重开续录或合并其他运行时长。新验证结果为 software=false／soak=false，控制子进程及 Recorder 正常退出 0、根 CLI 按预期退出 1，区分了正常清理与验收失败。

质量 cell 没有触发，未丢失或改写 force 数据；唯一监测器使用原始 failure_snapshot 停止 WPR，helper 正常保存 148897792 字节 ETL。源线程未加循环探针，原所有频率、TTL 与截止均保持原样。

ETL 零事件／缓冲丢失，实际保留 47.8553005 秒、可靠范围 21.5897160 秒覆盖故障。22,354 个时钟映射事件和 124,117 个故障窗口事件给出相同偏移，故障完整工作 33.1058 ms 中 Running 1.7089 ms、Ready 31.3941 ms、Standby 0.0028 ms。Owner 在 cutoff 后 39.1 µs 被切出，连续 Ready 27.4091 ms 后才在另一 CPU 运行。这是可运行但未获分派的真实时间，不应当成同长度 Python 计算或锁等待。

窗口内 20 核几乎无空闲，多数占用优先级 ≥9，高于该 Owner 的 8。SWVisualize 的即时替换只占 CPU12 0.1207 ms，不是整个停顿的单因；CPU12 的主要 25.6365 ms 属于 svchost2936 的优先级9线程。同一长存 PID 当前映射到 Dnscache；没有 DNS 请求／客户端事件，不能指认触发方。源线程 UserRequest 等待不能单独认作 GIL；Leader 40164 仅为时间一致候选，未当成注册确认。没有修改服务、优先级、亲和性或系统设置。详见 `diagnostics/admin_wpr_minimal_v3/V3_FAULT_REVIEW.md` 及机器收据；方法名的单独勘误不更改原审阅哈希。

### 独立确定性 arm-intent 竞态修复

失败当次被拒 intent 的身份原来没有记录，不能断言本次就是负年龄分支。另一方面，源码在统一 anchor 之后才读取单槽最新 intent，存在独立可复现竞态：期间发布的新 intent 若 captured_ns>anchor，会与真正过期共用 `arm_intent_ttl_expired`。原版已由 FakeClock 加两个 Event、无 sleep／硬件的测试实际复现并退出 1，原日志保留。

修改前再完整备份 `before_arm_causal_fix/`，174 项状态（173 现存文件三方 hash 一致、1 删除保留）。修复仅针对 Runtime 及相应 full_arm 测试：图像冻结后、统一 anchor 前冻结不可变 arm intent；本拍不再回读新 latest，冻结的 None 也不能被后到输入救回；startup 完成按原重取 anchor 位置先刷新引用。真正过期、未来输入、错误 epoch、发送前 TTL 和原正常截止仍保守拒绝，TTL200ms及RuntimeConfig不更改。拒绝证据使用独立新字段，不冒充原已接受命令。相关回归及最终源码冻结正在完成，不能将此修复声称为消除了独立记录到的 OS Ready 延迟。

修复与测试现已冻结：Runtime SHA256 `7eee89826607c046927c3401dc5b955d2fc006bc54e5b9d9da32d2013c4f1262`，full_arm 测试 SHA256 `aa4f27646480baa0fccdb942b9838651215625f11cab59ec3e23316294f9d8b7`。183 项专项实际退出 0，独立评审通过。精确覆盖后到更新本拍不选／下拍可用、冻结None、TTL−1ns／等于／超1ns、真正未来／错误epoch、startup刷新、epoch切换清旧候选、发送前+2ns过期和原deadline拒绝；实际A/B动作和原command字段均核对。原版失败与首轮fixture违背单调性约束的失败日志均保留，没有放宽单调性来求通过。

固定缓存版本 scoped pre-commit 适用项（含mypy）全部通过，前后字节一致。结构检查172项范围外状态相同，RuntimeConfig、ArmIntent、ArmMailbox、原正常／提交deadline表达式与force选择调用AST全部保持。对应证据为 `arm_causal_fix/REPORT.md`、`implementation_contract.json`、`structural_boundaries.json`、`final_targeted_20261025_140910_130683/` 及 `ci.arm_causal.summary.json`。最新交付为15文件相对原脏快照的最小差异，158项旧范围外文件未变；之前13文件差异另存 `implementation.pre_arm_causal.*`。

### 修复后真实后台短集成及最终长测

`arm_causal_short_ready/` 正常通过：主区间12.04秒，重开两段23.98秒，1804条控制行中accepted intent满足 captured≤cutoff<captured+原TTL、版本不倒退、实际逐轴成功动作与被选意图一致，拒绝字段均None。全部原quality／完整Owner／相机门禁、所有零计数及真实Control／两个Recorder退出0通过，24运行源码起末和当前一致，原报告hash未变。完整Owner各段P99最大1.57685ms、最大2.6074ms。独立复核见 `arm_causal_short_ready_independent_review.json`，不将短测当1800秒验收。

在全部测试／分析／短集成退出后，启动 `arm_causal_final_soak/`：无WPR、无诊断tap／额外监测器，1801／60.1／2×12原参数，Source400Hz、双640×480／50Hz、Owner50Hz及原编码／预览启用。根会话43382，实际Control32116／初次Recorder564／NORMAL32。15文件冻结指纹为 `9f1c65f204051addc3568734248207519a4f1c892cda65c36635e9e80faff6cf`，记录于 `ci.arm_causal.source-after.json`。结果待原全量质量核验与实际退出，不合并任何历史运行时长。

### 修复后无 WPR 长测：捕获年龄失败，未通过

原错误 `ValueError: Frozen image reference is stale` 来自 demonstration.py 的 `anchor-capture>camera_max_age_ms` 检查，在 image_resolver 之前触发，**不是池 generation／引用损坏错误**。尝试844.565701秒，14段合格主区间842.02秒，失败UID `790d978c-2f48-425e-9922-486a1b2f1279`。早期状态98帧为缓存快照；真实保留106帧，槽57194–57299均满足原100ms，紧接首坏槽57300／cutoff161927735579000：front／wrist帧龄114.9231／114.8835ms。失败尾段不计合格区间，无重开。

两路下一source sequence均严格+1，host capture-return间隔分别115.5371／114.9872ms，新capture晚于坏cutoff0.6140／0.1037ms，不能换入该拍；下一拍57301立即采用新帧。新pool publication→Control receive仅0.2725／0.3969ms。池高水位8/32、失败快照每路仅2个retained，无生产者错误／溢出，未发现camera/cache→pool→Owner锁逆序。旧ref身份及原owner_visible均保持；接收与冻结没有证据可为这次直接源空档背锅。

有界核证仅audit末2MiB加失败段control1.49MiB／frames0.51MiB，没有扫描全Raw或重跑解码。Control32116与Recorder564均正常退出0，根CLI依严格结果退出1。Owner同PID／TID35612／epoch0连续，arm_intent_rejection=null、原错误保持，不能叫arm修复回退或完整验收通过；24源码起末一致。详见 `arm_causal_final_first_stale_frame_alignment.json`。

源码核查：Synthetic读取先用原 `_source_stop.wait(remaining_deadline)`，再复制原base并标记像素，返回后由官方 `_read_loop`采host capture时间。当前证据只能定位源capture-return之前／附近约115ms空档，不能细分上一循环尾部、Event晚醒、GIL／OS调度、复制等。不得据此把Event改sleep或改时间戳求通过。

下一轮仅ignored诊断v4：每源实例的read／Event.wait／base.copy原样代理，预触有界file-backed mmap环记录阶段时钟与实际参数，像素继续原路径；普通采集路径无文件IO／flush／新锁或全局方法替换。Owner首超限标记新增原100ms图像年龄，仍保留原10ms力龄。独立监测仅停WPR，原录制／校验保持。Source阶段及trigger分别做确定性等价／退出／有界并发验证，生产代码保持冻结；尚未启动v4 UAC或负载。

### V4 诊断准备、真实短集成及启动前失败

源探针18项确定性验证、触发器／监测器43项模拟验证均实际退出0，最终独立审阅无阻断。两处诊断异常路径已补齐：记录错误不能改变原wait/copy/read返回或异常；首事件及WPR标记优先落盘，reader关闭失败显式保留；全部发现注册（包括partial）计入固定4 Recorder上界，每Recorder最多2角色／总8 reader／每文件8次重试／16条详细错误并保留累计数。原18／39项与所有失败尝试、注册hardlink受限及fixture记录均保留，不重写生产文件。

真实 `source_probe_v4_short/` 在无WPR、无伪造ready、无monitor条件下通过：主12.04秒、重开两段23.96秒，1803控制行的原质量、因果intent、原200msTTL、实际逐轴提交动作、零异常计数和真实Control／两个Recorder退出0通过。24生产源码与全部诊断冻结hash一致，原capture timestamp仍由官方后台路径采集，阶段QPC单独存放、不替代原时间或像素。

全部退出后仅一次refresh→snapshot→close，2个Recorder36164／42292共4源环均header coherent／diagnostic_valid=true、diagErrors=0／unstable=0。注册PID／source epoch／nativeTID与每条事件对应，512条每环实际保留约1.678–1.694秒，关闭后可读，Reader全部关闭，原ring未修改。见 `source_probe_v4_short_independent_review.json`、`source_probe_v4_short_independent_postclose_source_snapshot.json`；这仍不是1800验收或115ms原因证明。

正式V4使用未更改的minimal profile、全新capture／stop路径请求UAC。这次UAC实际确认成功，helper25372真实administrator=true，profiles／profiledetails／token／默认WPR空闲检查均退出0。随后管理员 `logman query -ets` 返回 **-2147020696／0x80071068**：`The GUID passed was not recognized as valid by a WMI data provider`。普通桌面令牌只读复查同样失败。安全预检因此拒绝启动，owned_start=false／capture_complete=false；没有正式V4录制或监测器启动，未全局cancel、未重置WMI或改服务／策略。

这次应与历史UAC取消区分：外层启动器返回0仅表示管理员helper被创建，不代表内核采集就绪。原失败完整保留在 `diagnostics/admin_wpr_minimal_v3/capture_v4_image_age_20261025/` 和 `logman_after_v4_preflight_failure.*`。下一步仅审计原生ETW只读会话枚举是否可作为完整、可核验的预检；未忽略未知会话，也没有再次启动UAC或负载。

关于 UAC 取消：启动脚本没有给 UAC 设置等待超时，工具让出不会主动取消进程，3000 秒只限制成功提权后的采集。Windows 统一取消文案本身不能证明用户点过取消。只读查询确认 EnableLUA／PromptOnSecureDesktop 均为 1；普通权限无法读取所查 UAC 日志，故无法确定此前是否超时或安全桌面确认未完成。没有自动审批拒绝记录，也没有改 UAC／系统策略。原结果及只读查询见对应 `uac_attempt_*.json`、`uac_readonly_context.txt`。

另有一次独立只读等待原语微测：Token0／NORMAL32、180 个样本、实际 exit 0，所有设置不变。NtQuery 报告 1 ms；sleep 与 Event／Condition／WaitForSingleObject 的实际超时不同，小样本只描述该进程与环境，不能据此归因 Owner 或解释 episode 帧数。原始记录和限制见 `diagnostics/timer_micro_run_20261025_121352_042925_21704/SUMMARY.md`。

新增证据：

- `kernel_workload_normal/software_load_report.json`、真实退出收据与 `.console.log/.exit.txt`。
- `kernel_workload_normal_independent_review.json`：独立原始引用／主表／收据与不可变性复核及其明确边界。
- `diagnostics/admin_wpr/capture_approved_20261025/`：管理员令牌、启动／停止、137363456 字节 ETL 及原生命令输出。
- `diagnostics/admin_wpr/exports_v1_stopped/`、`v1_etl_readonly_review.json`：离线解析与覆盖边界。
- `diagnostics/admin_wpr/uac_attempt_1.json`、`uac_attempt_2.json` 及 `admin_wpr_nosampling_v2/uac_attempt_1.json`：取消、成功与未启动状态分别留证。
- `ci.doctest-list.recheck.20261025_093219_311312_30080.receipt.json`：缺失文档列表日志的新增只读复查，退出 0、源码与列表前后哈希不变；不冒充原始执行日志。
