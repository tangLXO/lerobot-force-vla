# Teacher 最新帧缓存链路实施与验收报告

日期：2026-10-24（Asia/Shanghai）。状态：**代码实施完成；完整长测未通过**。

## 改动与范围

核心代码保留官方 `OpenCVCamera` 后台读取、颜色转换、最新缓存及公开读取接口，继续使用现有流式编码器。
新增独立序号谓词通知，每台相机各自等待；描述符到达即阻塞接收，保留默认非阻塞 API。
Owner 按“关节读取 → 非阻塞冻结图像 → 统一截止点 → 一次因果力选择”执行；移除强制下一拍可见与启动额外一周期等待。
切换 epoch 和关闭队列前停止并确认接收线程，增加唯一 epoch 结束标记，沿用先 pin 新引用再 release 旧引用的保护。

本次相对实施前脏工作区共 19 个文件：7 个核心文件、1 个合成设备边界模块、8 个测试文件，以及软件负载入口、性能脚本和说明文档。
增量差异见 [implementation.patch](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/camera_latest_20261024_224349/implementation.patch)，
逐文件哈希见 [implementation_manifest.json](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/camera_latest_20261024_224349/implementation_manifest.json)。
该差异以备份为基准，不把此前未提交工作计作本次新增。

实施前 166 项文件状态已备份并校验：165 个现存文件逐一核对复制前、备份与复制后 SHA256，另保留删除状态、HEAD 与 binary diff。
当前 151 个范围外既有文件与备份一致；原删除状态保留。
力控和安全配置、频率常量、相机配置、合成 YAML、参数模板及已有 8 个桌面界面/会话文件均保持原字节。

官方参照固定为 [`d3793b7e`](https://github.com/huggingface/lerobot/blob/d3793b7e36522321c1c455f0dc4826db3793dceb/src/lerobot/cameras/opencv/camera_opencv.py)，没有整体同步上游。
离线微基线源文件的 Git blob 为 `f67ae069d33e866925a46437c1a6d947618ddff9`，
SHA256 为 `8b607cb164bb3e120ee7d8548c3531ff953bfbdba7d9f7f965fabc46d511e96a`。
详细“官方复用／已有扩展／本次新增／后续待办”表见
[CAMERA_LATEST_CACHE.md](C:/Users/BEAR/Desktop/lerobot-force-vla/examples/force_teacher/CAMERA_LATEST_CACHE.md)。

## 正确性与 CI

主回归 JUnit：**426 passed，1 skipped，0 failures，0 errors**，耗时 629.49 秒。
覆盖相机通知与竞争、多消费者、停顿、Owner 冻结和单次力选择、接收与 epoch 边界、引用复用、队列异常、事务崩溃恢复、视频完整性、读取与源文件不变性、Teacher v1/v2/v3 与 Sidecar v1/v2、标准录制动作标签。
这是离线回归；没有执行硬件 smoke，也没有操作真实机械臂、相机或力传感器。

**进程退出异常单独保留**：该次 pytest 在打印通过汇总后原生退出崩溃，返回 `-1073741816`，即 `0xC0000008`。
WER 指向 `python.exe → ntdll.dll`，时间为 23:18:10；没有调用栈或转储，不能认定根因或称为已有基线问题。
因此不能把“断言全部通过”表述为“整次测试进程正常通过”。
见 [regression_final.xml](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/camera_latest_20261024_224349/regression_final.xml)、
[regression_final.log](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/camera_latest_20261024_224349/regression_final.log) 及
[pytest_native_exit_investigation.json](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/camera_latest_20261024_224349/pytest_native_exit_investigation.json)。

针对本次 19 个文件的固定版本 pre-commit 全部适用检查通过，包括 Ruff 0.14.1、mypy 1.19.1、Bandit、Prettier、Typos、Pyupgrade、Gitleaks。
文档列表、签名与配置文档检查通过；Interrogate 1.7.0 覆盖率 57.4%，高于 52% 门槛。
额外本地 mypy 2.3.0 的 `VideoWriter_fourcc` 错误在备份版本复现，固定版本检查通过。
详见 [ci.summary.json](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/camera_latest_20261024_224349/ci.summary.json)。

最新源码的相机缓存与全部 5 项验收门禁复查：**15 passed，直接子进程退出 0**。
视频／读取／标签小组在首个视频测试内再次原生崩溃，尚未执行后续读取与标签节点，未生成 JUnit。
faulthandler 指向 `finish_episode()` 等待编码线程；编码器、Dataset Writer、Dataset 和该视频测试文件与实施前备份 SHA256 完全一致。
这限定了复现路径，仍不能替代根因分析或证明改前整组一定复现。
详见 [shutdown_recheck.json](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/camera_latest_20261024_224349/shutdown_recheck.json) 和
[streaming_encoder_baseline_identity.json](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/camera_latest_20261024_224349/streaming_encoder_baseline_identity.json)。
最新 19 文件的固定版本检查再次全部通过，检查前后源码哈希一致、没有自动修正；见
[ci.final.summary.json](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/camera_latest_20261024_224349/ci.final.summary.json)。

## 性能对照

正式矩阵为双路 640×480、50 Hz 合成图像；完整链路另有 50 Hz 模拟控制、400 Hz 合成力、两路现有 H.264 编码和现有预览。
均匀、16/16/16/32 ms 历史形态和注入抖动分别重复三次。
改前组从校验备份恢复限定方法，其余负载保持一致；它不是整个旧工作区的完整二进制，也不是完整官方 Teacher。
官方微基线只运行固定提交的缓存核心，不包含 Teacher、IPC 或编码。

正式证据为 **45 个短测**：双路官方缓存核心 9 个、真实跨进程通道 18 个、完整负载 18 个，均为每种形态三次重复、每次 3 秒。
跨进程通道复用真实 Recorder 进程及有界释放命令，像素留在子进程，父进程只接收描述符；18 次关闭后图像池保留引用均归零。
两次测量脚本进程均正常退出 0。

下表为发布至接收 P99，单位 ms，三个值分别是三次独立重复，没有合并为一个更好看的分位数：

| 场景 | 形态 | 改前 P99 × 3 | 改后 P99 × 3 |
| --- | --- | --- | --- |
| 独立跨进程通道 | 均匀 | 1.525 / 1.562 / 1.552 | 0.501 / 0.318 / 0.329 |
| 独立跨进程通道 | 历史 16/32 ms | 1.610 / 1.589 / 1.658 | 0.297 / 0.308 / 0.336 |
| 独立跨进程通道 | 注入抖动 | 1.653 / 1.620 / 1.699 | 0.354 / 0.301 / 0.321 |
| 完整负载 | 均匀 | 3.494 / 3.263 / 2.955 | 2.181 / 2.065 / 1.758 |
| 完整负载 | 历史 16/32 ms | 2.901 / 3.131 / **失败，部分样本 3.677** | 2.340 / 2.486 / 2.304 |
| 完整负载 | 注入抖动 | 2.924 / 3.329 / 3.470 | 2.062 / 2.212 / 2.114 |

改后独立通道 9/9 满足 P99≤2 ms，完整负载 9/9 满足 P99≤5 ms，9 个完整负载均保存、解码成功。
改前完整负载 8/9 完成；历史组第三次因 `Frozen image reference is stale` 失败，保留 52 个已接收描述符的部分统计及原始失败，不计作完整通过，也没有重跑替换。

改后 9 个完整负载的阶段统计范围如下。每次的原始样本数和分布均保留在正式 JSON 中：

| 阶段 | 各次中位数范围 ms | 各次 P99 范围 ms | 所有次数最大值上界 ms |
| --- | --- | --- | --- |
| 捕获返回→缓存可用 | 0.091–0.102 | 0.346–1.724 | 2.413 |
| 缓存可用→池发布 | 0.276–0.313 | 1.063–2.713 | 4.839 |
| 发布→接收，含封口尾部排空 | 0.225–0.275 | 1.758–2.486 | **1888.679** |
| 接收→首次冻结可见 | 6.080–8.899 | 13.468–18.481 | 18.963 |
| 首次冻结可见→最终截止点 | 0.012–0.013 | 0.016–0.019 | 20.146 |
| 最终截止点处帧龄 | 8.366–12.724 | 31.700–46.166 | 78.904 |

`owner_visible_ns` 随复用保留原始首次可见时间，所以“首次可见→截止点”包含保留快照的年龄，不等于一次冻结函数的运行时间。
确定性回归证明截止点前已可用的新图像可供当前拍使用，冻结之后的新图像留到下一拍；固定一拍的去除不依赖上表的平均改善。
9 个改后完整短测的原生发布源缺口均为 0，因果选择复用率为 5.67%–22.67%，没有将复用帧伪造为新帧。

1888.6789 ms 最大接收延迟完整保留：该描述符在 Owner 封口后 11.7936 ms 捕获、12.3646 ms 发布，1901.0435 ms 后才接收；其身份未进入任何已保存 Owner 观察。
这是封口后的未选中尾部排空证据。正式 P99 仍使用全部 302 个接收描述符，未过滤尾部；仅作描述的封口前 300 个接收样本最大值为 4.1145 ms。
见 [receipt_lifecycle_analysis.json](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/camera_latest_20261024_224349/receipt_lifecycle_analysis.json)。

改后完整短测每组三秒的控制进程 CPU 增量为 0.359–0.750 秒，Recorder 为 3.766–4.609 秒；分别观测到的 RSS 峰值上界约 402.9/468.5 MiB。
进程 CPU 百分比按多核累计，未按机器 20 个逻辑核归一。
采样队列高水位上界：control=3、raw=26、images=2、commands=1、Sync spool=4；图像池占用上界 10，总容量 32。
编码队列真实入队高水位每路不超过 3，容量维持 30。
双路官方微基线的 CPU 增量为 0.0625–0.4375 秒，RSS 峰值上界约 409.7 MiB，缓存更新时刻起算的年龄 P99 为 0.107–0.137 ms。
该缓存年龄起点与完整链路的捕获返回帧龄不同，不能用于宣称完整官方 Teacher 的性能差异。

完整正式矩阵：[performance_formal_summary.json](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/camera_latest_20261024_224349/performance_formal_summary.json)。
原始测量 JSON 与失败均保留；正式报告另存完整性修正，不改写原始样本。
初次报告序列化故障后复用了已保存完整测量，只补录丢失结构化统计的两次通道测量。
原单路官方 9 个短测作为补充保留，其 CPU 百分比统计曾有计时变量错误；正式表使用另行完成的双路 9 个短测。

每个阶段保存样本数、中位数、P99、最大值；另记录源缺口、选择复用、帧龄、CPU、RSS、队列和图像池高水位。
性能门槛仅作本机验收结果，不进入通用 CI；不通过改时间戳、加宽帧龄、补帧或要求零复用改善数字。

## 复现命令

在仓库根目录用 PowerShell 执行，输出路径必须是新目录：

```powershell
$env:UV_CACHE_DIR = Join-Path (Get-Location) 'outputs/uv-cache'
$env:HF_HOME = Join-Path (Get-Location) 'outputs/hf-cache'
$env:HF_DATASETS_CACHE = Join-Path $env:HF_HOME 'datasets'
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME 'hub'
uv run --no-sync python -m examples.force_teacher.benchmark_camera_latest --output outputs/camera_benchmark_new --before-root outputs/camera_latest_20261024_224349/before/files --official-source outputs/camera_latest_20261024_224349/official_camera_opencv_d3793b7e.py --mode all --seconds 3 --repeats 3
uv run --no-sync python examples/force_teacher/teacher_50hz_software_smoke.py --output outputs/camera_soak_new --seconds 1801 --episode-seconds 60 --reopen-episodes 2
```

只读重算已完成尝试的判据、另存分析而保留原报告：

```powershell
uv run --no-sync python examples/force_teacher/teacher_50hz_software_smoke.py --output outputs/camera_latest_20261024_224349/soak_cache --analyze-only --reopen-episodes 2
```

## 1800 秒验收尝试：失败

| 项目 | 结果 |
| --- | --- |
| 要求 | 连续 Owner，累计合格录制至少 1800 秒，约 60 秒一段，保存后关闭/重开并续录两段 |
| 尝试录制墙钟时间 | 631.1481739 秒，保存等待不计入 |
| Owner 运行/保存等墙钟时间 | 819.984 秒 |
| 成功保存 | 10 段，30,045 帧，保存帧区间合计 600.70 秒 |
| 满足本次零超时门槛的保存时长 | 540.58 秒 |
| 保存、解码、引用完整性 | 前 10 段通过；源清单/控制/帧附件 30 项 SHA256 只读复核通过 |
| 已保存范围 | 零未知提交、零主槽缺口、零 Raw 队列溢出；1 次 Owner 总工作截止超时 |
| 第 11 段 | 未提交，保留 1499 行控制与帧证据，Sidecar 状态 QUARANTINED |
| 触发错误 | `Missing required Owner slot 40991 before recording seal` |
| 最终缺槽 | Owner 从 40990 跳到 40993，缺 40991、40992 两槽 |
| 长测结束后续录 | 因失败未执行；此前短测完成同一 Owner 下关闭/重开与两段续录 |
| 完整验收 | **false** |

截止超时发生在已保存 UID `9b5ec239-a061-449b-aaa6-64240a27e12d` 的 tick/slot 37869，包含 Runtime 之外的 Owner 发布工作。
只检查 Runtime 行的超时字段会漏掉它，最终判据使用完整 Owner 工作和封口证据。

缺槽窗口的相邻 tick 起点相隔 60.3372 ms，前一完整 Owner 工作为 4.5848 ms。
窗口中双路相机仍完成捕获、发布和控制侧接收；合成力有连续序号，但出现 24.7878/53.4331 ms 的实际样本间隔。
附近 ±5 秒没有记录 GC；最后遥测显示队列和图像池有余量。
约 200 ms 的遥测不能定位短时线程调度、GIL、锁或系统停顿，当前证据不足以归因于相机。

原始错误、未提交段、QUARANTINED 状态、BenchTrace、原报告和文件哈希均保留；没有修改期限、降频或补帧。
原报告：[software_load_report.json](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/camera_latest_20261024_224349/soak_cache/software_load_report.json)。
补充只读判据与哈希：[camera_acceptance_report.json](C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/camera_latest_20261024_224349/soak_cache/camera_acceptance_report.json)。

## 后续优先级与证据边界

| 优先级 | 后续事项 |
| --- | --- |
| P0 | 对长测漏槽和 Owner 发布超时做线程级跟踪；保留现有频率、截止点和失败证据 |
| P0 | 研究默认读取只排除证据充分的未提交隔离尝试；保留半提交、缺证据和共享文件冲突检查 |
| P1 | 审计快照与图像池的双重复制；建立明确所有权转移，保留编码队列的可变缓冲隔离 |
| P1 | 分别审计 Recorder 协调与旧入口的短超时轮询 |
| P0 | 定位视频编码线程原生异常；保留原生崩溃证据，不用强制退出或更换验证口径使其通过 |
| P2 | 分阶段测量预览、JPEG、编码和统计开销 |

真实相机吞吐/曝光/USB 验证待完成；物理控制、硬件 ACK 和动态任务验收待完成。
所有本次数据均为 synthetic，`training_eligible=false`、`formal_pipeline_qualified=false`。
