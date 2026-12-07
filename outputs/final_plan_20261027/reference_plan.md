**我的最终建议是：以当前 Teacher v4 为采集基线，保持 50 Hz、主动反馈、逐轴保护和现有数据契约；继续复用官方的数据集、相机、编码和训练组件，集中修复控制进程的长尾开销与验收缺口。部署时再让学习模型接替任务级 Teacher，继续使用同一个 Owner 和独立安全保护。**

我已完整阅读指定审查入口、其指向的诊断证据，以及你关于 Owner、反馈收发、50/100 Hz、数据记录与部署的讨论记录，并对照了固定版本的官方实现。完整方案整理成了 **24 页可编辑文档**，包含文件级实施清单、采集步骤、验收门和固定源码链接：

:chatgpt-content-reference{index="3"}[Force_VLA_50Hz_Final_Plan_20261027.docx](sandbox:/workspace/scratch/82e65f02d900/deliverables/Force_VLA_50Hz_Final_Plan_20261027.docx)

**当前状态必须明确：审查和方案已经完成；双摄录制尚未通过实机验收。此次没有修改业务代码，离线回放也不能替代 Windows/Python 3.12 和机械臂验收。**

---

## 一、故障结论：第二轴写入前，原有 20 ms 发送期限已经耗尽

### 1. 已经确定的直接故障链

以故障 tick 3934 的起点为零，关键时间如下：

| 事件 | 相对拍起点 | 判断 |
|---|---:|---|
| 决策锚点 | 6.3655 ms | 本拍七轴主动反馈已经取得 |
| 观测完成 | 6.5263 ms | 本拍决策输入已固定 |
| 第一轴原生写入开始 | 7.2175 ms | `shoulder_pan` 已实际开始主机写入 |
| 第一轴写调用返回 | 7.3533 ms | 写调用完成，不代表物理到位 |
| 第二轴外层发送入口 | 13.0269 ms | 尚未进入第二轴原生写入 |
| 正常发送截止 | 26.3655 ms | 决策锚点加原有 20 ms |
| 正常发送路径结束 | 27.7777 ms | 已超出截止约 1.4122 ms |

该事务中，发送节拍等待累计 **5.1634 ms**；绑定检查两次累计 **14.7488 ms**，其中一次达到 **14.6992 ms**。第一轴留下 `unknown`，其余六轴为 `not_attempted`，集中收包尚未开始。因此，这次故障不能归因于“最后一轴回包缺失”。[首故障完整证据](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/examples/force_teacher/diagnostics/20261027/dual_camera_first_fault.json)

这里有三个容易误读的地方：

- 顶层 `send_status=not_attempted` 是夹爪视角，不能据此说七轴都没有发出。第一轴已经写入的事实必须保留。
- `write_mask` 全 false 表示没有合格的正常动作标签，不能抹去第一轴已经写出的事实。
- 首故障快照里的 `fault_cleanup_ns=0` 是清理前复制的值；外层实际清理耗时 **22.0024 ms**，完整 Owner 故障工作约 **54.7497 ms**。[故障前后控制记录](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/examples/force_teacher/diagnostics/20261027/control_near_fault.jsonl)

**第一轴不能自动重发，也不能改记成“确定没有动作”。未知提交必须继续沿现有故障处理流程。**

### 2. 保存和 Teacher 保力都不是这次已证实的触发点

保存操作时间在故障拍之后约 **4.09 秒**。Recorder 首次失败时仍为 `RECORDING`，记录的原因是 Owner fault。因此，故障确实发生在保存之前；但这也不代表保存期间持续控制已经通过验收。[操作时间线](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/examples/force_teacher/diagnostics/20261027/operator_timeline.json) · [Recorder 故障证据](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/examples/force_teacher/diagnostics/20261027/recorder_failure.json)

故障拍处于 `FOLLOW`，`teacher_active=false`，平均力约 −0.0103 N。它不是发生在 I-P 保力计算有效运行的那一拍，也没有证据表明由超力触发。[首故障证据](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/examples/force_teacher/diagnostics/20261027/dual_camera_first_fault.json)

### 3. 纯遥操通过，只证明了较轻负载下的表现

纯遥操的 236.9907 秒、11,844 拍、49.9723 Hz 是有效成绩。但双摄运行的正常完整 Owner P99 已从约 **13.8576 ms** 上升到 **17.3402 ms**，录制片段在约 **43.8427 秒**中断，且存在故障长拍和尾部证据缺失。

这说明双摄负载下的时间余量变小了，不能仅凭平均频率接近 50 Hz 或筛选后的正常拍 P99，就把本次完整会话判为通过。[纯遥操审计](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/examples/force_teacher/diagnostics/20261027/teleop_engineering_review.json) · [双摄工程审计](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/examples/force_teacher/diagnostics/20261027/dual_camera_engineering_review.json)

---

## 二、原因排序：优先调查控制解释器竞争，但目前不能给底层原因定案

以下是**调查优先级**，不是已经测得的概率排名。

| 排序 | 候选原因 | 当前依据与不足 |
|---|---|---|
| 1 | Control 内其他线程的工作，与 Owner 恢复执行的延迟叠加 | 确实存在日志序列化、复制、IPC、Queue feeder；缺少对应线程运行和等待证据 |
| 2 | Windows 整机调度、驱动和资源竞争 | Recorder 的编码、磁盘、内存、USB 仍与控制共享宿主资源；缺 ETW 证据 |
| 3 | 校准文件身份检查或读取的 I/O 长尾 | 每轴确实执行文件检查和新字节读取；尚无分段时间 |
| 4 | GC、分配压力或持有 GIL 的长内部调用 | 机制上可能，但当前没有 GC 起止记录和线程栈证据 |

**14.6992 ms 不能直接叫作“磁盘读取耗时”。** `require_binding` 包括配置等值比较、绑定检查、其他文件身份检查，以及校准文件的前后身份检查、`seek/read` 和 SHA256；墙钟时间还包含线程期间未获得执行机会的时间。校准句柄复用已经存在，不能把“改为复用句柄”再列为本次新修复。[绑定检查实现](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/robots/rebot_b601_follower/full_arm_validation_backend.py) · [校准读取实现](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/robots/rebot_b601_follower/calibration_reader.py)

另外，入口已经设置至多 1 ms 的 Python switch interval。看到约 5 ms 的停顿，并不能证明仍在使用默认 5 ms。Python 官方将它描述为理想切换间隔，实际可能受长内部调用和系统调度影响；Windows 的 `Sleep(0)` 会让出时间片，线程处于 ready 状态也不保证立即运行。:chatgpt-content-reference{index="0"}

因此，**继续减小 switch interval、关闭 GC、提高到实时优先级，都不应成为未经测量的首选方案。**

---

## 三、最终架构：官方承担通用工作，自定义集中在确实需要的控制与数据契约

### 1. 当前已经不是“相机和控制全在一个进程”

实际结构至少包含以下四个主要进程：

| 进程 | 当前主要职责 |
|---|---|
| 桌面 UI | 操作、显示、监督 |
| Control | 唯一 Owner、主臂、X518 接收桥、全程日志、录制协调和 IPC |
| Recorder | 双摄采集、图像池、预览、Dataset、Sidecar 和保存 |
| X518 采集 | 独占传感器连接，执行 400 Hz 原始采集 |

Control 内仍有 Owner、主臂、`X518Receiver`、`force-bench-trace`、Recorder supervisor、Raw relay、图像描述符接收和 Queue feeder 等线程。图像像素、Arrow 和视频编码主要已经在 Recorder，不能再把“拆出相机和 Recorder”作为新的核心修复。[控制进程入口](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/examples/force_teacher/b601_tuner_process.py) · [Recorder](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/force_control/recorder_process.py) · [X518 进程结构](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/sensors/x518/sensor_x518.py)

目前值得测量的是：

- Owner 的 `trace.submit()` 对完整控制行做同步 `deepcopy`。
- 日志线程执行 `asdict`、base64、JSON 和写文件。
- IPC 的 feeder 仍要序列化。
- 订阅消费者还有快照复制。

`owner._publish()` 已只复制摘要，需要与上面的完整记录复制区分。[Owner](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/force_control/owner.py) · [Trace](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/force_control/trace.py)

### 2. “优先官方”落实到组件层，而不是直接替换整个执行入口

我的选择是：

| 能力 | 最终选择 |
|---|---|
| Dataset、视频编码、Camera、处理器、训练循环、模型存取 | 继续复用固定官方组件 |
| 七轴新鲜观测、唯一串口所有权、绝对期限、逐轴回执 | 保留当前 Owner 与必要驱动扩展 |
| Teacher、力限、提交历史 | 保留当前实现和保护语义 |
| 400 Hz Raw、Sync、因果历史、事务关联 | 保留 Sensor/Sidecar 扩展 |
| 录制与保存期间持续控制 | 保留当前独立 Recorder 生命周期 |
| 质量与训练入口 | 补齐下文明确列出的缺口 |

固定官方 B601 是请求反馈、poll、再读取 MotorBridge 最近缓存；状态存在不等于七轴都来自本轮查询。固定 MotorBridge 的普通状态没有接收时间戳与序号，也没有本轮命令的唯一关联。其多电机 120 μs pacing 不能替换你当前要求保留的 500 μs。[固定官方 B601](https://github.com/huggingface/lerobot/blob/d3793b7e36522321c1c455f0dc4826db3793dceb/src/lerobot/robots/rebot_b601_follower/rebot_b601_follower.py) · [固定 MotorBridge](https://github.com/motorbridge/motorbridge/blob/23c22998db072bc0f2ee841874220ac36844a550/motor_core/src/controller.rs)

固定官方录制入口虽然接收 `_sent_action`，构造动作标签时仍使用 `action_values`；`save_episode()` 也在该主流程同步执行。因此，直接切换入口会改变你需要的 submitted 标签来源和保存期间持续上位机控制的组织方式。[固定官方录制代码](https://github.com/huggingface/lerobot/blob/d3793b7e36522321c1c455f0dc4826db3793dceb/src/lerobot/scripts/lerobot_record.py)

---

## 四、最小测量与修复顺序

### P0：先让下一次失败能够归因

使用**按线程预分配的有界内存缓冲**记录整数事件。正常 Owner 路径不新增 JSON、打印、分位数计算或同步文件写入；故障后先按原策略安全收尾，再导出。

| 测量位置 | 最小字段或边界 |
|---|---|
| 校准绑定 | 配置比较、其他 stat、前 stat、seek、read、后 stat、hash 的起止 |
| pacing | ready 时刻、guard 起止、`sleep(0)` 起止、返回、实际写入起点 |
| 完整 Owner | runtime、trace.submit、发布、最后完整回执、下一拍起点 |
| 同进程工作 | 日志序列化、复制、IPC 发布的起止 |
| GC | start/stop、generation、原生线程 ID |
| 全局关联 | tick、axis、PID/TID、绝对 deadline、剩余预算、首失败阶段、溢出计数 |

这里要避免两个测量错误：

1. 父阶段与子阶段存在嵌套，不能重复相加。
2. `wall − thread_time_ns` 不能直接命名为精确的 I/O 或 GIL 等待。

还要把实际 `getswitchinterval`、GC 设置、Python 构建、Windows 版本、依赖和配置指纹写进**最终真正落盘的结果**。当前某些策略字段是在 `run()` 返回后才补到内存结果，缺字段不能直接推断策略未生效。[控制入口](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/examples/force_teacher/b601_tuner_process.py)

最小负载对照为：

1. 纯遥操。
2. 相机准备但不录制。
3. 完整录制，关闭可选预览。
4. 完整录制，开启预览。

所有频率、期限、力限、参数和校准保护保持一致。若分段计时仍无法归因，再采短窗口 WPR/ETW，关联 CPU Usage Precise、CSwitch/ReadyThread、File I/O、Disk、Hard Fault、DPC/ISR。重点判断 Owner 是 **Running、Ready 但未运行，还是 Waiting**；ETW 本身不会自动证明 Python GIL 因果。:chatgpt-content-reference{index="1"}

### P1：修复已经找到的多余 yield 窗口

当前 `tx_pacing.py` 在 `guard()` 返回后无条件 `sleep(0)`。如果 guard 已经让时间跨过 500 μs 的 ready，仍会额外让出 CPU；如果已经过期，也会晚一步才能拒绝。

最小修改是：

```python
guard()
now = perf_counter_ns()

if deadline_ns - max(now, ready_ns) < 1_000_000:
    raise TimeoutError(...)

if now >= ready_ns:
    return

yield_cpu()
```

**500 μs 下限、1 ms 写前余量、同一个绝对 deadline，以及调用方后续所有 live guard、年龄、绑定和写前检查全部保留。**[当前 pacing 实现](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/robots/rebot_b601_follower/tx_pacing.py)

本轮已经对原函数和独立原型做了五类虚拟时钟回放。人工注入 guard 0.6 ms、yield 5 ms 时，原函数耗时 5.6 ms，原型为 0.6 ms；真正超期和停止场景仍拒绝写入。

**这证明存在可消除的额外窗口，不证明此次实机故障一定由它造成，也不代表实机能节省 5 ms。**

### P2：先减少重复复制，再把有证据的重日志工作移出 Control

我的首选架构是：**一个职责很窄、覆盖整个 session 的 BenchTrace 日志进程。**

它应满足：

- Owner 启动前日志服务已经 READY。
- Owner 只发布紧凑、深度不可变的执行证据。
- 日志端恢复原有完整输出，不删 Raw、原始包、时间戳或失败字段。
- 队列有界，正常控制不等待磁盘背压。
- 队列满、日志进程退出、EOF、尾部缺口按既有审计故障语义处理。
- 覆盖纯遥操、录制前后和保存全过程。
- Owner 安全收尾后，排空并封存日志，再释放依赖资源。

**不建议直接并入现有 Recorder 主循环。** Recorder 的 commit 会同步阻塞该 worker，消费状态也与 episode 生命周期有关，直接合并会把纯遥操、保存和全程审计重新耦合。[Recorder 生命周期](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/force_control/recorder_process.py)

这个方案仍有父端 pickle 和 IPC 成本，必须实测。如果 P0 定位到的是实际文件 I/O 或系统调度，优先处理已证实的路径，不能把“搬日志”包装成必然治本。

### 校准检查始终保持等价

每次正常轴写入前仍要验证绑定、路径身份、新鲜字节和 SHA256。现有保护要求同大小、恢复 mtime 的轴间修改仍被发现。

所以，以下都不能替代当前保护：

- 缓存一次通过的 hash；
- 只看 mtime；
- 只依赖后台文件 watcher；
- 为了通过而隔几拍才检查。

可以增加子阶段 deadline 检查，让已过期路径更早拒绝；它无法中断已经进入的系统调用，也不能保证 Windows 不抢占线程。

---

## 五、Teacher 最终方案：本轮保留现有 I-P，明确“保力”和“位置保持”

### 1. 不在这次调度修复中改控制律

保留当前 2 N 目标、`Kp=1.7`、`Ki=12`、0.05 N 死区、无时间滤波和 FORCE_POS。控制量是左右**有符号法向力均值**：

\[
F_k=\frac{F_{L,k}+F_{R,k}}{2}
\]

普通跟踪拍的语义为：

\[
\Delta q_{\mathrm{close}}
=
K_I\,dt\,(F_d-F_k)
-K_P(F_k-F_{\mathrm{prev}})
+\Delta q_{\mathrm{contact}}
\]

其中积分项受原死区控制；普通稳定跟踪时接触对齐项为零。候选位置锚定**上一实际成功软件提交目标**，经过 Safety、驱动限幅和编码，再由实际提交回执决定是否推进历史。[Teacher 实现](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/force_control/teacher.py)

`propose` 与 `commit` 必须继续分开：部分、unknown 或期限失败不能推进 Teacher/Safety 正常历史，也不能生成正常动作标签。

### 2. 不同操作的行为要固定下来

| 意图 | 最终行为 |
|---|---|
| 空载接近 | 使用现有 FOLLOW/APPROACH |
| 接触并建立夹持 | 使用现有接触转换与 FORCE_TRACK |
| 抓住物体静止或搬运 | 夹爪继续 FORCE_TRACK；六轴保持或执行任务 |
| 只保持夹爪位置 | POSITION_HOLD |
| `freeze()` | 进入位置保持，不能当作持续保力 |
| `record_finish` | 结束当前录制，控制继续，后台保存 |
| `release_and_finish` | 先受限释放并停止控制，再保存 |
| 同段重新抓取 | 使用 hybrid 人工张开、清除接触、回 FOLLOW 的路径 |
| 终止式 RELEASE→DISABLED | 封段；后续抓取开启新的会话/episode |

这一区别直接影响你的“悬空保持”和“保存时继续夹持”需求。[操作分支](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/scripts/lerobot_force_teacher.py) · [终止契约](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/force_control/teacher_contract.py)

### 3. 决策样本冻结，独立安全监视可以更新

Teacher 和主表使用同一份决策时选中的不可变力样本。发送等待和收包中的独立安全 guard 可以读取更新的力，用于拒绝或停机；它不能回头替换本拍 tactile，也不能重写本拍动作所依据的观测。[运行时 guard](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/force_control/runtime.py)

### 4. 通信通过之后，还要单独验证力品质

本次 FORCE_TRACK 只有约 **4.726 秒**，时间加权 MAE 约 **0.1803 N**。全阶段 Raw 单侧峰值约 **3.7285 N**，相对 2 N 目标高约 1.7285 N，但未达到本次每侧 **14.709975 N** 的硬限。

这既不能写成“硬力限失效”，也不能据此判定抓取品质合格。[工程审计](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/examples/force_teacher/diagnostics/20261027/dual_camera_engineering_review.json) · [生效配置](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/examples/force_teacher/diagnostics/20261027/failed_run_config_and_exit.json)

物理质量必须另报：接触峰值、稳态误差、振荡、双侧差、扰动恢复、限幅比例、滑落/破损与任务成功。当前受支撑台架的七轴失能策略，也不能直接视为悬空负载安全已经验证。

---

## 六、最终数据采集契约与每条 episode 的操作细节

### 1. 每拍存什么

| 数据 | 固定含义 |
|---|---|
| `observation.state[7]` | 本拍动作前主动查询的七轴实测位置 |
| `action[7]` | 本拍实际 `receipt.submitted_deg` |
| `observation.tactile[2]` | 同一个选中 Raw 样本的左右法向力，单位 N |
| `force_target_N[1]` | 本拍明确有效的目标力 |
| front/wrist | 决策锚点前已经可见的图像及源身份 |
| `control.jsonl` | 人工意图、候选、安全后值、提交、原始包、阶段、逐轴时序与失败 |
| `frames.jsonl` | 主表行到 tick、力样本、图像身份的映射 |
| Raw/Sync | 全部原始采集尝试，以及每主帧的因果选样引用 |
| `sensor_windows` | 读取时重建的因果历史和 mask |

动作后回包保留为通信证据，不覆盖本拍 state，也不替代下一拍主动查询。力历史不塞进 state；候选动作和主臂请求不冒充实际提交动作。[帧构造与保存](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/force_control/demonstration.py) · [Sensor 数据契约](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/SENSOR_DATASET_FORMAT.md)

### 2. 时间对齐按真实因果关系执行

保持控制、主臂、双摄和主表 50 Hz，Raw 力流 400 Hz。但同频不代表同步：

- 每拍不保证恰好有八个有效力样本。
- 两台相机不保证与 Owner 同相位。
- 约 50 Hz 的采集返回率不等于硬件曝光同步。
- 样本的测量/响应时间与框架可用时间都不能晚于决策锚点。
- 相机还要验证图像池发布、Control 接收和 Owner 可见时刻。
- 合法复用旧图像时保留原序号、时间和 reused 标志，不能重新打“现在”的时间戳。
- 主表名义时间继续使用 `frame_index/50`，真实时间保留在 Sync 和控制审计。

新数据使用独立的 v4 根，保持当前 Sidecar/Raw/Sync 格式。旧版本只读解释，不把旧数据在线改写成 v4 语义。[v4 契约](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/examples/force_teacher/TEACHER_50HZ_V4.md)

### 3. 每次开采前

由操作者按固定清单核对：

1. 固定代码、依赖、实际解析配置、校准和设备指纹。
2. 两台同名相机按设备实例路径绑定 front/wrist，不能只依赖可能变化的 OpenCV 索引。
3. 核对分辨率、像素格式、请求与实测 FPS、曝光/增益和 USB 连接。
4. X518 分别按压左右指，确认当前左 channel 2、右 channel 1、单位和正号；接触中不重新归零。
5. Sensor、相机、Writer 和日志服务准备完成。
6. 完成原有启用、反馈、对齐流程后才允许开始录制。
7. 填实 `task`、`object_id`、`contact_condition_id`、Teacher profile/version、session 与操作者信息。

这些实际设备映射和配置应以本次证据为准，不能照搬旧文档中的相机名称。[实际配置](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/examples/force_teacher/diagnostics/20261027/failed_run_config_and_exit.json)

### 4. 录制与保存

一条完整示范应覆盖接近、接触、建立夹持、持续保持、运动或停留、放置/张开等阶段。

收到 `record_finish` 后：

1. Owner 确认最后 tick、首末序号/count、最后完整工作回执和录制边界。
2. Recorder 排空边界内的控制、Raw 和图像引用。
3. 验证 seal，按现有事务保存主数据和 Sidecar。
4. 保存期间 Owner 和必要力反馈继续运行。
5. 保存完成后关闭 Writer，再做只读完整验证。
6. 只有完整验证通过，才进入训练名单；下一段等待保存完成。

**视频能打开、帧数增加或界面显示“保存完成”，都不能代替事务与引用完整性校验。**

失败段保留原失败状态；不能删除尾部、补帧或拼接片段，生成看似连续的正常训练样本。Recorder 故障与控制故障继续按现有隔离策略处理。

---

## 七、必须补齐的四处质量与训练入口缺口

这四项与“稳定采集后能否正确训练”直接有关，属于必要增量。

| 缺口 | 当前问题 | 修复决定 |
|---|---|---|
| v4 相机频率门 | 实测 49–51 Hz 检查只进入 v3 分支 | v4 同样检查双摄实测返回频率与完整证据；缺证据失败 |
| 白名单未约束训练 | `fixed_fps_whitelist` 是报告输出，训练工厂和包装层不会自动消费 | 新增只读预检，核对 UID/index/manifest hash/模型窗口，显式传入官方 `episodes` |
| 恢复指标的 20 ms 常数 | 相邻 anchor 稍大于 20 ms 就重置稳定计时 | 使用版本化连续性定义、tick/epoch/segment 边界与真实时间；不改硬件期限 |
| 力品质结论不独立 | `control_force_validation` 实际只是时序与物理来源判断 | 将力误差、超调、恢复和任务结果独立判定 |

恢复指标已经用原函数离线复现：同样稳定的 2 N 序列，20.000 ms 间隔可判恢复，20.010 ms 间隔却不能。这个修复属于**离线质量分析**，不能借此放宽 20 ms 决策/发送期限。[质量实现](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/force_control/quality.py) · [训练视图](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/force_control/training.py)

---

## 八、训练与部署：语言进入大脑，内部目标进入小脑

### 1. 数据里有力，不代表模型已经使用力

当前普通策略自动输入推导会排除 `observation.tactile`，`force_target_N` 也不会自动成为模型输入。现有 CPU preflight 没有加载或训练模型，因此不能作为“学会力反馈”的证据。[策略工厂](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/policies/factory.py) · [训练预检](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/examples/force_teacher/teacher_training_preflight.py)

训练路线固定为：

- 先用官方 Dataset/处理器/训练基础设施验证七维位置动作基线，确认数据通路。
- 再明确接入力、目标力和因果历史，训练快分支。
- 训练、验证、测试按完整 episode 和 session 拆分，另留未见物体或接触条件；不随机拆相邻帧。
- 模型动作窗口变化后，重新生成并核对训练白名单。

### 2. 小脑首个部署基线选“闭合坐标速度”

现有 fast 视图已经有默认 **200 ms、200 Hz、40 点**的因果历史，Raw 仍为 400 Hz。其标签来自实际提交位置增量：

\[
u_k
=
\mathrm{close\_sign}\,
\frac{q^{submitted}_k-q^{submitted}_{k-1}}{dt_k}
\]

因此首选接口是：**小脑输出 \(u\)，Owner 用实际 dt，从上一实际 submitted 目标积分一次。**

当前 mask 只覆盖稳定 FORCE_TRACK，不能把它描述成已经覆盖完整接近、接触和释放的训练目标；这些阶段仍需完整采集，并在后续明确增加模式监督。[训练适配器](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/force_control/training.py)

### 3. 最终大脑—小脑接口

```mermaid
flowchart TD
    U["用户语言"] --> B["大脑：视觉与任务理解"]
    B --> G["内部目标：模式、力或位置、版本、有效期"]
    B --> A["六轴动作或动作序列"]
    G --> S["小脑：新鲜力与因果历史，50 Hz"]
    S --> O["唯一 Owner 与通用安全保护"]
    A --> O
    O --> R["七轴执行与实际提交回执"]
    R --> O
```

用户可以只给大脑语言。大脑内部输出：

- 六轴运动；
- `POSITION / ACQUIRE / MAINTAIN / RELEASE` 等模式；
- 数值力目标或位置目标；
- 目标版本、生成/可用时间与有效期；
- 可选语义向量。

“保持物体”时，内部目标应保持明确，不能每拍改成当前测量力，导致目标随扰动漂移。

大脑可以异步推理，执行仍为 50 Hz；旧动作序列不能重新打时间戳冒充新鲜意图。当前 150 ms 意图新鲜度约束也不能悄悄放宽。

### 4. 学习模型不能直接塞进现有 TeacherProposal

这是后续部署中必须做的接口扩展。

当前 `SafetySupervisor.apply` 不仅做通用限幅，还校验：

\[
\Delta raw=\Delta i+\Delta p+\Delta contact
\]

并包含 I 项方向阻断。因此，student 不是即插即用替换，不能伪造 `delta_i` 等字段通过校验。[当前 Safety](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/src/lerobot/force_control/safety.py)

最终应将通用输入、力限、位置、速率、期限和提交保护，与 Teacher 专属 I-P 一致性检查分开：

- Teacher 路径保留全部现有检查。
- Student 路径建立独立、明确、经过验收的速度候选契约。
- 最终学习力反馈部署移除任务级 I-P，不在模型输出后再叠加一次 Teacher。
- 后验 phase、成功标签、未来力和未来图像不能作为同拍预测输入。

固定 2 N 数据只能支持验证 2 N 能力；“任意语言数值力”需要后续单独扩展目标分布和物体工作范围。

---

## 九、最终采集安排与验收计划

### 第一阶段：修复与工程验收

实施顺序固定为：

**P0 测量 → P1 pacing 最小修复 → 有证据支持的 P2 控制减负 → 质量与训练入口修复 → 本地实机验收。**

每批独立提交、独立验证。实施前保存本地完整 diff、未跟踪文件和指纹，不能用云端固定快照覆盖操作者现有工作区。

### 第二阶段：10 条完整 pilot

在已确认适合当前 2 N 基线的物体上，完成 **10 条成功且完整的 pilot**，建议每条 30–60 秒，覆盖：

- 低速与正常接触；
- 至少一段持续 10 秒的力保持；
- 六轴运动中的保力；
- 已验收的小扰动恢复；
- 人工张开后重新接触；
- 终止式释放及封段。

不能多数时间都停留在空夹 FOLLOW。悬空场景只有在该工况停止策略的机械后果完成现场验收后才加入。

### 第三阶段：首批正式数据

建议起步规模为：

**3 类已验收物体 × 5 类场景 × 6 次完整重复＝90 条。**

| 场景 | 重点 |
|---|---|
| 静态抓取保持 | 初始开度、接触位置、接触峰值和稳态误差 |
| 提起与停留 | 支撑变化、滑落、保持力 |
| 搬运转移 | 姿态和运动中力波动 |
| 可控小扰动 | 恢复时间和限幅 |
| 放置、人工张开、重新抓取 | 模式切换与完整阶段 |

这个数量是可执行的起步工作量，不是泛化保证。新物体不适合 2 N 时，先单独物理验证并建立新参数版本，不强行混入当前故障对照基线。

每段分别给出四个结论：**文件完整性、控制时序、力品质、任务成功**。任务失败但文件完整的数据可以作为明确标注的研究资料，不能混作成功示范。

### 必须通过的工程门

| 项目 | 验收要求 |
|---|---|
| 基线 | 50 Hz、原期限、原力限、校准与动作语义不变 |
| 控制频率 | 实际平均 49–51 Hz，逐轴写入单独统计 |
| 完整 Owner | P99 ≤18 ms；拍/逐轴写入间隔 P99 ≤24 ms |
| 正常运行 | 无期限失败、部分/未知提交或缺失回执 |
| 力流 | 每完整 10 秒响应窗口 ≥396 Hz，Raw/Sync/序号完整 |
| 力龄 | 保持原硬保护；工程门 P99 ≤5 ms、最大 ≤10 ms |
| 双摄 | 两路实测返回 49–51 Hz，身份、健康和时间证据完整 |
| 动作窗口 | 非 padding 偏移误差 ≤20 ms；v4 相邻锚点连续性 ≤40 ms |
| 保存 | 保存前、中、后都有完整控制与 Raw 审计 |
| 数据 | 主表、视频、Teacher、Raw、Sync 和事务只读验证一致 |
| 物理品质 | 按物体预注册指标验收，不用时序通过代替 |

### 离线验证与实机验收的边界

**离线可以完成：**

- 当前 reader 路径的慢调用注入；
- 第二轴绑定 14.6992 ms 与 pacing 的组合回放；
- 第一轴 unknown、后六轴未尝试、无重发、历史不提交的断言；
- 同大小恢复 mtime、身份替换、截断、读失败等校准测试；
- Trace 满队列、进程退出、EOF、seal 与证据等价测试；
- 因果选样、图像 generation、事务恢复和 Reader 只读测试；
- 白名单与模型窗口绑定检查。

现有旧 `builtins.open` 慢调用测试不能覆盖当前复用句柄后的全部路径，必须补充新的注入点。[旧回放测试](https://github.com/tangLXO/lerobot-force-vla/blob/270a936bbb8f42fa4f268f7b40dcd297c1b288e1/tests/force_control/test_binding_deadline_replay.py)

**必须由本地操作者在场完成：**

1. 短时无接触、受支撑试验。
2. 两轮各至少 90 秒移动、开合和接触。
3. 三条各至少 60 秒双摄录制，并在每次结束后继续控制、等待保存。
4. 至少一次真正 FORCE_TRACK 保持跨越保存全过程。
5. 满负载长测：累计验证通过的有效录制区间不少于 600 秒，控制审计连续覆盖所有保存间隙。
6. 分别验证录制中停止、保存中停止、正常停止和下一段开始。
7. 检查七轴新鲜失能观察、串口关闭、相关子进程退出，以及全量数据和视频。

**本轮实际完成的是固定源码与全部诊断审查、证据指纹核验、五类 pacing 逻辑回放，以及恢复指标误判的离线复现。真正达到你要的“稳定可采集”，必须是上述控制、保存、数据和力品质四类门同时通过。**
