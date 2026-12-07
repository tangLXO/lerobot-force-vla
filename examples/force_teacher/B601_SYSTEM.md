# B601 联合大脑、计划管理和本地力控的无电机入口

入口为 [b601_system.py](b601_system.py)。服务端运行阶段三选定的完整联合大脑，工作站保留 50 Hz 本地 GRU、原 ForceRuntime、OwnerService 和 SafetySupervisor。执行设备只实现从录像读反馈、在内存中按 B601 原协议编码并返回软件提交回执。它没有硬件连接选项。录像中的物体与力随 Teacher 的原始动作变化；软件选了其他动作时，下一帧仍是原录像。

## 从现有数据复现

从项目根目录运行。原始十条录像和历史权重通常位于用户目录下的 `work/force-vla`，当前项目的 `outputs/b601_algorithm_stage3` 保存六轴权重、两步预测及复算数据。模拟编码读取同一采集会话 `bench_trace_root/manifest.json` 的映射寄存器读回。移动数据时需同时保留这些原始依赖。每次运行用新的输出目录。

```powershell
uv run --no-sync python examples/force_teacher/b601_system.py --mode human_oracle --run 7816e7b8 --output outputs/repeat/system/oracle_bottle
uv run --no-sync python examples/force_teacher/b601_system.py --mode archived_model --run 9d6d8602 --output outputs/repeat/system/ideal_plush
uv run --no-sync python examples/force_teacher/b601_system.py --mode oracle_plan --run 7816e7b8 --tracker local --output outputs/repeat/system/delayed_bottle
uv run --no-sync python examples/force_teacher/b601_system.py --mode oracle_plan --run 7816e7b8 --tracker calibrated --stall-frame 520 --extra-delay-ms 1200 --output outputs/repeat/system/outage_bottle
```

- `human_oracle` 使用人工正确的授权/释放时刻、源帧的示范六轴和接近/开爪指令。接触以录像力触阈，本地真实 GRU 从成功重置的下一拍开始独占夹爪。
- `archived_model` 在已有模型归档的源观察处供应实算的计划和语义。传输延迟取零，用来隔离动作质量。有授权且有数值目标才按原接近速度局部闭合；跟踪、接管或保护失败时记录停点。它没有借用临近时刻的正确夹爪动作。
- `oracle_plan` 将人工六轴未来参考放入同一异步队列，明确施加 300 ms 延迟，当前人工许可单独供应。即使给对远程参考，检查当地轨迹时仍可能拒绝。作为对照，`--tracker raw` 保留直接远程命令的 200 ms 时效，`local` 执行同源目标的局部反馈跟踪。
- 第四条命令在保力时让一个请求额外迟到 1.2 秒。输出能区分断供期间沿旧计划末尾继续的有限拍数、本地 GRU 的真实软件提交和计划耗尽后的停点。
- `--tracker calibrated` 使用八条训练录像中命令减实测的逐轴中位数，`source_reference` 使用原计划首槽与源实测的差来估计期望姿态。两者均保留原目标和源锚。`_lead20` 后缀仅用于显式改变本地候选的实测角邻域，并有 `local_lead20` 同邻域零偏置对照。所有组仍受同一原生产配置与 60°/s 当地命令变化率限制。重新估计训练侧经验值可运行 `fit_b601_tracking_offset.py --output outputs/b601_system_stage4/system/tracking_calibration.json`。

## 真实服务器与离线重放

在学校已备好的实验目录按[联合 RPC 作业脚本](run_b601_joint_rpc.sbatch)启动 H100 服务。工作站客户端用已有登录配置经 SSH 转发连接作业的回环端口。它实际上传双摄像素、源时钟、七轴状态、原句、双指原生时序及到达证据。服务器实际返回新算出的六轴位移、两个当下许可和目标力。工作站的 RPC 工作者与 Owner 消费线程分别运行。下例中 `$jobId` 为当前服务作业编号。

```powershell
uv run --no-sync python examples/force_teacher/b601_system.py --mode live --run 7816e7b8 --job $jobId --condition normal --output outputs/repeat/wire
uv run --no-sync python examples/force_teacher/b601_system.py --mode live --run 7816e7b8 --job $jobId --condition normal --tracker local_boundary --output outputs/repeat/wire_boundary
uv run --no-sync python examples/force_teacher/b601_system.py --mode live_oracle --run 9d6d8602 --job $jobId --condition server_block --output outputs/repeat/wire
uv run --no-sync python examples/force_teacher/b601_system.py --mode wire_replay --run 7816e7b8 --wire-dir outputs/repeat/wire/unified/normal/7816e7b8 --output outputs/repeat/offline_wire
```

`live_oracle` 明确将该次的运动决定交给人工正确对照，服务器继续真实推理并保存影子输出。阻塞注入安排在保力期间。单次 RPC 发送者长期不返回时，Owner 可以继续消费仍有效的计划、读取本地力并纠偏。计划耗尽或当拍安全条件失效时终止该次自主尝试。不会把旧包重新盖上当前时间继续运动。`wire_replay` 核对归档请求、响应摘要与真实消费拍后，在这些时刻重演；其虚拟时钟不计入重新执行的 CPU 用时。

第二条实传命令选择槽边界修复候选。它在处理完当拍输入后读本机单调时钟。若离下一个真实计划槽起点最多 1.5 ms、而且该槽确实存在，它短暂等待边界后再次读钟。之后仍用同一份带原时戳的六轴反馈求限幅命令，提交前复核；每次等待和真正选中的时刻都记录。该模式需实时时钟。可在保存的 `runtime/ticks.jsonl` 逐拍核对 `selection_ns` 与实际发送完成时刻。两种候选的正式实测见[通信报告](../../outputs/b601_system_stage4/network/RESULTS.md)。

## 本地执行合同

1. 本机登记任务原句/ID、版本、本次抓取、预期对象、Owner epoch、请求序号、源时钟和当时六个关节角。回包不匹配这些字段，或者源观察无法与本地记录对应时，拒绝。六轴位移始终加到原本的源关节。授权和释放只取当下读出，力值在同一任务版本内生效，超界和无效字段拒绝整包。安全停机、任务切换和收到外部错物证据均能显式终止尝试，抓取许可到期不会触发松手。
2. 按本地主机时钟取覆盖当拍的 20 ms 槽。较新的可用计划接替旧计划；替换时若新槽与当拍状态不符，记录拒绝，旧尾只能用到它原来的截止时间。乱序包不能让旧步号回退。LeRobot 的已执行步号及重叠块合并提供了比较基线，B601 还须逐拍考虑物理时间、姿态与许可。[官方客户端实现](https://github.com/huggingface/lerobot/blob/b6ec0060779550c0a157ae34feb89e0cf86012a8/src/lerobot/async_inference/robot_client.py)
3. 直接远程目标沿用源观察和 200 ms 限制。本地研究候选把到期槽当作参考，用当拍六轴实测、各自原接收时间和上一成功提交重新求一次受限目标。严格候选用 8/s 的位置误差增益、60°/s 变化率、20° 的参考姿态差门槛，以及会话记录的机械关节范围。这三项是软件对照用的参数。目标在关节范围内，而且须同时符合前一提交和当前测量的边界。旧计划不会靠重锚跳到当前姿态。
4. 当地命令以六个关节中最早的真实反馈接收时刻为寿命起点；该命令同时受当前计划槽、反馈年龄、决策年龄和原 Owner 时效中最早一项约束。提交前复核当前计划、同一份关节反馈与撤销状态，原 Owner 再检查原生力峰值、实际反馈年龄、超期、运动范围和提交回执。仅成功编码且得到内存提交回执的六轴值进入下一拍。接触许可需早于观测到的实际接触边沿；未知来源的接触在有效抓取许可期间仍可能被误接管。

每条运行的 `ticks.jsonl`、`receipts.jsonl` 和 `summary.json` 可追到源观察、计划步、当拍实测、拒绝原因、软件发送值、GRU 使用及退出。原始 H100 请求另保留完整报文、服务端计算时长和工作站接收/消费时刻。自主运行停止后仍可记录剩余录像和网络回包，停止后的影子结果不记作已执行动作。

发生故障或在录像结尾关闭仍激活的 Owner 时，内存设备锁住正常发送，按该次会话配置编码停用命令。逐轴原始字节和处置原因在 `stop_disposition` 或末尾的 `shutdown`，真正运动的提交数只计常规命令。硬件确认保持未知。

词序数值选择器可在同一源观察上随联合大脑做影子预测。它保留原始输出及独立的候选输出，当前执行入口只消费阶段三已锁定的读出。[语义旁路运行说明](B601_SEMANTIC_SHADOW.md)
