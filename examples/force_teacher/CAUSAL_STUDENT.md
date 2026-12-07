# 小脑因果历史接口

状态：软件集成及有限真机验证。2026-11-17 已按纯重置拍→下一有效拍反馈完成同一软层支撑瓶子、5 N、5秒短段的真实Shadow/Student检查和三条件先导比较；8段共2024次预测零容差回放一致。该证据不等于新物体、扰动恢复或长期运行验收。见[本轮报告](../../outputs/student_closed_loop_20261117/REPORT.md)，每次真机仍需核对当前现场与配置。

## 入口与兼容性

`StudentDeploymentConfig.history_contract` 默认是 `legacy`。不带 `contract` 的历史 checkpoint，以及显式标记 `legacy` 的 checkpoint，继续使用原 `StudentInference.step()`、特征配置和历史重置行为。不会从模型维度猜测合同，也不把旧权重自动转换成新历史语义。

新合同必须显式选择 `causal_contact_observation_v1`。它只接受独立实验的 `regression` checkpoint：9 个有序特征、20 帧历史、GRU、CPU、单位 deg/s、正方向为闭合。有效位作为第 10 个网络输入。Flow、不同特征顺序、单位、历史长度或合同均拒绝加载。

2026-11-17 七轴部署更新：上位机为此合同启用 `StudentDeploymentConfig.isolated_forward=True`，将同权重GRU计算放入独立CPU进程；直接Runner配置默认仍为False。硬件启动前核对checkpoint SHA并预热，在线历史与动作生成仍由Owner负责。结果必须匹配当前请求编号并在原决策anchor加 `decision_max_age_ms` 前返回，超时或错拍故障后不重试、不复用旧输出、不回退Teacher；Owner退出后清理计算进程。离线检查与回放仍使用原内联前向。正常上位机已完成同一模型20秒Student接管及全部六轴运动，884次预测零差异回放；保护未放宽，长期可靠性与专门扰动恢复未覆盖。见[复验报告](../../outputs/seven_axis_send_fix_20261117/REPORT.md)。

Python 加载入口为 `lerobot.force_student.inference.load_inference(path, history_contract=...)`。模型检查命令只读 checkpoint、验证并在 CPU 上预热，不创建 owner、设备或连接：

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
uv run --no-sync python -m lerobot.force_student.inference "C:\path\regression.pt" --history-contract causal_contact_observation_v1
```

当前本机 `.venv` 未以包形式安装本仓库，独立 `python -m` 命令需上述 `PYTHONPATH`；pytest 已由项目配置加入 `src`。

Runner 配置和桌面会话的 `deployment` 请求支持以下字段。它们不是已核准的真机配置：

| 字段                 | 含义                                                   |
| -------------------- | ------------------------------------------------------ |
| `checkpoint`         | 本地模型文件                                           |
| `mode`               | 原有 `teacher` / `shadow` / `student`                  |
| `history_contract`   | `legacy` 或明确的 `causal_contact_observation_v1`      |
| `coordinate_token`   | 调用方明确提供的坐标体系身份，新合同必填               |
| `history_max_gap_ms` | 调用方明确提供的历史连续性间隔，新合同必填，没有默认值 |

会话身份由当前 `trace.run_uid` 提供。坐标标识是调用方的声明，不等于软件已经验证机械零位或现场校准。Runner 在传感器连接、owner 启动前加载、预热并绑定模型，记录 checkpoint SHA256 和观察上下文。直接构造 `ForceRuntime` 时也可传入 `student` 与 `observation_context`；后挂载使用 `set_student()`，必须在 owner 启动前。

2026-11-17 桌面部署页已接入：加载模型信息时按 checkpoint 明确声明的合同检查，不从维度猜测；启动和回放使用检查得到的合同。会话端对因果合同从当前校准文件SHA256生成坐标标识，以当前Safety max_dt_s提供历史间隔预算；已有显式上下文仍保留。支持七轴hybrid和单夹爪approach部署，单夹爪入口只控制夹爪。新模型回放须选择完整原生日志stream，直接显示report.json；旧训练缓存不能重解释为新合同。CLI回放默认仍为legacy；模型检查CLI另提供仅用于检查的`--history-contract auto`。

因果GRU接入Owner时，在加载预热和设备连接前将CPU推理设为单线程，并记录student_cpu_threads。该设置减少小窗口推理的线程开销，不改变20 ms决策预算或其他Safety限值。上位机首段曾出现35 ms前向并触发decision_expired；保留失败段，修正后的单夹爪6秒复验及280次零差异回放见[桌面接入报告](../../outputs/student_desktop_20261117/REPORT.md)。不能据一次短时通过外推长期实时性。

## 每个 tick 的合同

1. Owner 读取关节反馈并选定一次因果力快照；Teacher 产生候选和预期相位。
2. 接触触发的会话以 `handoff_contract=reset_then_feedback_v1` 标记。`feedback_stage` 记录本拍决策阶段 `pre_contact`、`reset`、`force_feedback` 或 `inactive`。因果观察器在 Safety 和发送前保留前三阶段的有效帧，包含仍按位置控制的接触前帧。
3. `FOLLOW/APPROACH` 触阈当拍只撤掉闭向超前参考。I、P、设定值增量和网络增量均为零；Shadow 和 Student 只观察。Owner 成功提交该拍即完成交接。若 Safety 或驱动裁剪，`q_sent_deg` 与 `command_lead_deg` 记录实际发送目标及残余超前，后续基于 `q_sent_deg`，不追补。
4. 从下一有效拍开始，Teacher 同时计算 I、P：I 按原目标力计算，P 以成功提交的重置拍力为差分基准；若启用 P 滤波，其状态也由重置拍力初始化。首个反馈拍的设定值增量仍为零。Shadow 从这拍开始计算建议。Student 从同一阶段计算并发送网络候选，候选位置由上一拍真实发送目标与本拍网络增量相加。
5. 最终相位及发送结果在 `finish()` 中影响后续历史。当前发送值、标签、Safety 输出、最终相位不进入当前模型窗口。日志提交失败等更晚的 FAULT 也清空历史。

输入使用相同 host-monotonic 时钟域，测量时间、到达时间和反馈时间都不能晚于决策锚点；同时遵守生效的反馈时效限制。即使不把 feedback age 作为模型特征，反馈新鲜度仍会校验。同一 tick 的参数更新使用更新后的 owner 配置，而不是更新前的行头限制。

历史最多保留 20 帧，左侧补零并带有效位。身份变化、明确参考/episode 重置、下述例外之外的模式请求、tick 缺口、时间间隔越界、时间倒退、无效输入、退出观察域、发送失败或最终 FAULT 会清空历史。目标力变化、接触丢失/恢复和单独的动作角色标签变化不清空有效历史。

2026-11-12 后续修改：新因果合同的正常 Shadow → Student 不再因模式命令本身清空历史。接管帧把当前观测追加到原窗口，最多保留最近 20 帧；身份、时间、有效性和故障检查仍然生效。因此，继承例外不意味着遇到真实历史边界仍保留旧帧。接触对齐中的 `transition` → `teacher` 标签变化也可以连续观察。

旧 checkpoint 的 legacy 路径保持原行为。Teacher → Student、Student → Shadow、重复请求相同模式以及 `student_episode` 等显式重置仍清空历史；只豁免新因果合同的 Shadow → Student。

`student_observation` 记录预决策快照、上下文、policy token、checkpoint SHA256、窗口 SHA256、计数和重置原因；`student_prediction` 记录物理速率与候选位置。启动期间未观察帧改变重置原因时，记录最终生效原因，避免在线与回放不一致。日志只增加诊断字段，不修改 Sidecar 数据格式。

`student_mode_before` 记录本 tick 处理命令前的模式，预决策包中的 `student_mode` 记录命令处理后的模式。回放仅在事件为 `student_mode` 且二者明确为 `shadow`、`student` 时豁免该事件重置，原事件仍保留在日志中。旧日志没有这两个明确字段时，仍按原规则重置，不能猜测它当时进行了继承。

## 直接冷启动

配置 `mode: student` 可以直接启动，不要求先运行 Shadow。

- 加载时的 CPU 预热仅验证模型并完成首次运算准备，结果被丢弃，不计入观察历史，不发送动作。
- 历史为空时，首个有效观测追加为 1 帧。网络输入为 `[20, 10]`：9 个特征及 1 个有效位；前 19 行为零且有效位为 0，最后一行是真实的归一化观测且有效位为 1。
- 随真实观测逐帧增长到 20 帧；不重复第一帧、不读入上次运行历史、不等待固定帧数，也不混合 Teacher 动作来充当历史暖机。
- 直接进入 `FORCE_TRACK` 且原有控制条件满足时，第一帧即可给出 Student 候选。从 `FOLLOW/APPROACH` 开始时，等单拍重置成功提交后再预测。首个窗口实际有几帧就保留几帧。
- 新日志回放按 `feedback_stage` 选择预测帧。历史日志按当时的记录解释：`student_contact_reset=true` 表示当拍重置并执行网络增量，更早的日志在当拍只有观察。现有权重用于离线对照，本次接管验收使用模拟设备及测试模型。
- 没有有效当前观测时不能仅凭全零窗口输出控制动作，沿用现有输入错误和 FAULT 路径。曾发生 Shadow 错误、历史已经清空时，切换也不会复活旧帧，有效输入恢复后按短历史处理。

上述补零与有效位使用原有窗口编码；本次没有新增冷启动控制器、暖机准入或安全阈值。短历史的软件行为已经测试，其真实闭环表现仍需单独现场验证。

2026-11-12 后续实机检查：直接 `initial_mode=force`、`mode=student` 已从无接触开始运行，401 个窗口与预测零差异回放，历史从 1 增长到 20。但此路径从一开始就是 `FORCE_TRACK`，首次越过接触阈值**不会触发现有接触对齐**；本次首接触测得参考闭向超前约 6.13°。这项对齐验收仍未通过，不能用回放通过替代。`APPROACH` 路径会保留既有 Teacher 接近动作，不能称为全程 Student 寻触。原始证据与范围见 `outputs/causal_free_start_20261112/REPORT.md`，本轮未修改控制语义。

## 明确的拒绝和故障处理

本次没有新增动作剪裁、平滑、暖机准入、自动补输入或备用控制器。以下拒绝行为属于显式接口校验：

- 合同、模型类型、特征、整数历史长度、单位、方向或归一化不匹配时，加载失败；新合同请求非 CPU 时失败。旧加载器不能接收新合同。
- 新合同缺少非空坐标标识、有效会话身份或正整数纳秒间隔时失败。毫秒转换后不足 1 ns 也拒绝；不提供猜测的间隔。
- 挂载时合同与上下文必须匹配；未知合同、已启动 owner、缺少接触力阈值均拒绝。接触阈值使用现有配置，不补默认值。
- `observe` / `predict` / `finish` 必须属于同一 tick；未完成上一观察或预测窗口无效时明确报错。非有限预测也报错。
- Student 观察或推理错误走原 FAULT 路径，发送前错误不会改发 Teacher 动作。Shadow 错误保持其原 Teacher 控制并记录、锁存错误。新增 `finish` 错误沿用这种模式区分：Student 记录 `student_finish_error` 并进入 FAULT，Shadow 记录错误；已发生的发送证据不被抹掉。

## 离线回放入口

新合同使用同一命令入口，通过 `--history-contract causal_contact_observation_v1` 明确选择。输入须为完整 bench 日志目录中的 `control.jsonl`，旁边保留原 `manifest.json` 和 `raw_force.jsonl`，并使用日志记录的同一 checkpoint：

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
uv run --no-sync python -m lerobot.force_student.replay --history-contract causal_contact_observation_v1 --control "C:\path\stream\control.jsonl" --checkpoint "C:\path\regression.pt" --output "C:\path\new-replay" --export-windows
```

输出目录必须新建且在输入日志目录之外，不覆盖旧结果。API 为 `lerobot.force_student.causal_replay.replay_causal_trace(control, checkpoint, output, ...)`。不依赖 matplotlib，不加载机器人或传感器后端，不构造 owner，不执行回放动作。

| 输出              | 内容                                                                                          |
| ----------------- | --------------------------------------------------------------------------------------------- |
| `report.json`     | 输入文件证据、checkpoint 和上下文、原日志验证结果、窗口/预测计数、最大数值差异及显式容差      |
| `predictions.csv` | 每个控制帧一行，含窗口哈希、历史计数/重置、对齐帧/继承标识、记录值、重现值及差异              |
| `windows.jsonl`   | 仅在指定 `--export-windows` 时输出，保存逐观察帧的 `[20, 10]` 归一化窗口；无有效窗口时为 null |

回放先调用原 `validate_trace` 验证完整日志及 Raw 关联，再按 `student_observation.predecision` 重建窗口。窗口 SHA256、历史计数和重置原因必须完全一致。只重现原来实际成功计算并记录的预测；对齐帧只有观察、没有预测时仍进入历史。最终相位和发送结果只影响之后的历史，不进入当前预测输入。

默认 `--rate-atol 0 --candidate-atol 0`，即速率与候选位置也要求完全一致。确需跨环境浮点容差时，调用方须显式提供非负有限的 `--rate-atol`（deg/s）和 `--candidate-atol`（deg）；报告保留容差和实际差异，工具不会自动放宽标准。容差不适用于窗口、计数或重置原因。

新增拒绝仅作用于离线审计，不改变在线控制：

1. 原日志验证器拒绝不完整、损坏、文件哈希/行数不符或因果关联不合法的日志；本入口不会绕过原验证器。
2. 拒绝合同、checkpoint SHA、上下文不匹配；新合同不接受 legacy 日志或 `--prepared` 缓存，legacy 分支也拒绝新因果日志。
3. 拒绝缺失预决策观察、必需输入、应有预测、明确模式字段中的一半，以及预决策快照与 owner 行不一致；不补造对齐帧或继承依据。
4. 拒绝窗口哈希、历史计数、重置原因或预测不匹配，以及非有限预测。旧因果日志没有新增模式字段时，按其原有模式重置语义重现，不自动升级为继承。
5. 拒绝输出覆盖输入/旧结果、回放期间控制文件或 manifest 改变，以及没有任何成功预测可供比较的记录。

前置合同/文件校验失败时不创建输出目录；重建中失败会以非零状态退出，已有新输出中的 `report.json` 保持 `complete: false`、`matched: false` 并记录失败 tick，不能当作成功报告。成功审计的 `complete/matched` 只指软件重现；`source_terminal_state` 仍明确列出原会话是否以 FAULT 结束。哈希与重现一致性不构成独立的物理测量或真机验收。

测试及样例见 `outputs/causal_replay_20261112/REPORT.md`。这里只验证当前回归模型接口，GRU / Flow 的公平比较仍按 `RESEARCH_PLAN.md` 另行设计。

## 离线验证

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
uv run --no-sync pytest tests/force_control/test_causal_student.py -q
uv run --no-sync pytest tests/force_control/test_causal_replay.py -q
uv run --no-sync pytest tests/force_control tests/force_rl -q
```

专项测试用模拟设备、确定性时钟和临时 checkpoint，并禁止串口、网络连接和 B601 设备工厂。覆盖历史窗口独立计算、预决策与结果隔离、逐帧回放、旧模型兼容、加载失败不连接、七轴模拟遥操、手动释放和原安全故障。真实实验 checkpoint 的数值核对及回归结果见本机 `outputs/causal_integration_20261112/`；这不证明时序性能或真实闭环效果。
