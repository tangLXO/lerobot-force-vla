# 真实 checkpoint、原日志与真机回放核验（2026-11-12）

## 结论与范围

新因果回放入口已用桌面独立实验的真实 seed42 GRU 权重，以及本次 B601/X518 产生的两份原生硬件日志验证。接触对齐、Shadow → Student 连续历史、已有接触时无软件历史的直接 Student 冷启动均得到窗口和预测一致性证据。未修改权重、生产控制代码、RL、恢复或 Safety，未覆盖任何原有修改，也未改变参数文件。

这是一轮接口及短时运行验收，不是泛化、长期 50 Hz 稳定性、模型优越性或全臂任务验收。两次测试只使能夹爪，未连接 leader 或启动六轴运动。没有采集新的示范数据集，因此不声称保存/恢复流程得到本轮真机验证。

## 真实权重与旧日志

执行脚本：[audit_existing.py](audit_existing.py)；完整逐文件结果及 SHA/mtime：[existing_audit.json](existing_audit.json)。独立实验根目录为 `C:\Users\BEAR\Desktop\force-vla-cerebellum-offline-20261111`。

- `run_006_causal_history/regression_causal_seed42.pt`、`43.pt`、`44.pt`：三份均由当前因果加载器实际加载及预热成功。硬件测试仅使用 seed42，SHA256 为 `b2dce30dcd3944517a3676122f413f337c24f256624b5ff239614a348cc3fdd9`。
- 同目录三份 `flow_causal_seed*.pt`：按当前明确的 regression 合同拒绝。没有转换权重或借用 GRU 接口运行 Flow；这不是最终模型选型结论。
- 6 份权重及下表 22 份日志的已枚举 control/manifest/raw 文件，在核验前后 SHA256、长度和 mtime 相同。源目录没有修复或补写。

所有 22 份既有日志均实际调用了 `replay_causal_trace`，没有一份能被新入口原样接受。原因如下，不能统称为“没有任何因果证据”：

| 日志（相对上述实验根目录，另标明者除外） | 已有证据 | 不能作为本次新合同回放证据的原因 |
|---|---|---|
| `run_008_offline_contract/fake_trace_01/control.jsonl` | 102 ticks，101 个因果观察，99 个预测 | 仿真原型布局；清单缺少生产位置的 `metadata.student_checkpoint` 和 `student_observation_context`，缺少同目录原生 raw；不是本次生产原生合同 |
| `run_008_offline_contract/fake_trace_02/control.jsonl` | 同上 | 同上；保留原型 `causal_interface` 事实，没有说它完全缺少语义证据 |
| `run_009_trace_timing_20261112/formal/b1_1_bench_student/stream` | 仿真，1502 ticks，1501 观察，1499 预测 | 合同/context 位于原型位置；原验证器另报 2 项：结束状态 FORCE_TRACK 不合规、缺少 capture annotation schema |
| `formal/b2_4_bench_student/stream` | 同上 | 同上，原验证器 2 项 |
| `formal/b3_3_bench_student/stream` | 同上 | 同上，原验证器 2 项 |
| `formal/b1_3_bench_shadow/stream` | 同上 | 原型合同位置；原验证器 3000 项，包括结束状态、annotation schema，以及有效标签缺少顶层力/关节年龄预算 |
| `formal/b2_3_bench_shadow/stream` | 同上 | 同上，原验证器 3000 项 |
| `formal/b3_1_bench_shadow/stream` | 同上 | 同上，原验证器 3000 项 |
| `formal/b1_2_memory_shadow/stream` | 同上 | 无同目录原生 manifest/raw，入口拒绝；未借用 `replay_manifest.json` 投影替代原证据 |
| `formal/b1_4_memory_student/stream` | 同上 | 同上 |
| `formal/b2_1_memory_student/stream` | 同上 | 同上 |
| `formal/b2_2_memory_shadow/stream` | 同上 | 同上 |
| `formal/b3_2_memory_student/stream` | 同上 | 同上 |
| `formal/b3_4_memory_shadow/stream` | 同上 | 同上 |
| 主项目 `outputs/force_teacher_tuning/7a00457313624c7eb1fb9fe0c4c11a0d/run/stream` | 真实硬件，77315 ticks，原生验证通过 | 0 个因果观察、0 个 Student 预测；没有新合同及 context，不能从事后动作补造预决策历史 |
| 独立 I-P worktree `outputs/force_teacher_tuning/ce14bccab9ff446098d3acf5508dce10/run/stream` | 真实硬件，13163 ticks，5994 个 legacy 预测，原生验证通过 | 0 个新因果观察；旧 checkpoint/旧历史语义不能重解释成新合同 |
| 原训练 episode `5bb41f37-25b6-46ec-bf03-f0fd87aa957a` | 真实采集，918 ticks | 0 个因果观察；属于 Teacher 数据集 episode 布局，无同目录 bench manifest/raw，不能冒充原生因果 trace |
| 原训练 episode `cfa41abc-2061-47a8-9fb0-7727aa0b661f` | 真实采集，1536 ticks | 同上 |
| 原训练 episode `d4b708a1-3983-4bbb-a09b-34797eba5225` | 真实采集，2525 ticks | 同上 |
| 原训练 episode `0be99e64-489c-41ac-a941-d4b46821d3e9` | 真实采集，3801 ticks | 同上 |
| 原训练 episode `35fcff7e-a7ad-4073-9bf6-5b0683c39ec3` | 真实采集，3741 ticks | 同上 |
| 原训练 episode `a54c6473-5daa-4b27-a599-1dc488ff9954` | 真实采集，2381 ticks | 同上 |

表中 `formal/` 均位于 run009。六个训练来源的完整路径来自原 prepared manifest，并逐项保存在 JSON。上述原型日志都缺少本次新增的 before/after mode 对；这是不能证明本次继承语义的原因，**不是单独拒绝所有早期因果日志的规则**，当前回放仍保留“两字段都不存在时按旧模式重置”的兼容逻辑。原验证器完整错误分别保存在 `*_native_validation.json`。

## 真机操作与实测

用户明确授权连接并确认物体支撑、手离开运动范围、急停可用，测试顺序委托 AI 决定。沿用当前 `b601_capture_parameters.json` 的 5 N、Kp=2.5、Ki=12、接近速度 100°/s、接触阈值 0.1 N、双侧硬力限制各 14.709975 N、软角度 [-270,0]°、decision 20 ms、max_dt 60 ms 等参数。未修改这些值，也没有增加在线限幅或 Teacher 兜底。

本次只读检查：[readonly_hardware.json](readonly_hardware.json)。COM22 七关节均读到 DISABLED；20 次夹爪/X518 采样有效，夹爪约 -242.03°、双侧力接近零。只读过程无使能、运动或参数写入；两设备正常关闭。

执行脚本：[hardware_trial.py](hardware_trial.py)，使用既有 `b601_supervised_bench` → `lerobot_force_teacher.run` → OwnerService，不另建控制环。CPU intra/inter-op 均为单线程。配置、模型身份、坐标身份、实际请求和闭环结果分别保存在两个 `hardware_*` 目录。坐标 token 绑定校准 SHA、闭合方向及传感器地址/通道/单位，不代表额外校准过实物。物体类别沿用配置 `unspecified`，不冒充已确认的具体对象或独立泛化样本。

| 场景 | 原生 ticks | 有效窗口 | 对齐窗口 | 继承事件 | 实际预测 | 回放速率/候选最大差异 |
|---|---:|---:|---:|---:|---:|---:|
| Shadow → Student，8 秒 | 404 | 393 | 1 | 1 | 392 | 0 / 0 |
| 直接 Student 冷启动，4 秒 | 205 | 201 | 0 | 0 | 201 | 0 / 0 |

- 接触对齐在 tick 10：`APPROACH->FORCE_TRACK`，形成历史但不产生预测。tick 11 首个预测使用 2 帧，证实对齐帧没有丢失。
- 接管在 tick 162：前后 history_count=20，reset 和 external_reset 均为空；最终动作来源为 Student。接管后 241 个 Student 观察帧平均力 4.9564 N，范围 4.8764–5.0534 N，仅描述本次短段，不和包含接近过程的 Shadow 数据作优劣比较。
- 冷启动全新进程，没有 Shadow 或 Teacher 执行动作，201 个有效动作来源均为 Student。tick 3 首个预测使用 1 帧、19 行补零/无效位。物理接触已由上一段建立，初始平均力 4.4615 N；不覆盖空夹爪自主寻触。首预测为 -5.8048°/s，虽低于目标仍先给出小幅开向候选；随后实测平均力趋近 5 N。这说明精确重现不等于每一瞬间的控制响应都最优，未加入纠正或兜底。
- Shadow/接管段预测 inference_ms 平均 1.5325、P95 2.6367、最大 3.9992；冷启动段平均 1.4847、P95 1.9130、最大 5.8082。短段观察间隔最大分别 20.7528/20.6055 ms，不能据此排除长时间尾延迟。
- 两段原生验证均通过，runner errors 为空。末帧均是时限结束调用既有停机流程产生的 `FAULT/user_stop`，不是无故障终态 DISABLED；末帧未发普通动作。无额外 release/open 动作。
- 两段结束均记录失能命令提交及失能反馈、串口关闭；另做七关节只读查询，均观察到 DISABLED，查询串口关闭。[接管后证据](hardware_handoff/post_disabled.json)、[冷启动后证据](hardware_cold/post_disabled.json)。协议 ACK 仍为 unknown，`hardware_stop_confirmed=false`，不把状态反馈误称协议 ACK。进程检查未发现残留 Python/motorbridge。

完整指标：[hardware_summary.json](hardware_summary.json)。原生原件位于 [接管 stream](hardware_handoff/run/stream/manifest.json) 和 [冷启动 stream](hardware_cold/run/stream/manifest.json)。通用 runner 的历史 `hardware_status=hardware_not_tested` 字段未被回写；本报告的实机判断依据显式 b601 配置、设备 I/O、真实传感器及停机查询证据。

## 新入口的实际命令与验证

在项目 PowerShell 环境中，先设 `PYTHONPATH` 为 src、`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`，运行：

```powershell
uv run --no-sync python -m lerobot.force_student.replay --history-contract causal_contact_observation_v1 --checkpoint C:/Users/BEAR/Desktop/force-vla-cerebellum-offline-20261111/run_006_causal_history/regression_causal_seed42.pt --control outputs/causal_real_evidence_20261112/hardware_handoff/run/stream/control.jsonl --output outputs/causal_real_evidence_20261112/handoff_replay --export-windows
```

冷启动使用同一命令，将 control 改为 `hardware_cold/run/stream/control.jsonl`，output 改为 `cold_replay`。两个命令均退出 0，未设置非零容差。输出目录已存在，复验须使用新目录。报告：[handoff_replay/report.json](handoff_replay/report.json)、[cold_replay/report.json](cold_replay/report.json)，同目录含原样重建窗口及逐 tick CSV。

本轮补跑：`tests/force_control/test_causal_replay.py` 与 `test_causal_student.py`，**144 passed，0 skipped，0 failures**，19.92 秒；见 [targeted.xml](targeted.xml)。未重跑整个 force_control + force_rl 或全仓，不把此前测试数相加。`git diff --check` 通过（只有既有换行提示）。本轮没有生产代码修改，因此没有新增生产逻辑测试要求。

## 本轮新增检查逐项说明

仅输出目录内的验证脚本增加以下实验编排约束，均不改变在线控制合同：

1. 新输出目录必须不存在，避免覆盖历史证据；检查原输入哈希/mtime，不修复源日志。
2. 进入控制前复核当前失能读数和资源关闭；下一次实验要求上一轮无 runner 错误且七轴失能查询完成。失败就结束本轮，不重试、不解除锁定故障。
3. 约 3 秒 FORCE_TRACK 后发送一次显式 Student 请求；若已出现 Shadow 错误则使用现有 stop 事件结束，不用 Teacher 替代 Student。没有要求填满历史才允许预测的在线门槛。
4. 支持本输出目录 `STOP` 文件触发现有 stop 事件。8/4 秒仅为本次运行 duration，不改变持久配置或 Safety 上限。

现有参数、RL、恢复、Sidecar 数据合同、原日志验证器均保持不变。未确认或未覆盖的范围保留为后续工作，尤其是空夹爪寻触、多对象、长时性能、七轴遥操及数据保存/恢复。
