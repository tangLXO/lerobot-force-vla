# B601 硬件与控制时序审查

2026-12-06 · 历史真机日志的只读复算

**普通单夹爪预载路径有一次可定位的过期位置写入。** G3 在决策有效期结束后 28.421 ms 才记录位置包写尝试，28.622 ms 后才写完。G1 的长停顿发生在另一处，位置写完时刻未知。G2 的写入连续，预载仍未稳定。三种待比较的反馈器都没有进入评价。数据能回答哪些算法问题，见[算法可行性](ALGORITHM_FEASIBILITY.md)；下一次如何验收，见[安全探测方案](SAFE_PROBE_PLAN.md)。

## 复核的是哪个版本

首次工作区读取为 `git status --porcelain=v2 --branch`。分支 `codex/force-student-and-control-improvements`，HEAD `9cc5eb38e1ee17bd181772a89f8a264298e720a2`。索引无暂存项，70 个已跟踪文件有未暂存修改，另有 292 个未跟踪文件（`-uall` 展开目录，不含 Git 忽略项）。对这 362 项按 Git 返回顺序，把 `git -c core.quotepath=false status --porcelain=v1 -uall` 的每行、一个空格和对应文件原始字节 SHA-256 小写十六进制拼接，行间用 LF、无末尾换行，UTF-8 汇总 SHA-256 为 `762ddb8c3c1143996f154e6d2b24fac2540c8078e942c08cda0c74361e6ac17e`。本次三个新报告放在单独的 Git 忽略目录。交付前复算仍为同一分支、HEAD 和上述 362 项内容指纹。

现场冻结表列 20 个输入。当前 17 个逐字节一致，包括 Owner、串口后端、Teacher、Safety、等待预载的入口、现场配置和 BC 权重。其余 3 个与归档源码逐行比较：`stage9b_probe.py` 第 290 行绑定回调的请求 ID，`first_round_physical.py` 第 171 行提前保存审查结果的 run UID，`contact_probe.py` 第 173 行合并启动守卫条件。下文使用原日志判定当时发生的事，代码位置指向当前工作区。三抓的 6 份 control/raw 文件字节哈希均与各自 manifest 相符；G1/G3 的 trace complete 为 false，G2 为 true；三条均保留用于停止诊断，正式试次结局见各自回执。[现场输入及指纹](../b601_stage10/semantic_execution/field/block01/inputs.json) · [原版本源码归档](../b601_stage10/semantic_execution/verification/final/source_bytes.zip) · [逐抓记录](../b601_stage10/semantic_execution/field/block01/runs/)

## 一条位置命令的四个值

**代码设计。** Owner 用上一成功参考生成候选，Safety 输出允许下发的绝对角。B601 还按映射编码，成功后回报线缆目标 `submitted_deg`，Owner 据此更新 `q_sent_deg`。独立位置反馈来自解码的编码器包，主机收包时间用于对时。FORCE_POS 的驱动百分比和速度码是命令参数。现场的力定义是两指法向力的算术均值，左右峰值分别检查。[ForceObservation.mean_N，第 82 行](../../src/lerobot/force_control/types.py) · [ForceRuntime.tick，第 1322、1389–1458 行](../../src/lerobot/force_control/runtime.py) · [B601 反馈解码及目标编码，第 688、1665–1715 行](../../src/lerobot/robots/rebot_b601_follower/control_backend.py)

**历史真机例子。** probe04 开向第 134 拍，上一成功参考 −235.132349423°，候选和保护后目标均为 −235.182349423°，成功提交 −235.182346408°，决策使用的编码器读数为 −235.147876666°。编码器接收时刻 364964169834600 ns，比新位置写完 364964172671800 ns 更早。轴回执结束 364964173030400 ns，Owner 收到的整包结束时刻 364964173034900 ns。对应 `hardware_ack=unknown`。此链能定位宿主写完、反馈收包与参考更新；固件内部接收、生效与机械起动没有独立戳。[probe04 控制第 135 行，tick 从 0 起算](../b601_stage10/semantic_execution/field/runs/probe_04/stream/control.jsonl) · [逐请求回执，第 3 行](../b601_stage10/semantic_execution/field/reviewed_probe04/attempts.csv)

## 采样、发布、决策、推理和写完

X518 配置寄存器读回 400 Hz、kg、4 位小数，每寄存器计数换算 0.000980665 N；这是数值步长。采集进程在完整 Modbus 响应后取 `timestamp_ns`；父进程发布取 `arrival_timestamp_ns`。probe04 和 G1–G3 的有效力流宿主序号连续，设备采样时间及设备序号全空。能核实配置和宿主读数速率，ADC 实际逐次采样、独立采样数、设备到宿主延迟和绝对测力精度均无相应标定证据。[X518 读配置，第 260 行](../../src/lerobot/sensors/x518/protocol.py) · [选轮询频率及读响应，第 39、92 行](../../src/lerobot/sensors/x518/acquisition.py) · [父进程分发，第 338 行](../../src/lerobot/sensors/x518/sensor_x518.py) · [发布戳，第 216 行](../../src/lerobot/sensors/sensor.py) · [probe04 manifest](../b601_stage10/semantic_execution/field/runs/probe_04/stream/manifest.json)

下表各 Hz 均为同一运行内 `(事件数−1)/(末戳−首戳)`。前三种时钟分别是 Modbus 读完、父进程发布、Owner 决策锚点；位置提交按成功轴的 `write_completed_ns`。Owner 包括启动与故障行，写完频率仅覆盖首末成功位置命令，窗口长度不同。模型次数按实际在线算法与预测字段核对。

| 历史记录 | 有效双指读数 | 宿主读完 Hz | 宿主发布 Hz | Owner 行数 / Hz | 成功位置写数 / Hz | 学习策略推理 |
|---|---:|---:|---:|---:|---:|---:|
| probe04，同一摆位的第 4 次运行 | 2,446 | 399.496 | 399.498 | 305 / 50.000 | 301 / 50.001 | 0 |
| G1，预排 BC | 525 | 399.998 | 399.994 | 19 / 45.059 | 14 / 50.187 | 0 |
| G2，预排固定 I-P | 2,841 | 399.995 | 399.967 | 324 / 50.056 | 320 / 50.004 | 0 |
| G3，预排自适应 I-P | 481 | 399.298 | 399.205 | 18 / 42.570 | 14 / 42.569 | 0 |

probe04 的 305 个独立编码器回包时间戳约 50 Hz，只出现 8 个不同角码。G1/G2/G3 的控制窗内，连续发布时间最大间隔分别为 37.577、25.695、45.460 ms；同两条相邻宿主源读数仅相隔 2.517、2.653、2.115 ms。取控制首末决策锚之间的力源样本，返回至发布延迟 ≥20 ms 的为 7/160、2/2581、11/160。全记录还包括开停，此处没有把启动积压算入在控时延。相近的首末平均频率可以伴随连续数十毫秒没有新样本可供控制使用。[probe04 双指流](../b601_stage10/semantic_execution/field/runs/probe_04/stream/raw_force.jsonl) · [G1 双指流](../b601_stage10/semantic_execution/field/block01/runs/B1-G1/trace/raw_force.jsonl) · [G2 双指流](../b601_stage10/semantic_execution/field/block01/runs/B1-G2/trace/raw_force.jsonl) · [G3 双指流](../b601_stage10/semantic_execution/field/block01/runs/B1-G3/trace/raw_force.jsonl)

**已有学习推理的真机参照。** 11 月同瓶静态保力的另一版权重在 180 s 记录中有 8,999 个带 Student 预测的决策，按这些决策锚为 50.0001 Hz，9,000 次成功提交按回执结束为 50.0000 Hz。记录的推理耗时中位/P95/最大为 0.702/0.887/2.544 ms。该 GRU 每个 Owner 决策取一行历史，最多 20 行。Stage 10 另有按决策锚消费原生历史的 ObservationBuilder。G1–G3 的正式策略推理计数均为零，因此这组三抓的推理耗时分布无样本。[11 月原始控制流](../force_teacher_tuning/49269781d41e42e3920aedec9ad921e3/run/stream/control.jsonl) · [旧 Student 的窗口与推理，第 119、170、373 行](../../src/lerobot/force_student/causal.py) · [Stage 10 原生历史，第 159–217 行](../../src/lerobot/force_rl/observations.py)

## 位置写入前是否仍在有效期内

**代码设计。** 普通单夹爪 sequential 入口在 Owner 调用适配器之前检查拍截止、决策年龄、力和关节新鲜度。普通预载没有把这些共同约束的绝对截止传给 `send_gripper_position`。已登记探测另有 `send_by_ns` 分支；后端编码完成后才启动本地 20 ms 发送预算，若传入上界则取两者较早值。`_write_once` 检查剩余时间、记录 `command_attempt`、调用 `serial.write`，返回后取写完戳；之后还可能等反馈和检查预算。后端回执耗时包含写前与读回，位置命令返回 unknown 时可能没有写完戳。此处讨论的是普通预载实际使用的分支。[Owner 的拍内检查与分支，第 1283–1388 行](../../src/lerobot/force_control/runtime.py) · [后端写入，第 1596–1625、1655–1718 行](../../src/lerobot/robots/rebot_b601_follower/control_backend.py) · [实用配置，第 34–58 行](../b601_stage10/semantic_execution/field/probe_matched_contact/owner_settings.json)

**历史真机复算。** 三抓共 361 行，其中 349 行有位置回执，348 次成功、1 次 unknown，余 12 行没有位置提交。349 行的 `effective_send_deadline_ns` 均空。依原约束事后重建 `D=min(拍始+40ms, 决策+20ms, 力源戳+50ms, 关节收包+50ms)`，与实际传入的截止分别登记。对成功轴，在其 `send_start_ns` 至 `write_completed_ns` 内匹配唯一位置 `command_attempt`，排除查询和失能。348 次可配对写中，347 次尝试与写完均早于 D，1 次两者均超 D。另 1 次无法归类。分位数用线性插值，先在各抓内部计算相邻间隔，再合并。G2 占 320 次成功写，不能据合并分位数估计其他工况的可靠性。[G1 控制流，第 18 行](../b601_stage10/semantic_execution/field/block01/runs/B1-G1/trace/control.jsonl) · [G2 控制流](../b601_stage10/semantic_execution/field/block01/runs/B1-G2/trace/control.jsonl) · [G3 控制流，第 17 行](../b601_stage10/semantic_execution/field/block01/runs/B1-G3/trace/control.jsonl)

| 宿主阶段（ms） | 分母 | P50 | P95 | P99 | 最大 |
|---|---:|---:|---:|---:|---:|
| 决策 → 后端回执开始 | 349 | 0.781 | 1.254 | 1.453 | 44.950 |
| 后端回执开始 → 整包回执结束 | 349 | 1.130 | 1.904 | 2.205 | 37.968 |
| 实际位置包尝试戳 → 宿主写完 | 348 | 0.101 | 0.180 | 0.292 | 0.466 |
| 宿主写完 → 整包回执结束 | 348 | 0.402 | 0.542 | 0.719 | 1.009 |
| 决策 → 宿主写完 | 348 | 1.494 | 2.694 | 3.038 | 48.622 |
| 相邻成功位置写完间隔 | 345 | 19.994 | 20.834 | 21.843 | 66.007 |

写调用列从审计事件起算，包含调用前少量宿主开销；设备串口线上的最后一位、固件收命令和机械生效的实际时刻未知。只看成功样本会漏掉 G1 的 37.968 ms，因而回执列保留 unknown。每抓判断如下。

| 试次 | 截止及提交证据 | 共同预载与正式暴露 |
|---|---|---|
| G1 | tick 17 查询已有新鲜角。决策到回执开始 1.475 ms；回执历时 37.968 ms，整拍 45.335 ms。缺位置尝试与写完凭据，后续失能有自己的命令事件。 | 此前 14 次正常预载提交；BC 未接管。 |
| G2 | 320 次成功，最大决策到写完 3.615 ms，最大相邻成功写完间隔 29.582 ms。结尾等待预载未达、请求停止。 | 6.380 s 普通预载中，均力 1.691–1.973 N。8 个合格拍全部孤立，无一段持续 160 ms。正式固定 I-P 段未进入。 |
| G3 | tick 16 的 D 为 366390501742800 ns。位置尝试 366390530164000，写完 366390530364400，回执结束 366390531061300 ns。写前超 D 28.421 ms，写完超 D 28.622 ms，超拍截止 9.608 ms。随后以 `tick_deadline_after_send` 停止。 | 13 次正常预载提交，另 1 次成功写完后判故障。R1 评价拍 0。 |

G2 的 320 拍中，实角均在带内，左右力各 103/104 拍在带内，成功参考与实角差有 122 拍在带内，316 拍无裁剪；这几列允许重叠。真正满足均力 `1.83 ± (0.04/3) N` 的只有 tick 44、57、88、104、134、193、239、269，且均通过其余在线条件。就这条记录，即使其余条件全满足，均力也无法连续驻留。160 ms 资格按决策戳计算；调用者约每 5 ms 轮询最新行，以上计数用完整原始台账逐拍复核。三抓评分器的九个目标窗全未到达。三次均有失能反馈与传输关闭记录。[在线资格，第 246–294 行](../../examples/force_student/stage10_cerebellum.py) · [轮询，第 195 行](../../examples/force_student/stage9b_probe.py) · [逐抓复算](../b601_stage10/semantic_execution/field/block01/readback.json) · [正式评分原件](../b601_stage10/semantic_execution/field/block01/score/pilot_scores.json)

## 当前工作区的无电机复核

**在内存设备上复现了普通预载路径的截止缺口。** 本轮用仓库自带 `bench`、`track` 和 `step` 进入 `FORCE_TRACK`，仅在假夹爪发送函数入口推进手动时钟，再调用原 `FakeGripper.send_gripper_position`。两次用独立夹具，均为原 40 ms 拍预算。无注入时，收到的 `deadline_ns=None`，本拍成功并留在 FORCE_TRACK；注入 45 ms 时同样收到 None，假设备在决策后 45 ms 返回成功写完，随后 Owner 记 `tick_deadline_after_send`。这是当前代码在假设备上的实际运行。现场 G3 的停顿起因仍未知。[夹具，第 32、221–246 行](../../tests/force_control/test_runtime.py) · [假夹爪收到截止时的实现，第 231 行](../../src/lerobot/force_control/fake_hardware.py)

复算该反例的最小 Python 片段仅调用内存夹具。每次新建夹具避免故障状态带到对照。

```python
from contextlib import contextmanager
from unittest.mock import patch
from tests.force_control.test_runtime import bench, step, track

for delay_ms in (0, 45):
    with contextmanager(bench.__wrapped__)() as rig:
        runtime, device, _, _, clock = rig
        track(rig)
        send = device.send_gripper_position

        def delayed(*args, **kwargs):
            print("deadline passed to adapter", kwargs.get("deadline_ns"))
            clock.advance(delay_ms / 1000)
            return send(*args, **kwargs)

        with patch.object(device, "send_gripper_position", delayed):
            row = step(rig)
        print(delay_ms, row["send_status"], row["phase"], row["failure_reason"])
```

另外单独运行了 3 项现有 CPU 测试，3 项通过。显式提供过短截止时，假串口的后端确实拒写；冻结 BC 旁路后重新等待预载；不完整三向组排除于配对统计。这三项与上面的缺口复现覆盖不同入口。[显式截止用例，第 446 行](../../tests/force_control/test_b601_control_backend.py) · [预载复核用例，第 207 行](../../tests/force_rl/test_stage10.py) · [三向配对用例，第 28 行](../../tests/force_control/test_stage9b_probe.py)

## 工程阻塞与反证

1. **普通预载需要把同一个绝对截止传到实际写包处。** 在 probe04 的 301 个成功位置提交中，59 个携带已登记探测截止，59 个均在截止前写完，最小余量 4.456 ms。该结果证明探测分支在本次有成功路径；G3 表明普通预载分支仍需独立验收。[probe04 原始控制流](../b601_stage10/semantic_execution/field/runs/probe_04/stream/control.jsonl)
2. **共同预载要能在原限值下连续稳定。** G2 给出无需推理即可复查的卡点。G1、G3 的两次早期停顿与宿主力发布空档接近；G2 首批也有 25.695 ms 发布空档却继续运行。逐线程记录器刷盘、调度和驱动的边界时刻不全，不能指定某一线程、磁盘或硬件故障为根因。G1/G3 应各计一次起源故障，保护心跳不重复计数。[逐抓 I/O、力流和 GC 时轴](../b601_stage10/semantic_execution/field/block01/stall_audit.md)
3. **验收证据需覆盖正式接管和物理后果。** 保留独立摆位、现场承托观察、动作身份、双指源时/到达时、位置写完和独立实角回包。没有晚写且得到可评分目标窗，才可结束工程准备；一条合格承托试次只能验通链路。[算法可行性](ALGORITHM_FEASIBILITY.md) · [下一轮分级验收](SAFE_PROBE_PLAN.md)
