# 给定数值目标的夹爪反馈能做到哪一步

2026-12-06 · 算法可行性与数据可辨识性

**冻结小脑按给定目标做实物反馈，有窄工况的可行性证据。当前承托瓶的三法比较尚未取得第一次正式接管。** 一次匹配探测说明，改变成功提交的夹爪参考后，同抓内可以看到方向相符的晚期角度与双指力变化。能否在新抓点上预测这种差别，能否用它改善闭环，仍是两个待检验的问题。建议保留冻结 BC、固定及自适应 I-P 作为对照，暂缓选择新编码器或启动训练。[项目决定，第 7–13 行](../../RESEARCH_PLAN.md) · [硬件与提交时序](HARDWARE_TIMING_AUDIT.md) · [安全探测方案](SAFE_PROBE_PLAN.md)

## 已有能力与证据边界

| 证据层次 | 可支持的判断 | 决定性证据 |
|---|---|---|
| 代码设计 | `Samples.history` 以决策锚截断源时与可用时，物理历史包含双指力、实角、成功参考、年龄和有效位。P1/P2 共享结构，P2 另收事前给定的单次候选增量和随后的恒参考假设，预测 20/100/200 ms 的左右力与实角变化。反馈头另收目标力。 | [历史构造与两种读出，第 39、68、120、178 行](../../src/lerobot/force_student/contact_response.py) · [事前登记、回执与标签检查，第 127–211 行](../../examples/force_student/stage9a_response.py) |
| 历史离线运行 | 2,735 个成功 Teacher 反馈修正按实际增益可重建，最大差 0.000014°；同一观察换增益有 93 拍修正明显反向。模仿这些标签可以学习 Teacher 的动作风格，仅凭动作误差不能确定哪个动作控力更好。历史语言回放也能检验 Owner 消费哪一阶段的目标，实物到力还需读双指。 | [增益重建与输入指纹](../b601_stage8_algorithm/closed_loop/real_gain_fit.json) · [语言回放逐事件，含执行通道](../b601_gate_20261204/window1/events.csv) |
| 历史仿真闭环 | 接触和力同时留出的 72 种配对条件，优选示范短趋势 S2、混合增益 S2、统一整定 I-P 的计划窗均力 MAE 分别为 0.209、0.372、0.172 N。两组 S2 各含 3 个种子，不能把 216 条轨迹写成 216 种独立条件。 | [按 joint_holdout / novel / novel 筛选的评分表](../b601_stage8_algorithm/closed_loop/closed_loop_summary.csv) · [逐次仿真](../b601_stage8_algorithm/closed_loop/closed_loop_trials.csv) |
| 历史真机闭环 | 11 月较早 GRU 同一会话执行 5→3→6→2→6 N，去各段首 2 s，实测均力 4.982、3.022、5.963、2.301、5.962 N。训练档外的 6 N 两次接近目标，2 N 持续偏高。另一权重同瓶 5 N 可静态保力约 180 s，持续晃动另有一次滑落。独立物体泛化和可靠持物尚待检验。 | [多力值原控制流](../force_teacher_tuning/3aedcf71bcce4532ba68901555226b14/run/stream/control.jsonl) · [逐段分析](../force_student/position_feedback_age_ablation_20261104/live_analysis.json) · [另一权重原始静态流](../force_teacher_tuning/49269781d41e42e3920aedec9ad921e3/run/stream/control.jsonl) · [滑落实物观察](../student_endurance_20261117/CONTINUOUS_MOTION_20261118.md) |
| 当前试点的实物结局 | B1-G1/G2/G3 各一次独立重摆，计划分别评估 BC、固定 I-P、自适应 I-P。正式接管 0/3，目标窗到达 0/9。三个不同长度的预载 MAE 都来自共同 I-P。该组对三种反馈器的相对误差、恢复及持物效果没有观测。 | [原始评分及各文件 SHA](../b601_stage10/semantic_execution/field/block01/score/pilot_scores.json) · [接管与起点缺项](../b601_stage10/semantic_execution/field/block01/handovers.json) |

共同的被控量是双指法向力算术均值（N），同时核对每指峰值。算法决策时使用实际到达的力和实角；候选角、保护后角与成功线缆参考各自保留。成功写完可作为宿主动作暴露锚；编码器变化和双指变化必须由另外的观测给出。Stage 10 冻结 BC 的速度提议（°/s）经现场 0.5°/s 限幅后乘 min(实际控制间隔, 20 ms)，相邻决策或实际控制间隔超过 30 ms 时拒绝正式学习动作，加到上一成功参考；`ContactFeedbackGRU` 的候选接口输出的是每决策拍的角增量（°/拍）。旧 GRU、Stage 10 BC 与候选响应头的权重和输入合同分别核对。[Stage 10 时长与动作映射，第 207–211、511–519、552–561 行](../../src/lerobot/force_rl/online.py) · [候选反馈头，第 178–195 行](../../src/lerobot/force_student/contact_response.py) · [力定义，第 82 行](../../src/lerobot/force_control/types.py) · [三种位置与时钟的具体反例](HARDWARE_TIMING_AUDIT.md) · [现场 BC 文件指纹](../b601_stage10/semantic_execution/field/block01/inputs.json)

## 独立样本、缺失与划分

| 数据来源 | 真正的独立单位和有效激励 | 缺失、用途及划分 |
|---|---|---|
| 历史 Teacher | 10 条独立抓放录像，瓶与玩偶各 5 抓。保存 14,117 帧，112,917 对有效宿主原始力读数。2,735 个成功反馈修正为闭环动作；原记录未事前注册开、闭、保持三向恒参考组。 | 沿用 8 抓训练、2 抓开发，开发为瓶/玩偶各一次 5 N。正式盲测 0。保存帧比控制台账少 13 行，按 tick 身份关联；7 个位置回读复用，不能生成新位置观测。设备力采样戳与序号缺失。[十抓索引与原件](../model_development_20261126/teacher_pilot_index.json) · [每抓帧及排除行](../b601_contact_dynamics_pilot/extraction.json) · [划分，第 63 行](../b601_algorithm_stage7/DATA_CONTRACT.json) |
| 承托探测 01–04 | **同一瓶、同一摆位**，4 次通电。各次注册动作数 0/0/3/3。03 和 04 都完成保持、开、闭，各含两个非零阶跃；03 的起始左右力跨度 0.05296/0.05492 N 超过各 0.040 N 的预定匹配线。只有 04 的 2 个非零激励和 1 个保持对照合格。即 1 抓、1 组三向、9 个时距标签。 | 01 未获得双向余量，02 因累积行程保护停止，03 的九个标签排除于跨方向比较；04 九个标签齐全。四次各有 3,928/2,143/1,289/2,446 对有效宿主力读数。该摆位用于开发及 R1 标定，独立验证/盲测均为 0。现场事后确认承托，无可见滑移或干预，视频引用为空。[摆位与四次回执](../b601_stage10/semantic_execution/field/powered_sessions.json) · [03 原始起点复核](../b601_stage10/semantic_execution/field/probe03_match_audit/match.json) · [04 逐请求](../b601_stage10/semantic_execution/field/runs/probe_04/report/attempts.csv) · [观察原件](../b601_stage10/semantic_execution/field/runs/probe_04/field_observation.json) |
| 共同预载 G1–G3 | 在上述探测摆位之外，另有三次经现场见证的独立重抓。发生过共同预载的位置提交，正式方法有效暴露 0，预先指定目标阶跃 0 次实际激活。 | G1 一次提交结局未知；G3 一次已写完但迟到；G2 一次预载等候终止。三个预期接管起点和九个完整目标窗均缺，承托条件不能给出悬空持物结局。本轮与这组历史试点都没有新增训练更新。[逐抓记录与重摆原件索引](../b601_stage10/semantic_execution/field/block01/readback.json) · [现场目标日程](../b601_stage10/semantic_execution/field/block01/trial.json) |
| 历史随机探索反例 | 同一承托瓶的一次抓取有 41,202 次成功随机提交。剔除目标段首尾后为 25 段、40,459 个起点。100 ms 有 39,949 个可用起点；正负随机组的左右力增量差为 +0.01782/+0.01667 N。 | 该窗内原策略又提交 4–5 次。可支持该策略继续闭环时的平均后效，不能当作独立单步激励或新抓验证。保持为历史开发资料。[原始控制/双指流](../force_rl/rl_frontier_20261110/live02/9dbff02c6430487b8b2f086d1bd7d582/run/stream/) · [重建、错位对照及分母](../b601_stage9a/rl_innovation_audit.json) |

**划分风险。** 现有探测报告使用 `run_uid` 计算三向对照和抓数；四次通电有四个 UID，但现场登记只有一个摆位。如果今后合并多次通电，须先映射经见证的 `placement_id`，再按抓、会话及目标声明按需留出整件物体。一个摆位的所有时距、方向及恢复都进同一集合。本轮没有创建新的训练或验证集。[计数实现，第 442–448 行](../../examples/force_student/stage9b_probe_report.py) · [现场同摆位声明](../b601_stage10/semantic_execution/field/probe_matched_contact/prospective.json)

## 标签时钟与可辨识性

**旧录像不能直接以“下一帧”作 20 ms 标签。** 在 2,735 个成功反馈修正中，下一帧实角收包减本次轴回执结束的 P05/P50/P95 为 −0.049/1.393/2.059 ms，163 次 ≤0；相对宿主写完为 0.822/1.533/2.209 ms。两条开发录像的 549 个接触起点中，20 ms 已有 297 个跨过后续成功提交，未跨者 252 个；100 ms 分别为 256 个跨 4 次、293 个跨 5 次，200 ms 分别为 240 个跨 9 次、309 个跨 10 次。事后取得的下一条 Teacher 动作不能作为本拍已知条件。[按抓时钟复核](../b601_stage9a/response_clock_audit.json) · [逐起点结果](../b601_contact_dynamics_pilot/force_prediction_samples_wide_ridge.parquet) · [复算实现，第 56 行](../../examples/force_student/stage9a_teacher_audit.py)

**probe04 的三向标签可对齐到宿主时钟。** 保持、开、闭分别在决策后 1.129、2.802、1.243 ms 完成首次位置写入。原协议以决策为零、以决策前最后可见样本为基线，分别查找距 20/100/200 ms 最近的有效力源事件和位置收包。9 个标签的力时差为 −1.156 至 −0.795 ms，角时差为 +0.079 至 +0.353 ms，两源间隔 1.141–1.262 ms。它们量化的是选样误差；设备内部采样与机械起动的时差未知。起始角都为 −235.14788°，两指起始力跨度仅 0.00294/0.00392 N。20/100/200 ms 的全部实角差均为 0 个编码器码。[完整对齐表，第 2–10 行](../b601_stage10/semantic_execution/field/reviewed_probe04/time_alignment.csv) · [九个标签](../b601_stage10/semantic_execution/field/reviewed_probe04/responses.csv) · [逐方向实发与起点](../b601_stage10/semantic_execution/field/reviewed_probe04/attempts.csv)

| 能问的物理问题 | 当前可报告的量 | 可估计性及反例 |
|---|---|---|
| 同抓内方向是否影响读数 | 100 ms 的开减保持，左/右 −0.00294/−0.00098 N；闭减保持 +0.00588/+0.00883 N。恢复前最大有符号位移依次为保持 0、开 −0.13114°（6 码）、闭 +0.02186°（1 码）。 | 同抓描述可算，抓间差及置信区间**不可估计**。两指起始趋势外推 100 ms 可解释相当部分闭向差；03 的保持段也有实角变码。须保留漂移与保持对照。[六个配对差](../b601_stage10/semantic_execution/field/runs/probe_04/report/paired_responses.csv) · [04 完整窗与 03 轨迹](../b601_stage10/semantic_execution/field/probe04_readback/measurements.json) · [03 实测](../b601_stage10/semantic_execution/field/probe03_readback/measurements.json) |
| 局部刚度 | 旧 Teacher 中满足有向实角行程、持续接触和姿态筛选的均力窗共 83 个。仅取 1–2 N 加载段，瓶的电机侧等效斜率中位 0.457 N/°（4 窗/4 抓），玩偶 0.106 N/°（4 窗/2 抓）。该资料的主筛最小行程为 3.432°。 | 这些限定条件内的描述斜率可估。probe04 的 20–200 ms 实角分母为零，该窗局部斜率**不可估计**。恢复段用于 R1 的 1.11047 N/° 来自同一事件两个重叠窗、均只跨 1 码；改用 0.04° 激励门槛时为 0 个有效窗。材料刚度（N/mm）缺接触压缩量与几何标定，**不可估计**。[逐窗斜率](../b601_contact_dynamics_pilot/stiffness_analysis.csv) · [筛选阈值](../b601_contact_dynamics_pilot/stiffness_config.json) · [R1 逐窗敏感性复算](../b601_stage10/semantic_execution/field/r1_readback/replay.json) |
| 响应延迟 | 开、闭的首次实角换码距决策 280.196/380.350 ms，距写完 277.394/379.106 ms，均早于各自恢复。保持全窗无换码。旧 Teacher 160 次候选中 97 次同向过阈；过阈前无明显追加命令的 45 次全在非接触段。 | 可报告宿主观察到的首次越过量化阈时刻和未越阈窗；机械死时、设备执行时差、材料专属时延**不可估计**。零码期间可能已有亚码运动。不能据这两次观测改所有输入窗。[探测原始实角/力读回](../b601_stage10/semantic_execution/field/probe04_readback/measurements.json) · [旧逐事件状态及区间](../b601_contact_dynamics_pilot/dynamic_response.csv) |
| 固定位置的力松弛 | 旧 Teacher 有 2,486 个 ≥0.5 s 接触候选起点，实角近静剩 301，加六轴稳定剩 0。承托瓶被动撤手后的同码降力与 probe04 保持窗中的漂移可观察。 | 没有足够长且可复现、几何受控和载荷史已知的恒实角段。材料松弛时间常数、迟滞回线及摩擦系数**不可估计**。本轮未拟合。[十抓松弛覆盖](../b601_contact_dynamics_pilot/relaxation_coverage.csv) · [被动撤手原件](../b601_stage10/semantic_execution/field/passive_after_pressure_01.json) · [加载卸载配对](../b601_contact_dynamics_pilot/hysteresis_pairs.csv) |

## 算法取舍

- **当前可行。** 保持给定正确目标的冻结反馈路线，用现有 BC 和经典对照验收真实接管、到力及保持。原生力应保留用于单指峰值。十抓 2,811 个符合历史接触条件的拍间隔中，73 个至少一指的原生峰比端点高逾 0.05 N；但在两个独立开发抓上，用相同约 40 ms 历史跨度预测 20 ms，三拍趋势的左右 MAE 为 0.05089/0.04742 N，所有原生点拟合趋势为 0.05197/0.04896 N。提高策略推理频率的收益尚待验证。[逐抓趋势](../b601_stage9a/sampling_by_grasp.csv) · [原生峰值审查](../b601_stage9a/sampling_audit.json)
- **有条件可行。** 动作条件预测先与持值、短趋势、同等容量无候选模型、按相同信息拟合的局部线性模型比较。在独立重抓上，按方向相对保持的分指力与实角差、符号、绝对误差和覆盖率评分；打乱候选后应丧失相应区别。等量示范、相同保护与动作预算下，再看是否减少跟踪误差或调参成本。R1 要同时报告有新估计的拍数及倍率实际偏离 1 的拍数。[比较器，第 326–370 行](../../examples/force_student/stage9a_response.py) · [R1 更新和失效回退，第 79 行](../../src/lerobot/force_rl/adaptive_ip.py)
- **当前决定。** 足以继续研究受控后的真实响应；不足以宣称跨物体动作预测、学习优于经典控制，或决定加长编码器、采用视觉先验、启动 RL。最能改变判断的证据先是一条完整承托接管和目标窗，然后是新摆位上可重复的区别。若保持和短趋势在盲抓上已能解释所有变化，维持简单反馈方案。[本轮工程阻塞](HARDWARE_TIMING_AUDIT.md) · [分阶段取证及停止条件](SAFE_PROBE_PLAN.md)
