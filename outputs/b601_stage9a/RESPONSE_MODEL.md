# 已知一次夹爪动作，怎样预测接触响应

**接口、原件导入、训练、独立加载与因果检查已就绪。现有实录缺少跨接触、起始状态可匹配、事前排定的三向动作。本轮没有在实录上训练或发布 P1、P2 权重。** 历史单瓶随机动作可测原闭环的平均后效，无法替代这里的固定后续参考。[可辨识性证据](IDENTIFIABILITY.md)

## 从源事件构造同一个观察

三个输入流都是同一抓取内的真实事件。双指力单位为 N，角度全部用闭向为正的电机度。每种数据都先看是否已到达当前 Owner 决策，缺少新鲜有效的当前值时保留原因。实角源戳为位置回包时刻，保守可用时刻为控制记录首次读到该回包的决策。重复序号不能贡献新运动。命令历史仅纳入有完整成功回执的实际参考。连续物理历史可跨同抓目标修订，重抓、退出、故障和历史连续性中断各按原件处理。探测后自然失接触是可观测后果，同抓保持参考时测得的零力照常进入标签。[原件导入](../../examples/force_student/stage9a_export.py) · [观察与标签](../../examples/force_student/stage9a_response.py)

复用已有的 200 ms 双指有序编码及同一组位置、命令时间格。八格各 25 ms，由旧到新，每格 7 项为相对当前左右力的均值和有效位、相对实角均值和有效位、相对成功参考均值和有效位。单层 16 单元 GRU 将八格编码为上下文 `z`。读出另取当前左右力、成功参考减实角、三种源年龄和实角除以 180° 的固定尺度，共 7 项。绝对开口可能泄露工况，正式评价需要匹配开口并报告去除该槽的消融。物理分支没有任务目标、Teacher 增益、对象名或 VLA token。[复用的有序历史](../../src/lerobot/force_student/multiscale_feedback.py) · [模型与独立推理接口](../../src/lerobot/force_student/contact_response.py)

| 模型 | 当前观察与候选 | 输出 |
|---|---|---|
| P0 持值 | 三个当前测量 | 三个增量均为零 |
| P1 无候选 | 物理历史、当前状态，候选槽恒为零 | 每个时距的左右力变化与实角变化 |
| P2 有候选 | 与 P1 相同的结构，追加当前已知的闭向参考增量 | 相同三项输出。可在同一个 `z` 上比较不同候选 |

另有两组简单参照。一组外推过去 20 ms 的双指变化并保持实角，另一组用各时距独立的岭回归拟合起始载荷、趋势、命令超前量、开口、候选及载荷与候选的乘积。岭系数和网络标签尺度只在训练抓上拟合。P1、P2 同种子、优化器、更新数和参数量，按每个受支持时距内的训练抓取等权。三个输出按各自训练均方根缩放损失，评分回到 N 和度。[版本化配置](protocol.json)

## 一项动作和三个时距

候选是相对上次成功参考的单次增量，随后保持同一**绝对参考**。`known_at_ns` 约束整段计划在决策前已发放，包括 `hold_until_ns`。后续允许重复提交相同参考。实际动作及其时钟只用于核对标签。若当次未成功、三向命令无法在校准尺度上区分、出现新参考、Safety 介入、越过物理边界、独立标注的外扰或无可匹配读数，对应时距屏蔽，并保留原因。能否将提交命令区分开，用独立校准和实际回执判断。不会按事后是否产生足够大的受力或实际位移来筛成功。

名义 20、100、200 ms 从**决策**起算。在原生双指源时钟和独立角度接收时钟上分别找最近读数，两者都须晚于本次成功单轴回执。当前源时容差分别为 2.53105 ms 和 10.01 ms，依据传感间隔和位置回读分辨率。每条标签保留两种实际源时、可用时和偏差。20 ms 的力、角标签实际经过时间可不同。全部方法只在同一时域的同一批起点比较。训练侧有支持、开发侧无完整匹配组的读出不对外发布。能计分的时域仍须根据预测增益和可测效应决定是否用于控制。当前读出支持一次动作后保持。

## 数据与运行入口

1. 将已经保存的 Teacher 根按 `run_uid` 和 `episode_uid` 对应独立抓取。导入器调用生产只读验证和 Sidecar v2 Reader，在单独目录导出完整控制台账和双指原生表。一次历史瓶记录核对 1,392 个成功帧、11,136 对原生力，另保留一个无提交的控制末行。已验过的视频沿用原结果。[导入核对](export_check.json)
2. 用[清单模板](probe_manifest.template.json)登记整次试验。`ticks`、`native_force` 是相对清单的 Parquet。普通建模用 `train`、`dev`，完整会话与重抓不能跨划分。未保存的尝试仍用台账身份及 `unavailable_reason` 登记。`match_group` 表示事前同一条件、力档、预载方向与抓点。代码复核起始两指力、实角、最近双指趋势和命令超前量的校准跨度。支撑、共同力区及施扰来源要与独立记录核对。先验校准另用 `oracle_calibration` 角色。
3. 填真实单调钟的候选发放时刻、对应 `tick_id`、有符号增量、保持截止及匹配组。`external_intervention_intervals_ns` 写实测施扰区间，空列表表示探测段经核对无独立施扰。按时距保留登记、执行合格、三向组合完整、最终评分的分母。零变化留在 MAE 中。
4. `origin_audit.csv` 记录起点与排除原因。`per_grasp_mae.csv` 给每抓三输出的 MAE、可分变化数和判对数。`matched_predictions.csv` 保存逐点真值和估计。`action_vs_hold.csv` 在同一组历史上替换候选，比较开／闭相对保持的预测差与匹配抓取实际差，先按抓等权。P0、P1、单纯趋势在固定历史上的动作差为零。

以下均为 CPU 离线入口。使用新的输出目录，模板中的空值须由真实校准记录及采集台账填写。

```powershell
uv run --no-sync python examples/force_student/stage9a_export.py --root $teacherRoot --episode-uid $episodeUid --output $derivedTables
uv run --no-sync python examples/force_student/stage9a_response.py --manifest $probeManifest --output $auditRun --audit-only
uv run --no-sync python examples/force_student/stage9a_response.py --manifest $probeManifest --output $fitRun
uv run --no-sync python examples/force_student/stage9a_oracle.py --calibration-manifest $calibrationManifest --output $priorFile
```

独立 CPU 推理在启动时调用 `predict = load_response(checkpoint)`。每个决策用 `encode_history(...)` 得到 `history`，再运行 `z, by_horizon = predict(history, candidates_deg)`。每个经开发数据覆盖的时距返回 `[候选数, 3]` 的数组。预测模块不发动作。学习反馈臂通过 `ContactFeedbackGRU` 把同一物理编码和显式目标力接到 BC 动作头，C5 另用响应损失更新共享编码器。进入 Owner 仍需通过原接管与 Safety 合同。[原执行接口](../b601_stage8_algorithm/PORTABLE_FORCE_VLA_INTERFACE.md)

## 已经检验到哪一步

十条实录各选三个反馈起点，删去决策之后的控制行和仍未到达的原生力，重算得到完全相同的历史、当前状态、基线和成功参考。专项测试另覆盖在途／失败提交、重复包、裁剪、后续变令与时域删失、同抓失接触、会话重用、起始状态失配、模型加载、固定历史切换候选及共享编码器梯度。测试内的小型构造数据用于验证训练入口。本轮没有 P2 超过 P1 的独立实物成绩。[真实截断审计](response_clock_audit.json) · [专项及相邻回归](targeted_tests.xml)
