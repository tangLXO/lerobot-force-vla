# 承托三向探测与冻结重抓

**到台第一件事是选一件能稳定承托的开发物体，标记夹指抓点与物体朝向，记录支撑是否会动。** 六轴固定，确认双指零载波动、实角分辨率、预载稳定范围、独立观测方式和原有保护。随后用已有 9B 入口在同一抓内做一次保持、开向和闭向。三个方向只算一次抓取。

## 现场填表与首抓

1. 复制本目录的 `site.template.json`，路径可写为相对该文件的位置。在 `settings` 指向已核对的现场 I-P/Safety 设置；`probe_profile` 指向填好的 [9B 配置](../../../b601_stage9b/probe_profile.template.json)，填入抓点、预载、左右力与角度起点范围、趋势与参考超前量、三向起点允许跨度、开闭步长与单指力顶、分辨率及读回时钟容差。`probe_session_id` 写本次独立身份。保守保持预算取 `hold_ms − dispatch_ms`，现场要为 100 ms 标签预留两路源时偏差，并为 200 ms 尽可能保留已知后续参考。
2. 做冻结比较前再填 `trial`、`adaptive_ip`、`scoring_protocol`，分别使用[冻结试次](../../trial_profile.template.json)、[独立开发标定](../../adaptive_ip.template.json)和[共同评分](../scoring/pilot_protocol.template.json)。确定同一安全目标日程，安排不与施扰重叠的保持、升力、降力段。扰动表为每个事件预留编号、目标段号（从 0 起）、段内提示起止秒、结束后的恢复观察秒数、欠力／过力施扰位置与方式及假施扰手续。各方法在相同目标、相同段和相同提示时刻执行同一计划。实际力偏差大小仍从原生记录读回。
3. 第一次运行下列 `--check`。它只检查本次选中的原入口。现场按[9B 现场手册](../../../b601_stage9b/HARDWARE_PROBE_GUIDE.md)用同一命令把 `--check` 改为 `--hardware` 才出现操作者确认。探测输出在 `$runs/probe`。预载稳定后输入 `lock`，等 `probe.ready=true`，每次确认已恢复再做下一方向。各方向的绝对参考和截止时刻均先登记。把独立支撑和现场干预登记到 `probe/field_observation.json`，按该手册重建报告。

```powershell
$pilot = 'examples/force_student/first_round_physical.py'
$site = 'outputs/b601_stage10/onsite/site.json'
$runs = 'outputs/b601_stage10/onsite/development_01'
uv run --no-sync python $pilot --list
uv run --no-sync --with 'matplotlib>=3.10.3,<4' python $pilot --check --slot probe --site $site --runs $runs
uv run --no-sync --with 'matplotlib>=3.10.3,<4' python $pilot --score "$runs/probe" --output "$runs/probe_review"
```

看 `paired_responses.csv` 100 ms 的 `paired_mean_*`，分别比较开减保持、闭减保持的实角和左右力，与独立标定的角度分辨率和 `configuration_suggestions.json` 的稳定波动比较。查实角是否实际运动、夹指力是否出现可分且可重复的差异。保留 20/100/200 ms 的注册、有效、匹配数和 `time_alignment.csv` 的实际源时；保护、位移未分辨、保持窗内参考变化与缺样留在记录。一抓的跨抓 SD 留空。之后每次完整重抓可用同一冻结探测配置走同一流程，各次原目录一起传给 9B 报告取配对差的样本 SD。只在同抓开／闭／保持三种结果均可读时计入 `complete_triplet_grasps`。

## 三组重复性与起点核对

[预排表](order.json)以种子 20261204 随机排列三个平衡区组，每种方法在第 1、2、3 个位置各出现一次。每个格子重新松开、取下、摆回、对齐并建立共同预载；用一个新目录记录一次尝试。软件统一使用已钉指纹的 SAC 父 BC 配置，R2 还核对父 BC 权重。R1 需现场已有独立开发接触标定。R0、R1 在预载稳定后 `start`。R2 在同一 I-P 预载下 `shadow`，确认旁路读回并重新核对起点后 `start`。

```powershell
$slot = 'B1-G1'
uv run --no-sync python $pilot --check --slot $slot --site $site --runs $runs
# 独立运行完成后，补齐该抓的 physical_observation.json，再用同一评分器读回。
uv run --no-sync python $pilot --score "$runs/$slot" --site $site --output "$runs/score-$slot"
uv run --no-sync python $pilot --handovers "$runs/B1-G1" "$runs/B1-G2" "$runs/B1-G3" --site $site
```

操作者先用 `status` 读对齐状态、实角、先前成功参考、当前左右力和 Owner 决策钟。评分从首个 `evaluate_*` 已接管的评价段开始，按 Owner 生效目标及独立评分器确认的动作来源／成功提交确定暴露，止于预定窗口、下一目标、实际中止或结束边界。I-P 接触、对齐和旁路时间单列。R0 在预载和正式段都叫 `force_teacher_ip`，必须读 `evaluation_index` 与目标生效钟。R1 的 `adaptive_ip.usable` 和倍率说明当时是否实际取得自适应估计。`--handovers` 展示每段目标生效钟、接管决策、所选两路源时、首拍提交和首个非评价决策；现场 `--site` 同时核对每抓六项起点和三个独立重抓的逐项跨度。缺测、超界和配置变化逐项列原因，所有已尝试记录保留。

施扰开始与结束分别输入一次 `disturb`。Owner 的键盘标记与观察员确认的实际物理起止分别保留。按[观察模板](../scoring/physical_observation.template.json)将同一 `event_id`、类型、原始时间依据、执行情况及实际起止写入每抓 `physical_observation.json`，使用同一主机单调时钟。中止后已有的 `trial.json` 还保存全部预定事件和恢复时限。未实施、未恢复、人工接管和缺测照实留空或标记。保存独立原件和 `run_uid`。承托阶段观察支撑／移位。若另行选择悬空，独立视频或观察员需核实全程持物、掉落、物体移动、真正放手及落点；该单夹爪入口只执行原位承托试验，整臂悬空与抓放须使用项目已有相应任务入口并独立记录。承托结果不能填写悬空成功。

首轮每种方法三抓只看同一条件下的重复波动和配对差，每抓中的阶跃和扰动共享一次重抓身份。逐抓登记准备、预载、实际测试和复位耗时；按事件和方法分别记录成功覆盖与失败率。第二开发实例先用同口径探测确认响应确实有别，再在两个实例共同安全力域内比较；用 `second_development_instance` 登记证据。正式整件留出另填 `whole_object_holdout`，在方法、归一化、控制与评分冻结后开封。正式量由配对波动、独立实例数与实测用时决定。

## 本次离线执行

同一探测原件重跑的 16 份输出中有 14 份逐字节一致，包括原始逐动作读回、全部时钟表与三幅响应图；配对 CSV 增加同抓三向均值和跨抓 SD，Markdown 增加相应口径说明。[逐件 SHA-256 差异](probe_hash_comparison.json)

- 旧阶段 10 的三向软件会话原件为 `outputs/b601_stage10/software/contact_triplet`。重新读回 3/3 登记成功，每个时距均 3/3 有效并匹配。100 ms 开减保持的左／右／闭向实角为 −0.11561 N／−0.11561 N／−0.11569°，闭减保持为 +0.11566 N／+0.11566 N／+0.11573°。一抓，SD 空白。[逐时距结果](probe_readback/paired_responses.csv) · [源时](probe_readback/time_alignment.csv)
- 原冻结演练的 R0/R1/R2 都设 1 N 预载。实际接管观测分别为 0.64546、0.65886、0.80914 N，首拍均报告成功提交。代码预检通过仍能遇到不同起点。原件均为模拟；现场匹配须用本次标定的范围与跨度。[逐抓起点与时间边界](handovers.json)
- 带三个软件时钟事件的 B601 R0 `--check` 可保留全部计划、配置指纹与时限；学习器关闭，未生成试次目录。真正的现场设置、步长和 R1 标定待填。空现场表与空 9B 探测模板分别被对应入口拒绝。`--list` 产生九个计划格，新增真实试次为零。[只读收据](cue_preflight.json)
- 三项针对性回归通过。跨抓拼凑三个方向不会产生同抓配对差，重复拍不会增加 SD 分母；区组初态含缺项／跨度过大或使用同一事件窗时，检查会标出相应问题；把 R2 的父权重换成另一个文件会在派发前被拒绝。[回归记录](targeted.xml)

在仓库根目录复核本次执行：

```powershell
$p = 'outputs/b601_stage10/first_round/physical'
$old = 'outputs/b601_stage10'
$parent = 'outputs/force_rl/rl_frontier_20261110/live02/9dbff02c6430487b8b2f086d1bd7d582/run/rl'
uv run --no-sync python examples/force_student/first_round_physical.py --list
uv run --no-sync --with 'matplotlib>=3.10.3,<4' python examples/force_student/stage9b_probe_report.py --runs "$old/software/contact_triplet" --output "$p/probe_readback_recheck"
uv run --no-sync python examples/force_student/first_round_physical.py --handovers "$old/verification/ip" "$old/verification/adaptive_ip" "$old/verification/bc"
uv run --no-sync python examples/force_student/stage10_cerebellum.py --check --method ip --settings b601_capture_parameters.json --trial "$old/software/b601_profile_readback_only.json" --pilot-site "$p/readback_cues.json" --config "$parent/config.json" --output "$p/unstarted_grasp"
uv run --no-sync python examples/force_student/stage9b_probe.py --check --settings b601_capture_parameters.json --profile outputs/b601_stage9b/probe_profile.template.json --output "$p/unstarted_probe"
uv run --no-sync python examples/force_student/first_round_physical.py --check --slot probe --site "$p/site.template.json" --runs "$p/unstarted_onsite"
uv run --no-sync python -m pytest tests/force_control/test_stage9b_probe.py::test_probe_variation_requires_complete_independent_triplets tests/force_rl/test_stage10.py::test_first_round_regrasps_and_frozen_start_match tests/force_rl/test_stage10.py::test_first_round_dispatch_keeps_bc_parent_and_refuses_changed_bytes -q
```
