# 每抓的独立物理评分

在试验前复制 `pilot_protocol.template.json` 并登记统一的力带、持续入带时长、可支持的最大原生采样缺口、尾窗、最小覆盖率和计划窗内必须处于带内的时间占比。`window_s=null` 评分到预定目标平台末端，填写秒数则从目标生效起截取固定时窗。现场启动时锁定评分文件的 SHA-256。提交不同文件会保留该抓及诊断数值，并标记评分协议不符。预定窗中未观测的时间仍占计划时长。每条成功或中止的 Stage 10 运行目录各传一次。多个目录可放在同一条命令里，重复路径或同一 run_uid 会被拒绝。以下命令在项目根目录运行。

```powershell
uv run --no-sync python -m lerobot.force_rl.report $run --pilot-protocol $scoring --output $newScoreDirectory
```

- 评价段的起点由 Owner 的实际评估阶段、目标索引、生效时钟和正确来源的成功提交共同确定。第一次成功提交之前的共同 I-P 预载、旁路与对齐均排除。首段从该次回执结束起算，之后每个目标从实际生效时钟起算。程序读出运行配置中的目标日程，相邻同目标小段组成一个平台。每抓只有一个统计单位。
- 物理量使用左右有效原生力的算术均值。每个样本的误差按至下一源时的时长加权。无效状态及超过上限的整个样本间隔不贡献积分，边界外不外推。全窗和固定尾窗分别报 MAE 与覆盖率。目标激活前最近的有效且未超时样本给出有符号初始误差及源时。上阶过冲取实际最高均力超过新目标的部分，下阶欠冲取实际最低均力低于新目标的部分。左右绝对峰各用本指的有效原生读数。
- `sustained_entry_s` 是第一次连续留在力带满预定时长的起点，`sustained_confirmed_s` 是确认时刻，`observed_exits_after_hold` 数确认后观测到的再次离带。无充分覆盖、未回带、未到达平台分别保留。提前保护停机计入尝试及控制失败分母。未执行的整抓不进入尝试分母。
- 现场把 `physical_observation.template.json` 复制成该次 run 目录下的 `physical_observation.json`，核对 trace/manifest.json 的 run_uid，填写承托或悬空、独立视频或观察员出处、全程持住/掉落、移动、实际放手与落点。缺证据写 null。视频条件可记独立时码与落点说明；如果填写 `release_time_ns`，使用与记录对齐的主机单调时钟。仅记录 Raw 轨迹时，持物结果保留未知。
- 每项施扰使用 trial.json 预登记的 event_id 和类别。现场在 disturbances 数组添加 `{"event_id":"现场计划中的ID","kind":"underforce","executed":true,"start_ns":实际开始,"end_ns":实际结束,"source":"观察记录或视频时码"}`，两端填相同主机单调时钟的整数纳秒。未施扰填 executed=false，缺边界填 null。过力用 overforce，假施扰用 sham。Owner 的开关时刻单独输出。评分以真正结束为恢复起点，在登记的恢复时限、下次施扰和本目标结束三者最早处截止。计入欠/过力恢复需要扰动中实际出现相应方向的带外原生力。未到、未施、无时钟、方向未证实、超窗均逐项保留。
- 结果位于 `pilot_scores.json`。每抓含源文件 SHA-256、控制结果、保护原因、独立观察，以及每个平台的 Owner 目标和时间加权实测力。语义对照用同一 run_uid 及平台 index 关联。B601 真机语义执行的整任务还需该抓独立的正确对象、有效来源、许可、全程持物、实际释放和正确落点。人工给对目标或软件回放按各自来源登记。

## 实际读回

在以下路径中，`historical_readback` 和 `four_software_traces` 是已交付回执；复跑时给 --output 另取新目录。

```powershell
uv run --no-sync python -m lerobot.force_rl.report outputs/force_rl/matched_repeat_20261110_01/R01_balanced/85ee52bc8a6e4872a2e97eb8288bce43/run outputs/force_rl/matched_repeat_20261110_01/R09_balanced/48d90de0bac54bcea4c85a5c46452a33/run --pilot-protocol outputs/b601_stage10/first_round/scoring/historical_readback.protocol.json --output outputs/b601_stage10/first_round/scoring/historical_readback
uv run --no-sync python -m lerobot.force_rl.report outputs/b601_stage10/verification/ip outputs/b601_stage10/verification/adaptive_ip outputs/b601_stage10/verification/student outputs/b601_stage10/verification/bc --pilot-protocol outputs/b601_stage10/first_round/scoring/mock_only.protocol.json --output outputs/b601_stage10/first_round/scoring/four_software_traces
uv run --no-sync python outputs/b601_stage10/first_round/scoring/check_archived_windows.py
uv run --no-sync pytest -q tests/force_rl/test_report.py tests/force_rl/test_pilot_report.py
```

R01 的三个 10→1 N 平台，固定 0–45 s 的时间加权 MAE 为 0.094265、0.093311、0.094436 N，固定 40–45 s 尾窗为 0.021996、0.018849、0.020656 N。阶跃瞬间相对新目标的初始偏高为 8.971、8.967、8.981 N，下阶欠冲为 0.156、0.169、0.178 N。历史协议的 ±0.1 N 力带、0.5 s 持续时间和 25 ms 最大间隔仅用于读回。旧数据没有登记本次现场所需的覆盖率和带内占比通过线，故 R01 只给连续量。R09 在 5 N 段因 decision_expired 中止，后七个平台均未到达。两次真实旧尝试共一次完成、一次保护中止、两次缺独立持物观察。[真实旧迹评分和指纹](historical_readback/pilot_scores.json)

既有逐对汇总使用末有效控制拍作为窗端；在第一个 R01 降阶中该拍为 45.0401 s。对齐片段有原生源时和有效位，用相同时间权重裁到固定 45 s 后，合格对 1、2、4 的整窗 SAC−I-P 差为 −0.014764、+0.008398、+0.014650 N，尾窗为 −0.023766、−0.000117、−0.000705 N。同抓三个阶跃等权。对应旧锚点来自 partial_summary.json，三对整窗为 −0.014819、+0.008386、+0.014635 N。第 3 对起点未全过门，仍保留作描述。三对来自同一承托瓶，整窗差异方向不一致。[原对级结果](../../../force_rl/matched_repeat_20261110_01/partial_summary.json) · [固定窗结果及每份原件指纹](historical_anchors.json)

固定 I-P、自适应 I-P、11 月 17 日 GRU 对应方法、冻结 BC 对应方法的四条既有无电机轨迹，都经过相同评分入口，每抓三个目标窗，源文件校验均通过。此处 BC 等软件运行的权重由原运行目录决定。两抓达到演练判据，两抓未达。演练阈值仅测试计分逻辑。[四条软件追踪的判据和结果](four_software_traces/pilot_scores.json)
