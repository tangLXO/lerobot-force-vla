# 正式示范怎样采、怎样验收

**首轮建议用一对外观相近、接触响应预期不同的实物，每件独立重抓约 5 次，分两次会话。** 示例任务单一共 10 次，包含 4 次完整抓放和 6 次专门的反馈技能示范。先看每次能否识别抓点、达到共同安全力区并判清扰动结果，再决定下一批的力档和数量。本阶段新增实物录制为 0。[可编辑任务单](../../examples/force_teacher/stage7/collection_pilot.json) · [按会话展开的 10 项样表](collection/pilot_schedule.json)

## 两类任务

| 用途 | 每次取得的证据 | 足以纳入相应用途的条件 |
|---|---|---|
| A 类完整任务 | 一句原始数值力指令，接近、抓住、加载、抬起、搬运、放置、分离。两台相机看得到对象、支撑和落点。 | 按实际顺序确认各阶段。接管帧和双摄确认的接触相符，加载有实测闭合和力上升，放置有支撑或放稳依据，分离有实物画面。完整示范成功还需记录任务成功，且与掉落、碰错物或人工接管记录一致。 |
| B 类加载、停留、卸载 | 在同一抓点和支撑条件下保持臂姿，记录加载、位置停留、卸载方向及起止，区分实际指角与已提交的指令。登记预载、接触区域、参考照片，保存两指原生力及双时间戳。 | 每个加载/卸载段至少 8 个不同接收时间的实测位置，实测行程和力变化方向一致。停留超过 0.5 s，夹爪实测和提交角极差均不超过 0.25°，六个臂轴各不超过 1°。力没有下降也可以是有效停留。 |
| B 类稳定保力及恢复 | 稳定保持后独立标记某次施扰的实际时点、来源、施加方向、预期欠力或过力，以及同一抓取的事件 ID。保留纠偏、回带、未回带、失持、保护和人手接管。 | 对齐同机单调时钟，核实扰动前稳定、有带外实测和同向的成功反馈提交。持续回带且双摄确认仍持住，才计有效恢复。每次扰动单计事件，同一抓取中的多事件只贡献一次独立重抓。 |

5 N 历史同增益试次中，瓶和玩偶的加载行程不同，同一物体的抓次间也有明显波动。新任务先记录实际抓点、贴触部位和摆放。外观配对可以选同一外壳不同内填，先用共同力区和初始开度验证该对确有响应差异。软硬类别是实验条件，材料刚度的定量结论另需对应参考。第一轮预留的硬、软名称和历史 Teacher A 增益均为样表占位。实物登记时填真实实例和现场选定参数。[接触动力学原始报告](../b601_stage6/contact/REPORT.md) · [既有采集需求](../b601_contact_dynamics_pilot/COLLECTION_REQUIREMENTS.md)

示例中每件物体有两次 A 类、一次加载–停留–卸载和两次恢复技能试次。每个恢复方向先有一次机会。A/B 在会话内按固定种子交错。一次专门技能可以包含多个完整循环或标记事件。下一小批按首轮缺口选一项，保持其余条件匹配，再比较同件物体的第二抓点、同一抓点的第二目标力，或相同路线/相同暂停下的真实外扰与假施扰。样表已预留替代力值和接触条件。每一次假施扰也有独立时标。只有首轮波动和不可判率足以估计正式数量时，再按研究上最小有意义差异和每个结论所需的独立会话数定重复数。

## 安全值与划分

目标值在样表中留空。现场先检查标定、各实例和抓点确能安全持住的共同范围、工作位、支撑和停止条件，再填牛顿数。生成任务单时读取现有采集参数的目标上下限，现文件为 0–11.76798 N。现场适用范围可更窄。QC 逐条按实录的每指硬限、七轴下发位置界限和触觉时效检查。超限保留作失败/安全证据。正式采集沿用既有机器人保护和手动 Teacher 入口。本文分析用的行程、持续时间和力带只用于评分。任务单、事件键和质检均无设备动作入口。[采集参数](../../b601_capture_parameters.json)

| 分组 | 分配方法 |
|---|---|
| 训练 | 预先指定完整训练会话，同一物体可在会话内交错多个已选训练力档，避免力档和日期完全重合。只在训练会话拟合归一化和数据驱动阈值。 |
| 开发 | 先导与全部调参使用单独会话。旧十条及所有已查看的开发录像继续留在这里。若需要专门的开发留出实例/抓点，在任务单的 holdout 表为它们指定 development。 |
| 正式测试 | 另起完整封存会话。检验新物体时整件实例及其作为背景出现的场景一并留出。检验新接触条件时按接触条件 ID 封存。检验只换力值时可以使用已见物体和已见抓点，另留新会话，严格未见力还要用现有血缘登记核对父权重、有效目标及斜坡、归一化和开发选模。 |

排程从人工指定的任务行展开，session_id 只对应一个用途。实例与接触条件保留项跨组、原录像换名复用、同一重抓凭证重复均会被标出。正式训练/测试不能重新纳入旧十条的 UID 或文件指纹。划分在生成历史窗前完成。阶段、事件、单帧和连续纠偏拍均随整次抓取保留在同一组。[已有正式隔离规则](../../examples/force_teacher/B601_COLLECTION_PROTOCOL.md)

## 实际操作

在仓库根目录使用以下入口。任务单可更改会话、实例、抓点、支撑、方向、力档、Teacher 增益、各条件需要的阶段和恢复方向。保存前检查两次会话确实重新布置设备及物体。先导模板中 train-future 和 sealed-future 尚无试次分配。在实际采集前单独填写并冻结下一批协议。

~~~powershell
uv run --no-sync python -m examples.force_teacher.stage7.collection schedule --plan $plan --output $sheet
uv run --no-sync python -m examples.force_teacher.stage7.collection init --plan $plan --db $ledger
uv run --no-sync python -m examples.force_teacher.stage7.collection begin --db $ledger --trial $trial --operator $operator
~~~

台账在 Dataset 外建立，保存冻结的任务单、原参数文件路径及 SHA-256。先登记一次尝试，再启动已有 Teacher 录制器。一次尝试从重新布置/重新抓起开始，连续持物中换目标、来回两次加载或记录多个窗口都保留同一物理抓次。每个独立重抓在结束时填写能回查的画面、场记或操作员条目。没有证据的尝试留在总尝试数，独立重抓数暂不增加。

在采集工作站、同次开机内预先打开施扰标记入口。施扰者实际施加刺激时按 Enter。键时与物理施扰若有可见偏差，记录独立参考和不确定度。超出录像的时标不分配给首末帧。设备重新开机或时钟无法对应时，该事件保留未知。采集时还需要授权/撤销标记的任务，可同时使用原有 collection_markers 工具。

~~~powershell
uv run --no-sync python -m examples.force_teacher.stage7.collection mark --db $ledger --trial $trial --event-id $event --grasp-id $grasp --task-version 0 --cause $cause --direction under --applied-direction $axis --reference $reference
~~~

保存后按实际 episode UID 建立伴随标注。它继承既有 b601_collection_companion_v1 的原句、UID、摘要、阶段、事件及恢复范围。将场景中所有可见候选物加入 objects，包括干扰物。逐段填写双摄证据、抓取 ID、版本、零基半开区间和实物结果。acquisition_contact_review 用同一 object、contact_condition_id、grasp_point、orientation、support、source 和 evidence 对照实际抓点。acquisition_intervals 只放 loading、fixed_loading、fixed_dwell、fixed_unloading 或 steady_hold 的区间，每项沿用 start、stop、value、object、grasp_id、task_version、source、evidence。两项扩展均在外部伴随标注中。扰动后的 recovery 使用相同 event_id 和独立的结果标签。程序保留 Teacher 提交、实测角、已到达原生触觉和两路视频的原始出处。

~~~powershell
uv run --no-sync python -m examples.force_teacher.stage7.collection companion --db $ledger --trial $trial --dataset $root --episode-uid $uid --output $labels
uv run --no-sync python -m examples.force_teacher.stage7.collection finish --db $ledger --trial $trial --state saved --dataset $root --episode-uid $uid --labels $labels --reason $saveResult --regrasp-evidence $regraspReference
uv run --no-sync python -m examples.force_teacher.stage7.collection audit --db $ledger --output $qc
~~~

未保存也要运行 finish，使用 --state unsaved 和 --reason，记录编码错误、人工停止、保护等原因。能独立判定物体结果时加 --operator-outcome success/failure 和 --outcome-note。中断后仍处于 started 的条目会出现在统计里。正式未见力核验在 audit 增加 --registry，提供原窗口的权重/试次来源登记。[命令入口](../../examples/force_teacher/stage7/collection.py)

## 质检结果如何判读

每次独立重抓分别计数据完整、实际发生的阶段、实物结果与可用恢复。每个会话、划分、实例、接触条件、力值、Teacher 增益和 A/B 组合都有分母。标了事件却没有稳定前段、没有偏差、没有同向成功提交、时钟不合或双摄遮挡，都保留原因。目标不变且已稳定的前提，可避免把初次加载当成欠力恢复。负例同样可以提供有效数据。真正的任务成功另算。

初版分析力带为目标 ±0.5 N，施扰前需至少 0.2 s 稳定，恢复观察最多 2 s，连续回带 0.2 s。两段均核对同机已到达的原生双指力，能识别两个 50 Hz 动作拍之间的越带。有效恢复还要求双摄判定仍持物、没有同期掉落或人工接管。匹配的假施扰单列。整段缺少稳定返回或视频判据不会被计为成功。参数只供先导验证，正式测试前用训练/开发资料冻结。

| 本轮实测 | 结果 |
|---|---|
| 已有 Teacher 实录 | 用生产只读验证器复核 10 条原件、两路视频、14,117 帧、112,917 对原生双指测量、2,735 次成功 Teacher 修正。所有原生样本有效，最长相邻测量间隔 22.12 ms。按已有双摄观察，10 条有确认腾空搬运段，5 条有确认放稳段。 |
| 旧实录的失败与未知 | 有 3 份操作员丢弃、2 份错误的元数据，其中一次前摄编码器失败、一次 Owner epoch 变化。5 份的物体结果都是 unknown，无法据此确定对应几次独立物理失败。历史材料未提供独立施扰时标，可计的独立恢复事件为 0。旧数据进入正式训练/测试数为 0。 |
| 软件注入 | 一次模拟重抓、800 对 400 Hz 触觉、100 个 50 Hz 动作帧。两次独立施扰均有匹配动作和持续回带，只计一次有效恢复，另一次的力已回带而双摄标签记有掉落。 |

使用已有完整伴随标注再走一次逐试次验收，红盖瓶符合其历史申明的延迟松手用途。玩偶同样能读出动作与触觉，但主手已经打开才确认放稳，缺少所需正例。26 项新增专项测试和 12 项原验收回归通过。测试覆盖录制失败、相同重抓重复登记、时钟不符、留出对象/抓点泄漏、方向不符、回带后掉落、两个动作帧之间短暂越带，以及错误来源或增量被写进任务接口样例。

[十条实录的逐次读回与失败原因](collection/legacy_audit.json) · [模拟事件及逐项判定](collection/synthetic_recovery.json) · [专项回归回执](collection/collection_checks.xml)

实录从共享只读副本 C:\Users\BEAR\work\force-vla\data\b601_demos 读取。未完整落盘的五个 manifest 由原项目冻结索引定位，双摄区间沿用已有人工复核。以下命令可在本机仓库根目录重跑这两条证据链。

~~~powershell
uv run --no-sync python -m examples.force_teacher.stage7.collection legacy --data-root C:/Users/BEAR/work/force-vla/data/b601_demos --annotations C:/Users/BEAR/work/force-vla/runs/pi0-b601-history-learning-20261201/annotations.csv --output outputs/b601_stage7_engineering/collection/legacy_audit.json
uv run --no-sync python -m examples.force_teacher.stage7.collection simulate --output outputs/b601_stage7_engineering/collection/synthetic_recovery.json
~~~

**停止条件。** 第一条拟用于 A 或 B 的示范通过对应读回与标注后，才继续该用途的先导。若共同力区不可安全持物、抓点或放置结果不可复核、时标不可对齐，先停该工况，保留已开始的所有尝试。首轮覆盖 2 会话、每件约 5 次后停下来比较逐抓波动、有效方向与缺失比例，再定需要补的最小条件。现有证据支持离线工具的读回与故障判定，现场采集通路、独立触点/施扰时标、实物持稳与安全退出仍须由以后获准的实际试次确认。

## 与算法窗口交接

算法窗口已冻结 b601.stage7.pilot 1.0.0，SHA-256 为 b0b5de870f402c9a48ef3221282fc4f9e8147aefaf60a061a27cd0a6a87e8bf8。采集交接工具实际调用官方 load_pilot_data，并将十条录像的 run/episode 身份、帧与控制文件指纹、逐条帧数、原生样本数和有效反馈标签数与独立采集 QC 核对，全部一致。算法开发的 8/2 划分完整保留。这十条在正式采集台账中的用途全是开发。未来正式录制另起身份与采集清单，按已经发布的字段语义和掩码导出。正式批次的清单与引用由算法窗口另行版本化，旧十条清单保持只读。[冻结数据契约](../b601_algorithm_stage7/DATA_CONTRACT.json) · [字段及大小脑接口](../b601_algorithm_stage7/SHARED_INTERFACE.md)

官方 C0 样例是 5 N 瓶子的第 457 帧、第 871 个控制拍。用 TaskIntent 解析并核对原观察的时钟、对象、左右实测力及实际指角，再用 FeedbackAction 将 0.80754692595° 闭向增量作用于前次成功提交角，重建偏差为 0°。同一锚点的官方 causal_inputs 100 ms 历史包含 39 对原生力、5 个实测位置包、5 次前序提交，最近一次来自第 456 帧。39 对力的源序号、测量时刻及左右数值与公共 Sidecar Reader 相符。示范真值的抓取和释放概率均为空。样例中的任务修订号和 Owner 代次属于离线回放设置。[真实 C0 样例](../b601_algorithm_stage7/data/interface_c0.json) · [逐条交接回执](collection/algorithm_handoff.json)

算法契约按开发录像控制阶段支持度合计给出 8 段欠力、2 段过力，使用约 0.261 N 的历史工作带和 0.5 N 的强偏差门槛。算法表中的 event_id 标识以 run 和首拍命名的阶段区间。原有伴随标注 recovery 的 event_id 标识该重抓中某次独立施扰。两者通过录像、拍号、锚点及时间区间关联。独立施扰恢复统计还要求施扰者的同期来源和时间、方向一致的成功提交、持续回带和双摄实物证据。现有录像没有提交这类独立标记。新先导的 ±0.5 N 评分带及定时值保存在外部任务单，正式采集冻结时单独登记。训练读取器继续由算法窗口维护。[冻结契约](../b601_algorithm_stage7/DATA_CONTRACT.json) · [跨窗口交接](INTERFACE_INPUTS.md)

~~~powershell
uv run --no-sync python -m examples.force_teacher.stage7.collection handoff --output outputs/b601_stage7_engineering/collection/algorithm_handoff.json
~~~
