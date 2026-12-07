# 数值力语义先导

**同一句「抓时 3 N、持时 5 N」改变了两个冻结方法交给反馈器的目标。** 在同一段开发瓶录像的状态化读回中，两个软件 Owner 都在第 387 帧完成接触重置。结构化解析在第 388 帧走同抓修订，旧包重发遭拒，保留此前提交历史，接下来 9 拍反馈提交使用 5 N。学习选槽继续给 3 N，9 拍均使用 3 N。两个事件流都只在开始和阶段改变时更新，均在第 399 帧因条件过期停止，每法共 17 次内存提交。该抓实物当时按 Teacher 的 5 N 运行；反事实语言的实际力和持物结果为空。[逐拍原始语义、修订、实录力及软件提交](continuous_owner.json)

## 哪些信息进了方法

| 输入／执行条件 | 两法获得的相同信息和动作来源 | 可以回答的问题 |
| --- | --- | --- |
| 人工双候选场景与事件流 | 两个候选轨迹、类别和位置对应的路线表、已完成子抓、抓取就绪／阶段／支撑估计。人工夹具只给场景状态，两法各自从原句选物体和原文槽。六轴取所选位置预置的同一 Teacher 参考。 | 两数只换归属、两物只换左右位置、同物阶段事件提前／延后、同支撑的继续拿／可放与未定力值。数字交换保持运动，位置交换应使同一实例改用另一条路线。人工给的跟踪和阶段信息单列。 |
| 真实单物开发录像 | 阶段七冻结双摄对象读出和观察侧阶段／就绪／支撑分数来自两条固定录像。B1 与 B3 从共享可见候选、已持对象及各自语言程序中选实例、原文位置、单位和许可。事后人工标注只定位评分事件和金标。 | 在已见的真画面检验同物改句、阶段和许可。历史单物视觉读出没有给出两件实物的位置。 |
| 同抓连续软件读回 | 测量来自同一瓶录像的双指原生流、实测角与原六轴参考；两法各用同一冻结 B2，经原 HandoverCoordinator 和 MemoryActuator。只在开始与阶段改变时投递语义。 | 语义差是否穿过真的修订入口、反馈拍和保护。无法测出新动作在这件实物上的后果。 |
| 以后同场实物 | 两个可见实物、同一路线库和同一冻结小脑。每方法实际选哪个实例，调用该实例的路线。C0 人工正确目标单列。模型自生六轴的完整系统另外登记。 | 在视觉跟踪及六轴路线提供者可用后，独立重抓检验是否选对、控准、持住和按时放对。本轮这两种实物执行数均为零。 |

B1 沿用阶段八 L0 的分句、对象、阶段和单位规则。B3 沿用冻结 π0 文本特征、投影、局部卷积和 L2 变长原文选槽头。开发题重载既有特征和头权重。首次出现的新句式按需加载本地冻结文本塔提取特征。两法共享同一个观察侧阶段分类器，区别在于怎样把该阶段映射到原句和许可；阶段读出自身的准确性归于观察器。表内方法没有用原生 VLA 生成六轴。[9B 方法和任务划分](../../../b601_stage9b/LANGUAGE_FORCE_BENCHMARK.md) · [原方法、观察器及权重的完整指纹](method_freeze.json)

## 开发结果

| 每法的查询／事件 | B1 结构化 | B3 学习选槽 |
| --- | ---: | ---: |
| 双候选／阶段夹具，正例实例与原文位置都对 | 10/16 | 13/16 |
| 同夹具，应留空时正确留空 | 1/1 | 1/1 |
| 同夹具，允许抓取时发许可／不许抓时误授 | 8/10、0/7 | 8/10、0/7 |
| 同夹具，允许放手时发许可／不许放时误授 | 1/1、0/16 | 1/1、1/16 |
| 同夹具，对象、阶段、槽、活动目标和许可均对 | 11/17 | 10/17 |
| 同夹具，按整道题计全部子查询都对 | 7/9 | 6/9 |
| 单物录像，正例实例与原文位置都对 | 8/8 | 8/8 |
| 单物录像，允许放手时发许可／不许放时误授 | 0/4、0/4 | 0/4、0/4 |

录像 4 个允许释放的查询来自两个支撑画面，每个画面问两句；两个画面来自两次原始抓取。允许松时两种方法都漏授。夹具直接提供支撑状态后，B3 在「继续拿」上又出现一次误授权。高于阈值的释放概率、包含明确 release 的意图及最终成功开夹需分别核对。旧输出是 transfer／hold 角色，单靠 transfer 和高释放概率还不能通过 Owner 独立释放门槛。实际两物同场、不同作者盲题、两法产生的实物持物和落点均待验。[逐题两法对照](decisions.json) · [计数、输入和结果指纹](check.json)

## 复跑与盲题入口

在项目根目录运行以下命令。前两条已实际执行；后两条核对交换、迟到事件、同抓修订、失败和联合评分的反例。

```powershell
uv run --no-sync python examples/force_teacher/first_round_semantics.py --check
uv run --no-sync python examples/force_teacher/first_round_semantics.py --freeze
uv run --no-sync python outputs/b601_stage10/first_round/semantic/verify.py
uv run --no-sync python outputs/b601_stage10/first_round/semantic/verify_join.py
```

`decisions.json` 逐行保留原句、所选轨迹与对象类、数值及带单位的左闭右开字符区间、原文、归一 N、阶段、许可、软件 Owner 回执和物理栏。每个固定单帧的 `accepted_condition_n` 表示软件接收的条件；连续回放另记实际用于反馈提交的 `consumed_feedback_target_n`。原 Teacher 双指帧值和目标在 `source_teacher_only`。真实新试次的原生时间加权均力、实际持物和整任务结果都留空。连续软件回执和重新推理均不增添实物重复数。

正式题须由未参加开发的作者在方法冻结后提供。[开发可见题](development.json) 和 [独立评分键格式](score_keys.json) 可供制表。作者另存两份文件；公开题写入 `scope=independent_after_freeze`、`method_freeze_sha256` 和 `author_declaration` 的 `author_id, did_not_develop_methods, authored_at_utc`。用带时区的实际创作时刻。程序核对作者声明、时间、冻结文件和当前实现指纹，预测后才打开评分键。当前正式盲题数为零。独立性由外部作者声明及管理记录证明。

对于新录像，公开题用 `kind=observed_tracks_replay`，通过 `tracks_file, tracks_sha256, observation_index` 指向原始共享观察结果。每条需列 `producer, input_kind, arrival_ns, observation`，其中 `input_kind` 区分 `detector_outputs` 和 `named_human_oracle`。同源观察包含轨迹、与位置对应的路线、接触、完成进度、阶段概率 p_feedback、就绪／支撑分数及两种时钟。独立视频与图像保留供判读。真实两物感知结果必须来自这两件实物实际同时出现的画面。

```powershell
uv run --no-sync python examples/force_teacher/first_round_semantics.py --check --public $publicQuestions --key $privateKeys --freeze-file $methodFreeze --out $blindResults
uv run --no-sync python examples/force_teacher/first_round_semantics.py --join-executed $executionLedger --key $taskKeys --physical-scores $pilotScores --out $jointResults
```

## 现场整任务如何关联

后一条命令只读同一次真实执行的台账、Owner 原始回执、统一物理报告和独立现场记录。已有阶段 10 固定力日程只测 C0，单独持有该目录不能给事后语言预测赋实机成绩。当前没有真实 B1/B3 执行台账。现场首次使用前，确认实际语言 → Owner → 力窗口的时钟和身份已贯通；未记录到的环节保留为空。

- **执行台账。** `b601.executed_language_events/1` 的 `attempts[]` 保存 `attempt_id, instruction, method, execution, status, events, observation_file`。执行来源为 `shared_planner` 或 `model_six_axes`。每个事件记录 `id, run_uid, revision, window_index, trace_manifest_sha256, raw_prediction, owner_packet, source_ns, owner_receipt_file`。原始预测的 `kind=actual_executed_prediction`；其余语义字段与开发逐次记录一致。Owner 包使用 `PortableTask.to_payload()`；数据来源不能由评分方事后重新推断补写。
- **同一抓取。** 真实评分键按任务号、事件号填写。各事件的 `grasp_group` 在采集前登记，同抓换力共用组，换物或重抓另建组。通常每事件只用一个唯一力窗；同一授权时刻的多项读数确需共享窗时，在键内预定 `share_window_with` 为首个事件 ID。单抓跨 run、两物共用一抓以及未经登记的重复窗均会被拒绝。
- **实际生效。** `owner_receipt_file` 用相对运行目录的 `path, sha256` 指向执行方生成的 `b601.applied_owner_language/1`，含 `run_uid, manifest_sha256, events[]`。逐项记录 `id, owner_packet, applied_ns, owner_status, window_index, effective_target_n`。包的抓取号、任务号、版本、轨迹、来源、新鲜度、原文槽和实际许可需与原始预测匹配。激活时刻对应物理窗的 `target_activation_ns`。纯换力修订另保存同修订许可的 `intent_packet, intent_accepted_ns`。均力取同窗真实源时的 `mean_force_n`。完整试次的物理分缺失时，即使一窗通过也保留未知。
- **结局。** 评分键顶层给每个任务一个 `_task_kind`，可取 transfer、continue_holding 或 cancel。每个任务的 `observation_file` 以相对台账的 `path, sha256` 引用独立观察。原件列明 `attempt_id, grasp_groups`（组到 run_uid）、`kind`（independent_video／independent_observer）、`evidence_file`（真实视频或记录的路径和 SHA）、`outcomes`。搬运需核实 `correct_object_and_order, held_throughout, release_on_permission, separated, landing_correct`。继续持有核实对象、持住及未被提前释放。取消核实没有未授权抓取、物体仍在原位。逐抓与物理报告已核对的 `physical_observation.json` 交叉读回；承托的控力不能代作悬空搬运持物。缺独立证据或物理分时留空，保护、掉落、中止及接管保留为失败。纯取消无力窗缺少因果停留的执行证据，目前整任务成功仍留空。
- **复核。** `verify_join.py` 在临时目录构造一个明确的合成正例及 14 个故障反例，包括过期／错修订／错对象／错许可、输入校验变化、未知整抓控制、自由填写的观察、跨抓拼接和重复窗口；它们都不能成为成功。联合评分审查前的冻结记录单独保存。当前冻结与旧冻结的文件差异来自联合关联的证据约束和单列模块，原头权重、录像、开发题和两法逐题输出相同。[审查前冻结](method_freeze_before_join_review.json) · [本轮冻结](method_freeze.json)


### 新句式的冻结编码读回

额外对一条此前未缓存的开发句做 CPU 推理。masked bank 查询结果为 False，按实际冻结文本塔补编码后为 True；选槽头读到 3.75 N。缓存只在进程内增加，既有文件指纹不变。这条是代码路径检查，独立盲题计数仍为零。

```powershell
uv run --no-sync python -c "import sys;sys.path.insert(0,'examples/force_teacher'); import torch;torch.set_num_threads(4);from first_round_semantics import OUT,Comparators,ensure_features;from lerobot.policies.pi0.stage8_binding import masked_sentence,quantities;engine=Comparators(OUT);s='For this temporary software check, grasp the bottle using 3.75 N.';k=masked_sentence(s,quantities(s));print('previously_cached', k in engine.features['masked_bank']);ensure_features(engine,[s],'cpu');print('encoded',k in engine.features['masked_bank'],'pointer_output',engine.read('L2',s,'bottle','grasp',1.0,0.0).bound_force_N)"
```
