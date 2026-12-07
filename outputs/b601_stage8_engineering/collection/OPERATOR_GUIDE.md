# B601 先导采集操作说明

一份任务单安排 10 次反馈重抓和 6 条双物体语义任务。每次只打开当次任务的台账页。台账保存原句、意图、事件及复核，现有 Teacher 工作台保存双摄、七轴、成功提交和原生触觉。请在获准现场采集后按下列顺序操作。[可填写任务单](PILOT_TASK_SHEET.json)

## 第一次进场前

将任务单复制到自己的实验工作区，保留项目中的空白原件。给两件外观相近的物体贴上可见的 A/B 身份标记，保留真实库存号和两视角参考照片。A、B 是本次任务单中的稳定别名，更换实例应使用新别名及新会话。

| 填写位置 | 填什么 |
|---|---|
| objects 中的 A、B | name 填实际使用的物体名，instance_tag 填不可复用的实物编号，safe_force_N 填现场确认的最小、最大可持力，site_reference 填定标、抓点标记及照片来源。封存对象本轮可留空。 |
| conditions | 为中心、偏置抓点填写能在原图找回的接触区域、摆放方向与支撑。 |
| targets_N | low、high 填两件物体在已核验共同范围内可用的两个不同正数。held_force 留给后续预注册和权重暴露审计。 |
| teacher_profiles | 填各物体可行的实际 Kp、Ki 和 source（参数文件/版本、调参记录）。样表中的 2.5/12、2/25 仅来自旧配置。任务单支持两件物体采用不同增益。 |
| matched_stimulus_protocol | 填已批准的真实施扰及假施扰方式、方向、时长、参考物或独立时标、相同臂路线。需要例外时可在单条任务中填 perturbation_reference。不要把仿真的 4° 位移或默认力档抄到设备上。 |

在仓库根目录的 PowerShell 中，设置本次路径。$work 使用新目录。plan 显示安排和原句，init 将任务、参数文件摘要和双摄配置冻结到外部台账。以下两步均不会连接设备。

~~~powershell
$sheet = "D:/force-vla/next-pilot/PILOT_TASK_SHEET.json"
$work = "D:/force-vla/next-pilot/acquisition-01"
uv run --no-sync python -m examples.force_teacher.stage8.collection plan --sheet $sheet
uv run --no-sync python -m examples.force_teacher.stage8.collection init --sheet $sheet --work $work
~~~

## 一次试次

1. **登记。** 选择相应会话，例如 fb-01、fb-02、sem-01 或 sem-02。运行下面一行，程序优先恢复该会话尚在进行的尝试，否则选排程中的下一项。核对两物从左到右的位置、当次任务顺序和目标。输入实际发给操作者的原句。确实逐字照读样表才输入等号。口语改写照实保存。

   ~~~powershell
   uv run --no-sync python -m examples.force_teacher.stage8.collection run --work $work --session fb-01 --operator 操作者编号
   ~~~

2. **打开现有录制工作台。** 复制程序显示的整行命令到第二个终端。其中的 run_force_pos_teacher.bat 读取本条专用 settings.json 和 teacher_record.json，只预填参数。核对新目录、原句、实例、接触条件、前/腕双摄及配置来源。按既有流程连接只读、确认现场安全、启动正常全臂遥操，点击“开始录制”，等状态达到 recording。确认两视角能看到放置面、抓点和最终分离。若配置不适用，结束本条并记录原因。

3. **记录真实时刻。** 保留台账终端，同一工作站、同次开机。可由一人负责标记，预先输入一行，在事件发生时按回车。格式为“事件、物体别名、抓取周期、任务版本、必要说明”。每次回车返回事件 ID。传感器触阈/第一拍修正仍从 Owner 原日志核对。出现实际施扰估时误差时，把独立参考写进说明。

   | 用途 | 输入示例与判读 |
   |---|---|
   | 准备、允许、接触 | 依次可用 `prepare A g1 0`、`grant A g1 0`、`contact A g1 0`。下一实物使用新的抓取周期。不要把计划要抓谁填作实物已抓到谁。 |
   | 支撑、继续持有、放手 | 依现场次序使用 `support A g1 0`、`stable A g1 0`、`hold A g1 0 继续握住`、`release A g1 0 现在松手`、`separated A g1 0`。保留放妥到接到放手指令间的静止与实际持物。结束最后子任务时标 `end B g2 1`。 |
   | 取消和禁止 | 取消前标准备，并保存实际撤销原话，例如 `cancel A g1 1 取消，别抓甲`。禁止的例子用 `deny A g1 0 只观察，不抓取`。保留到 end，便于检查之后是否发生错误接管。 |
   | 外扰和假施扰 | 如 `disturbance A g1 0 under 外扰源和施加方向及视频参考`、`disturbance A g1 0 over 实际来源` 或 `sham A g1 0 sham 同一路线只模拟施加动作`。每次解除时输入 `stimulus_end A g1 0 e003`，将 e003 换成实际返回的开始 ID。先回到稳定基线，才开始下一个独立事件。 |
   | 同抓调力与换物 | 同抓调整仍用 g1，同时升级版本，例如 `target A g1 1 4` 中 4 必须来自本条现场核准的任务单。再在 Teacher 工作台按实际指令应用目标。核对 Owner 的生效时刻。换物用 g2 等新周期。不同增益按实际配置/回执办理，`gain B g2 1 参数来源及应用回执` 可记操作者时标。 |
   | 失败与暂停 | 使用 drop、intervention 或 protection 加物体、周期、版本、实际原因。终端键入 pause 可退出标记页并保留 started。同一命令可恢复。工作站重启或时钟不可对齐时按 fail 记录。 |

4. **结束保存。** 正常使用 Teacher 界面的“结束并保存”，确认 saved，再按原流程停用或关闭。控件“释放并结束采集”会追加机械动作。保留台账终端键入 save，专用目录只有一个完整 episode 时直接回车。按提示记录保存结果、实物结果与可追溯凭证。未形成重抓的禁止试次可留空。无文件、中断、编码失败或保护退出键入 fail，说明原因。不要因失败换一个编号重新登记同一次尝试。

5. **首条自动读回。** save 会立即解码两路完整视频，对照主表、源时钟、Raw/Sync 与七轴提交，生成当条 quality.json 和可编辑 companion.json。若有 Writer 占用，先依原流程关闭写入端，再运行 audit。已保存和未保存的尝试都保留在分母。刚生成的伴随标注只转录真实意图时标。未填的物理判断会列入缺口。

6. **双摄复核。** 打开两路视频并填写伴随标注。所有区间为从 0 开始的半开帧区间。原句若按现场改写，人工从原句确认 object_targets_N、证据及每段实际指代。scene_review 填 left_to_right、front、wrist 和 source=dual_camera_review。stages、events、release 分别标抬起/搬运/放稳、接触重置/主手开向/实物分离、真正可放的区间，均给 object、grasp_id、task_version 与可复核帧号。acquisition_contact_review 和 acquisition_intervals 分别确认现场抓点和加载/停留/卸载/稳定保力。recovery 与同期标记共用 event_id，写明已恢复、未恢复、中断或未知。physical_outcome_evidence 填双摄来源及落点/失持证据。遮挡保留未知，不能用于证明该项成功。[完整字段和原有标注方法](../../../examples/force_teacher/B601_COLLECTION_PROTOCOL.md)

   ~~~powershell
   uv run --no-sync python -m examples.force_teacher.stage8.collection audit --work $work
   uv run --no-sync python -m examples.force_teacher.stage8.collection views --work $work --trial "实际打印的试次ID"
   ~~~

quality_summary.json 包含每种任务已开始的尝试、有效重抓、可用语义任务、标记与有效恢复。正式声称未见力时给 audit 和 views 增加 --registry，指向该模型及其父权重的真实暴露登记。未知上游和隔离冲突会挡住该项资格。视图保留原始像素引用及输入/标签的独立来源，封存与开发角色在正式训练入口会被拒绝。一条确认原件、时标和实物证据均可读后，再继续相应用途。试次间波动、不可判率、受扰后实际持住和退出安全性，均须由后续现场获取。[验收报告](../COLLECTION_READY_REPORT.md)
