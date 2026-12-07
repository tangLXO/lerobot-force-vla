# B601 承托接触诊断现场操作

第一次做一件物体、一个抓点、一档安全预载。物体全程由台面或夹具承托，六臂位置事先布置并固定。这个入口只控制 B601 的 ID 7 夹爪。一次完成 `hold`、`open`、`close`，各自恢复到同一初始参考和预载范围后再发下一次。首轮 100 ms 优先，20 ms 检查最早可见变化，200 ms 取决于现场允许的保持窗和读回覆盖。

## 开机前准备

1. 在常用 Force-VLA 工作台核对夹爪和传感设置。保存本次 I-P 参数，确认关闭方向、失能只读反馈、双指力通道、零载噪声、角度量化、工作限位、单指保护及现有急停。保留 50 Hz Owner、400 Hz 原生双指力和 FORCE_POS。把预载设在该物体实测安全区，保留原有控制保护。检查系统配置中的接触平均力阈值，起始左右力区须能达到该阈值。关闭旧工作台会话，确认释放串口。
2. 复制[现场配置模板](probe_profile.template.json)，用本次校准填写。`calibration_id` 引用可核对的校准记录。`object_id` 标识物体实例，`condition_id` 标识工况，`grasp_point` 和 `support` 写清夹指接触位置和承托方式。第一版一个会话目录记一次独立抓取，抓内三种动作共用该身份。取下并重摆的下一抓使用新目录。可以用独立观察员或固定相机记录姿态、物体和支撑，以便对照接触异常。

| 配置项 | 现场填写口径 |
| --- | --- |
| `preload_N` | 双指法向力均值目标，和现有 Teacher 参数相同。`start_limits` 的第一、二项分别是左、右力的允许范围。 |
| `start_limits` | 用稳态实测确定六项起始范围。闭向实角是 `q_measured_deg × close_sign`，参考超前量是 `(q_sent_deg − q_measured_deg) × close_sign`，左右趋势用最近 20 ms 的实际源时计算，单位 N/s。 |
| `match_max_span` | 同一组开／闭／保持起点之间每项允许的最大跨度。由独立稳态和重摆前的重复波动定，单位与起始状态一致。 |
| `motor_angle_deg`、`ceiling_*_N` | 允许的原生电机角范围和每指保护上限。范围处于原工作区内，力顶处于原硬保护内。锁定前参考两侧都要容得下一步。 |
| `step_deg`、`minimum_distinct_command_deg`、`receipt_tolerance_deg`、`angle_resolution_deg` | 经现场校准的单次参考步长、可辨命令阈值、参考编码比较容差和实角分辨率。参考可辨而实角没动仍是一个结果。 |
| `hold_ms`、`dispatch_ms` | 均从登记时刻计。前者决定绝对保持截止，后者决定首条写入最迟时刻。用 `hold_ms − dispatch_ms` 看决策到截止的保守预算。要覆盖某个时距还应留出实际位置和力对齐所需余量。 |
| `settle_ms`、`recovery_timeout_ms` | 回到原参考后，起始力、角与趋势持续就绪的最短时间，以及现场允许的恢复等待上限。恢复超时触发既有保护。 |
| `force_label_tolerance_ms`、`position_label_tolerance_ms` | 根据现场原生双指力及位置读回的间隔和时钟误差定。尤其对 20 ms 保留真实标签偏差，宽容差会改变题意。 |

## 启动

在项目 PowerShell 里执行下面的配置检查。它只读文件。`$probeProfile` 指填完的现场配置，`$settings` 指自己实际核对过的参数文件。模板的空值会被拒绝。

```powershell
Set-Location C:\Users\BEAR\Desktop\lerobot-force-vla
$settings = '.\b601_capture_parameters.json'
$probeProfile = '.\outputs\b601_stage9b\first_onsite_profile.json'
$run = '.\outputs\b601_stage9b\first_onsite'
uv run --no-sync python examples/force_student/stage9b_probe.py --check --settings $settings --profile $probeProfile --output $run
```

检查输出的 `chosen_step_fits_nominal_limits`、原速度／加速度对应的单拍参考上限和保守观察预算。如果裁剪或位置分辨率让三种反应无法分辨，先检查实物和标定。现场可用文末 mock 命令提前准备绘图依赖。

在物体稳妥承托、人员离开运动范围、观察员到位后，使用**新的**输出目录启动。输入 `SUPPORT` 才授权现有 Teacher 的单夹爪原位启动和建力。Owner 会重新读取失能状态、映射及新鲜双指力。

```powershell
uv run --no-sync --with 'matplotlib>=3.10.3,<4' python examples/force_student/stage9b_probe.py --hardware --settings $settings --profile $probeProfile --session-id b601-first-supported --output $run
```

1. 输入 `status`，等 `phase` 为 `FORCE_TRACK`，观察左右手指都处于现场起始范围，实角稳定且目标力已建立。确认物体仍由支撑承托。输入 `lock`，Owner 把最近一次成功写入的角度锁为原始参考，转到位置保持。这里开始退出 Teacher 的任务级力纠偏。再次输入 `status`，等 `probe.ready` 为 `true`。`out_of_band` 会显示哪项仍未就绪。若初始力漂出匹配范围且现场安全，空闲时可输入 `resume` 回到原 Teacher，再建预载后重新 `lock`。
2. 输入 `hold`，随后查看 `status`。这一次把原参考、零增量、派发截止和保持截止先写入登记文件，再交给 Owner。`open`、`close` 一样，每次分别登记。`ready` 再次为 `true` 才做下一个方向。恢复阶段由 Owner 将参考还原，实际角度、双指力、趋势及超前量进带并持续就绪后才接收下一动作。记录每次标识和物体是否移位、触点是否改变。后续独立重复可以交错三个动作的顺序。
3. 三次结束且现场正常，输入 `release` 并等结束。这条命令走原有受限释放，随后失能和关串口。中途想结束、支撑移动、传感异常或出现未知状态时，输入 `abort` 或按 `Ctrl+C` 发出优先停止，必要时用现场急停。退出以 `run_receipt.json` 中的停机、关串口、失能观察为凭据。若失能不明确，沿用工作台的独立只读复核流程，先确认实际驱动状态再尝试下一次。

## 哪些结果算第一次有效

先打开 `report/REPORT.md`、`attempts.csv` 和三个响应图。检查原始记录完整、三次都收到已登记的绝对角度、保持窗里参考没有变化，也无保护剪裁或未知写入。核对独立支撑观察，再看 100 ms 行有无三向成组。`paired_responses.csv` 给出开向减保持、闭向减保持的左右力及实角差。

- 如果写入和时钟都通过，实角和双指力的三向差超过事先测出的分辨尺度及保持波动，本次获得了可判读的**承托接触响应**。
- 如果写入通过但实角与力变化淹没在保持波动内，试次仍有效入账，结论是该步长或时域辨不出响应。查看 `responses.csv` 的 `no_resolved_movement`。缩短不了时钟误差时可以优先看 100 ms，变化到了哪一拍由原始源时决定。
- 如果读回、保护、支撑或恢复失败，保留 `attempts.csv` 与原件。`origin_audit.csv` 逐时距列出排除原因。出现保护前的合格短时距可能仍有数据，报告同时保留整次失败状态。

`time_alignment.csv` 中，20／100／200 ms 是**从决策**计算的名义时距。串口写完、单轴回执结束、Owner 回执结束、独立实角位置包的主机接收、双指力源时与框架到达各自记录。回执的 `hardware_ack=unknown`，实角曲线提供运动证据。原生力源时是主机收样时间，位置源时是位置回包时间。首轮据此观察响应方向与可测时距；机械时延和力传感转化时延仍需独立时钟标定。

另把现场观察保存为本次目录下的 `field_observation.json`，与原始记录并存。字段为 `support_verified`（已核实才填 `true`）、`observer`、`evidence`（观察或视频原件标识及时间依据）和 `external_intervention_intervals_ns`。每段区间为 `[开始, 结束]`，与 Owner 使用同一主机单调钟。确认整段无施扰时给空列表。能确认有施扰但起止不清时，用对应尝试的登记至保持截止覆盖整段，并在 `evidence` 写明。自动报告会标记待补观察的真实记录。加入观察后用新目录重建报告。

```powershell
uv run --no-sync --with 'matplotlib>=3.10.3,<4' python examples/force_student/stage9b_probe_report.py --runs $run --output "$run\report_reviewed"
```

## 无电机演练与评价导入

```powershell
uv run --no-sync --with 'matplotlib>=3.10.3,<4' python examples/force_student/stage9b_probe.py --mock --output .\outputs\b601_stage9b\mock_rehearsal

uv run --no-sync python examples/force_student/stage9a_response.py --manifest "$run\report_reviewed\probe_manifest.json" --config "$run\report_reviewed\response_config.json" --output "$run\stage9a_audit" --audit-only
```

这条单夹爪入口沿用 `BenchTrace` 原生力订阅和逐拍台账，复用 `stage9a_export.py` 的写表及指纹记录，输出同一个阶段 9A `probe_manifest` 契约。双摄 Teacher 训练目录继续走原有 Sidecar 格式。首轮单抓足够核对采集、命令和响应。P1/P2 的训练和独立评价需要另外的训练／开发重抓。现场操作参数只从填写的配置及已核对的实际设备设置取值。
