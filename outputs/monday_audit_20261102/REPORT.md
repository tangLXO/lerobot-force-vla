# 周一只读审查：代码、参数与已有示范

审查日期：2026-11-02（Asia/Shanghai）。仓库：`force-vla @ 5fd603125caf95abaab1018a42190cf8b4c0de7a`。

## 结论

当前兼容采集契约下的 **17 条完整录制、62,463 帧、约 20.82 分钟**全部通过主表/Teacher/Raw/Sync/哈希与双摄完整解码；但不能直接作为本周多物体力控训练集。

- 2 条 v2 录制可用于数据适配器、双动作字段及短过渡回放。每条总 FORCE_TRACK 约 2.7 秒，单次连续段只有 1.1–1.6 秒。
- 1 条 v1 录制含较长保力，适合振荡定位：2 N 目标下，去掉每次进入 FORCE_TRACK 后前 2 秒，MAE 约 0.523/0.530 N，主波动频率约 5.56 Hz。
- 另 2 条仅含 3–4 秒自身接触，其余 12 条没有 FORCE_TRACK 帧，适合空载时序与回放。
- 用户本轮明确确认 **10 月 30 日接触测试是两指直接闭合接触**，不是夹持物体。该说明只写入本审查派生清单，不改写原始 metadata。对象/条件 `3/3` 对应的长段按该说明理解；其余历史段依原始 no_object/no_contact 标记，不能计为不同材料覆盖。
- 因此本周“3 种接触条件 × 3 个目标”的物体保力示范，**本次审查可直接纳入的数量为 0**。这不否定这些数据的接口和诊断用途，也不是对全部历史实验格式的训练价值作结论。

最新 11 月 1 日单夹爪调参日志给出了可复核的低稳态误差候选，但初触高峰值仍需处理。应先固定候选配置、复核初触与保护，再采正式示范。

## 1. 当前代码与参数

### 代码状态

当前有 3 个既有未提交文件：`examples/force_teacher/desktop/window.py`、`tests/force_control/test_desktop_ui.py`、`examples/force_teacher/DESKTOP_UI.md`。内容是调参页布局、缩放和读数显示调整。本轮保留原样，已保存审查开始时的 diff 与快照；审查结束时逐字节一致。

检查了采集契约、逐行验证器、动作标注、Owner 提交标签、I-P 计算、参数加载与力阈值检查。已保存帧的动作标签公式、tick 开始间隔和重算标注均无不一致。没有据本次证据修改生产代码。

### 日常参数文件

唯一日常文件为 `b601_capture_parameters.json`，schema 10。通过现有加载器及离线配置构建/校验；未实例化设备或执行动作。

| 项目 | 当前保存值 / 含义 |
|---|---|
| 平均目标力 | 2 N |
| I-P | Kp=1.7 °/N；Ki=12 °/(N·s)；积分死区 0.05 N |
| 跟随/接近速度 | 100 °/s |
| 主控制 / Raw 力配置 | 50 Hz / 400 Hz |
| 名义周期 / 故障截止 | 20 ms / 40 ms；二者不是同一个验收口径 |
| 日常七轴默认通信 | cached、最小发送间隔 120 μs；单夹爪定位路径为 sequential |
| 单侧硬力阈值 | 1.5 kg 转换为 14.709975 N |
| 夹爪标定界限 | [-300, 0]°；当前软件工作界限 [-270, 0]°，位于标定界限内 |
| 速度限制 | 开/闭各 3000 °/s；加速度限制关闭 |
| 命令跟踪误差 / stall | 100° / 100°、100 s；不能代替针对本次物体的较窄限制 |
| 总行程 / 总时长保护 | 当前未启用 |
| 对象 / 接触条件 | 日常配置仍为 unspecified / unspecified |

校准文件 SHA256：`25a43aeec278b2c4333188cf4d8b75297173f19c5c8cd7978072e8abf9234ec8`。本次文件读取不验证机械零位、实际行程或力的绝对标定；这些仍需在真实条件下确认。

配置的力单位链路是设备 kg → 语义 N，目标为双侧平均力，硬阈值逐侧检查。没有发现重复单位转换的证据。参数是否合法与参数是否适合下一次接触实验是两个判断；本轮没有改限值或增益。

## 2. Dataset 检查范围与结果

在工作区 `outputs` 中盘点到 162 个带 `meta/info.json` 的数据根。当前 `teacher_capture_contract_v1/v2` 共 13 根，逐根完整核验：9 根通过、4 根未形成可用闭合数据集。通过者共 17 条、62,463 帧，Raw 共 499,570 条、记录的无效样本数为 0。

| 控制阶段 | 帧数 | 比例 |
|---|---:|---:|
| FOLLOW | 54,848 | 87.81% |
| FORCE_TRACK | 5,252 | 8.41% |
| FOLLOW_WAIT_CLEAR | 2,363 | 3.78% |

17 条完整录制的目标均为 2 N。完整保存不等于任务质量合格；`task_result=success` 和有效标签都不能证明抓物成功或保力稳定。`capture_stage` 是控制拍后的阶段注释，不是独立的物理接触真值。

| UID 前缀 | 段号 | 主帧 | FORCE_TRACK 秒数* | 本次用途 | 数据根（仓库相对路径） |
|---|---:|---:|---:|---|---|
| `2c85cbba` | 1 | 1304 | 2.66 | v2 接口/短过渡调试 | `outputs/operator_teleop_test_20261030_143612_b6cec2/dataset` |
| `96a7e1bf` | 0 | 1469 | 2.72 | v2 接口/短过渡调试 | `outputs/operator_teleop_test_20261030_143612_b6cec2/dataset` |
| `54267598` | 0 | 6778 | 92.56 | 振荡诊断 | `outputs/teacher_demonstrations` |
| `adcd1517` | 0 | 8474 | 0.00 | 空载时序/回放 | `outputs/teacher_daily_hardware_20261030_01` |
| `db5d1a18` | 1 | 5023 | 0.00 | 空载时序/回放 | `outputs/teacher_daily_hardware_20261030_01` |
| `6a50a886` | 1 | 2638 | 3.04 | 短时自身接触诊断 | `outputs/teacher_cached_hardware_20261029_02` |
| `d71d7115` | 0 | 2021 | 0.00 | 空载时序/回放 | `outputs/teacher_cached_hardware_20261029_02` |
| `2d6c830c` | 1 | 4826 | 4.06 | 短时自身接触诊断 | `outputs/async_budget30_diagnostic_20261029/dataset` |
| `50882077` | 0 | 4409 | 0.00 | 空载时序/回放 | `outputs/async_budget30_diagnostic_20261029/dataset` |
| `553b2949` | 0 | 3665 | 0.00 | 空载时序/回放 | `outputs/async_rx_steps_20261029_112941/fixed_validation/dataset` |
| `de53874d` | 1 | 4380 | 0.00 | 空载时序/回放 | `outputs/async_rx_steps_20261029_112941/fixed_validation/dataset` |
| `9e826508` | 0 | 4046 | 0.00 | 空载时序/回放 | `outputs/async_timeout_fix_20261029_103926/dataset` |
| `0bc2fdb9` | 0 | 3603 | 0.00 | 空载时序/回放 | `outputs/teacher_pipeline_compare_20261029_01/sequential/dataset` |
| `7ecdec68` | 2 | 2071 | 0.00 | 空载时序/回放 | `outputs/teacher_capture_hardware_20261028_03/dataset` |
| `aaf28505` | 1 | 2194 | 0.00 | 空载时序/回放 | `outputs/teacher_capture_hardware_20261028_03/dataset` |
| `dced6bfe` | 3 | 3364 | 0.00 | 空载时序/回放 | `outputs/teacher_capture_hardware_20261028_03/dataset` |
| `e464372d` | 0 | 2198 | 0.00 | 空载时序/回放 | `outputs/teacher_capture_hardware_20261028_03/dataset` |

*总时长以 FORCE_TRACK 帧数/50 汇总；连续片段的实际时间与误差分析使用 tick 时间戳，见 `audit.json`。每条约 2.7 秒的总时长不等于一个连续 2.7 秒保力段。

无法纳入的 4 个数据根：

- `outputs/teacher_release_fix_hardware_20261029_03`：No complete Teacher demonstrations found
- `outputs/async_rx_steps_20261029_112941/phase_diagnostic/dataset`：4bde0862-c962-405f-af15-b284899d58b2: ValueError: Teacher episode is incomplete；Main Dataset episode closure lacks exactly one valid complete Teacher attachment per episode
- `outputs/teacher_capture_hardware_20261028_02/dataset`：e0073b61-dc10-4e0d-a403-25914b74bc3f: ValueError: Teacher episode is incomplete；Main Dataset episode closure lacks exactly one valid complete Teacher attachment per episode
- `outputs/teacher_capture_hardware_20261028_01/dataset`：No complete Teacher demonstrations found

原始失败/中断证据保留，未做恢复、补标记或迁移。其余 149 根主要为历史诊断、只读采集或其他 Teacher schema；本轮仅盘点元数据，未将旧 `teacher_demo_episode_v2/v3/v4/v5` 当作当前采集契约通过。7 个旧测试目录因访问权限无法遍历，错误路径保存在 `inventory.json`，未据此发起提权。

10 月 31 日交付报告中引用的 `outputs/validation_120us_20261031_123308/dataset` **当前不存在**。其 5 段/32,664 帧结论属于历史报告证据，不计入本次可访问训练库存；未推断其被删除的原因。

## 3. 画面与示范内容

每条完整段抽取首帧、中间帧、末帧及力控中间帧（如有），并完整解码两个视频。抽帧并非逐帧人工内容审核。

- `96a7e1bf`、`2c85cbba`：前视能看到操作区；腕部接触区域发虚。可用于接口/短过渡复现，但用户确认属于两指直接接触。
- `54267598`：前视指向天花板、操作者和屏幕，未覆盖操作区；腕部图像发虚。其两段长保力含稳定重复振荡，不能当作优质专家动作批量模仿。
- `adcd1517`、`db5d1a18`、`0bc2fdb9` 抽样双摄画面接近黑色。这是录制内容观察，未将原因归为相机硬件故障。
- 多条旧段前视朝向天花板/线缆，腕部画面仍可见夹爪。视频可解码与视觉任务可学习分开评价。

片段 `54267598` 的连续力控区间：

| 实际相对时刻 | 连续时长 | 去前 2 秒后的 MAE | ±0.2 N 内样本比例** | 主波动频率 |
|---|---:|---:|---:|---:|
| 11.54–41.94 s | 30.40 s | 0.5233 N | 16.55% | 5.57 Hz |
| 60.10–122.26 s | 62.16 s | 0.5295 N | 17.89% | 5.55 Hz |

**±0.2 N 只是本报告的描述性统计带，不是用户已批准的任务容差。误差按有效控制采样点计算，真实时间用于分段；不能把每拍当作独立试次。FFT 使用实际时刻重采样，仅描述明显周期，不定位振荡根因。

## 4. 11 月 1 日调参日志：可复用的新证据

额外只读检查了最近 4 个 `force_teacher_tuning` 日志，控制和 Raw 文件哈希均匹配、读取前后未变。它们是单夹爪日志，`recording=None`，没有完整七轴双摄 Dataset，不补造缺失字段。

这些日志包含在线改参；必须按 `parameter_update` 分段。当前日常文件仍为 1.7/12/100，最新运行末段实际为 **1.7/9/40**，尚未保存到日常文件。本轮没有替用户覆盖。

最新日志：`outputs/force_teacher_tuning/22ac82539d704340a5954452d7c0bc86/run/stream`。

| 片段（相对日志首 tick） | Kp / Ki / 接近速度 | 目标 | 去段首 2 秒后的 MAE | 解释 |
|---|---|---:|---:|---|
| 344.16–554.02 s | 1.7 / 9 / 40°/s | 2 N | 0.0355 N | 较长低误差保力候选，需同条件短重复验证 |
| 554.02–562.34 s | 1.7 / 9 / 40°/s | 8 N | 0.0507 N | 一次目标阶跃证据，不能据此批准扩大力范围 |
| 562.34–990.32 s | 1.7 / 9 / 40°/s | 2 N | 0.0435 N | 8→2 N 后的较长保力；段首约 8.13 N 属于降目标过渡，不误称 2 N 初触峰值 |

其他证据必须同时保留：

- 1.7/9、50°/s 的接近试次，进入力控后峰值约 5.67–5.73 N；40°/s 的另一试次仍到约 4.29 N。稳态好不能替代初触验收。
- 较早日志 `2483c1a4` 和 `2e870a79` 使用 1.7/12、100°/s 时，2 N 目标的初触峰值分别约 10.81 N、11.09 N，但随后稳态 MAE 约 0.0066 N、0.0132 N。这说明不能简单断言“1.7/12 必然振荡”，接触条件、模式和链路应逐项对照。
- Kp=Ki=0 的调参片段，力控阶段仍可记录有效命令标签，却没有正常 I/P 纠偏；另有 Ki=0 时失去接触但保留 FORCE_TRACK 的段。它们证明标签有效性不是物理任务成功或专家质量判断。
- 日志末尾的 `FAULT` 中终止原因均为 `user_stop` 或其异常字符串包装；按正常人工停止单列，不计作设备故障。

### 拍间 Raw 峰值检查范围

在 `2e870a79` 的零增益调参中，400 Hz Raw 有 3 个有效样本达到 **14.720762 N**，略高于当时单侧阈值 **14.709975 N**（超出约 0.0108 N）。三个样本均没有被任何控制拍选为当前力，邻近 50 Hz 控制拍最大值约 14.63/14.53 N，没有触发该硬力检查。

代码 `safety.py` 对当前 `inputs.force` 逐侧检查；它不能保证覆盖两控制拍之间所有 Raw 峰值。这里确认的是一个保护观察范围问题，不是硬件损坏、传感器标定正确或超过阈值就一定造成损伤的证据。

下一步应明确硬阈值是否要求覆盖全部有效 Raw；若要求，应在现有控制 Owner 边界接入有界的越限锁存证据，在下一次提交前执行既有故障处置。Sensor 层仍只负责采集/发布，不能直接发机器人动作。即使补上锁存，也不能宣称软件消除了已发生的拍内瞬态峰值。

具体 Raw 序号、时刻与前后控制拍见 `threshold_events.json`。不要通过调高阈值来掩盖该现象。

## 5. 优先处理清单

1. **初触峰值与保护范围。** 先复核拍间越限证据，明确并实现所需的保护语义；在同一接触条件下做短重复、一次只改变一个因素。现有 100°/s 日常接近速度不应仅凭低稳态误差直接用于批量示范。
2. **固定候选配置与实际生效值。** 1.7/9/40 作为新证据支持的复测候选，不能自动视为跨材料最优。记录参数版本和每次实际应用值，消除“界面曾应用过，但日常文件仍旧”的混淆。
3. **建立第一条真实物体示范。** 先一种可重复接触条件、一个已验证目标，记录接近、初触、保力与纠偏；结束用“结束并保存”，不追加动作。通过后再扩成九个组合。
4. **相机与任务标识。** 固定前视覆盖操作区，复核腕部对焦/曝光与接触可见性，给对象和材料明确说明。对纯力反馈小脑，图像不清不自动否定数值数据，但本周双摄/VLA 数据仍需可用。
5. **训练选择规则。** 在 `action_label_valid` / `label_valid` 之外，按参数版本、真实任务、接触状态和专家质量分段；保留完整时间线，排除零增益扫参、持续振荡和长等待段的动作损失，不改写原始证据。

当前没有证据需要重写动作单位、标签公式或用 RL 补救记录时序。RL 仍放在合格 BC 独立闭环之后。

## 6. 验证边界与交付物

- **软件回归：239 passed（60.67 s）。** 覆盖 `test_capture_annotations.py`、`test_demonstration_validation.py`、`test_demonstration.py`、当前修改后的 `test_desktop_ui.py`。未跑全仓库测试。
- **离线数据验证：** 13 个当前契约数据根；17 条完整段全部完整解码。动作公式/tick dt/标注重算不一致均为 0。
- **文件只读：** 13 根完整文件清单、大小、mtime 在验证和图像/Raw分析后均未变化；最近 4 个调参日志哈希及读取前后状态一致。
- **硬件：** 本轮没有连接设备、读实时传感器、改变参数或发动作。传感器单位链路核对不等于真实力标定复核；没有据历史日志宣称当前实机已验收。
- **用户代码：** 保留 3 个原有未提交文件；本轮只在 `outputs/monday_audit_20261102` 写派生分析、快照和测试结果，并使用独立 uv 缓存。

主要文件：`summary.json`（总览）、`eligibility.json`（逐段用途）、`audit.json`（完整核验与指标）、`inventory.json`（全量盘点及扫描限制）、`visual_raw_audit.json`（抽帧与Raw）、`recent_traces.json` / `tuning_segments.json` / `tuning_raw_peaks.json` / `threshold_events.json`（近期调参）、`current_config.json`（离线参数构建）、`pytest.xml`（回归）。

图像：`contact_overview_0.jpg` 至 `contact_overview_2.jpg`；逐段 `frames_<uid前缀>.jpg` 和 `force_<uid前缀>.png`；`force_zoom_54267598.png` 为 3 秒未平滑振荡局部图。
