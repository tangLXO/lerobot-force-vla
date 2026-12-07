# 50 Hz Teacher v4 交付报告

## 版本与边界

- 工作目录：`C:\Users\BEAR\Desktop\lerobot-force-vla`。
- 分支：`codex/forcepos-teacher`；Git HEAD：`d82f5d52a374e9c7ec63855cddf8eb240af4c932`。实现来自完整未提交工作区，未使用 HEAD 或远端覆盖本地内容，未提交或推送。
- 基线内容指纹：`e90ff7b54c9626e5831de8bb05e4f95c40db66d3e5ff24775594ff078ff0e801`，共 1,385 个文件。完整快照位于 `C:\Users\BEAR\Desktop\lerobot-force-vla-backups\teacher-v4-20261026-143601`。
- 官方对照固定为 `d3793b7e36522321c1c455f0dc4826db3793dceb`；重新核对本地官方源码缓存的 663 个 Git blob，全部一致，见 `official_verification.json`。
- 最终 626 个运行源码/依赖清单文件的集合指纹：`03ca40bc521bcc04ef6dc192cc6fcd3f790cd7b2bf53cb50a7b7dc6fa3d6037b`。逐文件 SHA256、完整工作区指纹见 `final_source_freeze.json`；本轮增量见 `baseline_to_v4.patch` 和 `changed_files.json`。
- 本轮未访问真实机械臂、主臂、X518 或相机；未下载模型、未训练。`hardware_ack=unknown`，物理验收待操作者执行。

## 解决了什么，为什么这样改

1. **调度与真实时间**：复用公共 CycleTimer，取消绝对槽补算和旧 19 ms 限制。保留实际拍起点 dt、原最大 dt 和所有安全参数；超大 dt 在 I-P 提议前拒绝。
2. **观测与发送**：每拍主动请求一次完整七轴反馈，同一不可变快照用于控制、限幅和录制。正常七轴只走连续写入/集中收包；移除回包优先复用和桌面策略选择。读取、准备、写入、收包共享本拍期限，原独立故障清理保留。
3. **提交与故障证据**：完整成功要求无事务错误及完整主机写入证据。部分/未知提交保持逐轴事实，不推进正常 I-P 历史、不重发、不自动续跑。旧单轴诊断补记已有真实写入时刻，执行顺序不变。
4. **录制持续性**：结束录制和保存不停止控制，不重启计时器。Recorder 的中断/错误单独保留，避免在退出汇总时把“保存中停止”重新标成控制故障。控制传感器、通信和独立审计故障仍优先执行安全保护。
5. **v4 与质检**：新根使用 `teacher_50hz_v4` / `teacher_demo_episode_v4`；旧根只读。实际执行拍缺口与普通抖动分开。`observation_complete_ns` 改为提议前输入完成时刻，发送结束单列。完整耗时统一采用 full 字段，缺失证据不补零；旧版严格槽规则不放宽。
6. **训练筛选**：慢视图遵守连续性限制；统一报告生成完整 episode 白名单，默认人工 success。按模型 action_delta_indices（缺省 0…49）检查决策与七轴写入窗口累计误差 ≤20 ms，保留官方尾部 padding，不插值、不补动作、不切片扩充。力与数值目标力保持独立。

I-P、Safety、主臂采样器、CycleTimer 本体、Sensor 框架/格式约定，以及 `b601.json`、`b601_camera_bindings.json`、两份私有 I-P 参数文件与基线 SHA256 完全一致，见 `preserved_parameters_and_core.json`。

## 验证证据

| 类别 | 最终结果 | 证据 |
| --- | --- | --- |
| 控制模块全量 + CycleTimer | 2,413 通过，9 跳过；0 失败 | `accepted_force_control.xml` / `.log` |
| 数据、事务恢复、相机针对性回归 | 106 通过 | `final_data_camera.xml` |
| 七轴、停止、恢复与主动读取成本模型 | 112 通过；1,000 拍模型最大 8.42 ms | `final_transport.xml`、`active_read_cost_model.json` |
| 统一质检、窗口与历史兼容 | 64 通过 | `final_quality.xml` |
| 同拍图像/力/状态/动作绑定 | 31 通过 | `final_frame_binding.xml` |
| 原始两处审查问题复现 | 4 通过 | `final_audit_reproductions.xml`、`audit_reproductions/` |
| 进程恢复与软件验收入口 | 14 通过 | `final_harness.xml` |
| 格式、静态与安全检查 | 所有适用 pre-commit hooks 通过 | `precommit_final.log` 及 `final_*_checks.log` |
| 行为回放 | 105 个案例、782 个提议/安全结果与完整基线逐项一致；另 1 个超大 dt 案例只少掉被提前阻止的提议/安全事件，共同前缀一致 | `behavior_replay_comparison.json`、`replay_baseline.json`、`replay_final.json` |
| 官方数据工厂 CPU batch | 通过；图像 uint8/CHW，动作 2×50×7，padding、统计量、有限性正确；读取前后文件树/mtime 一致 | `final_cpu_batch.json` |

上述测试组有重叠，不把通过数相加当成独立案例总数。未运行整个通用 LeRobot 策略/环境测试集合。
9 个跳过项属于旧 Tk 界面测试，本机 Tcl/Tk 资源不完整；主 Qt 与控制/录制测试另有通过证据。
3 条 pytest 警告为 record_property 与 xunit2 格式兼容提示，不是控制错误。

初轮失败、修复前后测试和原始日志均保留。早期旧单轴诊断回执缺写入时间导致的失败已修复，后续相关测试通过；不将前一轮失败日志改写为通过。

## 持续负载与剩余边界

**612 秒目标的软件长测通过，控制进程退出码 0，运行前后源码指纹一致。**
12 段主录制实际决策区间合计 **611.679 秒**；保存后合格帧按 50 Hz 计算为 **611.36 秒**，两种口径均超过 600 秒。
同一 Owner 下另完成 2 段 Recorder 关闭、重开与续录，实际区间合计 23.977 秒。

| 测量 | 结果 |
| --- | --- |
| 连续控制范围，包含保存与重开等待 | 847.420 秒，42,343 拍 |
| 实际拍平均频率 | 49.965790 Hz |
| 拍起点间隔 P99 / 最大 | 20.287 / 24.362 ms |
| 七轴主机写入平均频率 | 各轴约 49.965780 Hz |
| 七轴主机写入间隔 P99 范围 / 全局最大 | 20.526–20.538 / 24.215 ms |
| 完整工作 P99 / 最大 | 1.861 / 12.947 ms |
| 模拟力响应全区间频率 / 最低完整 10 秒窗口 | 399.844 / 398.9 Hz |
| 正常工作截止超限 / 实际控制记录缺口 / Raw 序号缺口 | 0 / 0 / 0 |
| 12 次保存等待合计 | 193.505 秒，不计入 600 秒录制量 |
| 保存期间 | 9,664 拍，全部七轴完整提交，所有保存窗口均持续 FORCE_TRACK |
| 保存时间范围 | 每次 15.252–18.430 秒 |
| 双路预览 | 14 段均有两路不同时间戳的预览交付证据 |
| 动作窗口 | 14 段全部通过默认 0…49 偏移检查 |

唯一大于 24 ms 的拍间隔为 tick 37740→37741 的 24.3623 ms，发生在保存窗口之外；
原始异常条目保留在 `final_load_summary.json`。工程要求是 P99 ≤24 ms，并未隐藏最大值或放宽安全限制。

结论分开：**软件工程时序通过**；离线控制保护回归通过且长测没有非预期控制故障；
**真实训练资格未授予**，因为全部为模拟来源、任务结果为 unknown，白名单为空；**实机验收未执行**。
保存本身仍约 15–18 秒，本轮没有重做 Recorder 保存架构；已验证其等待不打断 I-P。
完整预览证据覆盖 Recorder 预览生产和跨进程交付，不能代替真实相机或真实桌面操作的物理验收。
本轮是十分钟以上有效录制负载，不宣称完成 30 分钟实机或软件验收。

证据见 `soak612/software_load_report.json`、`soak612.log`、`final_load_summary.json`。
软件实际参数集合指纹为 `79474587902befdcb6422ec1d9f8056ec59c559622ad68ef1321e49b450e437d`，
完整数值存于长测报告的 `effective_parameters`；这些模拟参数不是实机校准。

软件负载验证不能代替真实总线、接触力、物理停止和实际相机行为。实机仍须操作者完成：短时无接触；两轮各至少 90 秒移动/开合/接触；三条约 30 秒录制，覆盖保存继续控制、录制中停止、保存中停止。

## 官方复用与必要自定义

复用官方 Dataset、Writer、编码、相机、CycleTimer、训练工厂与预处理，保留已有本地补丁。本轮没有增加 Robot/Teleoperator/Writer 包装层，没有重写 GUI、Recorder、Raw/Sync、恢复或训练架构。

必要自定义是 Teacher I-P/Safety、唯一总线 Owner、主臂独立采样、Sensor、独立控制审计和 Recorder 协调；本轮仅延伸 v4 契约、质量计算与窗口筛选。退出正常路径的是绝对槽调度、回包复用和发送策略选择；历史读取和诊断仍保留。

## 操作者入口与回退

运行 `run_force_pos_teacher.bat` 打开桌面；使用原校准/参数和按设备名绑定的相机，选择新 v4 数据根。移除旧命令中的 `--normal-send-strategy` 参数。

完整操作、质量报告与 CPU 检查命令见仓库 `examples/force_teacher/TEACHER_50HZ_V4.md`。

回退使用本目录 `rollback_to_baseline.ps1`。默认仅校验当前交付文件与基线指纹；已完成 50 个路径的只读预检。操作者明确需要回退时加 `-Apply`：先备份当前交付文件，再恢复冻结的实际本地内容，新文件移入备份。任何后续内容变化都会拒绝盲目覆盖。脚本不执行 Git reset，不使用远端或 HEAD，不访问硬件。本轮未执行回退。

```powershell
# 只读检查
.\outputs\teacher_v4_implementation_20261026\rollback_to_baseline.ps1
# 确实需要回退时，由操作者执行
.\outputs\teacher_v4_implementation_20261026\rollback_to_baseline.ps1 -Apply
```

`delivery_files.zip` 保存本轮 50 个文件的交付覆盖包，应与完整基线快照配套恢复。
包 SHA256 为 `17bdba8539460c27645cb2e5adff9a8fba2a5a748cf07e56c599212b55018f02`，见 `package_verification.json`。
