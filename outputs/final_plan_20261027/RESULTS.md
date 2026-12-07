# 最终方案软件实施结果 — 2026-10-27

已完成 P0 测量、P1 pacing 修复、P2 独立日志进程，以及质量/训练入口修复。
当前本地提交 `d8e274f06bc014dd5995fc24f1d08e0f20758044`，分支 `codex/forcepos-teacher`。
工作区干净；本次未 push。原基线 `270a936b`，快照在 `baseline/`。

**真实硬件未访问，不能宣布双摄实机稳定采集通过。**
两轮 90 秒、三条 60 秒、FORCE_TRACK 跨保存、累计 600 秒、10 条 pilot 和 90 条正式数据均待现场执行。
模型训练及 Student 部署依赖合格数据与单独接口验收，本次未启动。

## 已实现

- P0：固定容量、按线程的整数事件环，校准 stat/seek/read/hash、配置比较、pacing/guard/yield、
  写前拒绝/原生写入、Owner、trace、发布、IPC 与 GC；首次异常及覆盖数保留。
  实际解析配置、SHA256、解释器/平台/依赖、进程策略落入最终结果。
- P1：guard 后重读时钟，避免 ready 已到或期限已过时仍额外 yield；保留所有原保护。
- P2：默认独立 BenchTrace 进程；READY 屏障、深度不可变快照、有界非阻塞发布、
  Raw 证据保留、精确 seal 计数、死亡/EOF/满队列失败、超时租约保留。
- 质量：v3/v4 双摄真实频率与健康证据；版本化恢复连续性；独立的显式阈值力品质判断。
- 训练：官方 Dataset 构造前检查 UID/index/manifest 哈希、完整文件和实际模型动作窗口，
  显式传递允许的 episodes；视图可接入同一只读预检。未传报告的研究视图不标记为训练准入。

没有修改 Teacher I-P、硬件期限、力限、50 Hz/400 Hz、校准新鲜字节/SHA256、
unknown 提交保护，以及 Sidecar/Raw/Sync/事务契约。

## 自动化验证

| 验证 | 实际结果 |
| --- | --- |
| 全 force_control + Sensor Reader/窗口/事务 + DatasetConfig 回归 | 首轮 2616 passed、2 failed，703.51 秒；完整日志 `regression.log` |
| 上述两项失败 | 原 v3 汇总测试夹具只有频率数字，缺少新增要求的源时间/序号/健康信息；补齐夹具且增加 v4 参数覆盖，不改变门槛 |
| 修正后的整个 test_teacher_v3.py | 15 passed |
| 新质量、白名单、日志进程、诊断组合复测 | 28 passed |
| 进程策略/最终结果/诊断复测 | 14 passed |
| 最终写前拒绝阶段 + pacing + 当前校准 reader 回放 + 诊断 | 18 passed |
| 变更文件 pre-commit | 全部适用检查通过：Ruff、格式、mypy、Bandit、gitleaks、typos 等；`precommit-final.log` |
| git diff --check | 通过 |

这些是重叠测试集合，不把各次计数相加，也不声称首轮大回归没有失败。
未运行整个上游仓库的所有 policy/env/GPU 测试；本次变更相关广泛回归覆盖如上。

## 离线成本测量

`trace_snapshot_benchmark.json`：取原诊断的一条真实结构控制行，单项各重复 2000 次。

| 操作 | 中位数 | P99 |
| --- | --- | --- |
| 原 deepcopy | 258.3 μs | 479.1 μs |
| 深度不可变快照 | 146.4 μs | 293.8 μs |
| JSON 编码 | 113.1 μs | 225.5 μs |

这是离线单调用成本，支持减少已测得的复制/序列化工作，不能证明原故障的底层原因，
也不能推算实机节省时间。父端仍有 pickle/IPC 成本。

## 合成完整链路

第一轮：`synthetic_session/`，40 秒主录制、每段 12 秒、重开后两段 12 秒。
6 条文件均完整，视频/引用检查通过，控制异常计数均为 0；但其中 191 帧尾段只有约 3.8 秒，
不足一个完整 10 秒 Raw 频率窗口，`software_load_pass=false`，退出码 1。
失败段及报告原样保留；未裁剪、补帧或修改门槛。

第二轮：`synthetic_complete_episodes/`，主录制改为 36 秒，仍每段 12 秒，重开后两段 12 秒。

- `software_load_pass=true`；主录制三段 603、603、602 帧，重开两段 600、599 帧，共 **3007 帧**。
- 全部五段文件完整；视频解码、引用及事务检查通过。
- `validated_saved_interval_s=36.1` 是报告的主录制统计，重开两段单独列于 `reopened_episodes`。
- Recorder PID 从 50736 变为 36304；Owner 保持 PID 45508、TID 26372、epoch 0。
- unknown、slot gap、普通/完整 Owner deadline 超限、缺失/错误回执、引用时间违规、Raw 溢出均为 0。
- `acceptance_errors=[]`、`software_acceptance_failures=[]`、`errors=[]`，Control 退出码 0。
- 没有完成 30 分钟 soak；没有访问真实相机、X518 或机械臂。

诊断集成：`diagnostic_integration/` 使用既有放宽时序的 fake 单元测试配置，仅验证生命周期和导出。
保存的 trace valid=true，实际捕获 Owner/runtime/发布/完成/trace/IPC/GC 七类事件、4 个线程，
最终结果包含实际 `trace_worker=process` 配置和指纹。不能用此配置作硬件验收。

## 剩余现场阶段

按原方案，必须由在场操作者启动实机验收：先核对实时设备身份、校准与受支撑工况，
确认停止控制可用，再做四档负载对照和逐级工程验收。力品质需要针对物体预注册阈值。
实机失败应保留完整现场证据，不能以本报告的合成结果替代。

现场步骤和训练预检参数见仓库 `examples/force_teacher/FINAL_PLAN_EXECUTION_20261027.md`。
