# FV05 v3b 单模型实训与真机筛选

**保留冻结 S0。** 2026 年 12 月 17 日完成两瓶、两档目标力共 24 次实际尝试。v3b 控力通过 8/12，S0 通过 7/12。同时要求本抓自动回开成功时，两者均为 7/12。10 对同摆位完整比较中，v3b 平均慢 87.0 ms，末两秒 MAE 多 0.01388 N。没有新增真机学习或现场权重切换。

[真机结果与异常](FIELD_RESULTS.md) · [独立复算入口](review/README.md) · [24 抓逐次数据](review/evidence/trials.csv) · [训练曲线](review/evidence/offline/train_metrics.csv) · [论文和源码依据](references.md)

本次审查以 `codex/fv05-v3b` 的离线版 `29b4b70c` 为基线。离线工作从 `4516c121` 开始，早期诊断与等长修正分别见 `b227a67e`、`5f0fd011`。审查分支提供筛选、回开交接、独立学习分区及仅供复核的脱敏数据。保留原模型、现场记录和本机实验版本。审查材料不提供现场操作授权。

## 离线阶段的本机文件

实验目录为 `~/Desktop/lerobot-force-vla/outputs/fv05/v3b/joint_104_reviewed_20261217`。优先打开 `FV05_v3b.html`，文字版为 `RESULTS.md`。

| 文件 | 用途 |
|---|---|
| `FINAL.json`、`release/candidate.pt`、`release/candidate.json` | 唯一研究候选。第 32 轮、12,224 次更新，固定 q=0。SHA-256 为 `6a532dc9f349d7fb82ebc4a726c719f4466984f0242a3fb2575af7275cf8006a` |
| `release/best.pt`、`aligned/last.pt` | 含全部未折叠头、优化器、随机状态、折号与尺度的最佳和末轮状态。部署文件只含推理所需结构、张量与来源 |
| `manifest.json`、`samples/`、`splits.csv` | 原始角色、批次、抓次、父模型与文件指纹。每个 UID 独立保存实测输入、实际动作、可用时钟、阶段边界、事件与双指标签 |
| `events.csv`、`natural_actions.csv`、`oof_scores.csv`、`observed_pairs.csv` | 自然动作与选项的证据分列。自然近邻只用于诊断。没有实测正常对照的配对不能解释为正常反馈的实测增益 |
| `aligned/train_metrics.csv`、`aligned/gradients.csv` | 全部 42 轮训练、开发指标和每轮首个小批共享层梯度 |
| `release/reload.json`、`release/all_ticks.json`、`release/timings/` | 独立重载、逐拍字节等价及计时。计时超限另列，重载的 ok 仅指动作与编码等价 |
| `release/field_plan.csv`、`release/mock_trials.csv` | 仅供现场组织的冻结顺序及无设备夹具记录。不能作为操作许可或真机表现 |
| `release/diagnostics/learning-check/` | 与评价隔离的模拟更新、固定开发集复核、版本切换与回滚证据。模拟状态不可导出为实机策略 |
| `prior/` 和同级 `joint_104_checked_20261217/`、`joint_104_20261217/` | 已退役开发过程与负结果，均不参与部署 |
| `references.md`、`audit.json`、`commands.jsonl` | 机制出处、数据核验和本次主要运行回执。分段复核不合并为新增真实交互 |

## 本机运行

以下为原始归档持有者使用的离线命令。需要 Python 3.12、本机原始数据、S0 和 D 保留输入。审查者仅运行 `python -I -B research/tasks/FV-05-V3B/review/verify.py` 即可复算公开的结果，无需连接设备。

```powershell
Set-Location -LiteralPath "$HOME\.codex\worktrees\fv05-v3b\lerobot-force-vla"
$env:UV_PROJECT_ENVIRONMENT = "$HOME\Desktop\lerobot-force-vla\.venv"
$env:PYTHONPATH = "$PWD\src;$PWD;$PWD\examples\force_student"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:CUDA_VISIBLE_DEVICES = "-1"
$entry = "examples/force_student/fv05_v3b.py"
uv run --no-sync python $entry run-offline --resume
uv run --no-sync python $entry audit
uv run --no-sync python $entry verify-exports
uv run --no-sync python $entry stabilize --resume
uv run --no-sync python $entry validate
uv run --no-sync python $entry all-ticks
uv run --no-sync python examples/force_student/fv05_v3b_timing.py
uv run --no-sync python $entry plan-field
uv run --no-sync python $entry rehearse-update --name isolated-02
uv run --no-sync python $entry check-switch --name isolated-02
uv run --no-sync pytest tests/force_rl/test_fv05_v3b.py -q
```

`run-offline --resume` 只从完整轮边界恢复，已达到平台期的状态会读取结果并核对选择。复跑核验会刷新相应诊断回执。新增模拟更新需要使用不同的名称。要完全重建，请复制 `configs/fv05_v3b/checked.json` 至同目录，给 `run` 换一个新名称，在各命令中通过 `--config` 指定副本并从 `run-offline` 开始。修正版统一读取同目录 `aligned.json`。`stabilize` 使用同一模型和数据，按 `steady.json` 分目标计算偏移，其余参数相同。事前采用条件见 `predecision.json`。本次分目标版的最大偏移和平均开发代价下降，但 3 N 代价增加，因而未采用。该命令无权切换现场版本。算法所需的数据路径和源哈希由现有记录确定。对原始档案、固定名单和已有训练标签的改写会被拒绝。报告脚本针对本次已锁定的结果和目录写作，另需两次旧开发目录和本次 prior/ 诊断回执。

`verify-exports` 以独立 CPU 进程重载最佳状态并重算下一小批的参数变化。`all-ticks` 在低优先级 CPU 进程中逐抓缓存计时。各抓前 32 拍不进入时延统计。此回放在原始输入上比较折叠前后的命令编码，未把重放策略的建议提交到机械臂，也不将日志中的后继状态视为该建议产生的反事实状态。真实 Owner 状态机单独用假驱动演练。

## 学习与选择

- 第一层编码当前反馈和 200 ms 摘要，供动作、未来双指力、V 和 Q 共用。C 分支在第二层激活前加入 `q × (c + h × local)`，两项均从零开始。部署只需将常量项折入偏置、逐通道项折入权重对角线。未来读数、辅助头、优化器和动态选 q 逻辑都不进入推理。
- 状态价值 V 和选项价值 Q 拟合同一 400 ms 观测回报。独立的标签评估器按抓次区组交叉拟合，候选来自有实测覆盖的自然反馈和双向扰动。错误、反向、无支持和不可靠的选项保留在证据表中。自然动作近邻分析单独生成，不会向训练凭空补入正常对照。
- 准入优先核对实测失利和短长时窗反向，任何匹配输家均退出正条件训练。能否保留普通反馈和能否主动偏离它分开判定。探索动作还须在独立区组中超过始终选择正常反馈的准确率和平均回报。本批没有这样的探索动作，5,297 个合格正条件窗口都是实际稳态自然反馈。
- 连续 q 从 0 到 0.75 事先抽取。普通和正条件损失分别归一化。有效自然对照片段按同类模板取 5 或 9 个实际提交动作，禁止跨越后续干预与换力。未支持的状态仍参与 q=0 和适用的保持、预测或价值监督。
- 开发最佳由动作误差、保留漂移以及标准化的预测和价值误差决定。冻结模型后在固定的 24 个开发仿真场景选择 q。先比较失触和停止、缺尾窗与未确认建力，然后按三项不劣于 S0 的最快条件选择。该规则只选筛选候选。最终评价的任务门槛仍需真实 S0 重复及应用需求。
- 历史开发集和时间复核共享固定 B 瓶摆位，仿真 X/Y 是假设接触刚度。后续现场筛选保持单目标 5 s、两物体 × 两目标力 × 两策略 × 各三次，关闭探索和更新。自动采集改为每瓶原位重复，不能据此判断独立重摆泛化。

## 抓间学习与现场边界

`update-between` 只读未来已有的完整学习回执，要求 `--parent`、`--episode` 和未使用的 `--name`。只能接受采集前角色已是 learning、匹配父权重、原始操作与提交可复算、经核对已结束且独立回开卸载的记录。更新输出在独立目录中，仍需新进程的 `verify-exports --parent` 和同口径评价。不会覆写部署中的模型。模拟数据和筛选记录不能进入真实学习池。

原离线包的 24 格假驱动、24 对随机仿真和后续 24 抓真机筛选分别统计。离线 250,240 次编码核验无差异。预热后 246,912 拍有 6 拍超过 20 ms，最大 65.09 ms，计时不含设备通信。仿真平均 T10 快 2.40 ms，末两秒 MAE 和过冲分别上升 8.0% 和 2.3%。真机分母与统计口径见现场结果。

现场批次已经结束。流程保留唯一 Owner、独立 Safety、单轴 FORCE_POS、接触丢失停止及独立卸载读回。历史一次性回开程序和凭据留在本机。另行准备的 A 瓶 3 N 学习流程仅做过无设备演练，未获得新增真实轨迹。复测资格只用于受监护的版本比较，不能作为替代 S0 的依据。
