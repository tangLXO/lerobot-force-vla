# 阶段 10 现场运行说明

先用一件有承托的物体。固定六轴与抓点，只让原 B601 Owner 控制 ID 7 夹爪。沿用 FORCE_POS、50 Hz、400 Hz 双指采集以及原限位、单指力保护和急停。每次重抓使用新目录，先做三向诊断和冻结对照。训练需要在现场另行启动。

## 先做承托接触诊断

在项目目录打开 PowerShell。`$settings` 指现场实际核对过的 I-P 与 Safety 参数文件。复制并填写阶段 9B 的 `probe_profile.template.json`，由操作者根据实际硬件与工况决定预载、开闭步长、单指力上限、运动边界和保持窗。初次验收 100 ms 的开、闭、保持三向响应，20 和 200 ms 一并保留实际偏差。[原探测配置模板](../b601_stage9b/probe_profile.template.json) · [阶段 9B 完整操作](../b601_stage9b/HARDWARE_PROBE_GUIDE.md)

```powershell
Set-Location C:\Users\BEAR\Desktop\lerobot-force-vla
$settings = '.\b601_capture_parameters.json'
$probe = '.\outputs\b601_stage10\probe_onsite.json'
$probeRun = '.\outputs\b601_stage10\onsite_probe_01'
uv run --no-sync python examples/force_student/stage9b_probe.py --check --settings $settings --profile $probe --output $probeRun
uv run --no-sync --with 'matplotlib>=3.10.3,<4' python examples/force_student/stage9b_probe.py --hardware --settings $settings --profile $probe --session-id onsite_probe_01 --output $probeRun
```

输入 `SUPPORT` 确认承托、现场清空及急停就绪。看到 `FORCE_TRACK` 且预载稳定后输入 `lock`，等 `status` 显示 `probe.ready=true`。分别输入 `hold`、`open`、`close`，每次等恢复并检查实角和双指力。完成后用 `release` 走原有受限释放再退出。任何意外用 `abort`、`Ctrl+C` 或现场急停。若 B601 未观测到失能，先走原独立只读核对流程，再开展下一次试验。

首先看 `report/paired_responses.csv` 中 100 ms 的开减保持、闭减保持。`time_alignment.csv` 有决策、写入、实角回包、力测量及到达时钟。`attempts.csv` 保留裁剪、未知提交和恢复失败。`responses.csv` 标记无可分位移。`configuration_suggestions.json` 给出实际控制间隔、有效原生采样率、参考与实角波动、双指稳定力与起点分布，以及候选对时容差。候选容差是有效间隔 P95 的一半，仍要对照实际 20／100／200 ms 偏差。最小观察位移受机械动作和噪声影响，现场角度分辨率应由独立标定或重复离散码步确认。

如果已有零载或稳态的明确主机单调时钟标记，可以只分析原文件。`$zeroStartNs`、`$zeroEndNs` 和 `$settledStartNs`、`$settledEndNs` 填原始日志中的时刻。缺少哪种区间，就去掉相应开关和两个数。未标记的零载噪声留空。稳态默认使用探测已就绪的窗口。场边记录支撑和可见移位，报告按 9B 的 `field_observation.json` 规则重跑。

```powershell
uv run --no-sync --with 'matplotlib>=3.10.3,<4' python examples/force_student/stage9b_probe_report.py --suggest-only --runs $probeRun --zero-interval-ns $zeroStartNs $zeroEndNs --settled-interval-ns $settledStartNs $settledEndNs --output "$probeRun\configuration_review"
```

## 运行一次独立冻结比较

复制 `trial_profile.template.json` 为新文件。填写真实会话、物体、工况、抓点、承托、安全区、力日程和每段时长。预载取 `$settings` 的目标力，确认它也位于本次力区。学习输出的速度限额来自本台诊断。总体时长同时容纳接触建立、对齐和正式测量。先以相同预载和力日程完成固定 I-P，再交错运行其他策略。[独立试验配置模板](trial_profile.template.json)

```powershell
$trial = '.\outputs\b601_stage10\first_trial_onsite.json'
$run = '.\outputs\b601_stage10\onsite_ip_01'
uv run --no-sync python examples/force_student/stage10_cerebellum.py --check --method ip --settings $settings --trial $trial --output $run
uv run --no-sync python examples/force_student/stage10_cerebellum.py --hardware --method ip --settings $settings --trial $trial --output $run
```

输入 `SUPPORT` 后，Owner 用原 I-P 建立承托预载。先用 `status` 确认 `FORCE_TRACK`、对齐完成、左右力与实角都落在事前登记的起点范围。随后按下表操作。`start` 使用配置里的目标力顺序。对同档外扰，在施扰开始和结束各输入一次 `disturb`，另记录实际扰动物理起止与假施扰。序列结束自动退出并走原保护停机。`finish` 可提前正常收尾，`abort` 或 `Ctrl+C` 优先停止。换策略时结束本次、重摆物体、换目录重新启动。

| `--method` | 额外参数 | 对齐后操作 |
| --- | --- | --- |
| `ip` | 现场充分整定的 `$settings` | `start` |
| `adaptive-ip` | `--adaptive $adaptive`，用独立开发接触填写 `adaptive_ip.template.json` | `start` |
| `student` | 原 11 月 17 日有真机记录的 20 帧 GRU，入口校验默认权重指纹 | `start` |
| `bc` | `--config $bcConfig --bc $bc`，使用正式监督预训练产物和对应配置 | `shadow`，等 `shadow_bc_verified=true`，再 `start` |
| `sac` | `--config $policyConfig --checkpoint $actor`。测残差版本时加 `--bc $bc`，使用原父权重及相同输出限额 | `shadow`，等 `shadow_deployment_verified=true`，再 `start` |

历史 SAC 只做诊断，也走 `--method sac`。阶段 9R 已核对的真机 `live02` 末轮部署件指纹为 `a3a5957261a00268964aeec95f9bd9ad806fd16e203a8ea08f5a7872546a0d79`。用同目录的 `config.json`，并把该指纹作为 `--legacy-sha256` 传入。该末轮代表件仍缺独立冻结实物评价。11 月 17 日原 GRU 和原生力 BC 都能跑冻结对照。与将要训练的 SAC 共用同一个监督父权重的 BC 才是 R3／R4 的直接基线。[自适应 I-P 配置模板](adaptive_ip.template.json) · [历史冻结件及指纹](../b601_stage9r/legacy_artifact_receipt.json)

```powershell
$recorded = '.\outputs\force_rl\rl_frontier_20261110\live02\9dbff02c6430487b8b2f086d1bd7d582\run\rl'
$bcConfig = Join-Path $recorded 'config.json'
$bc = Join-Path $recorded 'bc.pt'
$legacyActor = Join-Path $recorded 'deployment.pt'
```

## 按段训练和保存

冻结对照和操作准备通过后，才选 `train-sac` 或 `train-residual`。把当前段实际时长预算填入 `training_budget_s`。总时长仍要覆盖预载和对齐。残差另填现场确认的 `residual_limit_deg_s`。下例中的 `$bcConfig` 和 `$bc` 分别是同一 BC 预训练目录的 `config.json` 和监督检查点。若需重新预训练，继续用原 `RL Teacher` 的「数据与预训练」或 `lerobot.force_rl.offline`，按完整物体／会话划分，保留输出的配置和血缘。`--check` 会审核输入和已有续训合同。

```powershell
$run = '.\outputs\b601_stage10\onsite_r4_segment_01'
uv run --no-sync python examples/force_student/stage10_cerebellum.py --check --method train-residual --settings $settings --trial $trial --config $bcConfig --bc $bc --output $run
uv run --no-sync python examples/force_student/stage10_cerebellum.py --hardware --method train-residual --settings $settings --trial $trial --config $bcConfig --bc $bc --output $run
```

1. 确认对齐和起点后输入 `shadow`，等 BC 旁路推理通过。`status` 若显示 `training_shadow_required=true`，继续输入 `shadow-training`，等 `training_shadow_verified=true`。新残差和任何续训段都要检查该段锁定的训练权重。
2. 输入 `bc`，等 `bc_submitted=true`，观察确定性 BC 的实际力和位置。现场确认允许有限探索后输入 `train`。预热时后台更新价值网络。动作和时序可信、`critic_ready=true` 后才输入 `actor`。一个交互段内始终由同一份权重操控夹爪。若该段包含经确认的扰动，同时用 `disturb` 记录起止。
3. 到预算自动结束，也可输入 `finish`。核对 `run_receipt.json` 的退出、`rl/last.pt`、`rl/deployment.pt` 和 `report/report.json`。`last.pt` 是完整续训件，`deployment.pt` 是下一次独立冻结评价件。新段用新目录并加 `--resume $last`，保留原 BC、奖励、动作合同和硬件保护。若只保存了 `interrupted.pt`，该文件用于定位故障，训练从上一份完整 `last.pt` 恢复。
4. 检查每段新增的交互与有效回放、Actor／Critic 更新、实际启停状态观察区间、目标覆盖、保护和通讯记录。与训练前锁定的 BC 及固定 I-P 做独立重抓，再决定下一段。工作台使用「切换到阶段 10」和相同合同。单独冻结时将 `frozen_only` 设为 `true`。新工作台训练中「暂停」会停机保存当前段。

上述全部方法、自适应校准和历史 SAC 指纹均可通过独立命令指定。工作台适合已选 BC 的常用配置和训练操作。

`trace` 保存动作提议、Safety 输出、提交回执、实角与原生力。每个目录是一项尝试。实际悬空持物、滑落、支撑移位和急停应在独立现场记录或视频里注明。承托力追踪、提交状态与真实悬空持物各有自己的证据。

`run_receipt.json` 的 `outcome` 区分完成、暂停中止、超时和故障。正常完成返回 0，留有证据但试验未走完返回 2，软件或运行失败返回 1。冻结中止仍记入尝试表。
