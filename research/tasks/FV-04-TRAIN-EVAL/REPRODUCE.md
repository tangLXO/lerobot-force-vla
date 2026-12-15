# 实验复现与现场证据核验

分支 `codex/fv04-train-eval`。只在新的本地输出目录中重现实验。`outputs/fv04` 是本次使用的位置，原始控制、传感器日志、模型和优化器都在工作树中，不进 Git。新目录不能冒充本次已经登记的输出。工作树由桌面工程共享虚拟环境，实际导入工作树源码。代码路径均从仓库根开始。

## 运行版本

| 对象 | 可核对的代码或登记 | 证据 |
|---|---|---|
| 原始整定、主模型、第一轮评估 | [eb3a61f2](https://github.com/tangLXO/lerobot-force-vla/tree/eb3a61f28f2aff3c72fc2c8b305a726af8a5d755)、[5501f786](https://github.com/tangLXO/lerobot-force-vla/tree/5501f7869a00704488aeed5826a5fabe4430ed1b)、[bd8a6aaa](https://github.com/tangLXO/lerobot-force-vla/tree/bd8a6aaad4231544c319475f3297d5f7c6b15499) | [整定](classics/)、[首轮结果](development/) |
| 原封存评价 | [65a10ff5](https://github.com/tangLXO/lerobot-force-vla/tree/65a10ff5892098f3462d1971323c5a4e77e26144) | [登记清单](RELEASE.json)、[未调参组合](locked.json)、[全种子](tables/all_seeds.csv) |
| 打通新模型和 Owner 的主回归 | [62d10e9c](https://github.com/tangLXO/lerobot-force-vla/tree/62d10e9ce83134bafd7c6dde093afee5d12d59c1) | [含失败的逐次回执](tables/owner.csv) |
| 11 月 3 日补充数据与开度消融 | [41ce02f7](https://github.com/tangLXO/lerobot-force-vla/tree/41ce02f75cca691f389020af67cf699cfd2649b2)、[27e531f6](https://github.com/tangLXO/lerobot-force-vla/tree/27e531f6a416b1279a7a0c45ca190eb6f4e0629d) | [录像清单](tables/archive_episodes.csv)、[独立因素](tables/factor_differences.csv) |
| 静臂承托 | [6 次接入记录](field/README.md) | [每次版本与流摘要](field/station_timing.csv)，本机 `field/<编号>/physical-01/trace` |
| 含接近的开放仿真 | [原时钟 87370d1e](https://github.com/tangLXO/lerobot-force-vla/tree/87370d1e29556ba7f9d6ad88d669b8bb7f6c28e1)、[修订 e523b407](https://github.com/tangLXO/lerobot-force-vla/tree/e523b4077063c8756ca731282ecdd8c05186e7aa) | [训练与计分](FAST.md)、[增益搜索](tables/open_tuning.csv)、[逐文件回执](tables/open_traces.csv) |
| 追加干预与实时时钟 | [6d9019e3](https://github.com/tangLXO/lerobot-force-vla/tree/6d9019e3bb0dd63c6757c8378884fcca8539711c) | [范围外输入](tables/open_feature_ranges.csv)、[位移压力](tables/open_stress.csv)、[假设备](tables/open_host.csv) |
| 完整训练、封存与第一组标定核查 | [6e6e7ecc](https://github.com/tangLXO/lerobot-force-vla/tree/6e6e7ecc5d42d29588e95e38e18bb113dba31fe1) | [110 份结果表与本机指纹](tables/evidence.json) |
| 两瓶四方法与重抓原件核查 | [21124199](https://github.com/tangLXO/lerobot-force-vla/tree/211241999fd93ac033a71ab0f2c61e763f871591) | [逐次原件和 32/48 核验](pair/verification.json) |
| 同输入动作诊断 | [368cf476](https://github.com/tangLXO/lerobot-force-vla/tree/368cf47608f10998039922911902bffb6cce6a60) | [原始输入和权重标识](queries/actions.json) |
| 曲线 | [512b260d](https://github.com/tangLXO/lerobot-force-vla/tree/512b260dcf8c4ee3b4e4eb69061990d8833de707) | [实际图表](figures/) |
| 结果快照 | [500dce52](https://github.com/tangLXO/lerobot-force-vla/tree/500dce525dc70a7f65abea6d8ea4815540592509)、[067c4a69](https://github.com/tangLXO/lerobot-force-vla/tree/067c4a6942447062d08861d76828b729a2550830) | [执行中断和现场观察](field/fixed_placement.json) |

[每模型账本](tables/runs.csv)的 `fit_commits` 和 `reload_commit` 分别是训练及重载时的 HEAD，`engine_sha256` 另用于断点保护。并行提交中有些只改变记录或其他模块，以实际引用的提交和指纹为准。`root` 是相对本机 `outputs/fv04` 的目录。每个目录有 `run.json`、`curve.json`、`summary.json`、`reload.json` 和 `best.pt / budget.pt / last.pt`。重载持有的输出以相同输入逐值重算，窗口数量与哈希均可回查。保存权重还含 AdamW、打乱器、Torch 和 Python 随机状态。`budget` 固定第 100 轮。中断时同一命令加 `--resume`，已完成的目录不拿来启动新实验。

## 环境与首轮命令

PowerShell 7，Python 3.12.13，Torch 2.11.0+cpu，NumPy 2.2.6，Pandas 2.3.3。按实际机器替换 `$desk`，这里代表保存旧数据和虚拟环境的桌面工程。下面示例只做本机离线研究与假设备复验。训练用单进程单 Torch 线程，多组通过 `--jobs` 并行。命令按逻辑阶段整理，多次单独启动的种子可合并传入。

```powershell
$desk = Join-Path $HOME 'Desktop/lerobot-force-vla'
$wt = (Get-Location).Path
$env:PYTHONPATH = "$wt/src;$wt;$wt/examples/force_student"
$env:UV_PROJECT_ENVIRONMENT = "$desk/.venv"
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$e = 'examples/force_student'
$base = "$e/fv04.py"
$out = "$wt/outputs/fv04"
$shared = "fv04.shared_angle_scale/2"
$relative = "fv04.shared_angle_scale_mask_q/3"
uv run --no-sync python "$e/stage9a_benchmark.py" --tune-ip --output "$out/fixed"
uv run --no-sync python $base tune-adaptive
uv run --no-sync python $base classics
uv run --no-sync python $base prepare --source sim
uv run --no-sync python $base prepare --source pilot --recordings "$desk"
uv run --no-sync python $base fit-check --source sim
uv run --no-sync python $base fit-check --source pilot
uv run --no-sync python $base train --source pilot --seeds 42 --experiment main --jobs 4
uv run --no-sync python $base train --source sim --experiment main --seeds 42 43 44 45 46 --jobs 5
uv run --no-sync python $base train --source sim --experiment balanced --sampling balanced --seeds 42 43 44 --jobs 4
uv run --no-sync python $base train --source sim --experiment diff --methods MLP-Delta MLP-NoDiff MLP-HistoryNoDiff --seeds 42 43 44 --jobs 3
uv run --no-sync python $base train --source pilot --experiment shared --normalization $shared --methods MLP-History GRU-Late GRU-Early --seeds 42 --jobs 3
foreach ($s in "sim","adaptive","recovery","family") {
    if ($s -ne "sim") { uv run --no-sync python $base prepare --source $s }
    uv run --no-sync python $base fit-check --source $s --normalization $shared
    uv run --no-sync python $base train --source $s --experiment shared --normalization $shared --seeds 42 43 44 --jobs 5
}
uv run --no-sync python $base replay --source pilot --experiment main --seeds 42
uv run --no-sync python "$e/fv04_evaluate.py" --experiment main --source sim --seeds 42 43 44 45 46 --variants best budget last
```

训练器本身会再起新进程调用 `fv04_train.py` 的重载入口，`replay` 是等效的单独复验命令。公开集其他组按 [evaluations.csv](tables/evaluations.csv) 的路径和实跑变体取对应的 `--experiment`、`--source`、`--methods`、`--seeds`。输入干预用 `fv04_interventions.py` 的 `--experiment`、`--source` 和 `--kinds` 选择，[干预表](tables/interventions.csv)保留原分母。

本次封存已在固定代码上按 `fv04_locked.py freeze`、登记提交、`fv04_locked.py evaluate --jobs 4`、`fv04_locked.py verify` 执行。只开一次。复核已有输出用下面的只读核验与重算报表，不重新冻结原批次。[封存定义](DECISIONS.md)列明 111 份登记及配对统计。

## 无电机接管与实录

```powershell
uv run --no-sync python "$e/fv04_recordings.py" --check-pilot "$desk" --output "$out/identity-v5.json"
uv run --no-sync python "$e/fv04_owner.py" --experiment shared --output "$out/owner_v3" --methods MLP-Summary MLP-History GRU-Late GRU-Early MLP-Current fixed_ip adaptive_ip
uv run --no-sync python "$e/fv04_owner.py" --experiment main --output "$out/ages_v1_recheck" --sweep-ages --cases normal --methods MLP-History MLP-Summary GRU-Late GRU-Early
uv run --no-sync python "$e/fv04_owner.py" --experiment shared --output "$out/ages_v3" --sweep-ages --cases normal --methods MLP-History MLP-Summary GRU-Late GRU-Early
uv run --no-sync python "$e/fv04_host.py" --output "$out/host-v1" --repeat 3
uv run --no-sync python $base prepare --source archive --recordings "$desk"
uv run --no-sync python $base train --source archive --experiment shared --normalization $shared --seeds 42 43 44 --jobs 4
uv run --no-sync python "$e/fv04_workspace.py" tune
uv run --no-sync python $base prepare --source workspace
uv run --no-sync python $base train --source workspace --experiment shared --normalization $shared --seeds 42 43 44 --jobs 4
uv run --no-sync python "$e/fv04_workspace.py" compare
foreach ($s in "archive","sim","workspace") {
    uv run --no-sync python $base train --source $s --experiment relative --normalization $relative --seeds 42 43 44 --jobs 4
    uv run --no-sync python "$e/fv04_mock_matrix.py" --source $s --jobs 3
}
uv run --no-sync python "$e/fv04_factorial.py" --jobs 4
uv run --no-sync python "$e/fv04_factorial.py" --archive --jobs 4
uv run --no-sync python "$e/fv04_factorial.py" --relative --jobs 4
uv run --no-sync python "$e/fv04_cross_recording.py" --desktop "$desk" --output "$out/cross"
uv run --no-sync python "$e/fv04_startup_sweep.py" --desktop "$desk" --out "$out/start-bench"
uv run --no-sync python "$e/fv04_startup_sweep.py" --monitor-tail --desktop "$desk" --out "$out/start-watch"
uv run --no-sync python "$e/fv04_startup_sweep.py" --monitor-tail --desktop "$desk" --out "$out/start-final"
```

三次启动比较分别用 [9431bf2b](https://github.com/tangLXO/lerobot-force-vla/tree/9431bf2bdf8d0adb1445cbb4ccc70128e36bd91f)、[646be461](https://github.com/tangLXO/lerobot-force-vla/tree/646be461155f34578b500ed300e84d006275019f)、[5e09a5cd](https://github.com/tangLXO/lerobot-force-vla/tree/5e09a5cd3b1fccd73ab2c9f375d16bac565d361b)。[动作矩阵](tables/matrix.csv)按 file_set 分开原版的 480 次与 v2 的 720 次，原版矩阵使用 [f50832ef](https://github.com/tangLXO/lerobot-force-vla/tree/f50832efe8c20f6734fe7204a70357a741a14edd)，修订采用 [faa409a7](https://github.com/tangLXO/lerobot-force-vla/tree/faa409a7c59004c9ed7a5d8d86d8e10deaa0e603) 之后的识别逻辑。使用今天的代码重新运行无法重造旧缺陷。原始实录按本机已有的演示和清单只读访问，入口见[采集与切分](next/README.md)。

## 读回时钟、含接近的仿真与压力测试

前后两版分别在 [87370d1e](https://github.com/tangLXO/lerobot-force-vla/tree/87370d1e29556ba7f9d6ad88d669b8bb7f6c28e1)、[e523b407](https://github.com/tangLXO/lerobot-force-vla/tree/e523b4077063c8756ca731282ecdd8c05186e7aa) 固定训练引擎。原版的根目录为 `$out`，组名 `relative`，种子 42、43、44，4 个作业。以下给出修订版的根目录和完整种子。两个来源可开独立训练进程，开发评估和重载都会在训练器内执行。

```powershell
$aligned = "$out/aligned_clock"
uv run --no-sync python "$e/fv04_fast.py" tune --root "$aligned"
uv run --no-sync python "$e/fv04_fast.py" prepare --root "$aligned"
foreach ($s in "open_fixed","open_adaptive") {
    uv run --no-sync python $base fit-check --root "$aligned" --source $s --normalization $relative
    uv run --no-sync python $base train --root "$aligned" --source $s --experiment aligned --normalization $relative --seeds 42 43 44 45 46 --jobs 5
}
foreach ($mode in "legacy","ages","feedback_ages","check","extra") {
    uv run --no-sync python "$e/fv04_fast_eval.py" $mode --jobs 3
}
uv run --no-sync python "$e/fv04_boundary_study.py"
uv run --no-sync python "$e/fv04_stress.py"
uv run --no-sync python "$e/fv04_age_probe.py" --out "$out/age_actual"
uv run --no-sync python "$e/fv04_open_host.py" --desktop "$desk"
```

`legacy` 读取上一版设置和整定结果，`check` 在修订时钟上同时评价两批权重，`extra` 只补修订版种子 45、46。两个年龄实验各用 2 个作业，单独在固定重置后变更年龄的组为 `feedback_ages`。结束时验证各策略的原生数组、观测前缀、成功动作、权重和计分。两种强扰动都是假设表面位移，未用于训练。实时时钟比较使用单进程串行执行，结果保留机器调度波动。

## 2/25 示范配对、接近和现场前复演

下列为本轮用过的离线命令，登记见 [慢响应追加检验](TRANSFER_CHECK.json)。先以 [3335749d](https://github.com/tangLXO/lerobot-force-vla/tree/3335749da923a5d3a1ae1231c3ce4efe66fa359e) 准备和训练 `open_b`，沿用前两组权重开发规则。[345806f3](https://github.com/tangLXO/lerobot-force-vla/tree/345806f3ef6c2f7c596b3466946a5684f17df5ca) 写定配置，[fce37715](https://github.com/tangLXO/lerobot-force-vla/tree/fce37715be7bc606f8d3683847410954487a08db) 提交登记后执行 `check`、`stress` 和 `followup`。按既有材料核验时不要再次冻结或覆盖。重载命令会验证准入哈希。

```powershell
uv run --no-sync python "$e/fv04_fast.py" prepare-b --root "$aligned"
uv run --no-sync python $base fit-check --root "$aligned" --source open_b --normalization $relative
uv run --no-sync python $base train --root "$aligned" --experiment aligned --source open_b --seeds 42 43 44 45 46 --jobs 5 --normalization $relative
foreach ($mode in "check","stress","followup") {
    uv run --no-sync python "$e/fv04_transfer_check.py" $mode --root "$out" --jobs 3
}
uv run --no-sync python "$e/fv04_open_host.py" --desktop "$desk" --b
foreach ($v in "normal","between") {
    uv run --no-sync python "$e/fv04_host_latency.py" $v --desktop "$desk"
}
uv run --no-sync python "$e/fv04_bottles_entry.py" schedule-fake --desktop "$desk" --out "$out/bottles/schedule-01"
uv run --no-sync python "$e/fv04_response.py" --root "$out" --out "$out/bottles/response-dev" --jobs 5
uv run --no-sync python "$e/fv04_response_guard.py" --root "$out" --out "$out/bottles/response-guard-v2" --jobs 6
```

`response` 依赖两瓶单独标定的本机输出。已有结果用下节复核。[3974045e](https://github.com/tangLXO/lerobot-force-vla/tree/3974045e837bc5ec669dfa54fbe67c1e07fc2c42) 固定窄域检查，[175eb3b9](https://github.com/tangLXO/lerobot-force-vla/tree/175eb3b9b0f4b1c7ca3121e8f1937006419c5954) 和 [111ec811](https://github.com/tangLXO/lerobot-force-vla/tree/111ec8111b3111df03c4647de9446ea00e10b07d) 增加较快响应与网格检查。首次联合表写出时遇到 NumPy 标量序列化问题，[97c03df3](https://github.com/tangLXO/lerobot-force-vla/tree/97c03df36746e0ac9541bf2b1d813ebda439222a) 修复并重做。按 `complete.json` 核验第二次结果，第一轮失败保留在本地 `response-guard`。`schedule-01` 为早期 3/5 N 无电机表。正式 2/3 N 四方法程序按下列历史目录和版本另作审核。相同程序回执与原始版本的关联见 [verification.json](pair/verification.json)。

```powershell
$f = "$out/bottles/frozen-cycle-05"
uv run --no-sync python "$e/fv04_attended.py" prepare --desktop "$desk" --frozen "$f" --mock-workers 4
uv run --no-sync python "$e/fv04_attended.py" returns --desktop "$desk" --frozen "$f"
uv run --no-sync python "$e/fv04_attended.py" supplement --desktop "$desk" --frozen "$f" --station V10
uv run --no-sync python "$e/fv04_attended.py" check --desktop "$desk" --frozen "$f"
uv run --no-sync python "$e/fv04_cycle_entry.py" check-prior --desktop "$desk" --frozen "$f" --site "$out/bottles/fixed-A-02"
```

`supplement` 只用于初次无电机窗口不完整的行，上例列出 V10。原第 05 版还有 V42、43、46、47，初次缺口分别在 10–14 ms，所有首次记录仍进报表。此命令不处理任何真机停机。前两版未启用多进程。旧的人工卸载窗口仅 `prepare`，没有定位动作。`frozen-return-01` 开始另做六组回位。

D 批承托示范的程序版本为 [9e7abd4c](https://github.com/tangLXO/lerobot-force-vla/tree/9e7abd4c72cd5d468b4d41e4434e149523560e72)。`fv04_teacher_station.py prepare --desktop "$desk"` 在该版本只检查 4 份不同控制配置和 6 组回位，结果位于 `teacher25/frozen`。D 批不用 V 对照作训练标签。具体角色见 [D 批预案](next/TEACHER.md)。仅在授权、记录和独立观察均完整时才能从静臂记录单独提取样本。


## 固定姿态真机的版本与分母

保留早期授权窗口、人工卸载旧批、当前批的每一个被占用的行和未发电机命令的接入。这里只列相对 `outputs/fv04/bottles/` 的本地位置。路径只用于审计，不能恢复已用过的现场授权。

| 记录 | 实际执行版本 | 对应文件夹 | 对照里的处理 |
|---|---|---|---|
| 人工卸载旧批 | [7b02a2b9](https://github.com/tangLXO/lerobot-force-vla/tree/7b02a2b9d3ccefb0d93a9513405413ae867da172) | `onsite-23`、`onsite-23-reopen` | 前者未开始，后者 V01–04 单列 |
| B V01 | [a90b41cf](https://github.com/tangLXO/lerobot-force-vla/tree/a90b41cf503161e99110d76d3c3518078ddfd154) | `onsite-return-01` | 独立按键回位 |
| B V02 | [d75cfbd0](https://github.com/tangLXO/lerobot-force-vla/tree/d75cfbd0b1c8b2d52be349a6a5679bab826a6ecd) | `fixed-B` | 回位后 364 对，未过 380 对 |
| B V03、04、13、14 | [6d889025](https://github.com/tangLXO/lerobot-force-vla/tree/6d8890253cd142e0f5e37f5fecff478f1a306cd1) | `fixed-B-02` | V14 最末拍读回超时，未回位 |
| B V15 前两次只读 | [4ab3be16](https://github.com/tangLXO/lerobot-force-vla/tree/4ab3be16dc60d515f358be1608bd4003ab0078cb) | `fixed-B-03-recheck-only`、`fixed-B-03` | 各 603 对，在开位检查时被拒绝，无动作 |
| B 其余 18 次 | [cef6132c](https://github.com/tangLXO/lerobot-force-vla/tree/cef6132c2d7bf36eaa765a7e996c50314339a1d4) | `fixed-B-04` | 人工复位后 V15 初始角单列 |
| A V05 前只读 | [cef6132c](https://github.com/tangLXO/lerobot-force-vla/tree/cef6132c2d7bf36eaa765a7e996c50314339a1d4) | `fixed-A` | 603 对，换瓶后开角不符，无动作 |
| A 换瓶首抓起 | [01c12cc4](https://github.com/tangLXO/lerobot-force-vla/tree/01c12cc496ab405fd59e75c976bc4194052bfe0b) | `fixed-A-02` | V05 初始角单列 |

启用连续循环后，每次定位仍与持力分开，两次操作各有前后只读。单独授权启动和中断后新授权各自留在本机。实际执行入口为 `fv04_cycle_entry.py supervise`，不提供自动恢复命令。对照版本、冻结顺序、力值、权重、配置和停止条件均留在各版 `lock.json` 和本地只读证据链。

## 从原件验算

下列命令只读已经产生的试验材料，输出写到新目录。使用已挂载的同一输出树时，跳过上方训练与评价，直接运行本节。03 未启动单独用 `fv04_station_audit.py` 验证，不能通过常规完整记录检查。现场使用的只读采样脚本及其哈希、现场许可、原始配置和全部状态包留在本机。物理命令不会包含在复现脚本中，任何实物接入需新的现场范围。

```powershell
$check = Join-Path "$out" ("audit-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
uv run --no-sync python "$e/fv04_station_study.py" --desktop "$desk" --out "$check/station"
uv run --no-sync python "$e/fv04_report.py" --out "$check/tables" --local "$check/large"
& "$out/plots-env/Scripts/python.exe" "$e/fv04_figures.py" --tables "$check/tables" --out "$check/figures"
uv run --no-sync python "$e/fv04_regrasp_report.py" --root "$out" --out "$check/pair" --site "$out/bottles/onsite-return-01"
uv run --no-sync python "$e/fv04_action_queries.py" --root "$out" --tables "$check/pair" --out "$check/queries"
& "$out/plots-env/Scripts/python.exe" "$e/fv04_field_figures.py" --root "$out" --tables "$check/pair" --out "$check/figures"
```

图表单独环境用 Matplotlib 3.10.9、Pandas 2.3.3 和 NumPy 2.2.6，字体优先 Microsoft YaHei。首批回环用 `fv04_loopback.py --out <新文件> --repeat 4`，各块依次为新、旧、旧、新，旧组另加 `--legacy-imports`。只连接本机回环测试夹具。

[证据清单](tables/evidence.json)含各表 SHA-256，文本按 LF 规范化，二进制文件按字节核验。重算时分析提交和路径可能不同，部分容器还含创建版本等元数据。优先对照原始流、表格、数组和指纹。原始录像、大轨迹、权重与现场私有配置禁止提交。

## D 批版本、实际运行和本机复核

本机工作树相对路径仍为 `outputs/fv04`。所有以下步骤只读取本地材料、拟合参数或使用内存假设备。真机历史在此只给已运行的入口和回执目录。**没有恢复动作的命令。** 操作者已经暂停，原批次保留 STOP 和更正，不能以新目录、重命名或移除标记重启。

| 活动 | 实际运行的代码 | 本机原件或提交的表 |
|---|---|---|
| 固定示范律，A 训练至 D14 | [9e7abd4c](https://github.com/tangLXO/lerobot-force-vla/tree/9e7abd4c72cd5d468b4d41e4434e149523560e72) | `teacher25/train-A`，含 D14 启动失败 |
| 子进程导入隔离，D16、换 B 首次只读 | [b95261e3](https://github.com/tangLXO/lerobot-force-vla/tree/b95261e392967bc14f88109aeccb41b9236a7fa6) | `teacher25r/train-A`，另有 `d14-fast.jsonl` 和[四次首样本](teacher/spot/startup_loopback.csv) |
| B 训练、独立重摆 A、B 开发至 D20 | [6ed8ad64](https://github.com/tangLXO/lerobot-force-vla/tree/6ed8ad64ec0de4110b541478aab84566d2654c98) | `teacher25b/train-B`、`teacher25b/dev-A`、`teacher25b/dev-B`，[B 摆位预测先于开发接入](https://github.com/tangLXO/lerobot-force-vla/tree/a892db3de1863a7cf2a88d63418fd505afa6b218) |
| D21 只读拒绝、纠正状态 | [848704a2](https://github.com/tangLXO/lerobot-force-vla/tree/848704a27bd5a3e98d245f64b22d79da48b17ca5) | `teacher25c/dev-B/D21/open-passive.json` 与同批更正指纹，[核对结果](teacher/dossier/post_stop.csv) |
| 原始编码、提前固定的拟合与动作查询 | [a3eb49b7](https://github.com/tangLXO/lerobot-force-vla/tree/a3eb49b7bedc355368bb0a3223c5e25198137cb6)、[4c975797](https://github.com/tangLXO/lerobot-force-vla/tree/4c975797e1f9d64b708b700d5ba2ca68cf385997)、[d6ab4dd3](https://github.com/tangLXO/lerobot-force-vla/tree/d6ab4dd3e41c694f182330f0c63c8a9cde8c0ddc) | `training-ledger`、`teacher-blind`、`blind-query` |
| 固定 100 轮输入消融 | [dddabf65](https://github.com/tangLXO/lerobot-force-vla/tree/dddabf65552cde71def939e71dff1b95549fc90a) | `teacher-mlp-ablation`、`teacher-mlp-results`，[早期临时结论](teacher/early/means.csv) |
| 全量主训练、重载与 D20 计分 | [2caeb67e](https://github.com/tangLXO/lerobot-force-vla/tree/2caeb67e8e4c8ffe968ec9a2adfca91715f0df08) | `teacher-through-D20`、`part-teacher-review`、`real-fits`、`law-D20` |
| 原件重建、加入开发查询与新权重 Owner | [6fe6eede](https://github.com/tangLXO/lerobot-force-vla/tree/6fe6eede952e5ace8847454306818c2c99aa6542) | `teacher-through-D20-rebuilt`、`d-mlp-all`、`d-owner` |
| 计分重算、只读查看器、中断提示 | [94390ba0](https://github.com/tangLXO/lerobot-force-vla/tree/94390ba0ece59e971529171cd8bfb51995529279)、[23858947](https://github.com/tangLXO/lerobot-force-vla/tree/23858947d21a71a30f269e2be22356923ba34085)、[d619c287](https://github.com/tangLXO/lerobot-force-vla/tree/d619c28777e4795ae24cab203207e3c5e6e26eec) | `dossier-v2`、`实测力复核_69条曲线.html`、[提示复算](teacher/dossier/interruption_panel.json) |
| 交叉示范选择、选模与复核 | [7987317f](https://github.com/tangLXO/lerobot-force-vla/tree/7987317f5a7c4511479d6fd8c3d8637dc11a0474)、[28da98fc](https://github.com/tangLXO/lerobot-force-vla/tree/28da98fcb4c7c70d7645757378b04aa89a696cb0) | `cross-D`、`cross-D-review`，[原始角色](teacher/split/splits.csv) |
| 全量输入消融的延长和复核 | [039d6dba](https://github.com/tangLXO/lerobot-force-vla/tree/039d6dba11e571d18d7997accac56a511a270a60)、[a12cb6f5](https://github.com/tangLXO/lerobot-force-vla/tree/a12cb6f5777f89aaa3022e2027adf623ad4bfd25) | `teacher-through-D20/diff_actual`、`diff_balanced`、`d-extra-review` |
| 相同更新量、反例 | [c2a0fe78](https://github.com/tangLXO/lerobot-force-vla/tree/c2a0fe78aab5123e33fd4e51a69a2f38d80c6bdf)、[12d0ddac](https://github.com/tangLXO/lerobot-force-vla/tree/12d0ddac3eff7e5a5912823066ba36a8583de3a9) | `same-steps`、`same-steps-review`、`cross-spot` |
| 派生材料导出、结果 B | [8d2bc844](https://github.com/tangLXO/lerobot-force-vla/tree/8d2bc844cc7fd5261a9d9e8c269c2cb09cdcae22)、[3cc10ea9](https://github.com/tangLXO/lerobot-force-vla/tree/3cc10ea9caa7846e40a472d8bd7c236d14a96162/research/tasks/FV-04-TRAIN-EVAL/teacher) | [文件指纹和三批绘图提交](teacher/index.json)，含 121 份文件的 SHA-256 和查看器本机指纹 |

### 直接核验，不重复训练

第一条只读已提交的表，标准库即可运行。余下命令使用已归档的设备回执、权重和本机输出。`$check` 必须是新的目录。D 批原始根由阶段和站号定位，`D21`、`D22` 不在训练缓存，首个版本与更正后版本的 `attempts.csv`、`x.npy`、`y.npy`、`labels.csv`、`coverage.csv` 五项逐字节相同。特征指纹 `58cb409e6f80867e00efd04d895c08cb916f79b918994a4a42cb5f1cbe1293cb`。`--through-d20` 在本版明确表示只重建这一份已核对的快照。

```powershell
uv run --no-sync python "$e/fv04_d_bundle.py" --verify
$check = Join-Path "$out" ("d-check-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
$table = "$out/reconcile-v2/pair2"
$d = "$out/teacher-through-D20"
uv run --no-sync python "$e/fv04_static_data.py" --through-d20 --root "$out" --out "$check/rebuilt"
uv run --no-sync python "$e/fv04_teacher_results.py" --root "$out" --data "$d" --table "$table/fixed_position_attempts.csv" --out "$check/field"
uv run --no-sync python "$e/fv04_real_training.py" --root "$out" --data "$d" --tables "$table" --out "$check/fits"
uv run --no-sync python "$e/fv04_ip_diagnosis.py" --through-d20 --root "$out" --tables "$table" --out "$check/law"
uv run --no-sync python "$e/fv04_dossier.py" --root "$out" --out "$check/dossier"
uv run --no-sync python "$e/fv04_real_owner.py" --root "$out" --data "$d" --out "$check/memory-backend"
uv run --no-sync python "$e/fv04_physical_view.py" --root "$out" --table "$table/fixed_position_attempts.csv" --teacher "$d/attempts.csv" --out "$check/view.html"
uv run --no-sync python "$e/fv04_crossed_review.py" --data "$d" --dest "$out/cross-D" --out "$check/cross"
uv run --no-sync python "$e/fv04_diff_review.py" --root "$out" --out "$check/extra"
uv run --no-sync python "$e/fv04_same_steps.py" review --root "$out" --out "$out/same-steps" --dest "$check/steps"
uv run --no-sync python "$e/fv04_spot_check.py" --root "$out" --out "$check/spot"
foreach ($v in "real_figures","d_figures","cross_figures") {
    & "$out/plots-env/Scripts/python.exe" "$e/fv04_$v.py" --root "$out" --out "$check/figures"
}
```

当时的两次失败验算也保留。最初的 `dossier` 假定每帧都返回七轴，原件实际为首尾各一次七轴和中间只读夹角，故该次校验中止。`dossier-v2` 逐种帧核实身份与禁能状态。交叉划分第一版把台账的 `instance` 写成了动作表的 `slot`，准备阶段就拒绝。修订后双表逐抓核对，全部划分通过再开始拟合。没有因为验算失败而执行补抓。

### 从头拟合时用过的命令

以下是各个已固定版本上的运行参数。请在另一个本机输出树中复现，保留来源材料的相对位置。`$D` 指新快照根，`$out` 指其上一级。仅复查既有结果用上一节。新运行的提交号、计时和容器指纹会变。交叉与延长训练的历史复核器会核对注册提交与父权重，不能用随后的新版本重训结果冒充原版。后来的 [Git 环境修复](https://github.com/tangLXO/lerobot-force-vla/tree/b927e32ab9a0fdd795ab3ca7ca50a7c34c06c7c8)也会更改引擎文件指纹。恢复旧断点时，按每行实际训练版本和原引擎复核，不能跳过版本比较。

```powershell
$d = "$out/teacher-through-D20"
$table = "$out/reconcile-v2/pair2"
$common = @("--root",$d,"--source","supported_teacher_25","--normalization",$relative)
uv run --no-sync python "$e/fv04_real_audit.py" --root "$out" --out "$out/training-ledger"
uv run --no-sync python "$e/fv04_blind_train.py" fit --root "$out" --dest "$out/teacher-blind"
uv run --no-sync python "$e/fv04_blind_review.py" --root "$out" --tables "$table" --dest "$out/teacher-blind" --out "$out/blind-query"
uv run --no-sync python "$e/fv04_matched_inputs.py" fit --root "$out" --base "$out/teacher-mlp-ablation"
uv run --no-sync python "$e/fv04_matched_inputs.py" review --root "$out" --tables "$table" --base "$out/teacher-mlp-ablation" --out "$out/teacher-mlp-results"
uv run --no-sync python "$e/fv04_static_data.py" --through-d20 --root "$out" --out "$d"
uv run --no-sync python $base fit-check @common
uv run --no-sync python $base train @common --experiment actual --jobs 5 --seeds 42
uv run --no-sync python $base train @common --experiment actual --jobs 5 --seeds 43 44 45 46
uv run --no-sync python $base train @common --experiment balanced --sampling balanced --jobs 4 --seeds 42 43 44 45 46
uv run --no-sync python "$e/fv04_blind_train.py" compare --root "$d" --dest "$out/teacher-blind"
uv run --no-sync python "$e/fv04_matched_inputs.py" review --dev --root "$out" --tables "$table" --base "$out/teacher-mlp-ablation" --out "$out/d-mlp-all"
uv run --no-sync python "$e/fv04_real_training.py" --root "$out" --data "$d" --tables "$table" --out "$out/real-fits"
uv run --no-sync python "$e/fv04_teacher_results.py" --root "$out" --data "$d" --table "$table/fixed_position_attempts.csv" --out "$out/part-teacher-review"
uv run --no-sync python "$e/fv04_real_owner.py" --root "$out" --data "$d" --out "$out/d-owner"
```

[交叉检验](next/REAL_CROSS.md)的准备、训练与重载分别调用进程。准备器会从主缓存按整抓建立七个划分并逐值核对。验证程序不允许把留出组合交给选模。模型的三个快照均保存在 `cross-D/models/<划分>/<模型>_s<种子>`。追加三种力差输入消融另放在主数据根的两个独立实验名下。[相同更新量](next/STEPS.md)从已有权重分叉，快照存入 `same-steps/models`，不覆盖旧记录。

```powershell
$ctx = @("--data",$d,"--dest","$out/cross-D")
uv run --no-sync python "$e/fv04_crossed.py" prepare @ctx
uv run --no-sync python "$e/fv04_crossed.py" train @ctx --jobs 4 --seeds 42
uv run --no-sync python "$e/fv04_crossed.py" reload @ctx --jobs 4 --seeds 42
uv run --no-sync python "$e/fv04_crossed.py" train @ctx --jobs 4 --seeds 43 44 45 46
uv run --no-sync python "$e/fv04_crossed.py" reload @ctx --jobs 4 --seeds 43 44 45 46
uv run --no-sync python "$e/fv04_crossed_review.py" @ctx --out "$out/cross-D-review"
$extra = @("--methods","MLP-Delta","MLP-NoDiff","MLP-HistoryNoDiff","--seeds",42,43,44,45,46,"--jobs",4)
uv run --no-sync python $base train @common @extra --experiment diff_actual --sampling shuffle
uv run --no-sync python $base train @common @extra --experiment diff_balanced --sampling balanced
uv run --no-sync python "$e/fv04_diff_review.py" --root "$out" --out "$out/d-extra-review"
$opts = @("--root",$out,"--out","$out/same-steps")
uv run --no-sync python "$e/fv04_same_steps.py" train @opts --seeds 42 --jobs 4
uv run --no-sync python "$e/fv04_same_steps.py" train @opts --seeds 43 44 45 46 --jobs 4
uv run --no-sync python "$e/fv04_same_steps.py" review @opts --dest "$out/same-steps-review"
uv run --no-sync python "$e/fv04_spot_check.py" --root "$out" --out "$out/cross-spot"
```

### 工作量口径

| 拟合组 | 完整训练 | 优化更新 | 三个快照的逐值重载 |
|---|---:|---:|---:|
| 历史实录和各仿真设置 | 297 | 9,176,965 | 891 |
| 新实录五方法两种采样 | 50 | 142,460 | 150 |
| 全量输入消融两种采样 | 30 | 72,760 | 90 |
| 交叉选择 D 示范 | 210 | 277,550 | 630 |
| **合计** | **587** | **9,669,735** | **1,761** |

另有 105 条续训轨迹，实际追加 105,000 次更新。15 条同参数复放用了 25,500 步，不加进从头拟合数。此组共新增 240 个快照，复查 360 个比较点时包含父快照和重复点。更早的 5 条盲训练 8,500 步、其余 27 条固定预算诊断 45,900 步均已在后续 100 轮点做复现，不重复算作独立支持。短批拟合检查也另列。所有这些数量均与独立物体、抓次及确认性试验分开。

## 交付前独立复核

[验算清单](teacher/replication.json)以 [3cc10ea9](https://github.com/tangLXO/lerobot-force-vla/tree/3cc10ea9caa7846e40a472d8bd7c236d14a96162) 重新从本机原件生成 96 个文件。70 张 CSV、9 张图、2 个训练数组、3 份 JSON 和曲线 HTML 共 85 个文件逐字节相同。其余 11 份元数据只有运行提交和由此改变的链接指纹，逐项检查了引用的文件。此处没有重新执行实物运动。原目录为 `outputs/fv04/d-check-3cc10ea9`。前面无电机 Owner 的 90 例使用原报告版本，单独核验。

[统一核验入口](../../../examples/force_student/fv04_verify.py)不带参数时只校验 Git 中的派生表，在保留原件的本机加 `--local` 可同时检查 18 个未发布的大表、48 份 V 和 22 份 D 回执及其原生流、停后两次只读、所有完整拟合与追加快照的文件哈希。不会加载模型或启动采集。已有权重文件的摘要校验和实验产生时的数值重载是两种检查。原始 V、D 控制记录没有上传。

```powershell
uv run --no-sync python "$e/fv04_verify.py"
uv run --no-sync python "$e/fv04_verify.py" --local "$out"
uv run --no-sync python "$e/fv04_readout.py" --viewer "$out/实测力复核_69条曲线.html" --out "$out/Force-VLA_04_实验报告_重建.html"
```

[文件指纹及回归记录](verification.json)含本机报告和阅读器 SHA-256。报告来自 [352eaaff](https://github.com/tangLXO/lerobot-force-vla/tree/352eaafff0497cff51c0abc74a96654c51212072)。直接打开 `outputs/fv04/Force-VLA_04_实验报告.html` 可按章节浏览或打印。曲线页有 V 的 48 条和 D 的 21 条，共 83,032 对用于展示的原生双指力，包含接触前 10 ms，10,264 次成功反馈。D14 没有力窗，D21 只读，D22 未执行。每条力曲线与实际角度及发送参考使用各自的时间戳。离线浏览器检查了 69 次选择、筛选、时间轴、D20 截断、五个报告页签和图表放大。隔离浏览器有临时缓存和网络服务警告，离线页面 DOM 与本地图像检查通过。

### 软件回归

- 范围为 `tests/force_control`、`tests/force_rl`、`tests/sensors` 和 `tests/datasets`、`tests/robots` 下的 `test_sensor*.py`。使用桌面环境的 Python、测试依赖及已有的本地离线夹具。未运行全仓库所有模块。合并复验记录于 `regression_combined_clean.log`，4,604 项中 4,601 通过、3 跳过、0 失败。跳过的 Tk 窗口项在隔离复验中通过。剩余两项是 CUDA 不可用和 Windows 文件符号链接权限不足。各轮重复检查不累加。
- 初始合并测试 18 项版本查询失败。复现到视频数据集恢复时，依赖库退出临时环境后，Python 映射仍有值为空的 Git 变量，Windows 继承环境已缺失该项。相同进程里直接调用 Git 返回 128，显式传递原环境返回 0。版本核验现在传入完整映射，未改 Git 配置或跳过任何版本核对。按数据集恢复、原 18 项、环境回归测试的顺序共 20 项通过。
- 排查时，临时诊断入口缺少主进程判断，Windows 子进程重复创建同名日志导致一次 11 项失败。失败日志保留。标准入口先复验两个模块 65 项通过，修正诊断入口后再从头跑上面的合并范围，保留 Windows spawn 测试。临时夹具以哈希核对，退出后仅移除当前复验放入且未变更的副本。
- 复核时不自动安装依赖。具备本机离线测试夹具的同一工作树可按下列范围运行。未上传的参数、旧数据或模型缺失时不能把失败计作通过。

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:WANDB_MODE = "disabled"
$env:QT_QPA_PLATFORM = "offscreen"
$env:MPLBACKEND = "Agg"
$env:LEROBOT_TEST_DEVICE = "cpu"
$pythonRoot = (uv run --no-sync python -c "import sys;print(sys.base_prefix)")
$env:TK_LIBRARY = "$pythonRoot/tcl/tk8.6"
$env:TCL_LIBRARY = "$pythonRoot/tcl/tcl8.6"
$tests = @(Get-ChildItem tests/datasets,tests/robots -Recurse -Filter "test_sensor*.py" | Select-Object -ExpandProperty FullName)
uv run --no-sync python -m pytest tests/force_control tests/force_rl tests/sensors @tests -q -rs --disable-warnings --tb=short
uv run --no-sync python -m pytest tests/force_control/test_b601_tuner.py::test_startup_receipt_updates_separate_timing_bar_without_replacing_request_values -q -rs
```

### 最终检查

[8ce12bae](https://github.com/tangLXO/lerobot-force-vla/tree/8ce12bae42187f2e819722a48b3637829d8bc541) 的统一复核覆盖早期 110 份派生表、V 对照 80 份表、动作查询 4 份表和 D 批索引中的 121 个文件。核对本机 48 份 V、22 份 D 执行回执与各自的流、1,761 个主快照、240 个续训与重放快照，文件哈希一致。[021d8067](https://github.com/tangLXO/lerobot-force-vla/tree/021d8067d12e85bfb2d74f6d95e8c2345c2cc7f8) 仅格式化本分支涉及的运行时、后端和两份测试，四个文件的抽象语法树逐一比较相同。完成后 FV04 专项、Owner、后端和相关运行时测试共 478 项通过，与合并范围重叠。相对基线 `514e1ba8` 的 132 个 Python 文件全部通过 Ruff 与格式检查。
