# 如何复核这次补充实验

分支 `codex/fv04-train-eval`，起点 `b8c0b1563de745afd8895e9b2ad041b46a3e07a5`，原文件和原分数均保留。2026-12-16 本地主机，仅软件仿真。无硬件读取、无训练、无设备部署。复核发布的表和图不需要任何设备、模型或实录。重做仿真才需要本机已有输入。所有命令从本分支仓库根执行。

## 计算账本

| 执行批次 | 实际运行提交 | 场景与次数 | 本机用时与证据 |
|---|---|---|---|
| 权重和原 96 | [2eb4cfd9](https://github.com/tangLXO/lerobot-force-vla/tree/2eb4cfd9c01120dc61df2a0a67d2dcc88a1f62dd) | 13 组旧结果直接复用，另对两份种子 42 各作 96 次逐点复现。15 份 D 权重新增 1,440 窗 | 7 进程，14.4 s。[指纹和复现差](receipts/original_index.json) |
| 新主批和三个对照 | [1068c68d](https://github.com/tangLXO/lerobot-force-vla/tree/1068c68d405e15ae8ffcf8f9d281cd20764e2705) | 主批 23,040 × 28，实录尺度 1,296 × 28，原五秒评分新条件 720 × 28。原 96 另作读回年龄敏感性，每份策略只改动并重算 74 条 | 8 进程，517.4 s。[协议](receipts/expanded_protocol.json) · [448 份回执](receipts/expanded_index.json) · [条件](receipts/expanded_layout.parquet) |
| 软接触配对复验 | [4b2cac60](https://github.com/tangLXO/lerobot-force-vla/tree/4b2cac60942a99f089ae7a120a752ea7b7d3ba66) | 24 组 × 6 起点 × 2 速度 × 2 目标 × 2 时钟 × 5 事件 × 28 = 161,280 窗 | 4 进程，247.2 s。[回执](receipts/servo_index.json) · [底参](receipts/servo_layout.parquet) |
| 单拍分支 | [9471a499](https://github.com/tangLXO/lerobot-force-vla/tree/9471a4992dc32673270a3a29e36ab298dfff696d) 及 [3dff2e6a](https://github.com/tangLXO/lerobot-force-vla/tree/3dff2e6a5073ba1bc9c1898d7fa3e87f7005067c) | 48 组 × 96 基础情况 × 26 策略 × 19 条分支，含原样基线和未触发项 | 10 进程。首轮最后进度 759.2 s 时按序收齐 858 份，结束前共有 899 份合格文件，续跑含复核 305.4 s。[分支运行版本与全部文件指纹](receipts/branches_index.json) |
| 评分复核与导出 | [446c5854](https://github.com/tangLXO/lerobot-force-vla/tree/446c5854) 主表，[112883b0](https://github.com/tangLXO/lerobot-force-vla/tree/112883b0) 轨迹与补充审计，[3dff2e6a](https://github.com/tangLXO/lerobot-force-vla/tree/3dff2e6a) 动作表，[f9183f5c](https://github.com/tangLXO/lerobot-force-vla/tree/f9183f5c019421a573e3f76a9a048fd112857846) 边界与图 | 分组不合并抓次、不同评分族或同一噪声前缀。首个 V/D 比较沿用 42，另保留 42–46 | [归档核验](traces/audit.json) · [本地全精度表校验](tables/local.json) · [发布指纹](sha256.json) |

主批 48 个假设接触，分软硬和伺服快慢。每种组合中有 0、0.003、0.009 N·s/° 三种黏性阻尼、四次独立随机抽取。24 个额外软接触底参和反事实 Q 批另计。各批并行时间有重合，不能相加作为总历时。原 96 和模型重载时的复现不计为新证据。所有分支的神经网络优化步数均为零。

**两处运行问题已单列。** 首次制表时两份历史 CSV 对 0.05 ms 的末位表示相差约 10⁻¹⁶ ms，现统一回原整数纳秒做配对检查。原浮点列保留。Q33 的 DH 46 有一次分叉前原生读数一致性断言失败，该次无合格文件。相同参数独立诊断 13 次没有复现，缺少首次差异的数值，起因未知。续版让同一前缀仅采用一个基准提议，分叉后立即独立推断，仍逐位核对原生双指、角度、提议和提交前缀。先前通过严格检查的 899 份按 SHA 复用，另 349 份从头跑，含该故障组合。349 份重复提议的最大偏差均为零。未把不同前缀当成成功对照。续版文件名见回执中 `continuation` 所列旧文件的补集。

## 权重来自哪里

[25 份权重的完整账本](receipts/checkpoints.csv)记载路径、数据指纹、训练提交、种子、开发最佳轮次、更新数、动作偏移与尺度。所有路径相对本机 `outputs/fv04`。原仿真用 `aligned_clock/aligned/open_b`，D 用 `teacher-through-D20/actual/supported_teacher_25`，Delta 用同数据的 `diff_actual`。均用自然采样、开发最佳点。真实 V 候选核对归档源，D 42 同时通过原实录 Owner 的身份检查函数，未调用任何执行入口。

| 种子 42 | 轮次 | SHA-256 前 16 位 | 开放输入槽 |
|---|---:|---|---:|
| SimS | 100 | 15e52611dd6aa8d5 | 22 |
| SimH | 55 | c94d52470c587ada | 78 |
| DS | 135 | eb993a49f04c4307 | 22 |
| DH | 170 | 1fd3481e236c93dc | 78 |
| DD | 105 | 3e36c1aba0a6031f | 12 |

- 原仿真训练 216 条、32,157 拍，含 448 个欠力恢复和过力纠正标签。训练目标 1.5、3、5 N，开发 2.3、4 N 共 48 条、7,140 拍，按开发闭环选点。D 训练 14 次、2,080 拍，开发 5 次、745 拍，目标均为 2、3 N，按开发抓等权动作误差选点。没有 V 反馈进入 D。D03、D20 均未进入有效标签。合格记录缺稳定后恢复经验。
- `fv04_evaluate.checkpoint` 与逐模型账本同时锁定 SHA-256，`load_policy` 校验单位、列顺序、输入版本及正负号。仅按训练行重算 `fv04.shared_angle_scale_mask_q/3`，保持历史有效位及绝对夹角屏蔽，输入均值、标准差、输出偏移和尺度逐值一致。在每份权重的 128 个开发输入上独立验证输出层 × 尺度 + 偏移，最大差 0°。这是载入检查，不计入闭环效果。
- 每份模型用自身决策点已经到达的观测。输出为每拍闭向角增量，直接加到上次成功提交参考。I-P 2/25 和 0.5/18 分开。自适应使用掩蔽重置前激励的 `MatchedAdaptive`，标定参考 0.5874566063 N/°，激励 0.9278270544°，0.1 N，0.5–1.5 倍，200 ms。不可用时保持该组基础增益。旧 64 组增益搜索直接复用，未重整定。所有学生无任务级 I-P 回退。

## 输出列和物理假设

主批以 50 Hz 控制、400 Hz 原生观测。位置伺服为原来的一阶滞后、延迟与限速。弹性含曲率与松弛。新增接触阻尼取真实模拟角速度乘阻尼系数，在前 0.75° 压入内渐增到全值，不允许拉力。两指均值计力，两指峰另列。各方法同一模拟权限，绝对参考 −270° 到 0°、单拍不超过 60°、相对实角不超过 100°，单指硬限沿用 14.709975 N。以上只解释原仿真。高压工况下单指可超过旧 6 N 参考，最高约 8.65 N，模拟保护为零不能说明实物安全。

- 正常组从开口起步，计分起点为首次原生接触到达。后续加载事件从重置后的原生子步开始，看各自无噪模拟接触力首次达到目标的 84%、92% 或 96%。受力先前可能已跨过阈值。17.5/20 ms 过渡，低值参数为目标的 2.5%、11.5%、14%、28%、45% 或 65%。换斜率、永久表面偏移、120 ms 暂态卸载各自独立。稳后计划施扰以反馈原生时钟的 1.80 s 为准，在计分轴上约 1.82–1.84 s。两种掉力或外部 ±0.45、0.90、1.80、3.60° 位移。位移在 2.25 s 撤回，正位移减少压入。正负方向与正常组共享同一无扰前缀。详见[仿真力律](../../../../examples/force_student/fv04_disturbances.py)。
- 原 `passed` 需 1.80 s 施扰点前有连续 400 ms 达标。独立 `window_pass` 只要求全窗内存在该段，核对了原 `field_band_pass` 和现场积分器抽样。原生采样后 0.2 ms 到达，首触后 1,200 对可用读数给出 1,199 个积分间隔。支持率和带内比例除以 1,200，MAE 除以有支持的间隔数，计划 MAE 除以 1,199 且每个失去的间隔按 14.709975 N 计。末段为最后 400 ms。通过要求无保护、无低值中断、带内至少 80%、覆盖至少 95%、最大间隔不超过 10 ms。实物执行资格、授权时钟与持物需独立判断。
- `low_pair` 依原规则在首个均力低于 0.1 N 或对齐后单指非正时中断评分。保留该点。观测过冲是有效前缀内双指均值高出目标的正部最大值。原 `peak_over_N`、左右指峰、参考行程和振荡还保留中断后继续模拟的诊断段。反向数忽略绝对值不超过 0.02° 的动作。总变差为相邻有效增量之差绝对值之和。行程为已接受反馈增量绝对值之和，各自单位为度，均不含接近与重置。模拟夹角位移另见 `plant_travel_deg`。
- 首次确认用 161 个连续带内原生点。建力突降从过渡或暂态结束算重新建力，既往未稳者不叫稳后恢复。稳后紧邻的 161 点均稳定、作用段确实出带才计严格资格。从变化过渡完成、暂态结束或位移撤回起重新连续 400 ms 达标，至窗末不复发、末稳且完整才记成功。计时中位数都有相应有效数，缺失不作零。原 5 s 层另用 `fv04_bench.rollout` 和 Stage 9A 原评分，轻接触、每拍上限 2.4°、±0.35 N、200 ms、单指 12 N、2.0–2.8 s 位移，分别保留。
- [完整指标列](tables/training_seeds.csv)按阶段和训练种子。主表按阶段等权，动作分支按设计的 8 类事件逐机会汇总。差值以候选减参照为方向，分别用 48 或 24 个接触簇、5,000 次有放回重采样的 2.5% 和 97.5% 分位数。先在簇内汇总，保留配对和五次拟合，区间只刻画当前参数抽样，不刻画实物、训练过程或机理不确定性。探索分层未做多重性校正。

## 复核和重跑

公开核验只读发布目录。Windows、Python 3.12.13、NumPy 2.2.6、Pandas 2.3.3、PyArrow 25.0.0，模型重放使用 PyTorch 2.11.0+cpu，绘图使用原 plots-env 的 Matplotlib 3.10.9。共享环境下务必使此工作树源码位于导入路径首位。

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$HOME/Desktop/lerobot-force-vla/.venv"
$env:PYTHONPATH = "$PWD/src;$PWD;$PWD/examples/force_student"
$env:PYTHONUTF8 = "1"
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$f = "examples/force_student"
uv run --offline --no-sync python $f/fv04_verify_supplement.py
```

[验证器](../../../../examples/force_student/fv04_verify_supplement.py)检查发布指纹、文档路径、逐次分母、三秒积分、汇总、所有分支及重摆平衡。文本统一 LF。主表、附加检查的压缩 Parquet 用 float32 存储显示用的连续摘要，离散标记来自全精度积分，不能用四舍五入后的值重新判定。完整精度文件位于本机 `outputs/fv04/supplement` 的 main、anchor、original、age、legacy、servo 六个 Parquet，模型与大型原生数组均未上传。

**本地重跑。** 既有工作树已有输入，不需解包。另一个干净的同版本检出可在本地将 `outputs/fv04/supplement/FV04_inputs.zip` 解到根目录，先确认目标文件均不存在。包内共有 92 个文件及内部校验表，含 25 份原始最佳权重、校验回执、训练特征缓存、13 组原仿真 CSV/NPZ 和经典整定证据，不含原生真机流。原包 SHA-256 为 `64f7e726915340e772b031c6968c2256894b497f37dd3e4ba6805cad46b36ae5`。需要包外单独提供仓库和 Python 环境。已用隔离解包目录重算出完全相同的权重账本，并核验 13 组仿真存档。不要将包或真实采集数据加入 Git。

```powershell
uv run --no-sync --offline python $f/fv04_offline_bundle.py outputs/fv04/supplement/FV04_inputs.zip --verify
# 下列命令仅在要重新模拟时运行。选择未使用的输出根。
$r = "outputs/fv04/recheck_" + (Get-Date -Format "yyyyMMdd_HHmmss")
$pub = "$r/derived"
uv run --no-sync --offline python $f/fv04_panel.py "$r/original" --jobs 7
uv run --no-sync --offline python $f/fv04_supplement.py $r --jobs 8
uv run --no-sync --offline python $f/fv04_servo_pairs.py "$r/servo" --jobs 4
uv run --no-sync --offline python $f/fv04_branches.py "$r/branches" --jobs 10
uv run --no-sync --offline python $f/fv04_paired_tables.py $r "$pub/tables"
uv run --no-sync --offline python $f/fv04_phase_audit.py $r "$pub/audit"
uv run --no-sync --offline python $f/fv04_trace_review.py $r "$pub/traces" --jobs 2
uv run --no-sync --offline python $f/fv04_branch_tables.py "$r/branches" "$pub/branches"
uv run --no-sync --offline python $f/fv04_curve_view.py "$pub/traces" "$pub/viewer.html"
uv run --no-sync --offline python $f/fv04_reposition_plan.py "$pub/reposition.csv"
& "outputs/fv04/plots-env/Scripts/python.exe" "$f/fv04_supplement_figures.py" $pub "$pub/figures"
```

上述版本使用修订后的统一分叉实现，可在同提交中断后用各程序的 `--resume` 复查已保存回执再继续。历史的 `--continue-prefix` 专供 9471a499 的中断，普通重跑不传。比较时优先对照配对标识、分母、逐项物理指标、前缀校验和权重指纹。新运行版本、计时、依赖与容器可能使文件字节不同。绘图可单独对公开表重做。程序核验并不依赖任何现场服务。

本轮 49 项定向测试通过。关闭项目级自动夹具，避免加载与本任务无关的设备探测。没有运行全库、硬件基准、训练或真实控制。离线网页以隔离的本地无头浏览器打开，检查七个场景、八种方法、首尾光标和左右指显示共 56 个组合。生成图已逐张检查。

```powershell
uv run --offline --no-sync pytest --noconftest tests/force_control/test_fv04.py tests/force_control/test_fv04_fast.py tests/force_control/test_fv04_response.py tests/force_control/test_fv04_static_data.py tests/force_control/test_fv04_transfer.py tests/force_control/test_fv04_supplement.py tests/force_control/test_fv04_branches.py -q
```

分组、重复测量和实物顺序复核参考 Experimental Design 1.5.0。方法文献见 Kassis T., Agarwal V., He Y., Patel D., Brueckner A. M. (2026), [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065)，核对版本 v2。
