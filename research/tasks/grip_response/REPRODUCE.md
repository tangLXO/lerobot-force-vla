# 复核与复跑

在独立工作树根目录执行。项目环境 Python 3.12，分析用 NumPy 和 pandas，绘图需要 Matplotlib 和中文字体。Git 内只保存小表、图、索引和代码。原始文件根目录是现场主工作树下的 `outputs/grip_response_20261226`，索引的路径均相对此处。新机需从原始记录持有者取得文件才能复算。

## 只读复算

```powershell
$env:PYTHONPATH="$PWD/src;$PWD"
$env:PYTHONUTF8="1"
$raw="原始文件根目录"
$doc="research/tasks/grip_response"
$names="sp1a","sp2","sf1","sf2","sf3","sf4","bp1","bp2","bf1","bf2","bf3"
$paths=$names | ForEach-Object { Join-Path $raw $_ }
$tables=Join-Path $raw "review-new"
Import-Csv "$doc/raw_index.csv" | ForEach-Object {
    $actual=(Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $raw $_.relative_path)).Hash
    if ($actual -ne $_.sha256) { throw $_.relative_path }
}
uv run --no-sync python -m examples.grip_response.analyze @paths --out $tables
python -m examples.grip_response.plot $tables
uv run --no-sync pytest tests/force_control/test_grip_response.py tests/force_control/test_grip_response_diagnostics.py tests/force_control/test_b601_control_backend.py -q
```

- `trials.csv` 每抓一行，单位 N、度、ms，`t0` 是单调时钟 ns。由 `run`、`id` 回原目录 `stream/control.jsonl` 的 `trial`，用 `force_sequence` 回 `stream/raw_force.jsonl`。原生力峰按该抓起止间的有效原始样本求。程序入口的旧字段 `hardware_status=hardware_not_tested` 是通用验证器固定文案。设备身份看原始 manifest、mapping、IO 包和回执，不把该字段当作真机证明。
- `individual.csv` 是中间对齐曲线，仅在本机生成。每个点为不晚于该点的有效样本，均力相对决策基线，实角相对决策时角，实发目标相对上次成功提交。图放大 −100 到 +600 ms。保留真实控制和力时间，实角同时使用查询和写后反馈，写后反馈只用于物理曲线。方向以闭合为正。force 最长前持 7.5 ms、角度 30 ms。时间网格 2.5 ms 不代表实角具备该精度。
- `curves.csv`、`onset.csv` 分别为逐时点配对汇总和三档空白带敏感性。`SC/PC/SP` 表示前者减后者。三次同向越带要所有贡献抓出现新样本，允许不超过上述新鲜度的间隔。峰为观察窗内绝对幅度最大处的带符号值，80% 为达到该峰绝对幅度八成、方向相同的时间。未越带的峰只描述样本波动。末端仍越带或不可见则右删失。P 消退需最后连续至少 50 ms 在带内。
- `pairs.csv` 按真实决策拍、区组给效果和各自实耗时，`decisions.csv` 汇总新鲜可用配对数、删失、四分位、极差、同拍噪声、相同区组相对首拍的增加量。第 30 拍仅部分抓仍在窗内。loo_above 是逐一去掉一个配对区组并重算空白带后仍同向越带的次数。`balance.csv` 为干预前不平衡和回切前 S−P，`gaps.csv` 标出相邻有效原生力间隔超过 5 ms 或序号不连续的起点。
- `holdout.csv` 是逐区组诊断，`hk.csv` 给 H × K 误差、方向正确率与折间标准误。基础 K 为 1、2、3、4、5、8、10，另列 7、11、14、15、20、25、28。`history.csv` 在原七个 K 上先在区组内平均，再跨区组给 H 对照，方向取符号一致率，包括接近零的对比。MAE 为单抓增量绝对误差，另列配对效应误差。按物体、阶段和 K 分别留出完整三抓，同一折的所有历史都用同批抓取。当前输入是双指均力、实角和追踪偏差。每个正 H 等分两段，每段取平均力相对当前、实发角增量、实角增量和段首偏差，当前基线的历史维置零。动作前缀为已知首写和允许时的第二次反向增量，加入动作与状态的乘积项。去动作对照将动作及乘积置零。误差标准误只描述六个留出区组的波动，训练折重叠，不能当独立重复训练的显著性检验。

## 新的现场采集

以下记录本次编排。仅在新批次重新核实设备、限位、支撑、危险区、监护和急停后执行。设置和标定使用本地原文件，不随仓库上传。每条命令都需新输出目录。故障或未确认卸载立即中止，不能把以下清单作为自动重试脚本。

```powershell
$settings="本机 b601_capture_parameters.json 绝对路径"
$run="新建的批次父目录"
# 无运动模式。只读模式先确认现场空载且驱动已失能。
uv run --no-sync python -m examples.grip_response.bench check sponge --settings $settings --out "$run/check"
uv run --no-sync python -m examples.grip_response.bench simulate sponge --settings $settings --out "$run/sim" --count 6
uv run --no-sync python -m examples.grip_response.bench inspect sponge --settings $settings --out "$run/sponge_empty"
```

每批按下表代入参数。运行前现场确认，结束后核对 `shutdown.json` 和 `validation.json`。先导参数用于本轮装置；换装后应重新查证。冻结文件 `sponge.json`、`bottle.json` 在对应先导后生成。换物前和末批后，用 `inspect bottle` 单独复核，保证前一 Owner 已关闭。

```powershell
# 一条示例，整批只启动一次
uv run --no-sync python -m examples.grip_response.bench pilot sponge --settings $settings --out "$run/sp1a" --start 1 --count 3 --delta 0.5 --supervised
# 首个正式区组单独读回
uv run --no-sync python -m examples.grip_response.bench formal sponge --settings $settings --out "$run/sf1" --start 1 --count 3 --supervised
uv run --no-sync python -m examples.grip_response.analyze "$run/sf1" --out "$run/first_check"
```

|目录|模式|物体|start|count|δ (°)|
|---|---|---|---:|---:|---:|
|sp1a / sp2|pilot|sponge|1 / 4|各 3|0.5|
|sf1 / sf2|formal|sponge|1 / 4|3 / 15|冻结值|
|sf3 / sf4|formal|sponge|19 / 37|各 18|冻结值|
|bp1 / bp2|pilot|bottle|1 / 4|各 3|0.5|
|bf1 / bf2 / bf3|formal|bottle|1 / 19 / 37|各 18|冻结值|

所有路径以实际机器为准。编辑或加载配置不会触发运动。现场参数镜像只供复核，命令依赖原本机文件和对应 SHA-256 的标定。
