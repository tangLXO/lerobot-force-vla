# Force-VLA 04 → 05 · 真机小脑学习审查

**纠偏修复了大部分 SAC 欠力。两路都还没有在稳态精度上超过同源 I-P 或初始学生 S0。** 两批共 56 次真机开合，使用同一固定承托 B 瓶。第一批检验了网络能否从交互中更新并改变实际控制。第二批比较两份纠偏权重与它们各自的六抓原版，未做训练或探索。

| 审查入口 | 要回答的问题 | 直接证据 |
|---|---|---|
| [32 抓学习与故障记录](FIELD_RESULTS.md) | 同一 S0 更新后有没有改善，第二次更新是否继续提升 | [冻结表](field/frozen.csv) · [更新表](field/weights.csv) · [实测参数](field/configs.json) · [逐抓记录](field/grasps.csv) |
| [24 抓冻结复测](FROZEN24.md) | 纠偏前后有何变化，是否优于 S0、Teacher | [六法汇总](frozen24/methods.csv) · [组内配对](frozen24/contrasts.csv) · [逐段记录](frozen24/plateaus.csv) · [删组检查](frozen24/leave_one_block.csv) |
| [数据和复算说明](review/README.md) | 数据到达时间、动作来源、受力时长、权重身份能否交叉核对 | [校验脚本](review/verify.py) · [32 抓索引](field/evidence.json) · [24 抓索引](frozen24/evidence.json) |
| [32 抓交互页](field/Force-VLA_32抓真机结果.html) · [24 抓交互页](frozen24/Force-VLA_24抓纠偏真机复测.html) | 逐次查看力、目标和实际动作，按换力顺序筛选 | 下载 HTML 后用浏览器打开。曲线数据已内嵌，表格下载链接依赖同目录结构。 |

## 建议先看 24 抓复测

三段目标为 2→3→2 N 或 3→2→3 N，时长为 5、5、8 秒。每组每法独立开合一次，后两组反转同顺序的出场顺序。按实测时间积分双指法向力均值，每段末两秒先算误差，再在每抓和每法内等权。通过要求各段分别满足 ±0.25 N 时间率 ≥80% 和连续达标 ≥400 ms。精度带另取 ±0.03 N。

| 控制器 | 通过 | 稳态 MAE（N） | 精度带时间率 | 首 3 秒宽带时长（ms） |
|---|---:|---:|---:|---:|
| S0 | 4/4 | **0.02074** | **75.56%** | 2688.86 |
| I-P 2/25 | 4/4 | 0.03055 | 66.52% | 2696.24 |
| SAC 原版 A6 | 0/4 | 0.16001 | 1.31% | 2317.23 |
| SAC 纠偏 | 4/4 | 0.04365 | 45.01% | 2697.72 |
| RWR 原版 R6 | 4/4 | 0.04174 | 40.79% | 2688.89 |
| RWR 纠偏 | 4/4 | 0.03431 | 51.75% | 2683.03 |

**三处值得独立质疑的结论**

1. SAC 的稳态 MAE 在 4 组都下降，平均下降 72.7%。偏差减少，波动略增。首三秒宽带平均仅比 I-P 多 1.48 ms，小于 400 Hz 的一个采样周期。可从[误差分解](frozen24/error_breakdown.csv)和[同输入动作](frozen24/same_input.csv)检查它保留了哪些行为。
2. RWR 稳态 MAE 平均下降 17.8%，4 组中仅 3 组改善。移除第一组后，平均差变为约 +0.00019 N。与原版相比精度带占比在 4 组都提高。对 I-P，3→2→3 N 两组误差较小，另两组较大。顺序与力值所占段数一起变化，难以单独归因。
3. 32 抓中，SAC 和 RWR 的稳态 MAE 在累计 6 次到 10 次训练机会间均变差。初始训练仅有 30 个带扰动的决策。奖励打乱、等权与反向权重对照要和观测动作变化分开看。检查[配对效用](field/paired_utility.csv)、[SAC 对照](field/anchors_A.csv)、[RWR 对照](field/anchors_R.csv)和[留对结果](field/anchors_summary.csv)。

不同批次的编号分别从 F001 开始。32 抓第一抓决策超时，独立回位，保留原失败。最终 31 抓完整、25 抓通过。24 抓全部完整、20 抓通过，4 抓未通过均来自 A6。置信区间与跨实例推广留待独立样本。无外部扰动、移动持物或完整抓放结论。

## 从仓库根目录复算

```bash
python -I -S research/tasks/FV-05-SAC-RWR/review/verify.py
```

Python 3.12 标准库即可。检查 56 个试次、60 个组内差值、40 个删组结果。不会装载权重、联网、训练或访问设备。输出差异会中止并标明核对项。

## 审查代码时的阅读顺序

- [分段计分与动作响应](../../../src/lerobot/force_rl/fv05_reward.py) · [时间对齐与经验归因](../../../src/lerobot/force_rl/fv05_data.py) · [SAC 与 RWR 更新](../../../src/lerobot/force_rl/fv05_learning.py)
- [抓间训练与独立进程重载](../../../examples/force_student/fv05_publish.py) · [控制权与原始轨迹复核](../../../examples/force_student/fv05_owner.py) · [版本与探索检查](../../../src/lerobot/force_student/fv05_online.py)
- [纠偏重训](field/analysis/anchors.py) · [候选选择与复测预排](field/analysis/candidate_review.py) · [冻结权重转换](../../../examples/force_student/fv05_frozen.py) · [24 位绑定](../../../src/lerobot/force_rl/fv05_retest.py)
- [早期开发判据](DEVELOPMENT.md) · [早期离线配置](development/settings.json) · [早期离线结果](development/summary.csv)。这六轮均为先前的单目标仿真研究，配置行含对照和重复条件，不计入真机分母。
- [FV04 前序研究](../FV-04-TRAIN-EVAL/README.md) · [早期 336 位预排](plan/fv05_plan.csv)。历史排程与实际执行分开，实际试次以两批表格为准。

本分支是基于 FV04 `a571c60b` 的公开审查快照。原实验代码和结果在本地 `2f26de43` 汇总，现场版本号、哈希和失败证据原样留作溯源。公开版用摘要比较取代四段历史授权原话，来源索引改为相对路径。任务书、现场授权文件、设备连接配置、完整日志和模型二进制保留在本机。公开数据能复核动作与计分，无法独立重训或重新加载权重。
