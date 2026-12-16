# FV05 实测数据复核

[返回结论与代码入口](../README.md)

在仓库根目录使用 Python 3.12 或更高版本。只需标准库。

```bash
python -I -S research/tasks/FV-05-SAC-RWR/review/verify.py
```

| 批次 | 双指力 | 反馈提交 | 卸载后力 | 来源摘要 |
|---|---|---|---|---|
| 32 抓学习 | [231,327 对](field/force.csv.gz) | [28,272 拍](field/actions.csv.gz) | [19,289 对](field/open.csv.gz) | [哈希](field/sources.csv) |
| 24 抓复测 | [176,414 对](frozen24/force.csv.gz) | [21,565 拍](frozen24/actions.csv.gz) | [14,464 对](frozen24/open.csv.gz) | [哈希](frozen24/sources.csv) |

以上是经过字段筛选的真实测量与提交记录。每个 gzip 文件内是一张带列名的 CSV。提交日志仅包含成功写入的反馈动作，未提交的故障拍不作为动作。硬件关断请求本身无独立 ACK，失能状态取另行被动读回的现场摘要。开位力流可单独重算均力和峰值。

- `n` 在每批内对应抓号。力流和动作流的时间单位是纳秒，零点为该抓首次接触，接触前数据为负。卸载流零点为首个被动样本，时间轴独立。
- `force.csv.gz` 保留左右指法向力、采集时间与主机到达时间。`actions.csv.gz` 的 `t_ns` 表示决策时刻。对应观测满足 `force_t_ns ≤ arrival_ns ≤ t_ns ≤ write_ns`，并按时间戳与双指原值交叉匹配。
- `net_deg` 是网络原始角增量，`probe_deg` 是外加探索，`proposal_deg` 是提议，`sent_deg` 是相邻两次成功提交的位置差，闭合为正。`measured_relative_deg` 为相对本抓首个反馈决策的夹角实测变化。I-P 的网络字段留空。
- 第 0 段从首次接触开始，后两段按新目标首次实际生效时刻切分。对同一段内能在段尾前到达的样本，取相邻点间隔为权重，超过 10 ms 的间隙不给分，不外推末样本。按末两秒的实测覆盖时长计算精度带时间率。分力值指标按相同目标的六个末窗等权。
- [公开文件校验值](checksums.json)覆盖数值流和主要结果表。文本校验统一为 LF。原始执行回执、数据流和模型的 SHA-256 在 [32 抓索引](../field/evidence.json)和 [24 抓索引](../frozen24/evidence.json)中，供持有原件的人独立比对。

[verify.py](verify.py) 检查数值流与分段、逐抓、配对、汇总表是否一致。原始模型重载、故障判定、未提交命令及轴状态仍须查本地原始凭据。公开来源哈希本身无法代替这些证据。[extract.py](extract.py) 是原始归档持有者使用的字段提取脚本，普通复核不运行它。
