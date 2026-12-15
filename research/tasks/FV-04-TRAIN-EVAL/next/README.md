# 下一批拟采集表

截至 2026-12-15，这里的 Teacher 新采集数和重抓对照数都为 **0**。首抓单独记在[现场页](../field/README.md)，当次授权已经用完。以下是待核定表格，不能作为硬件许可或已完成试次。由 [c7324366](https://github.com/tangLXO/lerobot-force-vla/tree/c7324366103fb4f30707d6087a68dce40141be22) 离线生成，[配置回读](allocation.json)已核对本机参数格式、前视与腕部双摄各 640×480、50 fps 及单段保存字段。没有打开设备、取图或验证视频编码。

1. **承托可测性先补齐**。上次保护发生在学生接管前。另获现场许可后才可按核定条件安排。应检查接触源时与到达时、限幅后参考残差、控制权、首次合格提交、随后独立角与力读回和既定完整窗。现场观察与保护记录分开。无授权、条件变化、保护或超时即停，复核失能。首抓、标定、调试、示范、对照分账。
2. **Teacher 建议起批**。[24 个空位](teacher.csv)为数据覆盖建议，每个开发实例与力值组合用 4 个训练、2 个开发整抓，分开会话，增加前复查每格实际覆盖与恢复样本。由录制端从头到尾维持同一目标。固定触点及方向并记录实际物体、增益版本、会话和人工判读来源。单独记录起提、搬运、放稳、首次许可开向提交与持物结局。保留所有尝试，保护、介入、掉落、事件不明的记录留在失败台账，不作成功示范。
3. **独立重抓开发**。[48 个预排位置](evaluation.csv)分三轮，每轮 4 个物力区组。每个区组含固定 I-P、自适应 I-P、Summary、History 各一次。种子 20261215，轮内随机置换 Williams 顺序，平衡方法位置和相邻先后。每次重摆、复位、重新抓取。第 32 次只查有效控制权、时序、安全和记录完整性。版本、方法与授权均未改变才可再做 16 次。一个版本一张表。权重、选模规则、参数及限制、计分、最小有意义差异与时限须在该批前填妥冻结。未获权重实测结论，不预先指定取得名次的方法。
4. **后续任务**。待有硬件授权与可测策略，统一六轴轨迹验证抓放。再固定同一 π0 与输入，比较 M10 和 M11。留存原句、对象及许可、模型输出、动作来源、实发、双指均力与峰值、持物、放稳位置和释放判读。正式验证的实例与目标组合另留，不进入采集、调试、整定或本轮选参。

## 离线准备

在工作树根目录，依[复现说明](../REPRODUCE.md)设置环境。把 [site.template.json](site.template.json) 复制到本机忽略目录填写，两个实例的外宽和加载响应须有实证。F1、F2 取两者均已核准的共同目标。空位、历史 5 N 和仿真阈值不给现场赋值。脚本只写新目录，保护本机原件。

```powershell
uv run --no-sync python examples/force_student/fv04_field_plan.py --desktop "$desk" --site "$out/site.json" --out "$out/prepared-local"
```

每项生成一份 settings.json 及 teacher_record.json，两者使用相同物体和触点。录制表只预填，目标力来自前者的 values.target_N。实际原句要在现场核对。按已有工作台授权与规程完成抓次，逐抓填写 pending.json 的真实主机标识、首尾拍和事件。与[最小记录示例](record.template.json)保持相同结构。保留原始全台账并将独立核实的成功记录汇入同级 eligible.json。不得伪造未发生的事件。

```powershell
uv run --no-sync python examples/force_student/fv04_recordings.py --manifest "$out/prepared-local/eligible.json" --output "$out/data/new"
uv run --no-sync python examples/force_student/fv04.py fit-check --source new --normalization fv04.shared_angle_scale/2
uv run --no-sync python examples/force_student/fv04.py train --source new --experiment shared --seeds 42 43 44 --jobs 4 --normalization fv04.shared_angle_scale/2
```

首次调用文件名或空目录冲突须另开版本。驱动、上电、自动重试均不在这些命令中。
