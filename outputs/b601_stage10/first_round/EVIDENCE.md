# 如何复核首轮对照

本工作目录为 `C:\Users\BEAR\Desktop\lerobot-force-vla`，分支 `codex/force-student-and-control-improvements`，HEAD 为 `9cc5eb38e1ee17bd181772a89f8a264298e720a2`。9A、9B、9R、10 的未提交实现与本地旧实录一起构成本次版本。复核从这个目录运行。只读检查结果与现场标定模板均在本目录下。

| 要复核的结果 | 实际入口、证据与输入 |
| --- | --- |
| 对手身份、输入与动作尺度 | `uv run --no-sync python outputs/b601_stage10/first_round/methods/check_methods.py`。四种对手加历史 SAC 的完整命令、返回码、权重与归一化来源见[逐项回执](methods/identities.json)和[方法对照](methods/METHODS.md)。Python 3.12.13，PyTorch 2.11.0，训练与设备用量均为零。[依赖与包锁](methods/environment.json) |
| 历史旧迹与失败分母 | 从 R01 和 R09 的真实 `run/stream` 重开 control 与 raw_force。只对已对齐的 24 个降力片段检查 45 s 边界，历史全量审计沿用原报告。四种冻结方法的既有软件会话都从同一入口读回。输入目录、评分命令与阈值见[评分说明](scoring/README.md)。 |
| 承托物理包 | `uv run --no-sync python examples/force_student/first_round_physical.py --list` 给出九格顺序。三向原始输入是 `outputs/b601_stage10/software/contact_triplet`，冻结演练来自 `outputs/b601_stage10/verification`。完整探测、预检、评分及区组起点命令见[到台手册](physical/FIELD.md)。[随机顺序](physical/order.json) · [源时与覆盖](physical/probe_readback/report.json) · [每抓起点](physical/handovers.json) |
| 语义包 | `uv run --no-sync python examples/force_teacher/first_round_semantics.py --check`。复用 9B 题型、阶段八 L0 与 L2、相同的候选、时钟、视觉阶段观察和六轴来源。两段真实录像都是各一件物体。候选场景、实录回放、独立出题与实际整任务的分母分开。B2 的软件反馈权重与 R2 物理台架的 BC 不是同一模型，跨包数值不作效果比较。[语义运行手册](semantic/FIELD_GUIDE.md) · [逐个原句与选择](semantic/decisions.json) · [同抓切换](semantic/continuous_owner.json) · [方法与结果指纹](semantic/check.json) |
| 全包锁定 | `uv run --no-sync python outputs/b601_stage10/first_round/verify_lock.py` 原地检查 Git HEAD、相关文件的 SHA-256 与主要运行依赖。每个原件和交付物的摘要在[锁定清单](lock.json)；新增/变化文件列在其中的 `first_round_changes`。 |

从首抓开始，物理包用同一个 `first_round_physical.py --score`。它按原始会话类型调用 9B 三向报告或冻结抓评分器。实际复跑了三向探测、四方法旧演练和 R01/R09；三份报告与各自直接入口的结果逐字节相同。一次真实现场抓取如果换用了不同于该抓预登记的评分文件，评分保留尝试与测量，并登记指纹不符，不能报通过。探测报告重建额外使用 matplotlib 3.11.1；模型加载和冻结轨迹评分使用项目原环境。[统一入口命令与输出指纹](physical/score_entry_receipt.json) · [合并测试](targeted.xml)

```powershell
uv run --no-sync python -m pytest -q tests/force_rl/test_report.py tests/force_rl/test_pilot_report.py tests/force_control/test_stage9b_probe.py::test_probe_variation_requires_complete_independent_triplets tests/force_rl/test_stage10.py::test_first_round_regrasps_and_frozen_start_match tests/force_rl/test_stage10.py::test_first_round_dispatch_keeps_bc_parent_and_refuses_changed_bytes
uv run --no-sync python outputs/b601_stage10/first_round/semantic/verify_join.py
```

## 本轮补上的缺口

- 原阶段 10 的只读回执给出奖励版本和保护合同，本轮补充实际生效的 Owner/RL 配置。现场包采用同一实录配置，R2 额外校验父 BC 身份，保存场次、输入指纹和预注册扰动。原注册、安全及控制执行仍走既有入口。
- 原报表可分别检查轨迹、奖励与目标段；本轮把真实接管后的固定窗、方向性超／欠冲、初始误差、再离带、缺测、保护、施扰与独立持物观察合到一份逐抓评分。原 9B 各组的均值还可能由不同抓次拼成；新列限定同抓完整三向并以独立抓算波动。区组按实测起点复核，避免相同设定预载被误认为相同接触。
- 语义先导将公开题面与评分键分开，可追溯原文数字位置、单位、对象、阶段、原始许可与软件 Owner 收件。在连续流程中另核对修订和实际软件反馈目标。申请、收件、执行与实物后果均保留各自证据。独立出题需在方法冻结后完成。
- 历史阶段 10 的 474 项通过、1 项 CUDA 跳过仅作为既有回归记录。本轮最终合并的 9 项针对性 pytest 均通过。独立语义关联复核另含 1 个合成正例、14 个不能通过的反例。[原验收](../acceptance.json)

## 指纹为什么变化

启动时与历史材料逐文件比对，9A 的 `RESEARCH_PLAN.md` 摘要属于较早稿，后续进度已经写入。9A 的 `stage9a_export.py` 摘要也已改变，9B 的报告记录了复用 Parquet 与散列写入的接口；未找到原 9A 导出器的完整快照，无法逐行归因。9R 有实际训练源码归档，可逐文件比对：当前 `stage9r_env.py` 升级投影和奖励合同，`stage9r_protocol.py` 增加再出带和持续回带诊断，`stage9r_train.py` 增加输出合同和末步截断检查。这五项差异在本轮编辑前就存在。阶段 10 验收列出的源码和交接材料在启动快照中全部吻合。[启动摘要](methods/workspace_before.json) · [9B 验证](../../b601_stage9b/PROBE_VALIDATION.md) · [9R 训练源码与补验解释](../../b601_stage9r/RL_ENVIRONMENT_VALIDATION.md)

9B 同一原探测记录的 16 个输出有 14 个逐字节相同。另两个是增加同抓配对差及跨抓波动列的表和解释新列的报告。正式盲题的语义锁采用联合评分反例修正后的版本，旧锁另存，语义权重和开发预测未改变。[探测输出逐文件比较](physical/probe_hash_comparison.json) · [语义冻结与复核](semantic/FIELD_GUIDE.md)

原独立命令的两组奖励指纹来自五个实参；本轮现场包显式共用设置，独立物理评分器读取自己的统一评分协议。旧 GRU 的归一化与 R2 不同；R2 血缘上三个 BC 的参数张量与归一化相同，文件身份及 Actor 输入合同依次变化。历史 SAC 的 Actor 另经过更新。开发回放的模型成绩、软件夹具输出、真实旧实录与这三种不同来源分别绑定。[奖励与权重差异明细](methods/METHODS.md)

## 对照为什么还要现场首抓

独立交叉复核在原文件上找到了三个会误导判断的反例。第一，同设 1 N 预载的三条模拟轨迹，接管观测实际约 0.645、0.659、0.809 N。第二，R01 最初约 9 N 的目标跳变误差和穿过目标的约 0.16–0.18 N 欠冲是不同量，固定尾窗和整段还可给出不同的配对方向。第三，接触重置前两方法均报 3 N，却都没有反馈执行；只有重置后的成功软件提交才区分解析器的 5 N 和学习头保留的 3 N。复核覆盖代码、软件和原始旧记录。接入真实双物执行时，还需从现场执行方取得绑定同抓号、修订和生效时刻的 Owner 回执；人工下发的台架目标不能补齐它。现场扰动、双物定位、释放与悬空持物仍待独立观察。
