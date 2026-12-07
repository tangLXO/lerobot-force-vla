# Force-VLA 阶段七算法结论

**小脑学到了怎样根据最近的受力变化，模仿 Teacher 调整下一拍夹爪动作。** 证据最清楚的是稳定保力中的细小收紧和回开。十条旧录像提供八条训练、两条开发，新增真机试次为零。实物是否在受扰后仍被持住，是正式实验要回答的问题。

1. **触觉有贡献，贡献主要来自历史。** 无触觉小脑仅靠位置和过去动作，开发瓶／偶的单拍误差为 0.1271／0.0818°。加入当前力后为 0.1129／0.1160°，玩偶变差。加入双指力和实测位置历史后为 0.0301／0.0463°，明显动作方向正确率从 67.1%／78.8% 提高到 87.3%／95.7%。保持位置历史、移除过去的力，误差又升至 0.1133／0.1199°。数值为每条录像上三个种子的中位数。玩偶加载本身高度可预测，单纯持续上一修正就有 0.1208° 误差，与 B2 的 0.1203° 接近。[独立小脑结果](SMALL_BRAIN_RESULTS.md)
2. **动态接触表征先保留两种。** 首选每只指头最近 20 ms 的力变化趋势，第二候选用八个有序时间格压缩最近 200 ms 的原生双指力，以保留加载曲线的形状。第一种由八条训练录像逐条留一选出。第二种源于原定 200 ms 斜率实验，进一步拆分输入属于事后敏感性检查。两者均有动作收益，玩偶的方向与幅度存在取舍。显式 N/° 斜率在多数控制拍缺乏激励，学习到的四维接触向量也未稳定胜过简单表示。当前证据支持传感趋势，材料刚度、阻尼、延迟和松弛仍待受控辨识。[接触窗口、捷径检查和停止条件](CONTACT_REPRESENTATION_RESULTS.md)
3. **大脑优先传可核对的牛顿数、当前意图、独立抓取和释放许可，以及它们属于哪个抓取周期。** C1 与八维任务向量 C2 使用同一冻结语言读出和局部观测。瓶／偶的动作误差分别为 C1 的 0.0266／0.0599° 和 C2 的 0.0272／0.0657°。C2 在明显动作方向上更好，幅度没有相应优势。保留 C2 做候选，工程首选 C1，并标明数值来自回归、规则还是学习选槽后复制。两者的权限都还只适合离线验证。[大脑语义与权限](BRAIN_SEMANTICS_RESULTS.md) · [实际 C1/C2 接口样例](condition_actions/interface_examples.json)
4. **已定位的算法问题可以用同一输入直接复现。** 固定瓶子和玩偶画面，只把原句的 5 N 改成 6 N，显式读出分别由 5.019 降至 3.301 N、由 5.057 降至 3.566 N。同一瓶子状态的 C1 夹爪增量也由 0.665 降至 0.613°/拍。正确给数的小脑在这个瓶子状态随 3→6 N 增加闭合，但玩偶状态没有同样的单调次序。六个同物体取消／禁止指令仍全部触发抓取授权。两片悬空区没有误放，放稳到原示范退出的 28／17 帧也全部漏放。简单规则在熟悉句式上能准确读数字，真实对象绑定、许可及操作仍需分别评价。[固定输入换数及实际动作预测](condition_actions/counterfactual_actions.csv) · [数值与取消探针](semantics/counterfactuals.parquet)
5. **必须由正式数据解决的是泛化和恢复。** 开发两片均为 5 N。四段合格欠力回带和一段过力回带都来自同一次抓瓶，玩偶没有同类段。瓶子四个明显过力动作，B2 只判对两个方向。十条演示缺少外扰起因标记、独立新物体及双物体同场切换，增益与物体开口还会提示答案。给定增益和最近状态，Teacher 公式几乎能精确重建全部 2,735 个标签，因此仅提高模仿分数不能区分“学会当前 Teacher 的规律”与“掌握可迁移的接触行为”。[逐事件、增益和原始计数](DATASET_AUDIT.md) · [逐拍增益反事实](small_brain/gain_counterfactuals.csv)
6. **下一步优先让一次正式比较同时检验力值泛化和持物。** 固定一套学习策略，在同一物体换留出力、同一力换接触条件，交错增益与抓点。加入从稳定状态出发且有起止标记的欠力和过力扰动，同步保存实测力、单指峰值、回带时刻和视频中的全程持物。语言部分优先补同场换对象、取消后继续接近、放稳后故意延迟开手。主要对照是匹配的无触觉策略、统一整定的 I-P 和逐物体预调 I-P。12 月中下旬的正式采集、封存后独立重抓和年底投稿均按研究计划的验收门推进。[总研究计划](../../RESEARCH_PLAN.md#阶段七主线与验收)

## 实验怎样比较

小脑动作只监督成功提交的反馈修正。原始 14,117 拍中，2,735 拍可计算该标签，2,237 拍用于训练、498 拍用于开发。测量与到达时间都不晚于当拍决策，旧的未来力预测特征表只用于查阅其原结论。以实际提交角为参考能在全部反馈拍精确还原绝对命令。两个开发录像已反复使用。窗口、连续事件和随机种子各有自己的分母，均不增加独立抓取次数。[数据契约 1.0.0](DATA_CONTRACT.json) · [真实原件与黄金窗口核验](data/verification.json)

| 实验 | 独立控制的因素 | 现有结果的适用范围 |
| --- | --- | --- |
| B0/B1/B2 与简单基线 | 同一批次、预算、动作头和正确目标，比较有无当前力、历史；增益真值只作诊断 | 示范上的单步修正。各录像、各连续事件和每颗种子都可复算。[动作评分](small_brain/scores.csv) |
| 六种历史长度及表征 | 在训练侧选窗，保持动作读出。接触报告对加载和稳定阶段各给一半权重 | 20 ms 趋势对两条开发录像均有贡献。200 ms 纯力有序压缩以补充实验入选。[训练留一分数](contact/window_scores.csv) |
| C0/C1/C2 | 共用模式头、局部输入和动作头容量。C2 移除真实目标及其派生项。检查真实模式下的全部动作，以及预测模式漏掉和多出的拍 | 预测请求覆盖瓶 268/268、偶 229/230 个正确反馈拍，另有 3／42 拍落在原示范反馈区之外。显式许可按即时送达的已有协议消费时延续至示范退出后 7／48 拍。[模式覆盖](condition_actions/coverage_by_run.csv) |

独立复核从原始回执另行重建标签，核对了 1,984 行分组及模型成绩，指标差最大为 1.42 × 10⁻¹⁴。15 份新小脑与 9 份任务条件动作头均重载。接触实验另重载 95 份权重，最终输入得到的 39 个完整候选逐拍预测与归档完全一致；其余 56 份是训练侧筛选折。三个大脑轻量头同种子重训后，各权重和 14,117 帧输出逐值一致。[独立动作复算](data/independent_scores.json) · [最终接触输入重载](contact/independent_check.json) · [语义重训复核](semantics/repeat.json)

## 接口、权重与复现

共享类型、数据读取和局部反馈特征由原项目提供。大小脑条件接口与数据契约均为 1.0.0，实际模型另有自己的权重摘要。大脑实验使用冻结 π0 文本主干、既有双摄对象读出和新训练的轻量头。消息携带源时刻、序号、任务版本与抓取周期。工程接口负责消费，时效保护、底层伺服及安全保护保留。工程侧使用同一特征计算和权重，在两个开发录像的 498 个反馈拍上重放 B2，最大差约 2.4 × 10⁻⁷ °/拍。两条录像各一个源帧的 C1、C2 共四个真实候选也通过工程侧读回并由内存 Owner 消费。六轴收尾使用了另一个窗口的独立预算，阶段均衡采样没有通过其运动形状与幅度判据。[共享接口](SHARED_INTERFACE.md) · [工程侧 B2 及 C1/C2 读回](../b601_stage7_engineering/deployment/b2_replay.json) · [六轴收尾](../b601_stage7_engineering/PI0_BASELINE_CLOSURE.md)

| 所需产物 | 位置 |
| --- | --- |
| 独立小脑 | [代码](../../examples/force_student/stage7_small_brain.py) · [权重](small_brain/weights/) · [种子、特征、预算](small_brain/protocol.json) · [逐拍图](small_brain/feedback_actions.png) · [训练曲线](small_brain/training_curves.png) |
| 接触表示 | [代码](../../examples/force_student/stage7_contact.py) · [主实验权重](contact/weights/) · [训练与保留判据](contact/protocol.json) · [曲线](contact/training_curves.png) |
| 语义与授权 | [代码](../../examples/force_teacher/stage7_semantics.py) · [语言头](semantics/language_condition.safetensors) · [权限头](semantics/observed_intent.safetensors) · [模式头](semantics/control_intent.safetensors) · [配置](semantics/fit.json) · [训练曲线](semantics/training_curves.png) |
| 条件如何影响动作 | [代码](../../examples/force_student/stage7_condition_actions.py) · [九份权重](condition_actions/weights/) · [配置与重载记录](condition_actions/protocol.json) · [同帧换力图](condition_actions/force_swaps.png) |
| 读数、训练归一化和公用动作头 | [数据读取器](../../src/lerobot/force_student/pilot_data.py) · [特征与预测入口](../../src/lerobot/force_student/pilot_experiment.py) · [版本化消息](../../src/lerobot/force_student/task_condition.py) |
| 验收 | 164 个不同的针对性测试全部通过，其中四项在已有绘图环境补跑。[基础环境回归](validation/algorithm_tests.xml) · [四项绘图训练回归](validation/plotting_regression.xml) · [交付版本与摘要](validation/artifacts.json) |

仅使用本地 CPU 和已有 RTX 5070。GPU 用于冻结 π0 文本特征提取，轻量动作与语义头在 CPU 训练。本算法会话使用学校 GPU 0 分钟。未启动接触仿真，新的闭环实物试次为零。以往的静态保力和晃动滑落记录分别归属于当时权重；本轮正式数据需求按上述失败条件冻结。

各专项报告给出原项目根目录中的复现命令。已归档的语义条件可直接用来重训动作头，所有数值保存在新目录。对交付权重运行 `--reuse-weights` 可仅复评。绘图入口读取保存的逐拍预测和损失日志。

```powershell
uv run --no-sync python examples/force_student/stage7_condition_actions.py --out outputs/b601_algorithm_stage7/repeat_conditions
uv run --no-sync python -B outputs/b601_algorithm_stage7/data/independent_scores.py
uv run --no-project --python outputs/force_student/.venv/Scripts/python.exe examples/force_student/stage7_action_plots.py
```
