# 大脑如何把原句中的力给对对象

**保留显式 C1。大脑先判断当前对象和当前操作对应原句中的哪一处，再复制那里的数值和单位。** 固定瓶子和玩偶的真实画面，将原句依次改成 3、4、5、6 N，新模型两次均依次返回 3、4、5、6 N。冻结回归头在 6 N 时分别退回到 3.301、3.566 N。更难的是两个物体各用哪个数、同一物体在搬运时是否要换力，以及什么时候根本不应发目标。独立盲题中，学习选槽比规则多绑对三个对象或操作阶段，也比规则多在五个应拒答的地方给了数。[固定反馈帧原始输出](semantics/same_frame_force_swaps.json) · [独立盲题逐项读数](semantics/independent/bindings.csv)

## 复制、绑定和拒答分别得多少分

L0 按数值所在分句、显式单位、对象名和操作词解析。L1 使用阶段七原八维语言头的浮点读出。L2 复用阶段四在 π0 文本特征上学得的投影和局部词序卷积，同一个新打分头对每个候选对象、当前操作和每个数字位置打分，另有拒答选项。输入特征中的数字替为同一占位。输出带原文数字的左闭右开字符区间、原始数值、单位和规范化牛顿数。毫牛、厘牛等按单位确定性转换。候选数随原句改变，参数量不随对象数增加。当前视觉读出只识别先导装置中的瓶子与玩偶。[模型与选槽实现](../../src/lerobot/policies/pi0/stage8_binding.py) · [逐句全部槽分数](semantics/raw_programs.json)

主语言实验在拟合前冻结了 600 句训练、68 句开发和 144 句新诊断。将对象名、数值和单位替为占位后，三组分别有 42、12、14 个表达模板，互不交叉。训练含阶段四原有的 464 句监督，真实原句来自八条训练录像，其余为语言监督。训练归一化数值为 2、3、4、5 N，新诊断为 1.875、2.625、4.125、7、7.375、8 N。6 和 6.25 N 归入已用开发条件。新模型有 19,496 个可训练参数，固定种子 831、320 次 AdamW 更新。L1 全部权重冻结。[划分、阈值和预算](semantics/protocol.json) · [完整原句与答案](semantics/frozen_cases.json) · [训练与权重签名](semantics/training.json)

| 144 句新诊断，按对象与操作提问 | L0 规则 | L1 浮点回归 | L2 学习选槽并复制 |
| --- | ---: | ---: | ---: |
| 有明确目标时原文位置正确 | 186/186 | 无位置输出 | 130/186 |
| 有明确目标时数值误差在 ±0.5 N 内 | 186/186 | 21/186 | 136/186 |
| 实际输出的值逐项与自己所选原文一致 | 186/186 | 无复制步骤 | 176/176 |
| 应无确定目标时，正确留空 | 18/18 | 6/18 | 6/18 |
| 双对象句两处原文全部选对 | 36/36 | 无位置输出 | 13/36 |
| 三个新对象的三处原文全部选对 | 6/6 | 超出原两对象头 | 1/6 |

常见的单物抓取、两物交换和禁止抓取在三组中都有不同句式，因此主表同时包含熟悉任务结构的新表达。三对象顺序任务只在新诊断中出现，六种提及顺序单独评分。这个子集检验结构扩展；单句改写的分数不能代替它。

L2 在十二个双对象同值任务中有六句给两物都报对了数，只有两句选中各自不同的原文位置。在 36 句双对象任务中，给对首个操作对象的只有 2 句。对同物抓起／搬运需要两个不同力的 24 个查询，L2 选对 12 个。对 12 个明确说“数值还未决定”的查询，它仍全部选了一个数。L1 对不在旧二分类器中的对象记无结果，保留在总分母。68 句开发的明确目标共有 84 项，L0、L2 分别选对原文 72、70 项。主基准的规则和模板由同一作者设计，规则的满分只适用于这套表达。[双对象、等值和三对象逐句结果](semantics/complete_bindings.csv) · [十类要求分项](semantics/ten_category_metrics.csv) · [新旧表达分项](semantics/language_metrics.csv)

**额外 12 句由独立审查者在规则和三种方法冻结后编写。** 审查者未看到原卷、候选方法或成绩。预测阶段只取英文原句，并预先对同一已登记对象词表与物理状态作答，之后才读取金标。泡沫方块的细粒度身份 `foam_cube` 未在视觉或固定词表中登记，保留为不支持的一项。[独立出题原卷](validation/blind_language_prompts.json) · [冻结签名](semantics/blind_freeze.json) · [独立评分回执](semantics/independent/verification.json)

| 独立盲题 | L0 | L1 | L2 |
| --- | ---: | ---: | ---: |
| 有明确目标时选对原文位置 | 9/14 | 无位置输出 | 12/14 |
| 有明确目标时误差在 ±0.5 N 内 | 9/14 | 1/14 | 12/14 |
| 双对象指令两处原文均正确 | 2/3 | 无位置输出 | 3/3 |
| 应无绑定时正确留空 | 12/12 | 0/12 | 7/12 |
| 给定已准备好时，禁止抓取却误授权 | 0/4 | 4/4 | 2/4 |

规则漏掉了“只拿玩偶，使用 1.6 N”中跨分句的绑定，L2 选对。在同瓶“以 2.8 N 抓起，搬运时减至 2.15 N”一题中，L2 进入搬运仍选 2.8 N。对“搁到架上也继续拿着，等后续口令才松手”，给定确有外部支撑，L2 的释放分数为 0.721，超过 0.5。另一题规定瓶子直立才可抓，两种状态下 L2 都识别出 1.75 N，却连准备好以后也没有发出抓取许可。独立盲题与主基准给出的规则／学习排名不同，当前证据支持保留两个显式候选。[独立得分](semantics/independent/summary.csv) · [阶段与授权反例](semantics/independent/state_permissions.csv)

## 实际画面能确认什么

沿用十条录像及阶段七冻结的双摄对象读出、观察侧接近与支撑分数，用三种语义方法重新生成每个源帧的任务条件。两条 5 N 开发录像各只有一个目标。活动窗口的瓶子 319/319 帧、玩偶 281/281 帧均识别对对象，L0、L2 均精确返回原文 5 N。L1 的原始牛顿数逐值复现阶段七，14,117 帧的两项概率最大差低于 6×10⁻⁸。[逐录像与事件](semantics/recorded_source_events.csv) · [全部真实源读出](semantics/recorded_predictions.parquet)

固定接触前源画面，换成指名另一个对象、数值相同的单对象指令，L2 对八个错物查询都未许可抓取。对于匹配画面但指令明确取消／禁止的 16 个查询，它仍有 4 个误授权，L0 与 L1 各有 0、16 个。固定物体已支撑的源画面，八个“继续拿住”和八个“支撑后松开”的匹配查询，三种方法均未给出一次释放。实际原指令下，两条录像明确悬空的 85、65 拍均无 L2 释放，已支撑至 Teacher 退出的 28、17 拍也均未许可，首次释放比示范退出晚 6、35 拍。单独将“未准备好”作为外部符号状态时三法都能抑制抓取，这只验证了许可与状态的组合。录像没有同时出现两个实物供模型选择，也没有成功率意义上的独立撤销或错触试次。[同画面换指令](semantics/fixed_scene_predictions.parquet) · [画面条件的分项计数](semantics/recorded_counterfactual_events.csv) · [符号条件单列](semantics/symbolic_authorization.csv)

## 交付和下一次正式标注

两个真实源样例均已从语义读出往返读取通用接口 1.1.0，传递双指法向均力的牛顿目标、生产者、原文数字位置、对象／子任务、修订号、抓取周期与独立许可。原句只留在算法侧审计材料中。工程侧仍需自己提供带来源的支撑证据和开向位置参考。通用小脑可以接收相同格式的 C1，各 VLA 须用自身证据确定当前对象和语义。[可回读消息与原文对照](semantics/portable_examples.json) · [通用接口](PORTABLE_FORCE_VLA_INTERFACE.md)

正式标注优先记录两物同场的真实位置与当前交互对象、同一物体的操作阶段切换、每个对象及阶段对应的原文数字位置、撤销适用的范围、实际放稳和人工松手各自的时刻。对于两个可用数字但归属未定的句子，明确标注应拒答。预定预算已经用完，本轮保留学习选槽与强规则参照用于后续先导。所有换句试验只更换语言输入，原动作和受力记录只有在原指令下才用于物理实验。

训练和评分入口为 [阶段八绑定脚本](../../examples/force_teacher/stage8_binding.py)，已保存 [完整 L2 权重](semantics/l2_span_binding.safetensors)、[训练曲线和两套语言分布对照图](semantics/binding_diagnostics.png)、[各步原数值](semantics/training_curve.csv)、[特征来源与设备](semantics/features.json) 和 [原始输出核验](semantics/verification.json)。在本地 RTX 5070 上提取冻结特征，轻量头在 CPU 训练，校内 GPU 分配为零。复现时从项目根目录使用新目录。独立盲测脚本会先核验此前封存的代码和权重签名，再另存评分。[独立盲测入口](../../examples/force_teacher/stage8_binding_blind.py)

```powershell
$resultDir = 'outputs/b601_stage8_algorithm/semantics_repeat'
$gpuPython = 'outputs/force_student/.venv/Scripts/python.exe'
$bootstrap = "import torch,site,sys,runpy; from pathlib import Path; site.addsitedir(str(Path('.venv/Lib/site-packages').resolve())); sys.path.insert(0,str(Path('examples/force_teacher').resolve())); runpy.run_path('examples/force_teacher/stage8_binding.py',run_name='__main__')"
uv run --no-sync python examples/force_teacher/stage8_binding.py freeze --out $resultDir
uv run --no-project --python $gpuPython python -c $bootstrap encode --device cuda --out $resultDir
uv run --no-sync python examples/force_teacher/stage8_binding.py fit --out $resultDir
uv run --no-sync python examples/force_teacher/stage8_binding.py evaluate --out $resultDir
Copy-Item -LiteralPath 'outputs/b601_stage8_algorithm/semantics/blind_freeze.json' -Destination $resultDir
$blindBootstrap = $bootstrap.Replace('stage8_binding.py','stage8_binding_blind.py')
uv run --no-project --python $gpuPython python -c $blindBootstrap --device cuda --out $resultDir
```
