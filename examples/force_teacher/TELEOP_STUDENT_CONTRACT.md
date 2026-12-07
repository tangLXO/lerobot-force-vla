# 遥操作小脑输入与输出：离线接口

2026-11-15 数据接口阶段完成离线数据准备、特征窗口和输出转换。随后新增独立训练入口，见下文。没有接入在线 Owner，没有启动硬件。原来的训练、推理和控制入口保持原行为。

## 输入选择

`base5` 顺序固定为：平均力、目标力、左右力差、映射主端目标减实测位置、上次成功发送目标减实测位置。角度差统一为闭合正方向。

`trend7` 在其后增加平均力变化率、映射主端目标变化率。用最近最多五个不同源时间戳的样本做因果直线拟合；仅有一个样本时为零。重复读取不重复计数，同一时间戳的值发生变化或时间倒退会拒绝该观察并清空历史。这是待对照的算法，不是已经证实的最优滤波。

窗口为最近 20 帧，左侧补零并附有效位。输出缓存保存未归一化的 float64 窗口，训练时须仅在训练划分内拟合归一化，然后转换为模型所用 float32。不能把本缓存传给旧训练入口。

主端指令从原日志 `arm_intent["gripper.pos"]` 读取，使用已有映射和裁剪结果；不把最终执行动作当作主端输入。主端请求/完成时间、序号及配置身份用于因果性与新鲜度检查，不输入网络。默认主端年龄 150 ms，控制间隔上限 60 ms，均保存到合同中。

FOLLOW、FORCE_TRACK、FOLLOW_WAIT_CLEAR 连续观察。阶段切换不清空历史，故障、未知发送、时序中断和身份变化会清空；最终发送结果只影响下一帧历史，不进入当前特征。旧保力 `label_valid` 不决定新标签，重新检查动作级证据，保留原标志。

## 输出选择

- `reference_velocity`：闭向速度，单位 deg/s，参考上次真实成功提交目标。
- `measured_offset`：闭向位置偏移，单位 deg，参考当前实际位置。

两种标签都来自真实成功提交的位置；转换是可逆的，但不证明这些动作值得模仿，也不证明闭环稳定。`teleop_contact_v1` 合同固定输入顺序、输出单位、参考位置和时间参数，拒绝混用。既有 checkpoint 加载器不接受这个新合同，尚无新 checkpoint。

## 数据准备

在项目根目录运行，输出目录必须不存在：

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
uv run --no-sync python -m lerobot.force_student.prepare_teleop --manifest outputs/force_student/deployment_training_20261104_105010/prepared/manifest.json --output outputs/teleop_contract_NEW/prepared
```

工具根据原清单核验控制日志 SHA256，在单独目录生成四种组合的 NPZ 和清单。完成后再次核对源文件哈希和 mtime。未完成目录没有完成清单，不能视为可用缓存。该工具不读取串口、不训练、不拟合全数据归一化、不改变 Sidecar 或 Robot state。

新采集会话使用 `--supervision reset_then_feedback_v1`，输入清单仍引用已验证的 Teacher 控制日志。每种缓存身份都记录该监督策略。接触前和重置拍保留在观察窗口中，重置成功提交后才从有效 Teacher 力反馈拍取监督标签。参照位置、输出单位和标签回算使用原动作合同。完整捕获中的通用动作有效位仍描述发送证据，重置拍可以有通用有效动作。旧采集日志使用原默认策略；旧四阶段实验训练入口只接受原缓存身份。

本轮结果：四种组合均有 14,902 帧记录，14,896 个有效动作标签，包含全部 32 帧接触对齐。6 个无有效动作的尾帧被排除。源文件保持不变。完整结果位于 `outputs/teleop_contract_20261115/prepared_final/manifest.json`；此前 `prepared` 是增加发送参考连续性核验前的中间输出，以 `prepared_final` 为准。

## 验证与尚未完成的工作

20 项新测试覆盖两种闭合方向、两种输出回算、因果趋势、重复采样、无效/过期输入、未知发送、阶段连续性、参考不连续、原日志只读及合同拒绝。加上已有因果 Student 与回放回归，共 164 passed。未运行全仓测试或硬件验证。

后续需要显式新合同的训练与推理适配、按采集会话划分及训练部分归一化、两种输出公平训练，再接入全程 Student 执行链。当前没有新增隐藏 I-P 或人工对齐控制。对齐标签包含旧控制器的大幅目标跳变，须结合既有质量分析评价，不能把缓存有效性等同于动作质量。

2026-11-16 更新：上述待办中的独立训练已完成，见 `outputs/teleop_training_20261115/REPORT.md`。四组合 × 三种子 × 六划分共 72 次拟合，包含 12 份全数据候选。在线推理及 Owner 接入仍未完成。168 项定向/兼容测试通过；未运行真机。CPU/GPU 默认精度存在非零差异，最终核验及单模型 TF32 诊断见该报告，不将离线结果称为可直接上线。

## 后续独立训练入口

`train_teleop` 实现四种合同、三个种子、三折留段验证、两次按运行留出诊断及全数据拟合。每模型固定 60 轮，不根据验证结果提前结束；batch128 四阶段各抽 32 条。训练前核验缓存标签与原日志成功提交，四组样本索引必须相同。归一化只使用训练段。训练缓存中的原始 float64 窗口归一化后转为 float32。

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
uv run --no-project --python outputs/force_student/.venv/Scripts/python.exe python -B -m lerobot.force_student.train_teleop --prepared outputs/teleop_contract_20261115/prepared_final --output outputs/teleop_training_NEW --device cuda
uv run --no-sync python -m lerobot.force_student.summarize_teleop outputs/teleop_training_NEW
```

实验输出中 `report.json` 的 `complete=true` 才代表全部模型完成，并在训练后再次核验原件与缓存。`episode_fold*` 权重仅用对应训练段；`all_train*` 权重使用全部旧数据，不具有独立验证成绩。跨运行划分同时改变了目标力，报告必须保留此限制。新权重明确标记 `offline_only_not_owner_integrated`，不能交给旧部署加载器。在线推理适配与全程 Student 执行链仍待完成。
