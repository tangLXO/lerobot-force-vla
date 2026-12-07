# π0 力条件与 Owner 离线接入

本页记录旧 π0 A/B 的实现。11 月 26 日已确定服务器大脑使用实测触觉，π0 和 π0.5 均为候选。若复用下文的 B 组，应单独核对训练输入是否保留原指令。旧处理器会将示范中当步的正确牛顿数写进提示词。[当前研究方向](../../RESEARCH_CHARTER.md)

日期：2026-11-13。目标力输入已按用户要求修正为语言；11 月 12 日的数值目标槽位方案已撤回。本页是[初始接口方案](PI0_CEREBELLUM_INTERFACE.md)的实现交接。保留当前仓库对应的官方 π0、处理器和 gRPC 队列；没有升级上游或修改实际硬件参数。当前打开的工作台未由本轮重启或接入新客户端。

## 已实现

| 项目         | 代码入口                                                                     | 当前结果                                                                                                                                 |
| ------------ | ---------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| π0 力条件    | `PI0Config.force_conditioning`、`PI0Policy.prepare_state`                    | `none`默认旧行为；`language`是 A；`language_tactile`是 B。两组目标力都进入语言，B 额外读取实际力                                         |
| 动作专家输入 | 官方 `PI0Pytorch.embed_suffix/state_proj`                                    | q 与实际两力槽在模型内部拼接，再补至 32 维；目标力不进入此向量；A 两力槽为零。未添加新网络或改变 flow matching                           |
| 远程观察     | `async_inference/helpers.py`                                                 | 线上完整 task 原样传递，桥接不发送数值目标力；实际 tactile 按 checkpoint 声明传入；基线仍排除实际力。相机尺寸查找支持配置中的 rename_map |
| Client 接点  | `RobotClient(..., robot=..., observation_provider=..., action_consumer=...)` | 外部资源由调用方管理；默认官方 Robot 路径不变                                                                                            |
| Owner 桥接   | `force_control/policy_bridge.py:OwnerPolicyBridge`                           | 读取既有 Owner 和完整相机缓存；调用 `submit_arm_intent`，不直接发送电机命令                                                              |
| 第一次观察   | `completed_tick_frame(..., include_action=False)`                            | 可在已有有效观察、尚未执行策略动作时取输入；正式录制默认仍要求完整提交回执                                                               |
| 夹爪意图     | `PolicyGripperIntent`、runtime/teacher                                       | policy 与 leader 测量分开记录；复用原接触/保力/退出规则。保力阶段只由 Student 替换夹爪候选                                               |
| 时序关联     | TimedObservation/TimedAction metadata                                        | 传递原观察锚点、Owner epoch、观察编号及动作步；记录客户端发送/接收/消费时间及服务端各阶段耗时                                            |
| A/B 请求一致 | `always_process_observations=True`                                           | 两组都在原有补充队列时机使用相同 must_go 语义，避免只按关节相似度丢掉力变化                                                              |
| 数据准备     | [prepare_pi0_ab.py](prepare_pi0_ab.py)                                       | 从实际会话 UID 生成官方 TrainPipelineConfig 的 A/B JSON；验证和测试清单单独保留                                                          |
| 训练统计     | `datasets.factory.selected_episode_stats`                                    | 新力条件模式仅使用选择的训练 episode 的原有统计，复用官方 aggregate_stats；不改写源数据                                                  |

固定输入布局：

```text
数据记录：state[7]、force_target[1]、tactile[2]；训练时 force_target 转成 task 文本后移除
大脑语言：例如“目标夹持力：3 N。抓取瓶子”，经官方 tokenizer 输入两组
A 内部向量:   [q_norm(7), 0, 0, padding(23)]
B 内部向量:   [q_norm(7), left_norm, right_norm, padding(23)]
输出:         七轴 degree 动作块；目标力不是动作的第八维
```

机器人状态和实际力分别经官方 normalizer 处理，目标力在分词前按原始 N 值写入语言，不做数值归一化。`FeatureType.STATE`在这里用于数值归一化分类，不会把 tactile 改名或写入 `observation.state`。训练预处理的统计、语言拼接步骤和条件模式随 checkpoint 保存。加载官方基座处理器时也会插入这一语言步骤。

训练数据中若 task 含 `{force_target}`，按当前帧目标替换，例如“以 {force_target} N 抓取瓶子”；旧的普通任务文本会加上“目标夹持力：3 N。”前缀。线上桥接不发送 `force_target` 字段，使用调用方已经写好的完整语言指令，不从实际测量力推断目标。小脑的数值目标仍走现有控制命令；本次没有新增自然语言解析器或改变它。目标切换时，上层应同步语言指令与小脑目标。

旧 `target/target_tactile` 配置对应已撤回的数值输入语义，需要用当前生成脚本重新生成；不静默重解释旧 checkpoint。

## 调用方式与范围

本轮完成的是可注入已有 Owner 的库接口与模拟验收。下面是组装关系，不是已经运行的真机入口：

```python
from lerobot.async_inference.robot_client import RobotClient
from lerobot.force_control.policy_bridge import OwnerPolicyBridge

# owner 与 camera_capture 由原应用管理，桥接层不打开设备。
bridge = OwnerPolicyBridge(
    owner, camera_capture.buffers, recording_config,
    checkpoint=client_config.pretrained_name_or_path,
)
client = RobotClient(
    client_config,
    robot=bridge,
    observation_provider=bridge.observation,
    action_consumer=bridge.consume,
)
```

A/B 共用客户端 `fps=50`、服务端 `fps=50`、`aggregate_fn_name="latest_only"`和 `always_process_observations=True`，动作步长匹配本轮原始 50 Hz 数据；这不是声称 π0 推理每秒完成 50 次。网络工作位于 Owner 线程外。`client.stop()`关闭自身网络，不关闭调用方的 Owner 或相机。

**尚未接入现有 Qt/Tk 的真机启动流程。** 当前 B601 七轴启动仍使用已有主臂校验流程，新桥接没有把 policy 元数据伪装成主臂证明来通过它；录制子进程也尚未向策略客户端提供共享的全分辨率图像。现有库可以接收外部已经提供的 Owner/相机缓存，后续实机入口需把这两处应用生命周期接上。没有为此新建第二套总线控制或自动接管正在运行的会话。

原观察年龄贯穿队列；迟到动作仍按现有 `command_ttl_ms`处理。多动作来自同一观察时，policy 的动作步序号可以增长而原观察时间保持相同；主臂测量原有严格时间/序号规则保留。不要用重新入队时间刷新原观察年龄。服务端耗时使用服务端自己的时钟差；两台主机的 monotonic 时间不能相减。

## 从采集表生成 A/B 配置

1. 使用 [采集表](PI0_CAPTURE_SHEET.md)登记真实 episode UID。
2. 复制并填写 [pi0_sessions.template.json](pi0_sessions.template.json)。同一个实际 control `run_uid`不能被改名成不同 session 后分到 train/test。
3. 在数据目录之外输出配置。以下命令仅生成文件，不加载 checkpoint、不训练、不连接设备：

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
uv run --no-sync python examples/force_teacher/prepare_pi0_ab.py --root C:/data/new_capture --session-map C:/data/session_map.json --output C:/data/pi0_ab_prepared --base lerobot/pi0_base --steps 1000 --seed 42 --batch-size 8 --device cpu
```

`1000`是配置生成示例，不是效果已验证的训练预算；`--steps`必须由调用者明确填写。脚本默认 CPU，指定其他设备时沿用官方配置的设备解析；正式训练前查看导出的实际 device。Windows 生成文件后迁移到 Linux 时，数据和输出路径需要对应目标主机；Hub 模型 ID 保持正斜杠。

输出 `train_A.json`、`train_B.json`和 `split_and_stats.json`。两组只有力输入模式/声明和输出目录不同，训练 episodes、seed、步数、batch size相同。两组 `dataset.eval_split=0`，不触发官方按任务/episode 自动切分；validation/test 列表用于后续独立评价。实际训练仍使用官方入口，但本轮没有启动。

## 真实旧数据审查

本轮实际检查了 11 月 3 日的 3 N 和 5 N 两个数据根目录，共六段示范。原验证器均通过（`verify_video=False`，未重新解码视频），保留输入文件大小/mtime及 JSON/JSONL SHA。

- 3 N 三段来自同一 `run_uid=87c39161-3ad2-4e96-b8d5-ae7a28cb9582`；5 N 三段来自同一 `run_uid=82fb8e0b-0e23-4291-a4f3-719b880d9f48`。
- 已有七轴、双相机、目标力和双指力字段。实际完成了一次“旧 3 N 全部作为训练、验证/测试为空”的 A/B 配置生成检查，没有开始训练，也没有产生独立评价。
- 六段均无新 `student_observation`，普遍缺少 `student_mode_before/student_mode/contact_alignment_before/gripper_action_source`。有效力特征不等于具备完整新因果历史证据；没有补造这些字段，也没有将它们冒充新合同回放样本。
- 这些是既有训练数据，不能在本轮重新称作独立验证或新物体泛化数据。

原始审查和测试记录见 [本轮报告](../../outputs/pi0_owner_integration_20261112/REPORT.md)。

## 尚未完成的现场/训练工作

新六会话采集、匹配 B601 的 A/B 微调、远程实际延迟、完整自主任务入口与真机 A/B 评价仍待执行。直接 Student 首次接触对齐的原缺口也保留。本轮未修改 Safety 阈值、自动恢复、Sensor Sidecar 格式或小脑权重，没有新增 Teacher 兜底。

## 2026-11-16：语言目标工程接线基线

新增 [verify_language_owner.py](verify_language_owner.py)，在同一假 Owner 会话中验证 3 N → 5 N 语言模板、实际 causal GRU 输入目标与七轴提交来源。使用已有 run006 seed42 权重，六轴来自脚本策略，数值目标由严格模板解析器提供。task_id、revision、原始语言、解析来源和目标命令版本随策略意图进入原生日志；夹爪候选来自 Student，再经过原 Safety。

最终 25 / 26 次提交、51 个窗口零容差回放、原生日志校验及 115 项专项测试通过。见[验收报告与复现命令](../../outputs/language_owner_20261116/REPORT.md)。这是独立离线入口，未接入 Qt/Tk、网络 π0 或真实 Owner 线程；单线程提交顺序不代表实时并发任务切换原子性。没有证明 π0 学会数值理解、实际抓放或首接触。首接触和现场保护确认前不上机。
