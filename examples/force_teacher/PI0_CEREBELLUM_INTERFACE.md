# π0 与小脑连接审查及接口方案

2026-11-13 修正：目标力与任务一起输入语言；本页目标输入段落已按用户要求修正，其余代码定位保留初始审查快照。力条件、异步观察、Owner 库桥接和数据准备已有离线实现，见 [当前实现交接](PI0_OFFLINE_INTEGRATION.md)。原文“待实施/会丢字段”等描述是修改前状态；真机启动接入仍未完成。

日期：2026-11-12。性质：只读代码审查和待实施方案。没有启动客户端、服务端、模型或设备，没有修改生产控制代码。配套：[最小改动清单](PI0_CEREBELLUM_CHANGES.md)、[可填写采集表](PI0_CAPTURE_SHEET.md)。

## 1. 结论与官方版本依据

当前项目有官方来源的 π0 异步推理，以及项目扩展的 B601 力控小脑；没有发现把两者连接起来的运行入口。传输、π0 模型、数据集和处理流水线都可以复用，缺的是观察传递、动作接入和明确的力条件输入。

- 本地 HEAD：`9cc5eb38e1ee17bd181772a89f8a264298e720a2`，含已有未提交修改。
- 本地 `upstream/main`：`b6ec0060779550c0a157ae34feb89e0cf86012a8`（2026-09-10）。本轮比较此固定版本：`src/lerobot/policies/pi0/`、`async_inference/robot_client.py`、`policy_server.py`、`configs.py`、`transport/`没有差异；`async_inference/helpers.py`只有已有的特征路由钩子改动（5 行增加、1 行删除）。
- 已在线核对官方固定版本的 [RobotClient](https://github.com/huggingface/lerobot/blob/b6ec0060779550c0a157ae34feb89e0cf86012a8/src/lerobot/async_inference/robot_client.py) 和 [π0 模型](https://github.com/huggingface/lerobot/blob/b6ec0060779550c0a157ae34feb89e0cf86012a8/src/lerobot/policies/pi0/modeling_pi0.py)。本文实现定位以本地同版本源码为准。
- 当前官方 [Remote Inference 文档](https://huggingface.co/docs/lerobot/main/remote_inference)已经将旧 `async_inference` 入口替换为 `lerobot-policy-server`、`lerobot-rollout` 和 remote/Zenoh 路径。本文选择复用当前仓库所含的官方版本；本轮不混入上游升级。将来升级需要整体迁移，不能把新文档参数直接套到当前 gRPC 客户端。
- 力传感器 Sidecar、Owner、Teacher 与小脑是本项目扩展，不把它们称为官方现成功能。B 组力条件输入也是待实施扩展，不是 π0 原生已经支持的能力。

## 2. 找到的旧 π0 运行线索

位置：`C:/Users/BEAR/Desktop/lerobot/logs/`，不是当前项目的小脑输出目录。

`robot_client_1783667144.log` 第 130 行记录 2026-07-10 的实际启动参数，第 35174 行起有收到动作的记录：

| 项目       | 日志记录                                                                                               |
| ---------- | ------------------------------------------------------------------------------------------------------ |
| 客户端     | 官方 `async_inference.robot_client` 路径                                                               |
| 机器人     | `so101_follower`，COM13，`my_follower`                                                                 |
| 模型       | `pi0`，服务端 CUDA                                                                                     |
| checkpoint | `/cluster/home/USER/nvme/runs/pi0/pick_tissues_bs32/checkpoints/050000/pretrained_model` |
| 任务       | `Pick up the green tissue pack`                                                                        |
| 相机       | `front`、`side`，640×480，30 fps                                                                       |
| 动作       | `actions_per_chunk=30`、客户端 `fps=30`、`chunk_size_threshold=0.5`                                    |
| 地址       | 客户端看到 `127.0.0.1:8080`                                                                            |

同日其他日志出现过客户端 10 fps。以上只证明当时的配置及动作接收；不证明任务成功或可靠延迟。地址可能涉及转发，但本轮未找到对应隧道配置，不能据此断言服务端物理位置。当前 checkpoint 是否仍存在、服务端安装版本及模型配置未远程查询。

当前项目 `logs/robot_client_*.log` 中读到的 `localhost:9999`、`policy_type=test` 是测试日志，不当作真 π0 运行证据。旧 SO-101 checkpoint 的动作维度、关节顺序和单位不能自动解释为 B601 七轴；本轮不把它指定为 B601 部署权重。

## 3. 当前真实代码路径

```mermaid
flowchart TD
  R[官方 RobotClient: robot.get_observation] --> O[TimedObservation: pickle + gRPC]
  O --> P[PolicyServer: prepare_raw_observation + preprocessor]
  P --> M[PI0Policy.predict_action_chunk]
  M --> A[postprocessor + TimedAction 队列]
  A --> S[RobotClient: robot.send_action]
  L[本地 102 主臂采样] --> I[OwnerService.submit_arm_intent]
  I --> F[ForceRuntime: 关节和因果力快照]
  F --> C[小脑 observe / predict]
  C --> T[夹爪候选替换 → 既有 Safety → B601 提交]
  F --> D[Teacher recorder: Dataset + 视频 + Raw/Sync]
  A -. 待连接 .-> I
```

关键定位（行号是本轮快照，后续可按函数名查找）：

| 所属           | 本地文件与函数                                                             | 已核实行为                                                                                                   |
| -------------- | -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| 官方异步客户端 | `src/lerobot/async_inference/robot_client.py:100,383,421`                  | 构造时直接创建并连接 Robot；循环取观察、发请求，再直接 `robot.send_action()`                                 |
| 观察转换       | `src/lerobot/async_inference/helpers.py:148`                               | `prepare_raw_observation`只返回 state、images、task；当前会丢掉 tactile 和 force_target                      |
| 服务端         | `src/lerobot/async_inference/policy_server.py`                             | `_predict_action_chunk`调用预处理、`predict_action_chunk`、后处理；`_time_action_chunk`按服务端 fps 安排动作 |
| π0 模型        | `src/lerobot/policies/pi0/modeling_pi0.py:529,1048,1076,1094`              | `prepare_state`只读 `observation.state`；状态投影经 `embed_suffix`进入动作专家；训练和推理共用此路径         |
| 模型特征配置   | `src/lerobot/policies/factory.py:339`                                      | 自动推断输入排除 tactile，B 必须显式声明；仅声明特征还不能使模型读取它                                       |
| 本地提交       | `src/lerobot/force_control/owner.py:265,405`                               | 接受带时间的度数意图；`CachedRobotProxy.send_action`明确不支持直接发送                                       |
| 小脑执行       | `src/lerobot/force_control/runtime.py:1411`                                | 小脑主要替换已对齐保力阶段的夹爪候选，手臂仍来自外部意图                                                     |
| 意图来源       | `src/lerobot/force_control/runtime.py:793,1579`                            | hybrid 输入仍要求 leader 元数据；手臂动作来源目前写为 teleop。不能把 π0 动作伪装成主臂采样                   |
| 采集           | `src/lerobot/force_control/demonstration.py:312`、`capture_contract.py:58` | 已有七轴 state、action、pre-safety 候选、tactile、force_target、task 和相机/力时间关联                       |

因此，不能只把 `robot.send_action`替换一个函数就宣称接通：客户端生命周期、观察入口、动作时间、hybrid 夹爪意图和来源标记都要明确。

## 4. 建议接口：保留现有格式，补齐缺失的传递

### 4.1 大脑观察

下面是张量语义示例，不是已经实现的新 RPC。继续使用官方 `TimedObservation`和 gRPC bytes 传输，现有 protobuf 无需因增加观察字典字段而改版。

| 字段                                 | 形状/单位                           | 来源与使用                                                                                                      |
| ------------------------------------ | ----------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `observation.state`                  | float32[7]，deg                     | `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_yaw, wrist_roll, gripper`；纯机器人状态             |
| `observation.images.front`、`.wrist` | RGB uint8[H,W,3]，模型前处理转 BCHW | 当前相机绑定请求 640×480、50 fps；角色按实际安装填写，checkpoint 映射显式配置                                   |
| `task`                               | 字符串                              | 包含目标力的完整大脑语言指令；小脑继续接收数值控制目标                                                          |
| `observation.force_target`           | float32[1]，N                       | 仅用于小脑和数据记录；训练读取时转成 task 文本，线上桥接不单独发送给 π0                                         |
| `observation.tactile`                | float32[2]，N                       | `[left.normal_force,right.normal_force]`；B 读入，A 不进入模型计算                                              |
| 观察时间关联                         | 本地 monotonic ns、序号             | 保留 decision/frame anchor、各相机时间、力 timestamp/arrival/sequence；用于对齐和证据，不作为阶段标签偷偷喂给 A |

在线读取 Owner 已发布快照及相机缓存，复用当前因果选择规则；不要另开 B601 串口读者或另采一次力来组成同一观察。网络传输在 Owner 50 Hz tick 外进行。相机完整帧用于推理，现有 UI 小预览不能当作模型输入替代品。

### 4.2 π0 动作到本地执行

```text
官方 postprocessor 的动作块
  → 官方队列按动作步选出一个七轴绝对度数目标
  → OwnerService.submit_arm_intent(...)
  → 六轴位置意图 + 夹爪开合意图
  → 当前接触生命周期选择夹爪执行者
  → Student 在保力阶段提供夹爪候选
  → 既有 Safety 与 B601 提交
```

- 动作维度仍是 7；不把目标力塞入第八个动作，不把夹爪角度解释成力。
- 小脑数值目标沿用现有任务/参数命令和记录。π0 的目标写在语言中，A/B 接收相同语言；目标切换时上层同步更新语言与小脑命令。
- 建议桥接输入是后处理完成的绝对 degree 目标。若 checkpoint 开启 relative actions，则由官方后处理还原；桥接层不再手工加一次当前关节值。
- 夹爪位置仍表达自由阶段的开合与释放意图，力控阶段由小脑执行。复用既有 FOLLOW/接触/退出逻辑，增加真实的 `policy`来源支持；不要生成假的 leader sequence/raw 测量。
- 本地记录 `source=policy`、checkpoint 标识、观察 ID、动作块/步 ID、实际提交版本。字段尽量复用 `arm_intent_metadata`，并使 `action_sources`准确报告来源。
- `TimedAction.timestamp`是由观察时间加步间隔得到的计划时间，不是服务端完成推理或网络发出的时刻。不能直接当作 `captured_ns`，更不能转成跨主机 monotonic 时间。
- 桥接显式保留本地原观察锚点及计划消费步。既有意图时效按真实来源年龄处理；到达或重复投递不刷新来源年龄。当前预算能否覆盖远程周转和动作块需用离线延迟注入先检查；不在本文预设放宽数值。
- Owner 50 Hz、数据主帧 50 Hz 已有合同；大脑推理完成频率由实测决定。模型动作间隔取训练采样间隔，客户端与服务端一致，不能照抄旧 SO-101 的 30/10 fps。本轮方案先使用 B601 数据原有 50 Hz 动作语义，后续若降采样需明确训练和消费的共同间隔。

### 4.3 当前小脑接口保持不变

`causal_contact_observation_v1`：20 帧，每帧 9 特征加有效位；9 特征为左右力、平均力、目标力、力误差、参考超前、dt、力年龄、接触估计。CPU GRU 输出闭向为正的 deg/s，再按真实上一发送参考换算位置。Shadow→Student 保留连续有效历史；真正重置沿用当前规则。

语言、π0 动作块、事后任务结果不塞入该历史。A/B 用同一 checkpoint。直接 Student 无接触启动的首次接触对齐仍是已知缺口；本文不以接口连接解决或掩盖它。官方也没有这个小脑模块。

## 5. 最小模型改动：复用官方 state_proj

以下目标输入语义已于 2026-11-13 按用户要求修正，并完成离线代码修改；不是效果已验证的研究结论。

当前 `max_state_dim=32`，七轴状态会补零后经 `state_proj`进入动作专家。建议在 `PI0Policy.prepare_state`里构造临时条件向量，再使用同一个 `state_proj`；不增加另一套网络，不改 flow matching、action expert 或动作输出头。

```text
默认官方行为： pad(q[7], 32)
A：             pad(q_norm[7], 0, 0; 32)；目标力在 task 语言中
B：             pad(q_norm[7], left_norm, right_norm; 32)；相同目标力语言
```

实际力拼接仅发生在模型内部局部张量中。Dataset 保留数值目标以服务小脑和记录；训练预处理将目标转成语言并移除数值字段，线上 RPC 不单独发送目标力。不得使用 rename processor 将 tactile 搬进 state。A/B 使用相同状态槽位、相同网络参数规模和相同目标力条件。

配置 `force_conditioning`：默认 `none`、A 为 `language`、B 为 `language_tactile`。目标力经语言拼接和官方 tokenizer 输入；state 与实际 tactile 使用训练会话的归一化统计。A 的两力槽在归一化后置零，不是向传感器数据写零，也不依赖实际力生成接触标签。

默认模式必须保留旧 checkpoint 输入行为。启用的新模式需要匹配训练；形状没变不代表旧权重已经学会读力。A/B 从同一个适合本次微调的官方 π0 基座开始，使用相同训练会话、步数、可训练层和配对随机种子，分别微调。首轮不同时切换 π0.5 或更换小脑。

大脑能够改变六轴动作和夹爪意图，才有可比较行为。采集完整抓取/移动/放回任务；固定手臂保力只能用于数据通路和局部控制检查，不能单独支持大脑力输入有收益。

## 6. 还需处理的两项实际连接问题

1. **hybrid 来源目前绑定主臂。** 最小修正应让同一夹爪意图路径区分 teleop 与 policy，复用已定义的开合/接触状态转换，并准确标注来源。不是添加新控制器。此项没完成前，只能做离线桥接，不能称为完整自主任务入口。
2. **官方旧服务端按关节距离过滤相似观察。** 力变化而关节几乎不变时，B 的新信息可能没有触发推理。首轮 A/B 应共用一次固定观察提交规则：在已有补充队列请求点，二者都用同样的 `must_go`语义让最新请求进入推理；不只给 B 加力触发器。保持客户端/服务端帧步一致，测试重复步与最新队列行为。这里是调度对照条件，不是新增安全门槛。

## 7. 本轮交付和核对范围

已完成源码路径审查、官方版本比较、历史日志定位、字段映射与配套文档。未执行 π0 模型、旧日志动作、硬件操作或新的训练。已检查本轮文档相对链接、代码围栏、24 个唯一计划段及每会话单一 split，并解析所引用 Python 源码。

另从当前 `helpers.py`提取实际 `prepare_raw_observation`函数进行隔离检查：仅替换上游 frame/state 辅助函数、不导入应用模块，输入包含 state、target、tactile、task，输出只有 state、task，确认数值力字段在该转换点丢失。此检查没有验证图像处理或整个服务端。源码 SHA/mtime 和检查结果在 [verification.json](../../outputs/pi0_interface_audit_20261112/verification.json)。本轮没有运行 pytest 或真实模型；文档与隔离检查不代替后续功能验收。

尚未核实：历史远端 checkpoint 当前状态、隧道拓扑、B601 大脑权重、真实远程延迟、B 组训练效果。它们不阻止先按现有 Teacher 采集路径准备完整示范。

设计方法使用 experimental-design Skill（会话划分和单因素 A/B）及 Ducktor 的证据边界规则；方法来源：Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065)。本轮在线核对作者和版本；该文不是力融合有效性的证据。
