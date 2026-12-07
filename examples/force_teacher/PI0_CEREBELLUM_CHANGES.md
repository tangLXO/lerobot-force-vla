# π0 与小脑最小改动清单

2026-11-13 用户修正：目标力输入语言，不占 π0 数值状态槽。以下相关条目已同步；数值目标保留用于小脑控制和原始数据记录。

后续状态：本清单的模型输入、传输、来源标记和数据准备已有离线实现，见 [当前实现交接](PI0_OFFLINE_INTEGRATION.md)。第 1 项的库接点已完成，Qt/Tk 真机启动和录制子进程全图共享尚未接入；下文保留初始实施清单，不作为当前全部待办。

日期：2026-11-12。状态：待实施。本轮只产出方案；所有生产文件保留当前版本。依据：[接口审查](PI0_CEREBELLUM_INTERFACE.md)。

## 1. 实施顺序

| 顺序 | 修改位置                                                                                | 必须补齐的内容                                                                                                                           | 复用内容                                                            | 离线完成标准                                                                        |
| ---- | --------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| 1    | `async_inference/robot_client.py`及现有 force_teacher runner 的接入处                   | 给客户端提供显式的观察供应和动作消费接点，默认仍用官方 Robot。B601 模式由现有 runner 管理 Owner；连接/关闭不可再次打开或关闭电机         | 官方握手、gRPC、动作队列、预取和队列合并                            | fake Owner 收到同序动作；客户端默认路径仍通过原测试；网络等待不占 Owner tick        |
| 2    | `async_inference/helpers.py`、`configs.py`                                              | `prepare_raw_observation`保留显式声明的实际 tactile；目标力随 task 语言传递；真实快照按现有特征表打包；必要时传递配置中的相机 rename_map | `build_dataset_frame`、图像前处理、RemotePolicyConfig               | 原观察两力、目标在服务端与原值/顺序一致；A 不使用实际力，图像名称可映射             |
| 3    | 现有 runner 与 `force_control/runtime.py`，必要时涉及 `types.py`/`teacher.py`中输入语义 | policy 来源经 `submit_arm_intent`进入；hybrid 输入支持真实 policy 夹爪意图，来源不伪装成 leader；修正当前手臂统一写 teleop 的记录        | Owner mailbox、当前自由跟随/接触/退出流程、Student 候选替换、Safety | 六轴来自 policy；保力时夹爪来自 Student；开向意图按现有退出规则处理；遥操作行为不变 |
| 4    | `policies/pi0/configuration_pi0.py`、`modeling_pi0.py`                                  | 显式条件模式；`prepare_state`仅构造实际力槽；目标力走 tokenizer；训练和推理走同一路径                                                    | 32 维 state_proj、动作专家、flow matching、动作头                   | 默认输出兼容；A 改变实际力时输入不变；B 对力槽有非零梯度路径；两组布局相同          |
| 5    | `policies/pi0/processor_pi0.py`及实验训练配置                                           | 训练时将记录目标转成语言并移除数值字段；归一化只处理 state/实际力；两组语言一致；保存模式和组件顺序                                      | 官方 processor pipeline、训练入口、Dataset                          | 保存/加载处理器一致；state 永远保持纯机器人 7 维；不修改全局自动加入 tactile 的规则 |
| 6    | `async_inference/policy_server.py`或请求发起处                                          | A/B 使用共同的请求准入规则；明确观察关联 ID 与动作块/步关联，日志补足实际收发和消费时刻                                                  | latest observation queue、TimedObservation、TimedAction             | 关节不动而力变化的已请求观察可被处理；A/B 调度规则相同；source age 可追溯           |
| 7    | 现有采集和训练读取配置                                                                  | 引用表内 session→episode 映射；按会话切分；先确认 Teacher-only 控制日志能否构造小脑所需预决策历史                                        | Teacher recorder、LeRobotDataset、Sidecar、原验证器                 | 同一原件构造 A/B 输入；不会跨 episode/真实历史断点拼窗口；缺字段明确列出            |

上表路径默认以 `src/lerobot/`为根。只在接点确实不适合现有文件时新增一个薄桥接文件，不复制整套官方客户端或控制循环。

## 2. 接入的具体边界

- 客户端初始构造调用 `make_robot_from_config().connect()`；新接点要包括生命周期和观察/动作调用，不能把 recorder-only `CachedRobotProxy`直接传入后绕开其发送约定。
- 用相机缓存的完整帧、Owner 状态和同一观察锚点选中的力组包。录制子进程当前只暴露小预览；应复用现有相机缓存类或增加完整帧读取接点，避免同一相机两个采集者。
- 大脑每步七轴角度输出经过官方后处理后再提交；六轴不由小脑改写。夹爪保力阶段不叠加 π0 角度增量和 Student 力控增量。
- 原观察锚点、网络到达时间和计划动作时间分别保留。模拟延迟先核对既有意图 TTL 能覆盖哪些动作，不新增自动调大时限、动作补发或 Teacher 兜底。
- 训练 label 首轮使用已有 `action[7]`，即成功提交目标；`teacher.action_pre_safety[7]`保留用于筛选/诊断。不要在 A 用一个标签、B 用另一个标签。
- 小脑 Teacher 数据适配与部署回放资格分别核对。Teacher-only 日志不含 Student 预测，不能宣称它通过了 Student 预测回放；若已有预决策字段足够，可由离线训练读取器构造历史，不改写原日志。

## 3. 必要验证，按修改范围执行

| 检查           | 使用的现有测试位置或新增小用例                                                | 判断内容                                                             |
| -------------- | ----------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| 官方客户端兼容 | `tests/async_inference/test_robot_client.py`、`test_policy_server.py`         | 默认创建/连接、图像和任务、队列合并、服务端调用保持可用              |
| 力字段通路     | 在 async 测试中加 fake 观察                                                   | 左右顺序、含目标力的 task、batch 维度和相机 rename；传输后值一致     |
| π0 条件输入    | `tests/processor/test_pi0_processor.py`、`tests/policies/pi0_pi05/`相关小测试 | 默认兼容；训练/推理共享 prepare_state；梯度路径及 processor 保存加载 |
| Owner 接入     | 现有 `test_runtime.py`、`test_hybrid.py`、`test_causal_student.py`            | policy 来源、单一提交者、夹爪退出/接管、历史继承和源时效             |
| 数据           | `test_capture_annotations.py`、`test_capture_trace.py`及采集验证相关用例      | state/tactile 分离、实际动作与候选区别、会话映射和因果窗口           |

本轮没有改这些文件，也没有运行上述功能测试。实现时先跑相关检查；涉及 runtime 后再跑 force_control + force_rl 模块回归，按轮报告，不累加重叠通过数。

## 4. 明确不属于本次接入的工作

传感器驱动、Sidecar 存储布局、保护阈值、重试/恢复机制、Student 权重、GRU/Flow 比较及 π0.5 升级不作为连接的附带改动。直接 Student 首次接触对齐单独处理；它没有被本方案修复。

现场采集可以先使用现成的 Teacher 遥操作入口，不依赖以上 π0 桥接开发完成。新 B601 大脑微调、网络时序测量和自主任务验收在后续实施阶段开展。
