# 大小脑任务接口 1.0.0

两个会话使用原项目 `C:\Users\BEAR\Desktop\lerobot-force-vla`。算法类型的唯一入口为 `lerobot.force_student.task_condition`，数据入口为 `lerobot.force_student.pilot_data`。冻结清单为同目录的 `DATA_CONTRACT.json`。接口版本和模型权重版本分别记录。

| 谁提供或消费 | 字段及含义 |
| --- | --- |
| 工程层提供身份 | 复用 `lerobot.force_control.async_plan.Attempt(task, revision, grasp, owner_epoch, object_id)`。当前任务版本、抓取周期及 Owner 代次限定许可范围。对象身份供路由和评估；学习模型从原句与观测自行决定对象。 |
| 大脑输出 | 每个 `TaskIntent` 包含原观察的 `sequence, source_ns`（本地主机单调时钟 ns）、`producer`（模型/规则及权重版本）、`interface_version`、`condition`、`mode` 和两项独立置信度 `grasp_probability, release_probability`。空值表示该源未提供该项，旧包、缺包与低抓取置信度均不构成释放事件。 |
| C0 / C1 / C2 | C0 为外部提供的正确模式和目标，供诊断。C1 的 `target_force_N` 为大脑预测的牛顿数。C2 的 `latent` 为 8 个有限浮点数，`target_force_N` 为空，生产者标识同时确定编码器版本。语义歧义时允许缺少任务条件。真实目标、由真值导出的力误差及正确对象不进入 C2 推理。 |
| 跟随与反馈 | `position_follow` 请求接近、开夹或释放，`force_feedback` 请求建力、持稳或恢复。这里的模式是当拍意图。现场触阈、纯重置、当前执行者及实际开夹另行记录。原六轴块沿用 `ArmReply`，位置跟随的夹爪参考携带自身来源。A6 的该参考为空。 |
| 小脑输入 | 当前任务条件，控制拍的真实间隔，此前成功提交的参考，本拍实测夹角，已到达的双指力、实角及命令历史，还有各自的时刻和有效掩码。原生双指力按左右顺序、单位 N，实角与命令用设备角度。每个模态在同次抓取中按时间选取，启动时保留实际长度。预接触到纯重置的有效历史可连续使用。换周期或异常中断后重新开始。 |
| 小脑输出与执行 | `FeedbackAction.delta_close_deg` 为闭合正向的度/拍。绝对候选 = 前次成功提交角 + 闭合符号 × 增量。纯重置只建立参考，下一有效拍才消费学习修正。Owner 唯一提交，负责过期、撤销、范围、模式切换和保护，输入历史只在成功提交后推进命令。 |

在原项目环境中，对 JSON 调用 `TaskIntent.from_payload(payload)` 校验版本、条件及概率。对一条反馈调用 `FeedbackAction(delta).absolute_target(q_prev_sent_deg, close_sign)` 可复核参考。可读回的首个真实样例见 [data/interface_c0.json](data/interface_c0.json)，含已保存的观察、成功提交与还原结果。身份中的抓取编号使用录像的 episode UID，任务版本与 Owner 代次是离线回放设置；示范的真值模式不提供独立抓取或释放许可概率。
