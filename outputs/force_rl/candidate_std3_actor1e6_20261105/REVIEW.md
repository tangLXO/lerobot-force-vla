# 已授权候选分支

用户已在本轮明确授权应用本候选的低探索与低 Actor 学习率设置，并继续真机验证。该候选已用于 run `10db4814a1ad41dd8b16f5911497c79e`，应用核对见 application_audit.json。

本次尝试的三个控制点依次为 DISABLED、ARMED、FAULT。在进入运动阶段前，因 X518 缺少满足 freshness 与因果性条件的力样本而结束。实际发送状态、q_sent、速度标签、submitted_action 及 RL 预测均为零次，启动证据为空，production_arm_authorized=false。前两个控制点的未发送候选仅等于当前参考位置，增量与速度均为零。此 run 未产生候选策略闭环数据。

与原 run `2c42cf30d63c41d79d8905256b5f89d2` 逐字段比较，硬件、I-P、Safety、通信与控制时序、标定、原上位机参数以及 ±3000 °/s 动作映射均一致。运行 profile 的变化仅为候选 checkpoint、RL settings 与新 trace 的路径，RL 参数差异仅为下列五项。

完整配置见 config.json，派生 BC checkpoint 见 best.pt，验证结果见 candidate_report.json。

候选沿用原 BC 编码器、融合层和均值通路，确定性输出逐样本保持一致。动作映射和硬件边界保持 ±3000 °/s。仅重新初始化标准差头，并更改以下学习设置。

- 初始归一化标准差为 0.001，零附近对应 3 °/s。
- log_std 范围为 -9 到 log(10/3000)，对应 tanh 前物理标准差约 0.3702 到 10 °/s。
- Actor 学习率为 1e-6。
- 归一化动作分布的目标熵为 -5.5 nats，std 0.001 的 Gaussian 熵约 -5.4888 nats。
- 其他配置保持原值，包括 Critic 预热、温度、动作映射、奖励、目标调度和硬件条件。

离线更新从候选 BC 均值重新开始，复用真实会话保存的 Replay、已预热 Critic、Target 和 Critic optimizer。Actor 与温度优化器重新初始化。记录 0、1、10、100 次附加 SAC 更新下的均值漂移和标准差范围。

这些结果只描述现有观测上的网络输出变化。Replay 探针参与训练，不构成独立验证。该候选尚未完成物理闭环验证。小标准差并不限制确定性均值，均值仍可在完整动作映射内变化。
