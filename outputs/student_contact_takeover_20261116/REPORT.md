# 接触触阈当拍由小脑接替I-P

2026-11-16。用户要求：触发接触阈值后一次重置目标，立即换到小脑力控制。本轮完成软件修改与离线测试，没有连接或操作硬件，没有改权重、增益、安全限值或训练预算。

## 当前执行方式

选择Student模式，从FOLLOW或APPROACH开始：

1. 接触前跟随/接近行为保持原样，APPROACH原有P制动仍存在。
2. 达到接触阈值的同一拍，小脑读取真实当前观察并输出速率。只撤销旧参考的闭向超前，已有开向参考保留。
3. 候选为 `q_prev_sent + close_sign * (delta_contact + network_rate * dt)`。I、P、设定值增量在实际Student候选中全部置零，切换当拍不再执行Teacher力控制。Teacher仍用于原状态机/候选预计算，其I-P计算值不进入最终动作。
4. Safety和驱动仍用真实上次发送目标检查总增量。后续候选为 `q_prev_sent + close_sign * network_rate * dt`，不追补被限幅的参考重置。

真实q_prev_sent同时保留在网络输入和Safety输入中。重置只作用于动作输出基准，没有将未发送位置冒充执行结果。网络输入合同、维度、归一化和特征顺序未变。

Teacher模式仍执行原来的一次重置加I-P；Shadow现在也记录触阈当拍的网络建议，但实际仍由Teacher执行。Student推理失败走原故障路径，不回退Teacher。直接force启动仍从FORCE_TRACK开始，不新增接触检测重置。

## 日志与回放

新增可选字段 `student_contact_reset` 标识同拍参考重置预测。`delta_contact_deg` 是参考重置量，`delta_student_deg` 是网络增量，`delta_raw_deg` 是两者之和；切换当拍 `u_raw_deg_s` 包含重置量，不能等同 `student_prediction.rate_deg_s`。

因果回放依据新标识计算输出参考，检查原始行与预决策快照标识一致。无此字段的旧日志继续采用接触当拍只观察的旧行为，不补造预测。既有训练标签筛选不改，新Student动作不作为Teacher标签。

## 已完成验证

- 专项347项通过。覆盖神经网络对象的短历史推理、FOLLOW/APPROACH同拍接管、双闭合方向、开向参考保留、限速后实际发送基准、后续不追补、无I/P叠加和推理错误无Teacher回退。
- 模拟Owner原生日志校验通过，窗口、速率和候选零容差回放一致；旧接触日志兼容及新标识篡改拒绝测试通过。相关测试禁止网络与真实设备连接。
- 定向pre-commit及diff检查通过。
- 现有真实run006 regression causal seed42权重加载、CPU预热通过，SHA256为b2dce30dcd3944517a3676122f413f337c24f256624b5ff239614a348cc3fdd9。见real_checkpoint_load.json。这只证明加载兼容，不是接管性能验证。
- 力控制与RL模块回归2539 passed、5 skipped、0 failures/errors，273.57秒，见regression.xml。3条warning来自既有record_property与xunit2格式兼容提示。专项和模块有重叠，不累计通过数。未运行全仓测试或真机测试。

## 证据边界

首次接触时因果历史可能只有1帧，其余为带无效位的补零；已有权重是否能处理首次力突变、短历史和参考重置后的状态尚未完成真实闭环验证。网络仍可能输出大的反向动作，不能根据移除I-P推断回冲已解决。

这次没有改造最近D离线网络的加载合同，也没有重新启动旧数据结构搜索。生产修改为runtime.py、force_student/data.py、causal.py和causal_replay.py；Teacher与Safety实现未改。

本报告由AI整理；写入论文前应逐项核对原始测试及权重证据。
