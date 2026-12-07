# 原冻结 BC 在更窄速度范围内的只读预检

**现有共父 BC 可在开、闭各 4°/s 的开发草稿配置下通过断开设备的 `--check`。** 生效动作尺度仍与原配置逐字段一致，开、闭归一尺度均为 3000°/s。加载的监督权重是 `bc:0e18913e271b`，SHA-256 为 `0e18913e271b7c75d54e5961cf95d5245f41f1b20595298e3c5740097b9f9d6a`。本检查没有创建运行目录、连接设备或启动学习。4°/s 取自已有草稿的 Safety 速度上限；只读检验使用临时试验表，现场操作与保护审批仍以实际使用者审定的完整配置为准。[完整生效设置和原件指纹](bc_check.json)

| 路径 | 实际动作和保护 |
| --- | --- |
| 原检查点与动作单位 | 加载器逐项核对传感历史、归一化、网络与动作尺度。`predict_speed` 将 Actor 输出按训练尺度解码为闭向为正的 °/s。 |
| 冻结 BC／完整 SAC／受限残差 SAC | 原决策 V3 路径对完整速度，或对父 BC 加残差的**合成速度**，应用总 `proposal_limit_deg_s`。按控制间隔（至多 20 ms）积分为度，再以原 `close_sign` 加到上一成功参考。长于 30 ms 的实际控制或决策间隔触发停止。25 ms 的软件例中，2°/s 的上限只积出 ±0.04°，按实际间隔换算为 ±1.6°/s。 |
| 原 GRU、预载和经典组 | 原 GRU 冻结评估在 Student 提议出口按同一 °/s 总上限积分。I-P 预载、静态／自适应 I-P 和旁路阶段执行各自原控制律；旁路模型预测不下发。共用 Safety 仍限制每条可发送命令。 |
| 唯一提交方 | ForceRuntime 对候选执行 `safety.apply`；成功提交用 `q_after_safety_deg`。各指原生过力、时效、位置、速度、加速度及现场已有保护仍由原链执行。真实预检没有驱动回执，不能据此推断夹爪位移或实际响应。 |

改动仅在 `RLConfig.validate_profile` 的动作速度验收。只有决策 V3、冻结会话、显式正有限总限速同时满足时，才按实际进入积分器的限速验收，且不得大于 Safety 较小的方向速度上限。缺少限速、训练会话和旧决策合同时继续按原检查点两方向尺度验收；对超出现场包络的原检查点，这些路径均被拒绝。原输入、BC 参数和归一化均未改。已训练的 V3 SAC 部署件还需满足它自己记录的总投影限速、残差父模型及来源合同；这一局部变化不解除那些条件。

```powershell
uv run --no-sync python outputs/b601_stage10/semantic_execution/frozen_admission/check_bc.py
uv run --no-sync pytest tests/force_rl/test_frozen_proposal_limit.py tests/force_rl/test_stage10.py -q --junitxml=outputs/b601_stage10/semantic_execution/frozen_admission/targeted.xml
```

25 项通过。包括单方向较紧限额、上述三个禁入情形、正反方向完整／残差速度经投影、积分和 Safety 的检查，以及过力反例。[测试结果](targeted.xml) · [预检脚本和临时表来源](check_bc.py)

