# B601 大脑联合离线推理

一次调用读取同一源时刻的双摄、原句、七轴实测位置、当前双指力和已到达的原生触觉窗口。轨迹候选和当前许可共用一个 π0 实例、一次双摄语言前向和一次 18 维历史编码。轨迹专家消费该前向的 KV 缓存，两个许可头消费同一次前向的上下文。数值力读出使用同一个骨干再编码一次原句，只读取文本。

学校 `~/work/force-vla/runs/` 下的 `b601-algorithm-stage3-arm/all_history_rel` 保存相对轨迹增量和冻结历史编码器。相邻 `b601-intent-heads-20261201/task_order/history_permissions.safetensors` 保存两个当前许可头，`b601-intent-heads-20261201/numeric_force.safetensors` 保存句级数值力读出。环境、原始基座和处理器沿用两组训练的冻结快照。

在学校 `~/work/force-vla/runs/b601-intent-heads-20261201` 执行以下命令，可重现两条已录示范第 450 帧的联合回放。作业以种子 417 生成固定噪声，做两步去噪并写出 `joint_brain.json`。先联合预测两条，再打开两个分支原先各自保存的结果逐项比较。

```bash
sbatch run_task_permissions.sbatch --joint-check
```

业务入口为 [B601JointBrain](b601_joint_brain.py)。复用已加载的模型时，传入一份批大小为一的真实源观察、同源原生窗口及其原始时钟。训练记录里的正确目标力、当前控制状态和未来模式不作为输入。

```python
brain = B601JointBrain(arm_folder, intent_folder, top.policy, train.meta.stats)
reply = brain.predict(
    raw, processor, source_ns,
    native_window=window, episode_start_ns=start_ns, num_steps=2,
)
arm = reply["arm"]          # delta_arm_deg[50, 6]、absolute_arm_deg[50, 6]、source_joints_deg[6]
current = reply["current"]  # grasp_authorization_probability、release_permission_probability、target_force_N
```

相对轨迹在还原时固定使用 `source_joints_deg`。三项当下输出共用这一观察的时间，只有臂轨迹有未来 50 个槽。该入口可用于无电机回放；任务版本、撤销、本地接管及最终指令提交归属执行端。两个许可和数值力在独立开发录像上仍有误判。
