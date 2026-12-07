# B601 活动物体、语言数值候选与任务阶段旁路

[B601JointSemanticShadow](b601_semantic_shadow.py) 可在同一源观察上调用阶段三联合大脑和阶段四语义模型。保留前者的 `arm`、`current` 和源时间，下游软件沿用阶段三合同。新增结果只写入 `semantic_shadow`，不会触发抓取、释放或修改 Owner 目标。

```python
from pathlib import Path
from transformers import AutoTokenizer
from comparison import PROCESSORS
from b601_semantic_shadow import B601JointSemanticShadow

folder = Path.home() / "work/force-vla/runs/b601-stage4-semantics"
tokenizer = AutoTokenizer.from_pretrained(PROCESSORS / "tokenizer", local_files_only=True)
shadow = B601JointSemanticShadow(joint_brain, folder, tokenizer, language_variant="local_context")
reply = shadow.predict(
    raw, processor, source_ns, native_window=window, episode_start_ns=start_ns, num_steps=2
)
legacy_force = reply["current"].target_force_N
predicted_object = reply["semantic_shadow"]["observed_object"]
assigned_number = reply["semantic_shadow"]["bound_force_N"]
active_number = reply["semantic_shadow"]["active_force_N"]
```

双摄、七轴、当前实测双指力、同源历史、原句和原观察时间来自同一次请求。旁路复用已加载的 π0 与冻结触觉编码器，重新读取同一窗口。若只需语义候选，可单独加载 [B601GroundedSemantics](../../src/lerobot/policies/pi0/grounded_task.py)，传入同锚的 `ObservedForceHistory`。接口不带正确对象、正确力或录像帧号。

词法步骤从原句枚举十进制数字，并把网络输入中的数值统一替换为占位数字。网络给每个候选预测瓶子、玩偶或无关项；图像分支预测当前对象，再复制分配给它的原句数值。该机制支持未在微调出现的小数，实际物理可控范围另验。`bound_force_N` 保存候选归属；预测为已完成或当前对象仅需等待、取消时，`active_force_N` 可为空。`physical_phase` 是传感观察判断，`language_role`、`language_order` 是原句的预测，`task_stage` 综合两者。阶段三与旁路的权限概率均可记录，独立真实试次前仍以原系统保护为准。

在学校实验目录运行 `sbatch run_b601_grounded_task.sbatch --joint-shadow`，会重新加载两组权重，对两条真实接触前观察交叉输入两句目标力互换的任务，核对增设旁路前后的六轴、锚点和阶段三当下输出。四种组合共用种子 417 和两步去噪，原始结果见 `joint_shadow.json`。这次旁路回放不测通信时延或物理闭环。
