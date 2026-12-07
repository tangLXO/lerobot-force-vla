# 六轴计划权重与恢复

学校服务器的实验目录为 `~/work/force-vla/runs/b601-algorithm-stage3-arm/`。每个实训条件各有一份 `receipt.json`、按优化步记录的 `draws.csv` 与 `training.csv`，以及该条件独有的 `weights.safetensors`。权重文件是需要覆盖到基座的已训练张量。当前力相对版、历史相对版及形状辅助组的同名目录在本地保留完整增量。历史版还保留了 `history_encoder.safetensors` 和训练侧归一化缓冲区。

| 内容 | 学校项目 `~/work/force-vla/` 下的位置 |
| --- | --- |
| π0 原始基座 | `pretrained/pi0_base` |
| 七轴与当前力配置、处理器、训练侧统计、分词器 | `runs/pi0-b601-tactile-20261127-7a21/training-v2/checkpoints/000016/pretrained_model` |
| Python 解释器 | `runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python` |
| 原版本 π0 与原生触觉编码器实现 | `runs/pi0-b601-history-learning-20261201/source/src` |
| 数据加载和原始权重合同 | `runs/pi0-b601-release-sampling-20261201/comparison.py`、同目录 `evaluate.py` |
| B 的单状态 token 融合与因果窗 | `runs/pi0-b601-history-concat-20261201/concat_model.py` 和 `runs/pi0-b601-history-learning-20261201/history_tools.py` |
| 历史编码初始化及旧版预训练记录 | `runs/pi0-b601-history-20261201/history_encoder.safetensors`、`runs/pi0-b601-history-concat-20261201/b_heads.safetensors` 和 B/C 的 `training.json` |
| 训练和评估录像 | `data/b601_demos`，整条示范的 UID 查各组 `receipt.json` |

源码值和处理器签名见 [runtime_manifest.json](runtime_manifest.json)。本次重新读取了 14 GB 基座、旧 A 权重和旧 B 权重，文件摘要与原冻结清单一致。[重新散列](frozen_file_hashes.txt)

## 单次离线推理

使用学校作业脚本给出的解释器和 `PYTHONPATH`，把当前仓库 `examples/force_teacher` 加入模块搜索目录。在服务器上可使用下面的调用。这里取一条已录观察来演示完整输入。

```python
from pathlib import Path

from comparison import setup
from history_tools import NativeWindows
from lerobot.utils.collate import lerobot_collate_fn
from load_b601_arm_candidate import B601ArmCandidate

top, train, held, processor = setup()
folder = Path.home() / "work/force-vla/runs/b601-algorithm-stage3-arm/all_history_rel"
candidate = B601ArmCandidate(folder, top.policy, train.meta.stats)
uid = held.run_uids[0]
frame = 450
raw = lerobot_collate_fn([held[frame]])
native = NativeWindows([uid])
window, source_ns = native.get(uid, frame, raw["observation.tactile"][0].numpy())
packet = candidate.predict(raw, processor, source_ns, native_window=window, num_steps=2)
```

评测复现时，再传入形状为 `[1, 50, 32]`、CPU 生成种子为 417 后转入 CUDA 的固定噪声。输入处理器只读取双摄、真实原句、原始关节及当前实测双指力。历史候选用同一源时刻的原生因果窗口。输出包含源时刻、源观察的六个关节角、50 槽绝对目标及相对候选的原始六轴位移。相对解码固定用随同请求保存的角度，单槽单位为度。机械臂动作包无需读取模式、释放、正确目标力或示范动作。

## 原始数据与对照复算

训练入口位于项目的 `examples/force_teacher/train_b601_arm_plan.py`。原三层和扩大专家范围共用题单。两份 Slurm 脚本分别执行单条及八条当前力对照、历史及形状目标对照。评分入口 `examples/force_teacher/score_b601_arm_plan.py` 接受 `--runs`、`--corpus`、`--index`、`--selection`、`--urdf`，可选 `--phases` 复算旧抬起和横移失败段。

本地总目录即本页目录。使用 `C:/Users/BEAR/work/force-vla/data/b601_demos` 的规范数据根，以及训练分支 `examples/force_teacher/teacher_pilot_index.json`。旧运动窗清单在 `C:/Users/BEAR/work/force-vla/runs/b601-algorithm-round2-20261201/arm/training_windows/selection.json`。选择整片公共起点时取 `frame % 50 == 0`，用 `valid` 去掉尾部补齐。各包保留额外运动窗和异步起点，因此直接累加包内所有槽会重复计数。给出延迟后实际使用哪个槽、是否过 Owner 保护，在整体异步评测中另行记录。

末端几何采用厂商 B601-DM 机械描述的固定版本。按关节 ID 1–6 和原生度依次做正运动学，读取基座到 `end_link` 的位置和朝向。零位为设备零位。该计算使用名义几何，未做现场标志点或现场工具偏置标定。[厂商 URDF](https://github.com/Seeed-Projects/reBot-DevArm/blob/8494bdfa91f4e3712bb7e7743e7bbcc63b01b9af/Rebot_Arm_description/DM/urdf/ReBot_Arm_DM.urdf)
