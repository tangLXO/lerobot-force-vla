# 阶段六复算与权重定位

从原项目根目录执行下列 CPU 步骤。项目已有 Python 环境提供 NumPy、PyArrow、PyTorch 和 LeRobot，接触和运动轨迹的绘图命令见各自报告。输入为原 Teacher 录像、阶段五冻结的 116 个诊断起点、保存的预测数组和本轮独立目录。训练配置和源码身份见 [H100 输入清单](job/train.inputs)、[源码与配置摘要](source_receipt.json) 和[数据根引用](locations.json)。

```powershell
uv run --no-sync python outputs/b601_stage6/motion/analyze_motion.py
uv run --no-sync python outputs/b601_stage6/motion/score_noise.py
uv run --no-sync python outputs/b601_stage6/train/verify_fit_results.py
uv run --no-sync python outputs/b601_stage6/contact/verify_contact.py
```

小样本固定窗、选取规则、三组噪声和停止判据见 [fit_protocol.json](train/fit_protocol.json)。两份独立运行配置为 [single.json](single.json) 和 [six.json](six.json)。两者均在原 π0 基座上启动。全量追加训练的权重和 AdamW 父状态是阶段五 A6 的完整 000500 checkpoint，继续使用它的训练／开发划分和窗口次序。[恢复与训练命令](train/run.sh) · [观测和门槛代码](train/stage6_observer.py)

学校工程目录为 `~/work/force-vla/runs/b601-stage6-20261202`。同级的 `b601-stage5-native-20261202/training-source/src` 是多噪声推理使用的原始源码；之后训练使用本次目录下的 `source/src` 和 [stage6_native.patch](stage6_native.patch)。训练环境为 `~/work/force-vla/runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python`。各作业脚本、Slurm 原始回执、资源账和磁盘权重校验位于 [job](job/)。在有授权的新独立实验目录中复现时，先复制原生训练源码、训练协议和本轮脚本，按 `prepare_stage6.py --root NEW_RUN --native NATIVE_RUN --paired PAIRED_RUN` 生成配置与路径，再使用 `job/stage.sbatch` 的相应分支。多噪声复算应在原始的阶段五源码上执行 `multinoise/probe.py`。保留的历史分配和结果目录用于只读复核。

每个 `training/<组>/diagnostics/step_*/score.json` 记录实际步数、详细得分及该步权重摘要。有增量的里程碑可用 [apply_delta](train/restore_delta.py) 恢复推理参数，传入使用相同 dtype 装载的完整父模型以及该步的 score.json。推理增量只包含有优化器状态的 173 个张量；恢复训练需要完整训练 checkpoint。下载工具逐文件校验 SHA256 后才移动至最终位置。[回执下载](job/fetch.py) · [权重下载](job/fetch_weights.py) · [GPU 结算](job/settle.py)

