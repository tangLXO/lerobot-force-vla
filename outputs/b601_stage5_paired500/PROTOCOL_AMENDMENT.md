# 评测噪声张量的跨平台校正

2026 年 12 月 2 日。A6 的第 300 次参数更新已完成，第一次导出在验证噪声摘要时停止。当时尚未为本轮任何开发录像生成动作预测。原协议在 Windows 上用 PyTorch CPU 生成一份 `float32[1,50,32]` 固定噪声。学校 Linux 的同一调用、相同种子 417 在 1,600 个元素中有 14 个不同，最大差为 1.1920929 × 10⁻⁷。两者数值接近，但逐字节配对要求同一份张量。[两端版本和逐值差异](inference/paired_noise_provenance.json)

| 版本或文件 | SHA256 |
| --- | --- |
| 按原字节保留的 v1 协议 | `af181ac77c75c6daa20b11fb1da6c8e2da129a672523d76134bd4201d2d95fe8` |
| v1 使用的 Windows 浮点载荷 | `508da83ebfa931c8b2c0c964d05190d548d4da354ce239300545a1bfb2005d86` |
| v2 协议 | `792fa3b4daff822fddf3f680b42236cf35350dfe7a2316a220f115a999309d9b` |
| 固定的 Linux 浮点载荷 | `15e5c337d63e605f7d85c46ae24b09082cf73fff80639343fb5bbd4843764fcb` |
| 存储 Linux 张量的 NPY 文件（含头部） | `17645ee3879345a25a403cb2e742759bba3ed6aebc9a15def0ed96b63884cd25` |

学校 H100 作业 1895902 的 A6、A7 零更新回执都记录了同一 Linux 载荷摘要。更早的 V100 作业 1890858 在同样的 CPU 张量上独立记录了同一原始字节摘要。阶段三正式动作评估的源码采用同一学校解释器、相同形状、种子和生成语句，并在不同源帧复用该噪声。其历史动作 NPZ 保存了源帧、预测和编解码结果，没有保存噪声张量本身。这限定了与历史模型逐值核验的范围。[H100 A6 回执](../b601_stage5_native/gpu/gpu-1895902/A6.json) · [H100 A7 回执](../b601_stage5_native/gpu/gpu-1895902/A7.json) · [V100 原回执](../../../../work/force-vla/runs/b601-algorithm-round2-20261201/handoff/training_origins/receipt.json) · [阶段三生成语句](../../examples/force_teacher/train_b601_arm_plan.py) · [阶段三解释器清单](../b601_algorithm_stage3/arm/runtime_manifest.json)

v2 为 A6、A7 两个时点和两种去噪步数固定同一个 NPY。每次导出校验文件和浮点载荷，数值核查重新核验每个预测包的噪声摘要。冻结脚本对比两版协议，只有版本号、噪声载荷摘要及新增的文件路径和摘要可变。原有 116 个起点、八／二整条录像划分、目标、指标、步数和训练设置保持一致。[原协议](protocol_v1_windows.json) · [校正协议](protocol.json) · [固定张量](inference/paired_noise_seed417_linux.npy) · [学校端重载回执](inference/paired_noise_reload_linux.json)
