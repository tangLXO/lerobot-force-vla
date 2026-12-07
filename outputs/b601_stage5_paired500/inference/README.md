# 冻结权重的配对预测与基座核验

在训练作业使用的运行目录内，按实际更新数传入完整的原生 checkpoint。示例为 A6 的第 300 次更新。

```bash
export PYTHONPATH="$PWD/source/src"
py="$HOME/work/force-vla/runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python"
"$py" inference/export_predictions.py --checkpoint training/A6/checkpoints/000300/pretrained_model \
  --protocol protocol.json --arm A6 --update 300 --output predictions/A6/step_000300
```

脚本读取存档中的模型配置、全量权重及配套预处理器和后处理器，要求全量 state 的键、形状和 dtype 严格匹配。CPU→GPU 后再次核对状态投影、动作输出投影和第一层专家注意力投影。每个输入源窗先把 Teacher 标签走一遍实际处理器，确认解码回原始角度的误差不超过 0.0001°。模型预测只读该帧双摄、七维状态和指令语言张量；脚本全程使用推理模式，每次按本批对应的源观察解码。

八条训练录像各取 8 个预先指定的完整窗，两条开发片各取 26 个完整网格窗。A6/A7、300/500 更新和两步／十步均共用 CPU 种子 417 生成的同一份 `[1,50,32]` 噪声。每个 `{train,dev}_{uid}.npz` 保存源帧号、七维源角、真实 Teacher 目标、有效槽、`pred_2`、`pred_10` 及噪声摘要，角度单位为度。A7 第七列为夹爪绝对目标。全套 10 包写完后生成 `receipt.json`，记录原生权重文件、配置、协议、预测包的 SHA256 和实际用时；恢复时逐包核对身份。预测耗时包含读取、两种去噪和解码，不能代替远程控制环路的实时性测量。

**固定噪声的跨平台复核。** 第一次 A6-300 导出在生成任何预测前停于 SHA 断言。Windows Torch 2.11.0+cpu 和学校 Linux Torch 2.11.0+cu126 都使用 CPU 种子 417 与 AVX2，1,600 个 float32 中有 14 个值不同，最大绝对差为 1.19209×10⁻⁷。学校 Linux 重建值的原始字节 SHA256 与先期 H100 两组回执逐一相同。协议 v2 在评分前把这份 Linux 张量保存为只读 NPY；窗口、种子、评估时点和指标均沿用 v1。导出需同时通过 NPY 文件和原始张量的 SHA256 校验。原始阶段三脚本也在学校运行时使用种子 417、相同形状；上轮 H100 已记录字节摘要，阶段三本身未留独立噪声哈希。已保存首轮失败信息和两版协议，以便复核。[固定张量](paired_noise_seed417_linux.npy) · [跨平台差值及哈希](paired_noise_provenance.json) · [原生加载器的 Linux CPU 复核](paired_noise_reload_linux.json)

## 分词器

原始 π0 基座 `policy_preprocessor.json` 指向 `google/paligemma-3b-pt-224`。取学校 Hugging Face 缓存中独立保存的官方快照 `35e4f46485b4d07967e7e9935bc3786aad50687c`，用同一原解释器加载它和 B601 的部署目录。完整的 257,153 个词条及各自的 ID 完全一致。运行时词表规范化摘要为 `172302ff5a868ff87c8a2ad87912ae524cad5ba8891d8c6c6c24a84c4b450ce8`。后端 model、normalizer、pre-tokenizer、post-processor、decoder、added tokens 逐项规范化后均相同，特殊 token ID 也一致。六条不同的真实指令和九条边界文本按原流程补换行、截断、右补齐到 48，15/15 的 token IDs 和 attention masks 匹配。归档原始文件字节摘要和逐句结果见[分词器回执](tokenizer_audit.json)。不同大小的 tokenizer.json 不能仅凭文件名或字节数判定运行时词表有变。

另向 Hugging Face 的公开树接口核对了五个文件的 Git 对象 ID。对两份 LFS 文件，用本地实际字节数和 SHA256 还原指针后计算 Git blob ID，两份均命中指定 revision 的公开对象。另三份普通文件直接对 Git blob ID，全部吻合。可在学校登录节点运行 `env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 "$py" inference/audit_tokenizer.py` 复核，输出为 JSON。[公开树元数据回执](official_tokenizer_tree.json) · [官方快照](https://huggingface.co/google/paligemma-3b-pt-224/tree/35e4f46485b4d07967e7e9935bc3786aad50687c)

## 可训练但未获梯度的张量

两组 H100 零更新回执分别列出 578,036,768 个可训练参数。314,713,120 个元素所在的张量具有梯度；唯一未获梯度的张量是 `model.paligemma_with_expert.gemma_expert.lm_head.weight`，形状 `[257152,1024]`，共 263,323,648 个元素，注册在优化器中。当前动作专家由层与末归一化得到动作后缀隐状态，再经 `action_out_proj` 计算流速度与监督误差，动作路径没有调用该词表输出矩阵。该计数区分了注册状态和本次真实反向的参与状态。运行 `python inference/audit_gradient.py` 可从上轮两份 H100 逐参数回执复核。[梯度审计](gradient_audit.json)
