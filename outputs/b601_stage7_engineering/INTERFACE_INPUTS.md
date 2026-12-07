# 阶段七工程与算法的交接

两个会话使用同一桌面 checkout。工程实现位于 `C:\Users\BEAR\Desktop\lerobot-force-vla\examples\force_teacher\stage7`，本次工程证据位于 `C:\Users\BEAR\Desktop\lerobot-force-vla\outputs\b601_stage7_engineering`。以下输入在工程会话中只读。

| 共享资源 | 位置或版本 |
| --- | --- |
| 十条 Teacher 示范 | `C:\Users\BEAR\work\force-vla\data\b601_demos`。原项目的 `outputs/model_development_20261126/teacher_pilot_index.json` 给出每条录像的 run_uid 与 episode_uid |
| 六轴 A6-500、冻结噪声及原生导出入口 | 学校 `/cluster/home/USER/runs/force-vla/b601-stage5-paired500-20261202` 的 `training/A6/checkpoints/000500`、`inference` 和 `protocol.json` |
| 均匀 A6-1000 | 原项目 `outputs/b601_stage6/training/extend/checkpoints/001000`，学校 `/cluster/home/USER/runs/force-vla/b601-stage6-20261202/training/extend/checkpoints/001000` |
| 均衡 A6-1000 | 学校 `/cluster/home/USER/runs/force-vla/b601-stage7-engineering-20261202/baseline/balanced/checkpoints/001000`。模型 SHA-256 为 `d766827fee62e07f9ac2e59e588e82236d9b249dbd48d55c7bcb944c2ac012c7`。[完整权重与优化器回执](baseline/checkpoint.json) |
| 既有本地 50 Hz GRU | `C:\Users\BEAR\work\force-vla\runs\b601-algorithm-round3-20261201\gru\total_s42.pt`，模型输入采用 `causal_contact_observation_v1` |
| 本地 B2 真实权重 | 原项目 `outputs/b601_algorithm_stage7/small_brain/weights/B2_s42.pt`。对应 1.0.0 契约的 100 ms 窗，工程选预设第一个种子 42 测速。 |
| 采集来源 | LeRobot 主数据与 Sensor Sidecar v2、已有 Teacher provenance、阶段四 companion 与扰动 marker |

算法会话已在同一 checkout 发布 1.0.0。文件根为 `C:\Users\BEAR\Desktop\lerobot-force-vla\outputs\b601_algorithm_stage7`，工程会话核对了以下 SHA-256。

| 文件 | SHA-256 |
| --- | --- |
| [SHARED_INTERFACE.md](../b601_algorithm_stage7/SHARED_INTERFACE.md) | `01ec349cb9eb736c555920277b695b98f2d4865e87c864bc8be26005a44c7bda` |
| [DATA_CONTRACT.json](../b601_algorithm_stage7/DATA_CONTRACT.json) | `b0b5de870f402c9a48ef3221282fc4f9e8147aefaf60a061a27cd0a6a87e8bf8` |
| [真实 C0 样例](../b601_algorithm_stage7/data/interface_c0.json) | `2b79d516d0ee74606ab8b5a209b5003a75228ade41233e024b4fd53132d4700d` |

公共任务类型来自 `lerobot.force_student.task_condition`。C0 为外部真值诊断，C1 携带预测牛顿数，C2 携带有生产者版本的 8 维预测向量。抓取与释放概率分别解释。六轴 A6 的远端响应只带 50×6 绝对角及源观察身份。正式小脑输出是每个决策拍的闭向角度增量，参考是上一次成功提交的角度。旧 GRU 的单位为度/秒。读十条先导录像和对齐历史由 `lerobot.force_student.pilot_data` 负责，正式采集台账只补充实物试次与扰动证据。
