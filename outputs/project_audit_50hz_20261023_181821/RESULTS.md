# 统一 50 Hz 审查与实施结果

官方基线：`b6ec0060`；开工项目 HEAD：`d82f5d52`。初始 314 个文件逐项审查，另列本轮 9 个新文件和 1 个官方文件扩展。代码保留在当前工作区，没有提交或推送。

## 解决了什么

- Teacher 的 Owner、七轴提交、主臂采样、双相机请求及主数据集统一为 50 Hz。每个 20 ms 绝对槽全部关节到期，正常截止最多为槽后 19 ms，并取原阶段预算中较严的一项；不追赶漏槽。
- 保留六轴 MIT、夹爪 FORCE_POS + I-P、跟随、接触接管、力控和人工张开逻辑。自动阶段、人工结果、时间段标注与独立目标力 `force_target_N` 均保留。
- 新录制使用 `teacher_50hz_v3` / `teacher_demo_episode_v3`；一槽对应一主帧，保留真实控制编号、反馈和三态提交证据。主动释放完成的无位置命令事件保留在附件中，不生成虚假动作帧。
- 保留唯一独立 Recorder 的编码、落盘、封口、逐流确认、核验和恢复。删除旧在线控制器及专用核验进程、100/50 Hz 分频流水、旧相机专项配置、重复 smoke 和未被正式工厂调用的 SDK Teacher 原型。
- 新建同名相机的设备路径选择及预览确认，连接时重新解析当前索引；标准相机工厂也拒绝两个角色使用同一显式路径。预览关闭后才交接正式采集。
- 修复新相机的采集格式：设备能力表显示 640×480 的 YUY2 最高 30 Hz，MJPG 支持 50 Hz。两轮实测通过后，已将 MJPG 写入本机绑定；角色、设备路径、分辨率和曝光保持不变。
- 续录额外核对附件 FPS、主表 FPS、特征名称与顺序；质量报告不再把相机未达标的 v3 片段计入扩大采集所需的成功样本。

## 为什么保留这些能力

| 来源 | 处理 |
| --- | --- |
| 官方 LeRobot | 继续使用可配置 FPS 的标准录制、Robot、Dataset、Writer、编码器与数据读取接口；没有把标准接口全局限制为 50 Hz |
| 原有项目功能 | 保留 X518、400 Hz Raw、Raw/Sync、Sidecar v2、历史窗口、夹爪控制及安全保护 |
| 开工前的后续扩展 | 保留独立 Recorder、IPC、提交证据、事务封口、恢复与相机来源追踪，统一到 v3 契约 |
| 本轮新增或扩展 | 稳定设备路径、相机角色预览、v3 单槽数据契约、50 Hz 校验与回归覆盖 |

Sensor Sidecar 仍为 v2；Raw/Sync、存储布局、事务 journal 和主表证据仍为 v1。Reader 只读，恢复必须由持锁 Writer/RecoveryManager 执行。旧 Teacher v1/v2 按原有规则读取，不与新根混写。

正常“结束并保存”只结束采集，控制会话继续；主动释放仍是独立操作。保存不会自动把任务标为成功。

## 验证结果

以下计时数据来自本轮已保存证据。模拟控制的结果不代表真实电机到位、硬件 ACK 或物理任务成功。

| 验证 | 结果 |
| --- | --- |
| 30 分钟合成全链路 | 通过：实际采集 1800.20 秒，30 个片段，90,007 帧；无失败尝试 |
| 模拟控制频率 | 49.9994–50.0006 Hz；各段间隔 P99 最差 20.71 ms，全程最大 24.69 ms |
| 模拟逐轴提交 | 七轴均为 49.9995–50.0007 Hz；间隔 P99 最差 20.81 ms，最大 24.80 ms |
| 完整 Owner 工作 | P99 最差 1.99 ms；录制区间零漏槽、零末尾漏槽、零正常截止超时 |
| 模拟 Raw | 10 秒窗口最低 398.9 Hz；序号缺口与队列溢出均为零。此项不是实机 X518 验收 |
| 内存采样 | 采集期间控制进程约 400–403 MiB，Recorder 最高约 610 MiB；保存和离线核验的峰值另有日志 |
| 真实双相机独立采集 | 60 秒通过：前景 50.08 Hz、腕部 50.07 Hz；640×480 / MJPG，曝光读回均为 -7，关闭确认成功 |
| 真实相机捕获间隔 | 前景 P99 33.42 ms、最大 34.72 ms；腕部 P99 34.15 ms、最大 36.10 ms。相机独立按实际 49–51 Hz 验收，不套用控制间隔门槛 |
| 真实双相机 + 模拟控制/力的 Recorder | 60 秒通过，3001 帧完整落盘；两路实际捕获均约 50.06 Hz，控制间隔 P99 20.66 ms、最大 21.09 ms |
| 相机因果选帧复用 | 前景 500/3001（16.7%），腕部 514/3001（17.1%）；实际捕获频率与所选唯一来源频率分别记录，没有用视频 FPS 替代实测 |
| 适用静态检查 | Ruff、格式、typos、pyupgrade、Bandit、gitleaks、mypy 等通过；本轮没有变更 workflow，相关检查跳过 |
| 文档及界面 | 静态文档检查通过；文档覆盖率 57.2% ≥52%；无设备 I/O 的界面启动/关闭检查通过 |
| 2026-10-24 主从臂 + 相机 + X518 联合只读 | 60 秒 / 3000 帧通过；主帧 50.00035 Hz、主臂 49.99982 Hz、相机 50.0665 / 50.0694 Hz、Raw 399.9792 Hz；零漏槽、零跨槽完成、零 Raw 无效样本/序号缺口 |
| 最终相关模块回归 | **4245 passed / 19 skipped / 0 failed**，945.66 秒；含旧版本只读、连续录制/续录、进程退出/恢复、溢出/写盘/缺帧、相机绑定与标准录制/rollout mock 接口 |

此前的一次广泛全仓尝试为 **4514 passed / 65 skipped / 10 failed**，在 10 个失败处停止，不能记为全仓通过。失败分别是 1 项缺少 `cl` 编译器、2 项 Windows 符号链接权限、7 项缺少可选 `diffusers` 依赖。收到“不在本机训练”的要求后，后续验证限定在控制、相机、传感器、Dataset、只读视图及 mock 接口，不继续模型/训练测试或下载训练权重。

相机频率是主机捕获返回时钟下的实测，不冒充硬件曝光时间或硬件帧编号。软件提交保留 `hardware_ack=unknown`。

## 还有什么未解决

- 2026-10-24 设备就绪后，X518 连接与联合只读验证已通过：60 秒 / 3000 主帧，主从臂采样约 50 Hz，双相机约 50.07 Hz，Raw 399.98 Hz。21,000 条关节反馈均为 DISABLED，视频和 Raw/Sync 核验通过；该结果不替代主动控制验收。
- 真实 B601 七轴动作提交、夹爪闭环和物理遥操作验收需由操作者启动。102 主臂只读采样已通过。本轮没有运行真实保持、使能、位置或力矩命令。
- 分辨率暂保留 640×480，最终选择仍由你决定。
- 实际训练在服务器运行；专用 Teacher 视图仍需模型显式调用，没有自动接入通用 `lerobot-train`。迁移时复制完整、已封口的数据根目录及附件。

## 文件与入口

- [逐文件处置表](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/project_audit_50hz_20261023_181821/REVIEW.md>)：用途、来源、处置、调用和测试。
- [机器可核对清单](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/project_audit_50hz_20261023_181821/review.json>)：逐文件 SHA-256、官方基线后 26 个提交的来源索引和测试结果。
- [完整验证索引](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/project_audit_50hz_20261023_181821/validation_summary.json>)、[长测摘要](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/project_audit_50hz_20261023_181821/soak_summary.json>)、[相机 Recorder 摘要](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/project_audit_50hz_20261023_181821/camera_pipeline_summary.json>)。
- [Teacher v3 使用指南](<C:/Users/BEAR/Desktop/lerobot-force-vla/examples/force_teacher/TEACHER_50HZ_V3.md>)与原有 [面板启动器](<C:/Users/BEAR/Desktop/lerobot-force-vla/run_force_pos_teacher.bat>)。

开工备份位于 `C:/Users/BEAR/Desktop/lerobot-force-vla-backups/uniform50_20261023_181821/`，源码 ZIP 已逐条 SHA-256 回读校验。四份原始本机参数/校准与备份哈希一致；用户确认的相机绑定在修改格式前另存为 `camera_bindings_user_confirmed_before_format.json`。已有录制、日志、校准与个人参数没有清理。

最新联合验证详情：[2026-10-24 只读验证报告](<C:/Users/BEAR/Desktop/lerobot-force-vla/outputs/project_audit_50hz_20261023_181821/readonly_retry_20261024_02/RESULT.md>)。
