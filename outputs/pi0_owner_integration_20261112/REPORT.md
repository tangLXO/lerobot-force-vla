# π0 力条件、Owner 桥接与数据准备：离线交付

2026-11-13 补充：用户明确目标力必须与语言一起输入。本文保留11月12日的历史实现/测试记录，其中数值目标槽方案已撤回；当前修正和检查见[语言目标报告](../pi0_language_target_20261113/REPORT.md)。旧 target/target_tactile 配置需重新生成，不应作为当前训练配置使用。

日期：2026-11-12。用户授权继续完成计划，保留“不动真机、基于官方代码、不增加多余保护”的范围。工作目录为当前主项目；没有切换分支、提交、撤销已有修改或操作运行中的工作台。

## 交付结果

1. π0 增加显式 `force_conditioning=none/target/target_tactile`。默认 none 保留原行为；A/B 共享目标力条件和 32 维 state_proj，只有 B 读取实际双指力。保持 state[7]、target[1]、tactile[2]字段分离，训练和推理复用同一 prepare_state。
2. 官方异步观察转换只保留模型显式声明的力字段，支持相机 rename_map 对应的目标尺寸。Client 增加外部观察/动作接点，默认 Robot 创建与连接方式保留；gRPC/protobuf、动作队列和模型预测框架复用原实现。
3. `OwnerPolicyBridge`使用同一 Owner 快照和完整相机缓存组观察，通过现有 mailbox 提交七轴绝对度数意图。第一次观察不依赖一次已经执行的策略动作；正式 Dataset 录制的默认完整动作回执要求不变。
4. `PolicyGripperIntent`将策略指令与主臂测量分开。FOLLOW、接触对齐、Student 保力、开向退出共用原状态转换；日志准确写 policy/Student 来源。没有额外 Teacher 输出混入 Student。
5. 保留原本地观察时间、Owner epoch和动作步。记录客户端发送/接收/消费时间与服务端阶段耗时；既有意图 TTL仍生效，不刷新陈旧输入年龄。A/B 可共用 always_process_observations 请求规则。
6. `prepare_pi0_ab.py`及会话 JSON模板生成配对的官方训练配置；同一实际 run_uid不能跨split。新力条件模式从训练episode的既有元数据统计出发，使用官方aggregate_stats，避免读入整根目录的验证/测试统计。原数据不改写。

当前使用说明：[PI0_OFFLINE_INTEGRATION.md](../../examples/force_teacher/PI0_OFFLINE_INTEGRATION.md)。

## 修改范围

| 范围 | 文件 |
| --- | --- |
| 官方 π0 局部扩展 | `src/lerobot/policies/pi0/configuration_pi0.py`、`modeling_pi0.py`、`processor_pi0.py` |
| 官方异步接点与字段传递 | `src/lerobot/async_inference/configs.py`、`helpers.py`、`robot_client.py`、`policy_server.py` |
| 项目 Owner/Teacher 接入 | `src/lerobot/force_control/policy_bridge.py`（新增）、`types.py`、`runtime.py`、`teacher.py`、`demonstration.py` |
| 训练统计 | `src/lerobot/datasets/factory.py` |
| 配置准备 | `examples/force_teacher/prepare_pi0_ab.py`、`pi0_sessions.template.json`（新增） |
| 新测试 | `tests/policies/pi0_pi05/test_pi0_force_conditioning.py`、`tests/force_control/test_policy_bridge.py`、`test_pi0_data_preparation.py` |
| 文档 | 三份初始方案加当前实现交接、RESEARCH_PLAN入口、Ducktor决策/原则 |

runtime、teacher、types 等原本已有其他任务的未提交修改；上表不是将整个 Git diff归为本轮。真实小脑权重、Safety实现及阈值、传感器驱动、Sidecar存储合同、持久硬件参数未由本轮修改。

## 测试证据（各轮不相加）

| 证据 | 结果 | 范围 |
| --- | --- | --- |
| [targeted.xml](targeted.xml) | 96 passed | 首轮修正后的 async、π0输入与 hybrid针对性测试 |
| [capture_data.xml](capture_data.xml) | 77 passed | 无前序动作观察、采集默认行为、数据准备 |
| [regression_final.xml](regression_final.xml) | 2552 passed、5 skipped、0 failures/errors | force_control + force_rl + async_inference + π0条件输入 + 受影响delta/window批读取检查 |
| [final_targeted.xml](final_targeted.xml) | 161 passed、0 skipped、0 failures/errors | 大回归后最终相机rename/配置导出等改动的补充回归，含async、桥接、数据、π0和capture |
| [precommit_final.log](precommit_final.log) | 全部适用检查通过 | 受影响源码和测试的Ruff、mypy、Bandit、typos、pyupgrade、秘密扫描等 |

五项跳过为四项依赖未安装matplotlib的Student训练/绘图测试，以及一项CUDA测试（当前环境CPU）。三个既有警告是JUnit record_property格式兼容性。未运行全仓测试或真实硬件基准。

大回归命令：

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
uv run --no-sync pytest tests/force_control tests/force_rl tests/async_inference tests/policies/pi0_pi05/test_pi0_force_conditioning.py tests/datasets/test_delta_timestamps.py tests/datasets/test_sensor_window_batch.py -q --junitxml=outputs/pi0_owner_integration_20261112/regression_final.xml
```

最终补充回归用同样环境执行：

```powershell
uv run --no-sync pytest tests/async_inference tests/force_control/test_policy_bridge.py tests/force_control/test_pi0_data_preparation.py tests/policies/pi0_pi05/test_pi0_force_conditioning.py tests/force_control/test_demonstration.py tests/datasets/test_delta_timestamps.py tests/datasets/test_sensor_window_batch.py -q --junitxml=outputs/pi0_owner_integration_20261112/final_targeted.xml
```

π0测试使用真实prepare_state、真实suffix/state_proj路径和小尺寸投影，以及官方归一化保存/加载；完整transformer采样用替身避免下载大模型。Owner测试使用模拟七轴设备与确定性时钟。两者不构成真实π0 checkpoint质量或网络性能验收。

保留初始失败：`initial.xml`包括新测试调用约定修正及一次旧基线力字段兼容失败，随后改为checkpoint显式选择字段；`regression.xml`为2516通过、2失败、5跳过，两失败均是未设置PYTHONPATH导致子进程无法导入lerobot，补环境后`subprocess_recheck.xml`两项通过，最终模块回归通过。没有降低业务断言或保护参数来通过测试。

## 真实数据检查

[real_data_audit.json](real_data_audit.json)与[audit_real_data.py](audit_real_data.py)：

- 3 N三段和5 N三段的原生验证均通过，`verify_video=False`，未重新完整解码视频。
- 六段来自两个实际run，均是既有训练数据。本轮没有将它们重新划为独立测试；3 N真实数据仅用于“train有数据、validation/test为空”的配置生成检查。
- 有效力特征行可读取，左右力/目标力/七轴/相机主数据齐备；旧control缺新历史的mode、接触对齐前状态及动作来源等字段。未补齐、猜测或重写这些历史。
- 校验源文件树的大小/mtime及JSON/JSONL SHA前后不变；输出写在本轮独立outputs目录。

## 剩余工作与具体限制

- 库接口已完成；**Qt/Tk真实七轴启动和录制子进程完整图像共享还没有接入远程策略**。现有真机启动路径依赖主臂校验，未用伪造主臂元数据替代。当前接口接收由调用方已经提供的Owner和相机缓存，不是已验收的独立自主启动入口。
- 现场6会话/24段仍为先导采集计划，未执行。新数据还需要按真实物体、接触条件及run登记，才能形成独立验证/测试。
- 没有进行实际A/B微调、H100任务、远程真实π0延迟测量、真机任务或泛化评价。已保存时序字段不等于已有可靠延迟数字。
- 直接Student首次接触对齐、历史67.69ms停顿根因没有在本轮解决。

本轮没有自动重试控制故障、放宽阈值或添加新的在线保护。新增检查限于输入特征/来源合同和离线会话划分的正确性。
