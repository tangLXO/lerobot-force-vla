# 离线软件独立验收

**现场结束后，共享工作树的 94 个针对性测试全过。** 其中另抽取 BC 旁路后重新等待稳定预载、仅阶跃模式和输入指纹变化拒绝三个用例，在同一工作树复跑亦全部通过。相同版本的放手回放重现 40 项条件查询、4 次人工支撑辅助开夹；原生视觉分支的 4 个明确放手查询仍无开夹。实树补测前后比对了封存范围内文件的字节，放手回执也核对了实际实现来源。[实树测试](checkout_now/targeted.xml) · [接管三项](takeover_current.xml) · [实树放手链](checkout_now/release/paired_release.json)

完整入口验收冻结在 HEAD `9cc5eb38e1ee17bd181772a89f8a264298e720a2` 的本地工作树。保留了 1,280 个源码、配置、测试文件，包含未提交字节。源包 SHA-256 为 `fe1db9e64c6728e7f8ce081f673e70d4e82dbfa734e09701804d95193ed6cb44`，方法冻结清单 SHA-256 为 `183a0d94f47de46c95c7086707c9bfb653fd7d3965a6689d8bf95dc930209255`。在临时目录解包，以本项目原 Python 和相同录像、权重调用常规断开设备入口，核验实际 import 指向该目录并记录每条命令及退出码。封存内的 93 个测试全过；同期其他工作修改了 Owner 等文件，后续实树多收录 1 个测试。实树当次与封存版有 7 个文件不同，差异原件和逐文件指纹另外保存。首批实树回归曾有 1/92 失败，同一观察的升修订请求被返回 superseded；随后的实树及封存入口已分别复核。各次运行独立计数。[源包](sealed/source_bytes.zip) · [方法冻结](sealed/development_check/method_freeze.json) · [命令](sealed/commands.json) · [封存测试](sealed/targeted.xml) · [实树变化](checkout_now/changed_files.zip) · [首批失败](targeted_before_recheck.xml)

| 检查 | 观测结果 |
| --- | --- |
| 开发语义 | 25 个公开开发事件 × 4 方法 = 100 条决策，每个事件的 4 份输入哈希一致。每法 17 个场景夹具事件、8 个既有单物帧事件。整任务实物结果留空。[开发评分](sealed/development_check/check.json) |
| 任务条件的更新、到期和撤销 | 核对 5 种投递策略的 284 条逐帧记录。仅阶段事件和重复旧包都在第 399 帧过期停住。触后用新观测续期时，原 B3 仍有 17 拍消费错误的 3 N，B1 及明确阶段约束候选消费 5 N。第 401 帧取消时目标已清空、零提交，旧包遭拒。接近阶段每帧更新全部许可的反例在第 387 帧停在接管前。[逐帧证据](sealed/lifecycle/frame_chain.csv) |
| 阶段判别 | 独立对照原诊断的首个错槽为第 388 帧，阶段输入为 hold。8 句 × 2 阶段中，B3 原版 6/16、规则辅助版 14/16，B1 两版都为 16/16。另核对指针输入、结果原件与权重指纹。[原头输入输出](../phase/pointer_io.json) · [阶段对照](../phase/controls.json) |
| 已支撑时开夹 | 两个录像支撑帧、两法共 4 个放手正例，原生视觉 0/4。人工提供已知支撑时 4/4 出现开向内存提交。继续持有组 0/4，另外 24 个缺项、否定或超时反例均未开夹。成功同拍条件清空，松手前已观察的高序号迟到包受阻。[封存版逐次回执](sealed/release/paired_release.json) |
| 冻结 BC | 从原父检查点 `0e18913e271b…` 读取，动作尺度和归一化由原加载器核对；共同提议限额为 4°/s，未创建设备运行目录，学习器关闭。[只读预检](sealed/bc.log) |
| 三向动作软件演练 | 保留第一份单动作演练：1 次登记完成，3 个时距有标签、0 个匹配对照。修正后第二份 fake 运行 3 次登记完成，20/100/200 ms 各 3 个匹配标签，共 6 个对照。两份都重新核算了控制和原生力文件哈希，独立重抓数不由这 9 个窗得出。[首份演练](../software_matched_triplet/report/report.json) · [第二份演练](../software_matched_triplet_v2/report/report.json) |

封存版 93 项分别覆盖探测 18 项、被动读取替身 3 项、冻结限速 11 项、Stage 10 15 项、明确开夹子句 6 项、Owner 交接 23 项、便携协议 5 项、阶段约束 8 项和原槽位选择 4 项。全程使用 CPU、档案记录、替身或内存执行器。此验收的真实设备连接、实机动作及训练更新次数均为零。

在项目目录可复用已封存字节重新运行。已有录像和权重继续从项目数据目录读取，模型与数据未复制进源码包。

```powershell
$v = 'outputs/b601_stage10/semantic_execution/verification'
uv run --no-sync python "$v/sealed_checks.py" run "$v/sealed"
uv run --no-sync python "$v/verify_evidence.py" "$v/sealed"
```

子进程的完整参数、Python 路径、工作目录、输入检查和日志已保存。45 份结果与核验原件的 SHA-256 在验收清单中；每个方法文件及源包中 1,280 个文件还有各自指纹。[验收清单](acceptance.json) · [源码逐文件指纹](sealed/working_bytes.json)
