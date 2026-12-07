# Arm-intent 因果冻结修复

本次只修改 `src/lerobot/force_control/runtime.py` 与
`tests/force_control/test_full_arm.py`，以已验证的
`before_arm_causal_fix` 备份为基准；具体增量在 `implementation.patch`。
这是既有本地 Runtime/ArmMailbox 的因果修复，不是官方 LeRobot 相机或编码器的新实现。

## 已证明的问题与修复

原实现先建立统一 anchor，后读取 ArmMailbox.latest。
确定性 FakeClock/Event 回归在 Sensor 读取处发布 captured=anchor+1ns 的新 B，
原 Runtime 当拍误报 `arm_intent_ttl_expired`，虽然此前可用 A 仍有效。
原版失败日志、JUnit、命令、退出码 1 和原 Runtime SHA 保留在
`before_fix_20261025_135511_325235/`。

现在在图像冻结之后、原 anchor 之前读取一次现有 mailbox，保留不可变引用；
后续验证、动作构造与提交前 TTL 检查都使用该引用。冻结 None 也是显式值，不能回读 latest。
start 的前置验证使用相同候选；已有长 startup 结束分支则先刷新引用，再取已有 completion anchor。
显式 epoch 过渡清除旧冻结引用，不复活旧输入或读取过渡之后的新输入。

拒绝身份单独记录在 `arm_intent_rejection`，只包含版本、epoch、捕获/TTL/cutoff/检查时刻、
anchor_age/checked_age 与原因等标量；旧错误字符串及正常 `arm_command_*` 写入含义保留。
初始拒绝不填正常 accepted 字段；若输入在 anchor 时已接受、提交前才过期，
accepted 字段仍表示当时选择，拒绝字段记录实际检查年龄，`submitted_action` 仍为空。

正常 Tick 只前移原有一次 mailbox 锁读取，没有新增锁、等待循环或历史缓存。
`RuntimeConfig`、`ArmIntent`、`ArmMailbox`、normal/submission deadline 表达式和所有力样本选择调用的
AST 对比均不变，收据在 `implementation_contract.json`。

## 最终验证

`final_targeted_20261025_140910_130683/`：**183 passed**，普通 pytest capture、
`-X faulthandler`，实际解释器退出码 **0**，运行前后两个源文件哈希一致。
Ruff check / format 均通过；没有运行硬件 smoke 或长负载。

覆盖了实际 Tick 的 A→freeze→anchor→B→提交 A、下一拍 B，clock 返回点顺序、冻结 None、
旧过期 A 不被新 B 救活、200ms−1ns / 200ms / 200ms+1ns、真正未来与错误 epoch、
startup 300ms 后刷新、hybrid/hold-current、teleop/takeover epoch 过渡，
以及提交前仅推进 2ns 就过 TTL 时保持原拒绝与双年龄证据。
额外兼容回归覆盖 Runtime、Owner、leader metadata cache、startup 原 receive 时间与图像集成。

首轮 TTL−1ns 测试曾用一份捕获时间倒退的新 leader，正确触发既有
`nonmonotonic_hybrid_leader`；该失败保留在 `after_fix_20261025_140132_209455/`。
修正的是测试构造：沿用同一真实引用逐拍到 TTL 边界，没有放宽该保护。

最终 SHA256：

- Runtime：`7eee89826607c046927c3401dc5b955d2fc006bc54e5b9d9da32d2013c4f1262`
- 专项测试：`aa4f27646480baa0fccdb942b9838651215625f11cab59ec3e23316294f9d8b7`

## 未作出的结论

实际历史失败缺少被拒 intent 身份，不能断言该次必走 future/latest 分支。
ETL 已证明的 OS Ready 调度长尾也没有因此被消除；真正过期、错误 epoch、原本未来输入和
原 normal deadline 仍保守拒绝。row=None 的独立 startup/validation guard 没有新增全局行上下文；
该诊断边界未扩大为额外架构。本次没有更改 TTL、力控参数、频率、保护期限、原始数据或相机配置。
