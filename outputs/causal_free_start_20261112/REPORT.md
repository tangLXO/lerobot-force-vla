# 无接触直接 Student 冷启动验证，2026-11-12

## 验收结论

**历史增长、预测重现和无 Teacher 兜底通过；接触对齐未通过，当前直接启动路径没有触发对齐。** 这是一次真实 B601/X518 短时运行，使用独立实验真实 seed42 权重。未修改生产控制代码、权重、持久参数、RL、恢复或 Safety，没有为消除缺口增加临时行为。

| 检查 | 实际证据 | 结论 |
|---|---|---|
| 无接触起点 | 启动前五次双侧力都低于既有 0.1 N 阈值；首预测平均力 0.01128 N，位置约 -242.03° | 通过传感器判据，未独立拍摄间隙 |
| 直接 Student | mode=student，initial_mode=force，全新进程；401 个普通动作均为 student，Teacher active=0，I/P 分量均为 0 | 通过；没有 APPROACH/Shadow 暖机 |
| 首次接触 | tick 13 平均力 0.11327 N；距首预测约 0.20034 s | 观察到阈值跨越；tick 14 短暂回到 0.09512 N，tick 15 再到 0.47219 N |
| 接触对齐 | 无相位转换、无 alignment_pending，所有 delta_contact=0 | **未通过：并未执行对齐** |
| 参考超前 | 首接触时 q_prev_sent=-231.22362°，q_measured=-237.35543°，闭向超前 6.13180°；本段最大 6.28901° | 明确保留，未被回放成功掩盖 |
| 历史增长 | tick 3 起 count=1，逐帧增长至20；接触附近 count=9、10、11、12、13，reset为空 | 通过；无接触帧也进入当前 FORCE_TRACK 观察域，越阈值不重置 |
| 窗口与预测 | 405 原生 ticks，401 窗口/预测，零对齐窗口；新入口零容差重现全部 | 通过，速率/候选最大差异均为 0 |
| 独立窗口复算 | 不调用生产历史/特征函数，按原预决策输入、checkpoint 归一化和过去20帧重建，401 个 float32 窗口逐元素完全相同 | 通过；首帧前19行全零，全部有效位计数正确 |

目标力沿用 5 N。首个网络输出为 +106.0803°/s；它不是既有 APPROACH 的 100°/s 规则，而是 Student 预测，继续接受原 Safety。实测平均力最大 5.07690 N，最后一秒平均 4.95450 N，末个有效值 4.95579 N。上述是单次短段描述，不是长期稳定性、泛化或模型优越性证明。

## 为什么没有对齐

当前 `teacher.py` 在 `APPROACH/FOLLOW -> FORCE_TRACK` 或已有 contact_alignment_pending 时计算 delta_contact；直接 `initial_mode=force` 从一开始就是 FORCE_TRACK，后续力跨过阈值不会生成这个转换。`runtime.py` 在该路径首个有效帧即选 Student 候选，历史也从该帧增长。于是本次真正由 Student 寻触，但**没有经过原来接近流程里的对齐步骤**。

反过来，使用 `initial_mode=approach` 虽可得到对齐事件，却会在接触前执行既有 Teacher 接近候选，不能写成全程 Student。本轮选择如实测试现有直接路径，没有偷换这两个实验。若下一步要使直接 Student 首接触也执行对齐，需要明确设计其触发、候选/参考和历史语义，再做离线与受控硬件验证；本轮未擅自修改。

## 运行与退出证据

1. [只读检查](readonly_hardware.json)：七轴均失能，但夹爪仍约 4.20 N 预载，不能作为无接触起点。
2. 单独[开夹准备](prepare_open_02/run/result.json)：通过既有 position 模式，目标为上一轮实测无接触位置 -242.032812°，速度沿用当前 position_speed 150°/s，运行2秒。该段有位置控制动作，明确排除在 Student 冷启动结果之外。首版准备脚本在构造 position 配置时缺少目标，被 validate 拒绝，尚未连接设备；错误原件为 `prepare_console.txt`。修正为完整构造再校验，使用新目录 `_02`，未重试物理故障或删除旧证据。
3. [正式 Student 原件](student/run/stream/manifest.json)：全新进程、CPU intra/inter-op 各1线程、8秒 duration。启动前再做五次只读检查并关闭读者；只有双侧绝对力都小于既有接触阈值，才接受为本次无接触实验起点。
4. 唯一 FAULT 是 tick 404 的既有 `user_stop`，源于按时结束，send_status=none；runner errors为空，原生验证通过。没有追加开夹/释放动作。
5. [结束后七轴只读复核](student/post_disabled.json)全部 DISABLED，串口关闭；既有停机证据含失能命令提交和失能反馈。协议 ACK 仍 unknown，hardware_stop_confirmed=false，不把状态反馈称为协议 ACK。执行完成后未发现残留 Python/motorbridge 进程。

实际对象仍标记 unspecified，不据此声称已测试新的对象类别。使用既有传感器及校准身份，未重新标定或改零点。

## 可复查材料

- [summary.json](summary.json)：接触邻域、首预测、参考超前、历史计数、动作来源、退出状态。
- [replay/report.json](replay/report.json)、[replay/windows.jsonl](replay/windows.jsonl)、[replay/predictions.csv](replay/predictions.csv)：原 CLI 回放结果。
- [window_oracle.json](window_oracle.json)：独立窗口复算结果，明确 `alignment_verified=false`。
- [trial.py](trial.py)、[analyze.py](analyze.py)、[window_oracle.py](window_oracle.py)：本次脚本。
- [input_integrity.json](student/input_integrity.json)：四处核心源码、参数文件、实际 checkpoint 在本段执行前后 SHA 相同。准备段也有同样核验。

回放命令（输出目录已存在，复验须指定新目录）：

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
uv run --no-sync python -m lerobot.force_student.replay --history-contract causal_contact_observation_v1 --checkpoint C:/Users/BEAR/Desktop/force-vla-cerebellum-offline-20261111/run_006_causal_history/regression_causal_seed42.pt --control outputs/causal_free_start_20261112/student/run/stream/control.jsonl --output outputs/causal_free_start_20261112/replay --export-windows
uv run --no-sync python outputs/causal_free_start_20261112/window_oracle.py
```

两项均退出0，未设置非零容差。没有生产源码变更，本轮未重复 pytest 或全仓测试；上一轮144通过不冒充本轮新增测试。`git diff --check` 通过，仅有既有换行提示。

## 新增实验编排检查，逐项说明

仅输出目录脚本有以下检查，未加入 owner/Safety：新目录拒绝覆盖、原件哈希核对；开启下一段前要求上一段无执行错误并已失能关闭；开夹准备目标必须是开向；正式段双侧力须低于现有阈值以满足“无接触起点”；保留 STOP 文件触发现有 stop 事件。任一检查失败均不补造状态、不改发 Teacher，也不自动重试控制故障。8秒只限定本段测试时长，不修改持久安全配置。
