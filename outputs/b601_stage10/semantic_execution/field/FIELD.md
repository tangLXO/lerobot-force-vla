# 本轮瓶子现场单

**12 月 4 日现场更新。** 操作者已在同一标记处完成承托与被动加载标定。第一抓共通电四次。前三次保留起点余量不足、累计行程触发保护及跨方向预载不匹配的原始结果。第四次以 1.83 N 重新建立每个方向的预载，取得一组完整匹配。每次结束均读回夹爪失能且传输已关闭。以下早期空表和 5 N 基线保留作溯源。实际首抓采用四份逐次登记的配置；第一组三法采用另存的 1.83 N 现场表。[四次逐次设置与回执](powered_sessions.json) · [第四次响应曲线](probe04_readback/probe04.png) · [独立重抓协议](block01/PROTOCOL.md)

已将用户确认在场的瓶子编号为 `dev-bottle-01`。同一份 [site.json](site.json) 已关联本目录全部现场文件。现有 B601 设置已按原字节复制到 [owner_settings.json](owner_settings.json)，可据现场标定编辑该副本。原文件中的 5 N 目标、保护设置和角度工作区只用于追溯。工作台启动后的软件标签、接线或标定发生变化时，应重新核查。

## 已在真实设备读到的数据

| 本轮证据 | 实际读数 | 可用于 |
|---|---|---|
| X518 单独只读 2 s | 左 2、右 1，800 对有效力，399.9984 Hz，缺序、无效、订阅溢出均为 0，采样间隔 P95 为 2.812 ms。左／右中位 −0.00392／−0.01961 N，P05 至 P95 分别为 −0.00686 至 −0.00196 N、−0.02157 至 −0.01863 N。 | 验证通道、单位和当次采样波动。接触或零载状态仍待操作者注明。 [原始双指读数及时间戳](force_readonly_01.json) |
| COM22 七轴独立回包 | 5 组均为失能，ID7 均为 −253.79185°。ID7 寄存器 21 为 12.5 rad，现行 16 位解码每码对应 0.02186°。端口已关闭。 | 当前角度与控制器的数字量化尺度。机械运动分辨能力还受间隙与受力影响。[逐包角度与寄存器](angle_readonly_01/result.json) |
| 现场软件预检 | 用本轮 site 对 9B 首抓和 B1 三格分别执行 `--check`，均返回 2。首个缺项是可追溯的本次接触标定标识，后面还有未测数值。 | 可检查的文件、顺序和阻塞原因。静态读数没有生成三向动作曲线。[四条命令与回执](preflight.json) |

这两组只读记录分别采集，未发送位置、力矩或使能命令，无法据此评价动作后的力响应。原设备映射、源文件完整 SHA-256 和当前设置快照的基线摘要在 site 的 `verified_static_reference`。旧真实 R01 也使用 ID7、50 Hz Owner、400 Hz X518 和同一双指映射。检索本工作树正常实验目录，原 5 份 9B 会话和 27 份 Stage 10 run 回执均为模拟后端；另有更早的真瓶 SAC 数据。其 100 ms 窗内还有 4–5 次成功参考变更，无法还原本次开、闭、保持的已知后续参考。[此前真机辨识分析](../../../b601_stage9a/IDENTIFIABILITY.md)

**操作者确认承托瓶轻触、手已离开的第二个静态窗口。** 797 对有效样本，左／右中位为 +0.00196／−0.01471 N。独立失能角回包保持同一位置码。眼见轻触与双指已建立可测预载是两个不同的现场观察。[双指原件](force_contact_01.json) · [实角原件](angle_contact_01/result.json)

### 手动加载与卸载的同步只读记录

如需看手动动作对量测的影响，在无其他 Owner、操作者在场时运行下面的原位诊断。先读映射与七轴失能，过程只询问 ID7 状态，同时保留正确映射的 X518 原始流，最终再读七轴状态。听到／看到三个阶段提示，依次保持原位、从夹指外侧轻微移动并保持、卸除手加载再保持；实际动作与提示时刻的偏差由操作者记录。未知力或运动范围时仅做被动观察。程序用最近已到达的有效力样本对齐角包，保留源时、到达时与失效，逐阶段报告后半窗三量的中位数差。10 ms 为该诊断可更改的配对时间上限。该记录不能替代由 Owner 成功提交、后续绝对参考已知的三向探测。

```powershell
$f = 'outputs/b601_stage10/semantic_execution/field'
uv run --no-sync python "$f/passive_contact.py" --settings "$f/owner_settings.json" --check
uv run --no-sync python "$f/passive_contact.py" --settings "$f/owner_settings.json" --phase-seconds 4 8 5 --output "$f/passive_hand_01.json"
```

9B 首抓会在输入现场确认后按 `initial_mode="force"` 建立 I-P 预载，活跃的 `FORCE_TRACK` 当拍会对力误差积分。0.1 N 接触阈值不会阻止已经处于该模式的 I-P 闭向提议，三向探测的局部保护在 `lock` 后才接手。当前快照若使用 5 N、Ki=12 °/(N·s)、20 ms、双指均力近零，仅积分项已约为 +1.2°/拍，实际命令还受原 Safety 处理。Stage 10 的 `approach` 也会在触阈前主动闭合。主动行程、瓶上力界与可分微步明确后，再决定是否建预载。[9B 配置入口](../../../../examples/force_student/stage9b_probe.py) · [Teacher 初始模式与提议](../../../../src/lerobot/force_control/teacher.py) · [三项替身验证](passive_targeted.xml)

## 首抓只填探测项

1. 在瓶上标记接触点、拍照或写明瓶子的识别标记，记录朝向、瓶内状态、台面或夹具的实际支撑与是否移位。查实可达的现场急停。把支撑与抓点写进 [probe.json](probe.json)，并在 site 的 `object_identity` 记观察出处。该抓的主机身份已分配。已有可信的同瓶、同抓点标定可直接引用原件与数值。
2. 填该瓶实测吻合的预载、六项起点范围与最大跨度、每指力顶、允许运动范围和可辨微步、参考回执容差、实际角位移分辨率、力与角的对时容差、保持／派发／稳定／恢复时间。把校准记录编号填入 `calibration_id`；在 Owner 设置将 `target_N` 调到同一预载。左右力、闭向实角、双指 20 ms 趋势、上次成功参考与实角差各有自己的起点尺度。若只保存了设备通用配置，还需对这只承托瓶做现场标定。目前没有可从只读静止数据外推的安全步幅或瓶上安全力。
3. 在仓库根目录按下面的 `--check` 核实。操作者到位、参数核实且检查通过后，同一入口的 `--hardware` 才进入现场确认。先等共同 I-P 预载稳定，`lock` 后确认 `probe.ready`，依次 `hold`、`open`、`close`，每次恢复到同一起点再继续。另记支撑和人为干预的实际时钟。在首抓目录补 `field_observation.json` 后运行统一评分入口，检查三条绝对参考的回执与保持期间是否有其他命令。以 `paired_responses.csv` 中约 100 ms 的开减保持、闭减保持分别看左右力与实角。20、200 ms 同时保留源时和覆盖。与保持波动及可辨尺度比较；一抓内多个时窗共享同一个独立抓取。停机、缺失、动作后实角未动、单指力没有可分变化逐项入表。

```powershell
$f = 'outputs/b601_stage10/semantic_execution/field'
$cli = 'examples/force_student/first_round_physical.py'
$runs = "$f/physical_runs"
uv run --no-sync python $cli --check --site "$f/site.json" --runs $runs --slot probe
# 首抓真实记录完成后执行；输出使用新目录。
uv run --no-sync --with 'matplotlib>=3.10.3,<4' python $cli --score "$runs/probe" --output "$f/probe_score_01"
```

## 第一组另填冻结比较项

探测可分后，把同一抓点／支撑填入 [trial.json](trial.json)，填共同安全目标日程及每段时长、失接触判定、学习提议速度限额与最大运行时长。[scoring.json](scoring.json) 填力带、连续回带时长、最大采样缺口、尾窗、覆盖率与达标带内时间。site 内 U1/O1/S1 分别填欠力、过力、假施扰的事前做法、段号与提示／恢复时限。R1 的 [adaptive_ip.json](adaptive_ip.json) 需要独立开发接触标定得到的响应参照、足够的位移激励、接触下限、增益倍率范围与有效期。已核实的设备映射或数字角分辨率不能代填这些接触参数。

固定顺序为 **B1-G1 冻结父 BC（R2），B1-G2 固定 I-P（R0），B1-G3 自适应 I-P（R1）**。三次分别取下、重摆、独立重抓，均沿用同一预载与评分文件。R2 先在共同预载下 `shadow`，旁路通过并再次核对起点后 `start`；R0 和 R1 核对起点后 `start`。每格先做 `--check`，真实运行另在现场确认。加入独立观察后用同一 `--score` 汇总，按原生力、实角、回执与观察记录区分控制和持物，未执行与执行失败分开登记。

```powershell
foreach($slot in 'B1-G1','B1-G2','B1-G3') {
    uv run --no-sync python $cli --check --site "$f/site.json" --runs $runs --slot $slot
}
# 三个目录均指各自真实尝试；评分输出使用新目录。
uv run --no-sync python $cli --score "$runs/B1-G1" "$runs/B1-G2" "$runs/B1-G3" --site "$f/site.json" --output "$f/block_01_score"
uv run --no-sync python $cli --handovers "$runs/B1-G1" "$runs/B1-G2" "$runs/B1-G3" --site "$f/site.json"
```

现场操作者协调的只读命令如下。再次读取时使用新的输出名，保留原件。原 X518 通用烟测示例的左右映射为 1/2，本轮读取器用实际 B601 配置的 2/1，直接保存每条读数。

```powershell
uv run --no-sync python "$f/read_force.py" --settings b601_capture_parameters.json --duration-s 2 --output "$f/force_readonly_01.json"
uv run --no-sync python examples/force_teacher/cached_feedback_readonly_hardware_smoke_test.py --port COM22 --samples 5 --output "$f/angle_readonly_01"
```
