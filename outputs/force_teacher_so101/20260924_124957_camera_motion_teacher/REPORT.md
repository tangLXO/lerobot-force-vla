# 相机、运动与 Teacher 分层验证报告

2026-09-24。**两路相机录制及回读通过；六关节真实人工遥操作完成；Teacher完成30Hz模拟和真实力数据离线候选验证，尚未完成SO101真实夹持力闭环。** X518未安装到夹爪，不能把自由放置传感器的力读数当作夹持反馈。

仓库force-vla / c241b29da6fa12148d2b4af55b75631241dec8f3，保留已有未提交工作。本轮只新增outputs中的诊断脚本、日志和数据，没有改生产代码或普通recorder。用户明确确认现场清空、整臂按现有标定行程、按官方绝对跟随不额外限速，结束卸扭矩并断开；后续明确准备好进行60秒手动活动。

## 相机 + 双臂 + X518

两相机预览均为640×480 RGB：索引0为夹爪近景，索引1为桌面广角。先做5秒独立预览，再进行60秒带视频的静态只读同步录制，启用已有streaming编码启动预热。

| 项目 | 实测结果 |
|---|---|
| Main / Sync / motor trace | 各1800帧 |
| 主帧频率 | 29.992957Hz |
| 两路视频 | 共3600帧，全部解码与时间轴核验通过 |
| 相机0 / 相机1实际主机收帧率 | 29.806329 / 29.790147Hz |
| 相机0 / 相机1主帧重复引用 | 79 / 98次，即4.39% / 5.44% |
| 相机0 / 相机1被选中的不同帧 | 1721 / 1702 |
| 相机latest缓存年龄最大值 | 约47.93ms |
| 相机读取错误 | 0 |
| X518 Raw | 24020条，399.949336Hz，invalid0、sequence gap0 |
| 已存Raw发布延迟P99 / 最大 | 0.605986 / 3.2876ms |
| 首秒发布延迟P99 / 最大 | 0.885360 / 2.0588ms |
| 力样本选取年龄P99 / 最大 | 2.775247 / 3.2851ms |
| 采集后资源 | 两臂、Sensor、相机及线程均关闭 |

相机频率来自VideoCapture成功返回时刻，独立于MP4帧数，不是曝光时间戳。缓存年龄不包含设备曝光与USB内部缓冲。视频30fps不代表每一帧都对应新的曝光图像；重复率已单独列出，不宣称严格无重复30Hz视觉。

X518有1个响应间隔超过4.5ms，最大10.6899ms，未出现序号缺口。最终滚动生命周期统计仍有最高37.0482ms发布延迟（P99 10.634235ms），包含录制窗口之外样本；已存Raw最大3.2876ms。不能宣称整个启动/停止生命周期均为低于10ms的实时采集。

## 真实运动

启动处理：主臂始终使用只读guard，禁止所有电机写入；从臂保留官方configure和send_action。暂时延迟configure内部的使能，完整配置成功后先将真实当前raw位置写入Goal_Position并逐项读回，再使能，避免以旧目标启动。正式循环使用官方teleop_loop和默认恒等processors，没有位置偏移或额外速度/相对步长限制；只拒绝超出用户指定既有标定范围的目标。读取改为逐关节严格状态检查，避免SDK同步读取丢弃舵机错误状态。

第一轮30秒中主臂静止，仅观察到从臂起始小幅对齐，未将它作为动态验收。用户再次明确准备好后进行第二轮60秒手动活动：

| 项目 | 第二轮结果 |
|---|---|
| 实际循环持续时间 | 60.0216858秒 |
| tick / 软件目标提交 | 1797 / 1797 |
| 实测频率 | 29.939263Hz |
| 关节位置读取 | 21564次，全部有效，序号连续 |
| 电压/通信错误 | 未检出 |
| 主臂发送包 | 11250条，全部READ |
| 从臂发送包 | 6 PING、11268 READ、87单写、1797 Goal_Position SYNC_WRITE |
| 主臂期间扭矩使能 | 60轮检查均为0 |
| 从臂期间扭矩使能 | 60轮检查均为1 |
| 结束卸扭矩 | 六关节严格读回均为0 |
| 校准文件与主臂审计寄存器 | 未改变 |
| 清理 | 无错误，全部串口关闭 |

从臂87条单写逐包核对，仅为官方配置57条、当前目标预置6条、使能与Lock12条、结束卸扭矩与Lock12条。不能说从臂配置完全未写入；校准文件及校准项没有被本程序改写。

| 关节 | 主臂活动跨度 | 从臂活动跨度 | 对上一软件目标的最大绝对偏差 |
|---|---:|---:|---:|
| shoulder_pan | 109.011° | 107.604° | 15.121° |
| shoulder_lift | 38.857° | 37.363° | 6.989° |
| elbow_flex | 56.176° | 51.516° | 12.000° |
| wrist_flex | 37.802° | 33.758° | 10.813° |
| wrist_roll | 4.308° | 3.341° | 1.934° |
| gripper | 68.237个百分点 | 66.235个百分点 | 47.156个百分点 |

这些偏差含动态跟随滞后，是下一批反馈与上一帧软件目标的比较，不是稳态到位精度。没有预先给定精度验收阈值，因此只能认定真实运动/发送/反馈/卸扭矩链路完成测试，不能宣称到位或精密跟踪通过。夹爪单位是原生0–100百分点，不是角度。运动测试与相机同步录制分别执行，没有把静态视频作为动态遥操作视频。

## Teacher

1. P与PI（负向fake close_sign）的模拟运行均显式配置30Hz，每次123 ticks。实测P 29.780570Hz、PI 29.850383Hz；独立trace校验均valid=true、complete=true，最终DISABLED。参数只属于SIMULATION ONLY示例，没有写入真实机器人。模拟力源实测约63.7/64.1Hz，不能把其名义采样设置当作实测结果。
2. 针对性mock测试258项通过（5.57秒），覆盖配置、P/PI、Safety、Runtime、Owner、Runner、Trace、B601窄接口及SO101只读层。不是软件全套测试或实机故障注入。
3. 使用此前真实录制的24022条X518 Raw及1800个30Hz主帧anchor做离线回放。双侧语义N的因果选择与保存Sync/main tactile逐项一致，源数据SHA/mtime不变；双指平均力约0.09561–0.10248N。
4. 离线回放不调用submit或commit，全部mask=false。为遵守现有Teacher接口，每帧独立生成APPROACH候选，位置参考和配置明确标为fake。它只验证真实输入的因果选择与候选链路，不验证真实输入下的连续P/PI跟踪、积分或接触状态转换。

**尚缺的真实Teacher验收：** 当前SO101只有只读层；现有硬件Teacher backend和P3动作空间面向B601。SO101夹爪percent_0_100不能直接冒充position_deg，还需要明确映射、闭合方向和专用owner/提交/故障处置适配。X518需安装到真实受力路径，之后才能标定力目标/阈值/速度行程安全值及Kp/Ki，验证接触闭环。本轮没有用自由放置的X518或fake参数驱动真夹爪，也没有编造实机闭环通过。

## 实际运行命令

均在仓库根目录运行，以下实机与校验命令退出码为0：

```powershell
$session = 'outputs/force_teacher_so101/20260924_124957_camera_motion_teacher'
uv run --no-sync python "$session/preflight.py"
uv run --no-sync python "$session/camera_capture.py"
uv run --no-sync python "$session/motion_verify.py" --execute-motion
uv run --no-sync python "$session/motion_dynamic_60s/motion_verify.py" --execute-motion

$offlineRoot = 'outputs/force_teacher_so101/teacher_offline_20260924_124836'
uv run --no-sync python -m lerobot.scripts.lerobot_force_teacher --config_path=examples/force_teacher/fake_teacher.yaml --runtime.control_hz=30 --trace_root="$offlineRoot/p_30hz"
uv run --no-sync python -m lerobot.scripts.lerobot_force_teacher --config_path=examples/force_teacher/fake_teacher.yaml --teacher.controller_type=pi --teacher.ki=0.5 --close_sign=-1 --runtime.control_hz=30 --trace_root="$offlineRoot/pi_negative_30hz"
uv run --no-sync python examples/force_teacher/validate_trace.py "$offlineRoot/p_30hz"
uv run --no-sync python examples/force_teacher/validate_trace.py "$offlineRoot/pi_negative_30hz"
uv run --no-sync pytest tests/force_control/test_config.py tests/force_control/test_teacher.py tests/force_control/test_safety.py tests/force_control/test_runtime.py tests/force_control/test_owner.py tests/force_control/test_runner.py tests/force_control/test_trace.py tests/force_control/test_b601_io.py tests/force_control/test_so101_readonly.py -q
uv run --no-sync python "$offlineRoot/shadow_replay.py" --source-root=outputs/force_teacher_so101/20260924_124119_overall_30hz/sync_60s --output-root="$offlineRoot/real_force_shadow"
```

P/PI stdout和validator结果各保存为对应*_run.json、*_validate.json；pytest输出在targeted_tests.txt。另运行PowerShell相机设备枚举、Git状态检查、uv临时脚本编译和4项运动离线检查（绝对目标保持、发送不明不推进、越标定拒绝、操作员停止阻止发送），以及相机时间戳/包/轨迹的离线分析。未再运行全套测试。

## 新增文件与位置

本目录：

- preflight.py / preflight.json / preflight.log：只读姿态与相机预检；camera_0.png、camera_1.png为真实预览。
- camera_capture.py / .log：双相机同步录制；camera_capture_times.jsonl、camera_selection_times.jsonl、camera_capture_errors.json、camera_timing_summary.json为采集和复用时序证据。
- camera_sync_60s/：真实静态视频、主Dataset、Raw/Sync、关节诊断与完整验证结果；packet_audit.json、transmitted_queries.jsonl是串口审计。
- motion_verify.py / .log、motion_report.json、motion_trace.jsonl、motion_packets.jsonl、motion_observed_ranges.json：第一轮静态输入的30秒实际使能/跟随/卸扭矩诊断。
- motion_offline_checks.json：4项不接硬件检查。
- motion_dynamic_60s/：第二轮60秒动态脚本、完整日志、逐帧/逐包证据、范围与误差统计。
- overall_validation.json：三类验证机器可读汇总。
- REPORT.md：本报告。

相邻teacher_offline_20260924_124836目录：p_30hz/、pi_negative_30hz/与各运行/校验JSON；targeted_tests.txt；shadow_replay.py及real_force_shadow/中的候选、来源哈希、summary。目录p/与pi_negative/是早期默认频率的离线样例，保留原始证据，但本轮目标结论只采用明确30Hz结果，没有进行50Hz实机测试。

所有真实诊断数据/候选均非训练标签，未上传Hub、未训练学生、未改π0.5、未开展B601实机测试。仍待安装传感器、SO101 Teacher适配和人工参数标定后进行真实接触闭环验收。
