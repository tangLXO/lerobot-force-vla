# 外扰恢复执行与判读

正式外扰恢复仍待验收。用户已运行一段 60 秒持续晃动的先导试验，见[实机日志复核](CONTINUOUS_MOTION_20261118.md)。60 秒独立配置与日常参数逐项解析比较，只有运行时限从 180 秒改为 60 秒。固定有力模型的 SHA256 已重新校验。

现场使用可控的外部工具，使手全程留在机械臂和夹爪运动范围外。按原计划保持六轴静止，目标 5 N。对同一支撑瓶记录三次扰动和完全松开时刻。记录应能对齐到原生日志的 `host.perf_counter_ns`，并附上视频帧或其他独立证据及时间误差。先核实现场方案，再启动试验。

从项目根目录加载测试参数的入口为 `run_force_student.bat --settings-file outputs\student_endurance_20261117\recovery_settings.json`。确认页面加载有力 Student 及 60 秒限制后，保存本次原生日志目录 `run/stream`。

采集后，把原生 `manifest.json` 的 `run_uid` 和三次事件填入 `events.json`。每次事件各填一项，时间均用整数纳秒。以下数值仅演示字段，使用前应换成真实记录并补齐三项。

```json
{
  "run_uid": "与 manifest.json 一致",
  "clock": "host.perf_counter_ns",
  "events": [
    {"onset_ns": 12000000000, "release_ns": 12500000000,
     "release_uncertainty_ns": 10000000, "evidence": "原始视频文件、帧号和对时记录",
     "retention": "retained", "retention_evidence": "同一物体在夹指间的连续画面和对应帧段"}
  ]
}
```

```powershell
uv run --no-sync python outputs/student_endurance_20261117/score_recovery.py <stream目录> <events.json路径>
```

判读读取原始双指力与同一段的控制日志。扰动前用 1 秒样本核对基线，并报告从基线起的夹爪实测闭合量。力恢复要求松开后 3 秒内回到 4.5–5.5 N 并连续保持 1 秒，时间上界计入松开时刻误差。物体滑落填 `lost` 并判为 `object_lost`。力符合判据但物体状态缺少证据时，判为 `retention_unverified`。全程处于力带的事件保留峰值并标注 `no_band_excursion`。同时查看整段停止原因、Student 提交和退出状态。
