# Qt 工作台界面恢复验证

工作树：codex/teacher-capture。验证日期：2026-10-30。

- Qt UI 与无界面会话专项：62 passed。
- Windows 中文字体、1366×768 逻辑尺寸；125% 和 150% 缩放分别 17 passed。
- 最终串行 tests/force_control：1926 passed, 1 skipped，197.95 秒。
- Ruff check / format、uv lock --check、git diff --check 通过。
- Qt 与 --legacy-ui 的 --smoke-test 均成功退出，未连接设备。
- 初次完整测试的一个子进程录制用例出现 episode incomplete，第一次局部重试也有失败；无并行负载的局部重试两个分支通过，最终完整串行回归通过。未修改该用例或采集后端来消除失败。

1_recording.png、2_tuning.png、3_devices.png、4_diagnostics.png 为离线合成演示截图；render.py 可重现截图。

本次没有执行机械臂运动或真实硬件验收。原有未提交采集修复保留，未提交或推送 Git。
