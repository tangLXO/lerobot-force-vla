# 2026-11-15 离线输入/输出接口验证

- 新增 `teleop_contract.py`、`prepare_teleop.py`、定向测试及接口说明。生产 Owner、Safety、旧训练/推理入口未修改。
- 5/7 输入 × 两种输出，各 14,896 个有效标签，含 32 个对齐标签。数据来源为原有 6 段、2 个采集运行，不增加独立实验数。
- 原件 SHA256 与 mtime 核验通过；原 `label_valid`、数据和权重未修改。
- 最终缓存：`prepared_final/`，包含四组 NPZ 与 manifest。`prepared/` 为中间检查产物。
- 定向及兼容性测试：`uv run --no-sync pytest tests/force_control/test_teleop_contract.py tests/force_control/test_causal_student.py tests/force_control/test_causal_replay.py -q --junitxml=outputs/teleop_contract_20261115/targeted.xml`，164 passed。
- Ruff 检查通过。最初命令因未设置 PYTHONPATH 找不到本地模块，设置 src 路径后重跑成功。
- 没有训练、真实模型性能对比、在线控制接入或硬件验证，没有运行整仓测试。输出表示回算正确不代表旧对齐动作是优质标签。
