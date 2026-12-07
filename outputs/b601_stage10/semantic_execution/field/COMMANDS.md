# 现场命令与证据对应

以下命令从仓库根目录运行。各次写入独立目录，保留未匹配与保护停止。[原始运行标识及文件 SHA-256](powered_sessions.json) · [首组入口与环境指纹](block01/inputs.json)

```powershell
$f = 'outputs/b601_stage10/semantic_execution/field'
uv run --no-sync python "$f/read_force.py" --settings b601_capture_parameters.json --duration-s 2 --output "$f/force_readonly_01.json"
uv run --no-sync python examples/force_teacher/cached_feedback_readonly_hardware_smoke_test.py --port COM22 --samples 5 --output "$f/angle_readonly_01"
uv run --no-sync python "$f/passive_contact.py" --settings "$f/probe_settled_contact/owner_settings.json" --stationary manual_unload_rest --phase-seconds 1 1 1 --output "$f/before_probe04.json"
```

首抓每次均使用原 9B 硬件入口与现场确认。一次仅传入当前行所列的 profile。表中最后一列是通电后输入的现场命令。

| 会话 | 设置所在目录 | 编号 | 命令 |
|---|---|---|---|
| probe_01 | active_draft | dev-bottle-01-probe-01 | triplet |
| probe_02 | probe_lower_preload | dev-bottle-01-probe-02 | triplet |
| probe_03 | probe_settled_contact | dev-bottle-01-probe-03 | triplet |
| probe_04 | probe_matched_contact | dev-bottle-01-probe-04 | matched-triplet |

```powershell
$n = '04'
$p = "$f/probe_matched_contact"
$entry = 'examples/force_student/stage9b_probe.py'
uv run --no-sync python $entry --check --settings "$p/owner_settings.json" --profile "$p/probe.json" --output "$f/runs/probe_$n"
uv run --no-sync --with 'matplotlib>=3.10.3,<4' python -u $entry --hardware --settings "$p/owner_settings.json" --profile "$p/probe.json" --session-id "dev-bottle-01-probe-$n" --output "$f/runs/probe_$n"
```

独立重抓使用原首轮调度入口。先核对现场重摆及只读采样，然后对当格执行命令。本轮三格实际输入均为 `SUPPORT`、`pilot-start`。自动预载等候只在已选择 `pilot-start` 后生效，等待实测双指与角度进入范围。冻结 BC 旁路通过后重新等待预载再接管；冻结评价段和真实起点仍须从落盘的逐拍记录核实。

```powershell
$d = "$f/block01"
$slot = 'B1-G1'
$entry = 'examples/force_student/first_round_physical.py'
uv run --no-sync python $entry --check --site "$d/site.json" --runs "$d/runs" --slot $slot
uv run --no-sync python -u $entry --hardware --site "$d/site.json" --runs "$d/runs" --slot $slot
```
