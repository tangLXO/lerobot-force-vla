"""Qt-only RL Teacher admission and draft behavior with a detached fake controller."""

import json

import pytest

from tests.force_control import test_desktop_ui

application = test_desktop_ui.application
desktop = test_desktop_ui.desktop


def test_rl_tabs_use_current_ip_speeds_and_require_object_identity(desktop, tmp_path):
    window, controller = desktop
    window.demo = False
    page = window.rl_teacher
    window.navigation.setCurrentRow(6)
    assert window.pages.currentWidget() == page.page
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == [
        "数据与预训练",
        "准备与配置",
        "在线微调",
        "评估对比",
        "模型与部署",
        "记录与诊断",
    ]
    controller.view.state = "monitoring"
    controller.view.values.update(max_open_speed_deg_s="710", max_close_speed_deg_s="930")
    controller.view.revision += 1
    window.poll()
    policy_units = {"learning_scale_deg_s": 20, "policy_limit_deg_s": 400}
    assert page.draft["action"] == policy_units | {"opening_deg_s": 710, "closing_deg_s": 930}
    assert page.start.isEnabled() is False
    window.recording_enabled.setChecked(False)
    checkpoint = tmp_path / "best.pt"
    checkpoint.touch()
    page.bc_checkpoint.setText(str(checkpoint))
    page.confirmed.setChecked(True)
    assert page.start.isEnabled() is False
    assert "物体标识" in page.start.toolTip()
    page.object_id.setText(" bottle-a ")
    assert page.start.isEnabled()

    page.group.setCurrentIndex(page.group.findData("action"))
    page.config_table.item(0, 2).setText("650")
    controller.view.values.update(max_open_speed_deg_s="711", max_close_speed_deg_s="931")
    controller.view.revision += 1
    window.poll()
    assert page.draft["action"] == policy_units | {"opening_deg_s": 650, "closing_deg_s": 930}
    page._use_ip_limits()
    assert page.draft["action"] == policy_units | {"opening_deg_s": 711, "closing_deg_s": 931}
    page.start.click()
    name, payload = controller.calls[-1]
    assert name == "start" and payload["mode"] == "approach" and payload["confirmed"]
    assert payload["rl"]["object_id"] == "bottle-a"
    assert payload["rl"]["settings"]["action"] == page.draft["action"]
    assert payload["rl"]["bc_checkpoint"] == str(checkpoint)


@pytest.mark.parametrize("size", [(1050, 700), (1366, 900)])
def test_rl_page_fits_and_gates_bc_and_sac_separately(desktop, application, size):
    window, controller = desktop
    page = window.rl_teacher
    window.resize(*size)
    window.navigation.setCurrentRow(6)
    page.tabs.setCurrentIndex(4)
    controller.view.state = "running"
    controller.view.capabilities["rl_command"] = ""
    controller.view.telemetry = {
        "phase": "FORCE_TRACK",
        "decision_anchor_ns": 1,
        "send_status": "submitted",
        "gripper_action_source": "teacher",
        "force_target_effective_N": 3.0,
        "rl_sidecar": {"state": "recording", "frame_count": 50, "root": "sidecar"},
        "rl": {
            "stage": "shadow_bc",
            "requested_stage": "shadow_bc",
            "contact_detected_ns": 0,
            "shadow_bc_verified": True,
            "shadow_deployment_verified": False,
            "sac_evaluation_ready": False,
        },
    }
    controller.view.revision += 1
    window.poll()
    application.processEvents()
    assert window.size().width() == size[0]
    assert page.tabs.currentWidget().horizontalScrollBar().maximum() == 0
    actions = {name: widget for widget, name in page._commands}
    assert actions["bc"].isEnabled()
    assert not actions["deploy"].isEnabled()
    assert not actions["evaluate_sac"].isEnabled()
    assert not actions["mark_disturbance"].isEnabled()
    assert "50 帧" in page.diagnostic_state.text()
    actions["bc"].click()
    assert controller.calls[-1] == ("rl_command", {"value": "bc"})
    assert "I-P" in page.status.text()
    assert "BC 接管" in page.status.text()
    assert json.loads(page.config_table.item(0, 2).text()) == page.draft["observation"]["window_s"]
    controller.view.telemetry["rl"].update(
        stage="evaluate_sac",
        requested_stage="evaluate_sac",
        sac_evaluation_ready=True,
        evaluation_index=0,
    )
    controller.view.telemetry["decision_anchor_ns"] = 2
    controller.view.revision += 1
    window.poll()
    assert actions["mark_disturbance"].isEnabled()
    actions["mark_disturbance"].click()
    assert controller.calls[-1] == ("rl_command", {"value": "mark_disturbance"})
    controller.view.telemetry["decision_anchor_ns"] = 3
    controller.view.telemetry["rl"]["disturbance_mark_ns"] = 3
    controller.view.revision += 1
    window.poll()
    assert "已记录扰动" in page.notice.text()


def test_rl_fault_keeps_saved_receipts_and_blocks_stage_actions(desktop):
    window, controller = desktop
    page = window.rl_teacher
    controller.view.state = "disconnected"
    controller.view.telemetry = {
        "phase": "FAULT",
        "failure_reason": "rl_contact_lost",
        "rl": {
            "stage": "train",
            "learner": {"updates": 1016},
            "saved": {
                "path": "run/rl/last.pt",
                "deployment_path": "run/rl/deployment.pt",
            },
        },
    }
    controller.view.revision += 1
    window.poll()
    assert "故障停止" in page.status.text() and "SAC 微调" in page.status.text()
    assert "run/rl/last.pt" in page.online_state.text()
    assert "部署模型 · run/rl/deployment.pt" in page.online_state.text()
    assert "rl_contact_lost" in page.diagnostic_state.text()
    assert all(not widget.isEnabled() for widget, _ in page._commands)
    controller.view.state = "running"
    controller.view.capabilities["rl_command"] = ""
    controller.view.revision += 1
    window.poll()
    assert all(not widget.isEnabled() for widget, _ in page._commands)


def test_rl_exploration_display_tracks_physical_scale_without_changing_parameters(desktop):
    window, controller = desktop
    page = window.rl_teacher
    controller.view.values.update(max_open_speed_deg_s="3000", max_close_speed_deg_s="3000")
    controller.view.revision += 1
    window.poll()
    before = json.dumps(page.draft, sort_keys=True)
    text = page.exploration_caption.text()
    assert "±400 °/s" in text and "u/20" in text
    assert "σ=0.15" in text and "≈ 3 °/s" in text
    page.active = json.loads(before)
    page.draft["action"]["opening_deg_s"] = 1000
    page._refresh_formula()
    assert "张开 M=1000" in page.exploration_caption.text()
    assert page.exploration_caption.text().count("≈ 3 °/s") == 2
    assert json.dumps(page.active, sort_keys=True) == before


def test_critic_ready_does_not_enable_actor_without_owner_request(desktop):
    window, controller = desktop
    page = window.rl_teacher
    controller.view.state = "running"
    controller.view.capabilities["rl_command"] = ""
    controller.view.telemetry = {
        "phase": "FORCE_TRACK",
        "decision_anchor_ns": 1,
        "rl": {"stage": "critic_warmup", "requested_stage": "train", "critic_ready": False},
    }
    controller.view.revision += 1
    window.poll()
    actions = {name: widget for widget, name in page._commands}
    assert not actions["enable_actor"].isEnabled()
    controller.view.telemetry["rl"]["critic_ready"] = True
    controller.view.revision += 1
    window.poll()
    assert actions["enable_actor"].isEnabled()
    assert controller.calls == []
    actions["enable_actor"].click()
    assert controller.calls[-1] == ("rl_command", {"value": "enable_actor"})
    controller.view.telemetry["rl"]["actor_updates_enabled"] = True
    controller.view.telemetry["decision_anchor_ns"] = 2
    controller.view.revision += 1
    window.poll()
    assert page._pending is None and not actions["enable_actor"].isEnabled()
    page.group.setCurrentIndex(page.group.findData("session"))
    keys = [page.config_table.item(i, 0).text() for i in range(page.config_table.rowCount())]
    assert "historical_mix" not in keys and page.draft["session"]["historical_mix"] == 0
