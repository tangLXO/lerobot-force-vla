"""Official async transport and policy intents against cache-only/fake Owners."""

import json
import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lerobot.async_inference.configs import PolicyServerConfig, RobotClientConfig
from lerobot.async_inference.helpers import map_robot_keys_to_lerobot_features, prepare_raw_observation
from lerobot.async_inference.policy_server import PolicyServer
from lerobot.async_inference.robot_client import RobotClient
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.force_control.demonstration import JOINT_NAMES
from lerobot.force_control.policy_bridge import OwnerPolicyBridge
from lerobot.force_control.runtime import ArmIntent
from tests.force_control import test_hybrid as hybrid_tests
from tests.force_control.test_demonstration import camera_buffer, record_config, snapshot
from tests.mocks.mock_robot import MockRobotConfig


@pytest.fixture
def rig(request):
    yield from hybrid_tests.rig.__wrapped__(request)


def test_capture_through_actual_server_conversion_to_injected_client(tmp_path, monkeypatch):
    owner = Mock()
    owner.snapshot.return_value = snapshot()
    bridge = OwnerPolicyBridge(owner, {"front": camera_buffer()}, record_config(tmp_path), checkpoint="pi0-B")
    config = RobotClientConfig(
        robot=MockRobotConfig(),
        policy_type="pi0",
        pretrained_name_or_path="unused",
        actions_per_chunk=2,
        fps=50,
        aggregate_fn_name="latest_only",
        always_process_observations=True,
    )
    monkeypatch.setattr(
        "lerobot.async_inference.robot_client.make_robot_from_config",
        lambda _: pytest.fail("Injected client must not construct or connect hardware"),
    )
    client = RobotClient(
        config, robot=bridge, observation_provider=bridge.observation, action_consumer=bridge.consume
    )
    observations = []
    monkeypatch.setattr(
        client, "send_observation", lambda obs: observations.append(pickle.loads(pickle.dumps(obs)))
    )
    client.control_loop_observation("以 3 N 的目标力抓取并放回")
    observed = observations[0]
    assert observed.must_go
    server = PolicyServer(PolicyServerConfig(fps=50))
    server.lerobot_features = map_robot_keys_to_lerobot_features(bridge)
    assert server.lerobot_features["observation.state"]["shape"] == (7,)
    server.actions_per_chunk = 2
    input_batches = []

    def predict(batch):
        input_batches.append(batch)
        return torch.arange(14, dtype=torch.float32).reshape(1, 2, 7)

    server.policy = SimpleNamespace(
        config=SimpleNamespace(
            image_features={"observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 4, 4))},
            input_features={
                "observation.tactile": PolicyFeature(FeatureType.STATE, (2,)),
            },
        ),
        predict_action_chunk=predict,
    )
    server.preprocessor = lambda batch: batch
    server.postprocessor = lambda action: action
    actions = pickle.loads(pickle.dumps(server._predict_action_chunk(observed)))
    torch.testing.assert_close(input_batches[0]["observation.tactile"], torch.tensor([[0.5, 0.75]]))
    assert "observation.force_target" not in input_batches[0]
    assert "force_target" not in observed.observation
    assert input_batches[0]["task"] == "以 3 N 的目标力抓取并放回"
    client._aggregate_action_queues(actions, config.aggregate_fn)
    for _ in actions:
        client.control_loop_action()
    assert owner.submit_arm_intent.call_count == 2
    for index, call in enumerate(owner.submit_arm_intent.call_args_list):
        assert list(call.args[0]) == [f"{name}.pos" for name in JOINT_NAMES]
        assert call.kwargs["captured_ns"] == observed.metadata["source_capture_ns"]
        assert call.kwargs["metadata"]["policy_sequence"] == index
        assert "leader_sequence" not in call.kwargs["metadata"]
    client.stop()
    owner.stop.assert_not_called()
    owner.close.assert_not_called()


def test_first_observation_does_not_require_a_previous_policy_action(tmp_path):
    owner = Mock()
    first = snapshot()
    first.row.update(
        phase="DISABLED", send_status="none", per_joint_results=[], send_start_ns=None, send_end_ns=None
    )
    owner.snapshot.return_value = first
    bridge = OwnerPolicyBridge(owner, {"front": camera_buffer()}, record_config(tmp_path), checkpoint="pi0-B")
    observation = bridge.observation("pick", 0)
    assert observation.observation["task"] == "pick"
    assert observation.metadata["source_capture_ns"] == first.row["decision_anchor_ns"]
    owner.submit_arm_intent.assert_not_called()


def test_camera_resize_respects_checkpoint_rename_before_processor(tmp_path):
    owner = Mock()
    owner.snapshot.return_value = snapshot()
    bridge = OwnerPolicyBridge(owner, {"front": camera_buffer()}, record_config(tmp_path), checkpoint="pi0-B")
    raw = bridge.observation("pick", 0).observation
    prepared = prepare_raw_observation(
        raw,
        map_robot_keys_to_lerobot_features(bridge),
        {"observation.images.side": PolicyFeature(FeatureType.VISUAL, (3, 8, 8))},
        rename_map={"observation.images.front": "observation.images.side"},
    )
    assert prepared["observation.images.front"].shape == (3, 8, 8)
    assert "observation.images.side" not in prepared  # The official processor performs the rename next.


def policy_tick(rig, *, force, gripper, sequence, captured=None, arm=0.0):
    runtime, _, sensor, clock = rig
    clock.now += 20_000_000
    sensor._publish_sample(
        {"left.normal_force": force, "right.normal_force": force}, clock(), arrival_timestamp_ns=clock()
    )
    goals = {f"{name}.pos": gripper if name == "gripper" else arm for name in runtime.config.joint_names}
    runtime.post_arm_intent(
        ArmIntent(
            tuple(goals.items()),
            sequence + 10,
            runtime.epoch,
            clock() if captured is None else captured,
            200_000_000,
            json.dumps({"source": "policy", "policy_sequence": sequence}),
        )
    )
    return runtime.tick()


@pytest.mark.parametrize("rig", [JOINT_NAMES], indirect=True)
def test_policy_contact_student_and_opening_have_honest_sources(rig, monkeypatch):
    runtime, device, _, clock = rig
    monkeypatch.setattr(device.plant, "advance", lambda: None)
    runtime.post("arm", version=0, epoch=runtime.epoch)
    policy_tick(rig, force=0.1, gripper=0.8, sequence=0)
    runtime.post("start", version=1, epoch=runtime.epoch, value={"mode": "hybrid", "position_deg": None})
    assert policy_tick(rig, force=0.1, gripper=0.8, sequence=1)["gripper_action_source"] == "policy"
    contact = policy_tick(rig, force=0.7, gripper=0.8, sequence=2)
    assert contact["phase"] == "FORCE_TRACK"
    assert contact["contact_reference"]["leader_sequence"] is None
    assert contact["contact_reference"]["policy_intent"]["sequence"] == 2
    for sequence in range(3, 8):
        row = policy_tick(rig, force=0.7, gripper=0.8, sequence=sequence)
    runtime.student = Mock()
    runtime.student.step.side_effect = lambda row: {
        "rate_deg_s": 1.0,
        "candidate_deg": row["q_prev_sent_deg"] + row["dt_control_s"],
    }
    runtime.student_mode = "student"
    source_time = clock()
    row = policy_tick(rig, force=0.7, gripper=0.8, sequence=8, captured=source_time, arm=0.2)
    assert row["gripper_action_source"] == "student"
    assert row["action_sources"]["shoulder_pan.pos"] == "policy"
    assert row["delta_i_deg"] == row["delta_p_deg"] == row["delta_setpoint_deg"] == 0
    opened = policy_tick(rig, force=0.7, gripper=-0.2, sequence=9, captured=source_time)
    assert opened["phase"] == "FOLLOW_WAIT_CLEAR"
    assert opened["gripper_action_source"] == "policy"
    assert opened["arm_command_timestamp_ns"] == source_time


@pytest.mark.parametrize("rig", [JOINT_NAMES], indirect=True)
def test_remote_age_still_uses_existing_owner_ttl(rig):
    runtime, _, _, clock = rig
    runtime.post("arm", version=0, epoch=runtime.epoch)
    policy_tick(rig, force=0.1, gripper=0.1, sequence=0)
    row = policy_tick(rig, force=0.1, gripper=0.1, sequence=1, captured=clock() - 300_000_000)
    assert row["phase"] == "FAULT"
    assert "arm_intent_ttl_expired" in row["failure_reason"]
