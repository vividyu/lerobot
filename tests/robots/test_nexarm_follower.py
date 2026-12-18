#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the NexArmFollower robot and NexArmLeader teleoperator classes.

Exercises connect/disconnect lifecycle, get_observation, send_action,
max_relative_target safety clamping, and calibration using mocked serial
and camera I/O — no physical hardware is required.
"""

from unittest.mock import MagicMock, patch

import pytest

serial = pytest.importorskip("serial", reason="pyserial is required for NexArm tests")

from lerobot.motors.nexarm.nexarm import JOINT_NAMES  # noqa: E402
from lerobot.robots.nexarm_follower import (  # noqa: E402
    NexArmFollower,
    NexArmFollowerConfig,
)
from lerobot.teleoperators.nexarm_leader import (  # noqa: E402
    NexArmLeader,
    NexArmLeaderConfig,
)


def _make_bus_mock(positions: list[int] | None = None) -> MagicMock:
    """Return a MagicMock that mimics NexArmMotorsBus."""
    if positions is None:
        positions = [2048] * 6

    bus = MagicMock(name="NexArmBusMock")
    bus.is_connected = False

    def _connect():
        bus.is_connected = True

    def _disconnect():
        bus.is_connected = False

    bus.connect.side_effect = _connect
    bus.disconnect.side_effect = _disconnect
    bus.read_positions.return_value = list(positions)
    bus.write_positions.return_value = None
    bus.set_torque.return_value = None
    bus.v1_command.return_value = bytes.fromhex("01 00 00 08 01 02 01 02 03 04")
    bus.listen_identity.return_value = ("leader", list(positions))
    bus.exit_lerobot_mode.return_value = None

    return bus


@pytest.fixture
def follower(tmp_path):
    """Create a NexArmFollower with fully mocked bus and no cameras."""
    bus_mock = _make_bus_mock()

    with (
        patch(
            "lerobot.robots.nexarm_follower.nexarm_follower.NexArmMotorsBus",
            return_value=bus_mock,
        ),
        patch.object(NexArmFollower, "configure", lambda self: None),
    ):
        cfg = NexArmFollowerConfig(port="/dev/null", cameras={}, calibration_dir=tmp_path)
        robot = NexArmFollower(cfg)
        robot._bus_mock = bus_mock
        yield robot
        if robot.is_connected:
            robot.disconnect()


@pytest.fixture
def follower_with_positions(tmp_path):
    """Create a NexArmFollower returning known position values."""
    positions = [100, 200, 300, 400, 500, 600]
    bus_mock = _make_bus_mock(positions)

    with (
        patch(
            "lerobot.robots.nexarm_follower.nexarm_follower.NexArmMotorsBus",
            return_value=bus_mock,
        ),
        patch.object(NexArmFollower, "configure", lambda self: None),
    ):
        cfg = NexArmFollowerConfig(port="/dev/null", cameras={}, calibration_dir=tmp_path)
        robot = NexArmFollower(cfg)
        robot._bus_mock = bus_mock
        robot._expected_positions = positions
        yield robot
        if robot.is_connected:
            robot.disconnect()


class TestConnectDisconnect:
    """Lifecycle tests for NexArmFollower."""

    def test_not_connected_initially(self, follower):
        assert not follower.is_connected

    def test_supports_position_hold(self, follower):
        assert follower.supports_position_hold is False

    def test_connect(self, follower):
        follower.connect()
        assert follower.is_connected

    def test_connect_observes_v1_without_handoff(self, follower):
        follower.connect()
        follower._bus_mock.v1_command.assert_called_once_with(0xE0)
        follower._bus_mock.enter_lerobot_mode.assert_not_called()

    def test_legacy_cannot_connect(self, follower):
        follower._bus_mock.v1_command.side_effect = TimeoutError("no E0")
        with pytest.raises(TimeoutError):
            follower.connect()
        assert not follower.is_connected
        follower._bus_mock.enter_lerobot_mode.assert_not_called()
        follower._bus_mock.set_torque.assert_not_called()

    def test_disconnect(self, follower):
        follower.connect()
        follower.disconnect()
        assert not follower.is_connected
        follower._bus_mock.set_torque.assert_not_called()

    def test_connect_idempotent(self, follower):
        follower.connect()
        follower.connect()
        follower._bus_mock.connect.assert_called_once()

    def test_disconnect_when_not_connected(self, follower):
        follower.disconnect()


class TestGetObservation:
    """Tests for NexArmFollower.get_observation()."""

    def test_returns_all_joint_keys(self, follower_with_positions):
        robot = follower_with_positions
        robot.connect()
        obs = robot.get_observation()

        expected_keys = {f"{name}.pos" for name in JOINT_NAMES}
        assert set(obs.keys()) == expected_keys

    def test_returns_correct_values(self, follower_with_positions):
        robot = follower_with_positions
        robot.connect()
        obs = robot.get_observation()

        for i, name in enumerate(JOINT_NAMES):
            assert obs[f"{name}.pos"] == float(robot._expected_positions[i])

    def test_values_are_floats(self, follower_with_positions):
        robot = follower_with_positions
        robot.connect()
        obs = robot.get_observation()

        for key in obs:
            assert isinstance(obs[key], float)

    def test_camera_stale_frame_falls_back_to_async_read(self, follower):
        cam = MagicMock()
        cam.is_connected = True
        cam.read_latest.side_effect = TimeoutError("stale")
        cam.async_read.return_value = "fresh_frame"
        follower.cameras["front"] = cam

        follower.connect()
        obs = follower.get_observation()
        assert obs["front"] == "fresh_frame"
        cam.async_read.assert_called_once_with(timeout_ms=2000)


class TestSendAction:
    """Tests for NexArmFollower.send_action()."""

    def test_standalone_action_does_not_bypass_studio(self, follower):
        follower.connect()
        with pytest.raises(RuntimeError, match="V1"):
            follower.send_action({f"{name}.pos": 2048.0 for name in JOINT_NAMES})
        follower._bus_mock.write_positions.assert_not_called()
        follower._bus_mock.read_positions.assert_not_called()

    def test_passes_correct_values(self, follower):
        follower.connect()
        values = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]
        action = {f"{name}.pos": val for name, val in zip(JOINT_NAMES, values, strict=True)}
        result = follower.preview_action(action)

        follower._bus_mock.write_positions.assert_not_called()
        assert result == action

    def test_clamps_out_of_range(self, follower):
        follower.connect()
        action = {
            "shoulder_pan.pos": -100.0,
            "shoulder_lift.pos": 5000.0,
            "elbow_flex.pos": 2048.0,
            "wrist_flex.pos": 2048.0,
            "wrist_roll.pos": 2048.0,
            "gripper.pos": 2048.0,
        }
        result = follower.preview_action(action)

        written = [result[f"{name}.pos"] for name in JOINT_NAMES]
        follower._bus_mock.write_positions.assert_not_called()
        assert written[0] == 0
        assert written[1] == 4095
        assert result["shoulder_pan.pos"] == 0.0
        assert result["shoulder_lift.pos"] == 4095.0

    def test_rounds_float_values(self, follower):
        follower.connect()
        action = {f"{name}.pos": 2048.7 for name in JOINT_NAMES}
        result = follower.preview_action(action)

        written = [result[f"{name}.pos"] for name in JOINT_NAMES]
        follower._bus_mock.write_positions.assert_not_called()
        assert all(v == 2049 for v in written)
        assert all(result[f"{name}.pos"] == 2049.0 for name in JOINT_NAMES)

    def test_max_relative_target_clamps_step_size(self, tmp_path):
        bus_mock = _make_bus_mock([2000] * 6)
        with (
            patch(
                "lerobot.robots.nexarm_follower.nexarm_follower.NexArmMotorsBus",
                return_value=bus_mock,
            ),
            patch.object(NexArmFollower, "configure", lambda self: None),
        ):
            cfg = NexArmFollowerConfig(
                port="/dev/null",
                cameras={},
                calibration_dir=tmp_path,
                max_relative_target=150.0,
            )
            robot = NexArmFollower(cfg)
            robot.connect()
            action = {
                "shoulder_pan.pos": 2600.0,
                "shoulder_lift.pos": 1400.0,
                "elbow_flex.pos": 2050.0,
                "wrist_flex.pos": 2000.0,
                "wrist_roll.pos": 2000.0,
                "gripper.pos": 2000.0,
            }
            result = robot.preview_action(action)

            bus_mock.read_positions.assert_called_once()
            written = [result[f"{name}.pos"] for name in JOINT_NAMES]
            bus_mock.write_positions.assert_not_called()
            assert written == [2150, 1850, 2050, 2000, 2000, 2000]
            assert result["shoulder_pan.pos"] == 2150.0
            assert result["shoulder_lift.pos"] == 1850.0
            robot.disconnect()


class TestNexArmLeader:
    """Tests for NexArmLeader teleoperator."""

    def test_get_action_maps_leader_to_follower(self, tmp_path):
        bus_mock = _make_bus_mock([1000, 1000, 2048, 2048, 2048, 2048])
        with patch(
            "lerobot.teleoperators.nexarm_leader.nexarm_leader.NexArmMotorsBus",
            return_value=bus_mock,
        ):
            cfg = NexArmLeaderConfig(port="/dev/null", calibration_dir=tmp_path)
            leader = NexArmLeader(cfg)
            leader.connect()
            bus_mock.set_torque.assert_called_once_with(False)

            action = leader.get_action()
            assert action["shoulder_pan.pos"] == 1000.0
            assert action["shoulder_lift.pos"] == 3096.0  # mirrored: 4096 - 1000
            assert action["gripper.pos"] == 2833.0
            leader.disconnect()


class TestConfig:
    """Tests for NexArmFollowerConfig defaults."""

    def test_default_baudrate(self):
        cfg = NexArmFollowerConfig(port="/dev/null")
        assert cfg.baudrate == 1_000_000

    def test_disable_torque_on_disconnect_default(self):
        cfg = NexArmFollowerConfig(port="/dev/null")
        assert cfg.disable_torque_on_disconnect is False

    def test_max_relative_target_default(self):
        cfg = NexArmFollowerConfig(port="/dev/null")
        assert cfg.max_relative_target is None

    def test_custom_port(self):
        cfg = NexArmFollowerConfig(port="COM19")
        assert cfg.port == "COM19"

    def test_cameras_default_empty(self):
        cfg = NexArmFollowerConfig(port="/dev/null")
        assert isinstance(cfg.cameras, dict)
