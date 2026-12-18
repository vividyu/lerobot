# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

"""NexArm follower (slave) robot — LeRobot Robot subclass.

Competition builds expose V1 observations and action previews only. The
Studio gateway owns the live write lease, watchdog and emergency stop.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.motors import MotorCalibration
from lerobot.motors.nexarm import NexArmMotorsBus
from lerobot.motors.nexarm.nexarm import JOINT_NAMES, POSITION_MAX, POSITION_MIN

from ..robot import Robot
from ..utils import ensure_safe_goal_position
from .config_nexarm_follower import NexArmFollowerConfig

logger = logging.getLogger(__name__)

MOTOR_FEATURES = {f"{name}.pos": float for name in JOINT_NAMES}


class NexArmFollower(Robot):
    config_class = NexArmFollowerConfig
    name = "nexarm_follower"
    supports_position_hold = False

    def __init__(self, config: NexArmFollowerConfig):
        super().__init__(config)
        self.config = config
        self.bus = NexArmMotorsBus(port=config.port, baudrate=config.baudrate)
        self.cameras = make_cameras_from_configs(config.cameras)

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        ft: dict[str, Any] = dict(MOTOR_FEATURES)
        for cam_name in self.cameras:
            cam_cfg = self.config.cameras[cam_name]
            ft[cam_name] = (cam_cfg.height, cam_cfg.width, 3)
        return ft

    @property
    def action_features(self) -> dict[str, type]:
        return dict(MOTOR_FEATURES)

    @property
    def is_connected(self) -> bool:
        return self.bus.is_connected and all(cam.is_connected for cam in self.cameras.values())

    @property
    def is_calibrated(self) -> bool:
        return len(self.calibration) > 0 or self.calibration_fpath.is_file()

    def connect(self, calibrate: bool = True) -> None:
        if self.bus.is_connected:
            return

        opened_cams = []
        try:
            self.bus.connect()
            status = self.bus.v1_command(0xE0)
            if len(status) != 10 or status[0] != 1 or status[1] not in (0, 1) or status[2] != 0 or status[4] & 4:
                raise RuntimeError("请使用已锁存或空闲的 V1 从臂进行只读采集")

            if calibrate and not self.is_calibrated:
                self.calibrate()
            elif self.calibration_fpath.is_file() and not self.calibration:
                self._load_calibration()

            for cam in self.cameras.values():
                cam.connect()
                opened_cams.append(cam)

            self.configure()
            logger.info(f"{self} connected.")
        except Exception:
            for cam in reversed(opened_cams):
                with contextlib.suppress(Exception):
                    cam.disconnect()
            if self.bus.is_connected:
                with contextlib.suppress(Exception):
                    self.bus.disconnect()
            raise

    def calibrate(self) -> None:
        for i, name in enumerate(JOINT_NAMES):
            self.calibration[name] = MotorCalibration(
                id=i + 1,
                drive_mode=0,
                homing_offset=2048,
                range_min=POSITION_MIN,
                range_max=POSITION_MAX,
            )
        self._save_calibration()
        logger.info(f"Calibration saved to {self.calibration_fpath}")

    def configure(self) -> None:
        """A read-only connection must not change torque or mode."""

    def get_observation(self) -> RobotObservation:
        positions = self.bus.read_positions()
        obs: dict[str, Any] = {f"{name}.pos": float(positions[i]) for i, name in enumerate(JOINT_NAMES)}
        for cam_name, cam in self.cameras.items():
            try:
                obs[cam_name] = cam.read_latest()
            except TimeoutError:
                # On Windows, camera frames can become stale between episodes.
                # Fall back to waiting for a fresh frame from the background thread.
                logger.warning(f"{cam_name}: stale frame, falling back to async_read")
                obs[cam_name] = cam.async_read(timeout_ms=2000)
        return obs

    def send_action(self, action: RobotAction) -> RobotAction:
        raise RuntimeError("比赛版禁止独立写入，请使用 Studio 的 V1 控制会话")

    def preview_action(self, action: RobotAction) -> RobotAction:
        """Compute policy targets without writing to the hardware."""
        goal_pos: dict[str, float] = {name: float(action[f"{name}.pos"]) for name in JOINT_NAMES}

        # Cap goal position when too far away from present position.
        if self.config.max_relative_target is not None:
            present = self.bus.read_positions()
            goal_present_pos = {
                name: (goal_pos[name], float(present[i])) for i, name in enumerate(JOINT_NAMES)
            }
            goal_pos = ensure_safe_goal_position(goal_present_pos, self.config.max_relative_target)

        goal = [max(POSITION_MIN, min(POSITION_MAX, int(round(goal_pos[name])))) for name in JOINT_NAMES]
        return {f"{name}.pos": float(goal[i]) for i, name in enumerate(JOINT_NAMES)}

    def disconnect(self) -> None:
        if not self.bus.is_connected:
            return

        for cam in self.cameras.values():
            with contextlib.suppress(Exception):
                cam.disconnect()

        self.bus.disconnect()
        logger.info(f"{self} disconnected.")
