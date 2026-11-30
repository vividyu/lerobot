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

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from ..config import RobotConfig


@RobotConfig.register_subclass("nexarm_follower")
@dataclass
class NexArmFollowerConfig(RobotConfig):
    """Configuration for the NexArm follower (slave) robot.

    The follower connects to a slave ESP32 via USB serial. The slave ESP32
    forwards commands through an AT32F421 co-processor to control HX-30HM
    servos. CMD 68 enters LeRobot bridge mode for direct servo access.

    Attributes:
        port: Serial port for the slave ESP32 (e.g. "COM19", "/dev/ttyUSB1").
        baudrate: Serial baud rate (default 1 Mbps).
        cameras: Camera configurations keyed by name (e.g. "front", "wrist").
        disable_torque_on_disconnect: Release servos on disconnect (default False to hold pose).
        max_relative_target: Optional per-step safety limit (in raw 0–4095 ticks) capping the
            maximum target delta relative to the present position. Can be a single float or a
            per-joint dict keyed by joint name.
    """

    port: str
    baudrate: int = 1_000_000
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    disable_torque_on_disconnect: bool = False
    max_relative_target: float | dict[str, float] | None = None
