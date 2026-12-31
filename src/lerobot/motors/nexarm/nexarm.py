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

"""NexArm serial motor bus driver.

NexArm uses a custom CommProtocol over USB serial at 1 Mbps.
Frame format: [0xFF][0xFF][ID][LEN][CMD][ARGS...][CHECKSUM]

The master ESP32 directly controls HX-30HM servos (leader arm).
The slave ESP32 forwards commands through an AT32F421 co-processor (follower arm).

Supported commands:
    CMD 68  — Enter/exit LeRobot bridge mode (slave only)
    CMD 96  — Read 6 servo positions (reply: 12 bytes, 6 × int16 LE)
    CMD 97  — Write 6 servo positions (12 bytes, sync-write, no reply)
    CMD 98  — Enable/disable torque on all 6 servos
    CMD E0–E5 — Explicit v1 follower control and status (no automatic probing)
"""

from __future__ import annotations

import contextlib
import logging
import math
import re
import struct
import threading
import time
from numbers import Real

import serial

logger = logging.getLogger(__name__)

SYSTEM_ID = 0xFF

CMD_LEROBOT_MODE = 68
CMD_READ_POS = 96
CMD_WRITE_POS = 97
CMD_TORQUE = 98

JOINT_COUNT = 6
JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

POSITION_MIN = 0
POSITION_MAX = 4095

DEFAULT_BAUDRATE = 1_000_000
DEFAULT_TIMEOUT = 0.05
REPLY_TIMEOUT = 0.15
_V1_TIMEOUT = 0.08
_OEM_RADIO_TIMEOUT = 1.0  # E3 can reconfigure Wi-Fi AP into ESP-NOW.
_V1_STATUS = 0xE0
_V1_REQUEST_SIZE = {CMD_LEROBOT_MODE: 1, _V1_STATUS: 0, 0xE1: 0, 0xE2: 4, 0xE3: 6, 0xE4: 0, 0xE5: 0, 0xE6: 0, 0xE7: 0}


def build_frame(device_id: int, cmd: int, args: bytes = b"") -> bytes:
    length = len(args) + 2
    data_raw = bytes([device_id & 0xFF, length & 0xFF, cmd & 0xFF]) + args
    checksum = (~sum(data_raw)) & 0xFF
    return b"\xFF\xFF" + data_raw + bytes([checksum])


def parse_frame(data: bytes, *, strict: bool = False) -> tuple[int, int, bytes] | None:
    """Parse a CommProtocol frame. Returns (id, cmd, args) or None.

    Unless strict, accepts both the full-range checksum and the buggy short checksum
    from the master firmware (tx_packet_complete uses rx_packet.elements.length
    instead of tx_packet.elements.length).
    """
    if len(data) < 6 or data[0] != 0xFF or data[1] != 0xFF:
        return None
    device_id = data[2]
    length = data[3]
    if length < 2 or length > 64:
        return None
    total = 4 + length
    if len(data) < total:
        return None
    cmd = data[4]
    n = length - 2
    args = data[5 : 5 + n]
    checksum_byte = data[total - 1]
    expected_full = (~sum(data[2 : total - 1])) & 0xFF
    expected_short = (~sum(data[2:5])) & 0xFF
    if strict and device_id != SYSTEM_ID:
        return None
    if checksum_byte != expected_full and (strict or checksum_byte != expected_short):
        return None
    return (device_id, cmd, bytes(args))


def map_leader_to_follower(leader_pos: list[int | float]) -> list[int]:
    """Map leader (master) raw positions to follower (slave) positions.

    ID2 (shoulder_lift): mirrored → 4096 - pos
    ID6 (gripper): remapped → 2833 + (pos - 2048) * 4, clamped to [1195, 2833]
    """
    result = []
    for idx, pos in enumerate(leader_pos):
        p = max(POSITION_MIN, min(POSITION_MAX, int(round(pos))))
        if idx == 1:
            p = 4096 - p
        elif idx == 5:
            p = 2833 + (p - 2048) * 4
            p = max(1195, min(2833, p))
        result.append(max(POSITION_MIN, min(POSITION_MAX, p)))
    return result


class NexArmMotorsBus:
    """Serial bus driver for NexArm 6-DOF robot arms.

    Handles USB serial communication at 1 Mbps with CommProtocol framing.
    Thread-safe — all serial I/O goes through a lock.
    """

    def __init__(
        self,
        port: str,
        baudrate: int = DEFAULT_BAUDRATE,
        timeout: float = DEFAULT_TIMEOUT,
    ):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self._serial: serial.Serial | None = None
        self._lock = threading.RLock()
        self._v1 = False
        self._oem_radio = False
        self._leader = False

    @property
    def is_connected(self) -> bool:
        return self._serial is not None and self._serial.is_open

    def connect(self) -> None:
        with self._lock:
            self._connect()

    def _connect(self) -> None:
        if self.is_connected:
            return
        if not self.port or not self.port.strip():
            raise ValueError("未指定 NexArm 串口，请先智能探测或指定端口")
        self._v1 = False
        self._oem_radio = False
        self._leader = False
        # Configure the control lines before opening the device. Do not pulse
        # the ESP32 reset/boot pins as part of a telemetry connection.
        device = serial.Serial(
            port=None,
            baudrate=self.baudrate,
            timeout=self.timeout,
            write_timeout=self.timeout,
        )
        device.dtr = False
        device.rts = False
        device.port = self.port
        try:
            device.open()
            time.sleep(0.1)
            device.reset_input_buffer()
        except Exception:
            device.close()
            raise
        self._serial = device
        logger.info(f"NexArmMotorsBus connected on {self.port}")

    def listen_identity(
        self, timeout: float = 1.6, *, distinguish_silence: bool = False
    ) -> tuple[str, list[int] | None]:
        """Recognize unsolicited leader logs or full follower telemetry without writing to USB."""
        with self._lock:
            if self._serial is None:
                raise ConnectionError("Serial port not open")
            self._leader = False
            deadline = time.monotonic() + timeout
            buf = bytearray()
            while time.monotonic() < deadline:
                chunk = self._serial.read(max(1, min(1024, self._serial.in_waiting)))
                if not chunk:
                    continue
                buf.extend(chunk)
                del buf[:-2048]
                match = re.search(rb"\[POS\]((?: +[0-9]{1,4}){6})\r?\n", buf)
                if match:
                    pos = list(map(int, match[1].split()))
                    if all(0 < v < 4095 for v in pos):
                        self._leader = True
                        return "leader", pos
                # CMD 11 also has a short coordinates-only response. Require the
                # 24-byte payload and the full checksum, including servo positions.
                for start in range(max(0, len(buf) - len(chunk) - 29), len(buf) - 29):
                    if not buf.startswith(b"\xff\xff\xff\x1a\x0b", start):
                        continue
                    frame = buf[start:start + 30]
                    if sum(frame[2:]) & 0xFF == 0xFF:
                        return "follower", list(struct.unpack_from("<6h", frame, 17))
            if distinguish_silence and not buf:
                return "silent", None
            return "unknown", None

    @property
    def has_pending_input(self) -> bool:
        """Check for late traffic before issuing a discovery query."""
        with self._lock:
            if self._serial is None:
                raise ConnectionError("Serial port not open")
            return bool(self._serial.in_waiting)

    def disconnect(self) -> None:
        with self._lock:
            self._v1 = False
            self._oem_radio = False
            self._leader = False
            if self._serial is not None:
                with contextlib.suppress(Exception):
                    self._serial.close()
                self._serial = None
                logger.info(f"NexArmMotorsBus disconnected from {self.port}")

    def v1_command(self, cmd: int, data: bytes = b"") -> bytes:
        """Send one explicit v1 request. Return the first matching payload, including rejection statuses."""
        if (
            not isinstance(cmd, int)
            or not isinstance(data, bytes)
            or (_V1_REQUEST_SIZE.get(cmd) != len(data) and not (cmd == 0xE4 and len(data) == 24))
        ):
            raise RuntimeError("Invalid NexArm v1 command or payload length")
        if cmd == CMD_LEROBOT_MODE and data[0] not in (0, 1):
            raise RuntimeError("Invalid NexArm v1 bridge selector")
        with self._lock:
            if not self._v1 and cmd != _V1_STATUS:
                raise RuntimeError("未通过 V1 握手，禁止发送控制指令")
            timeout = _OEM_RADIO_TIMEOUT if cmd == 0xE3 and self._oem_radio else _V1_TIMEOUT
            try:
                result = self._send(
                    build_frame(SYSTEM_ID, cmd, data), expected_cmd=cmd, reply_timeout=timeout, strict=True
                )
            except OSError as exc:
                raise RuntimeError(f"NexArm v1 serial error: {exc}") from exc
            if result is None:
                raise TimeoutError(f"No valid NexArm v1 reply for CMD 0x{cmd:02X}")
            payload = result[1]
            if cmd == CMD_LEROBOT_MODE:
                if payload != data:
                    raise RuntimeError("NexArm v1 bridge echo mismatch")
            elif cmd == 0xE6:
                if len(payload) != 12:
                    raise RuntimeError("未获取有效主臂目标，请保持主臂稳定并检查无线连接")
            elif cmd == 0xE7:
                if len(payload) != 6:
                    raise RuntimeError("从臂未返回有效的关节偏差详情")
            elif len(payload) != 10 or payload[0] != 1:
                raise RuntimeError("Invalid NexArm v1 status length or version")
            if cmd == _V1_STATUS:
                self._leader = False
                self._v1 = True
                # Only the OEM direct + autonomous capability combination.
                self._oem_radio = (payload[4] & 0xF8) == 0x18 and payload[5] == 2
            return payload

    def _send(
        self,
        frame: bytes,
        expect_reply: bool = True,
        reply_timeout: float = REPLY_TIMEOUT,
        expected_cmd: int | None = None,
        strict: bool = False,
    ) -> tuple[int, bytes] | None:
        with self._lock:
            if self._serial is None:
                raise ConnectionError("Serial port not open")
            strict = strict or self._v1
            self._serial.reset_input_buffer()
            written = self._serial.write(frame)
            if strict and written != len(frame):
                raise RuntimeError(f"NexArm v1 short write: {written}/{len(frame)} bytes")
            if not expect_reply:
                return None
            return self._read_reply(reply_timeout, expected_cmd=expected_cmd, strict=strict)

    def _read_reply(
        self, timeout: float, expected_cmd: int | None = None, *, strict: bool = False
    ) -> tuple[int, bytes] | None:
        buf = bytearray()
        received = False
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            avail = self._serial.in_waiting
            if avail:
                received = True
                buf.extend(self._serial.read(avail))
                while True:
                    result = self._try_parse(buf, strict=strict)
                    if result is None:
                        break
                    if strict and expected_cmd == CMD_READ_POS and result[0] == _V1_STATUS:
                        status = result[1]
                        if len(status) == 10 and status[0] == 1:
                            if status[2] == 9:
                                raise RuntimeError("NexArm v1 position read busy")
                            if status[2]:
                                raise RuntimeError(f"NexArm v1 position read failed: result {status[2]}")
                    if expected_cmd is None or result[0] == expected_cmd:
                        return result
            else:
                time.sleep(0.001)
        # Discovery can tolerate a silent peer, but never treat noise or a
        # discarded frame as silence. _try_parse may have emptied the buffer.
        if received and strict and expected_cmd == _V1_STATUS:
            raise RuntimeError("Invalid NexArm v1 status reply")
        return None

    def _try_parse(self, buf: bytearray, *, strict: bool = False) -> tuple[int, bytes] | None:
        max_buf_bytes = 1024
        if len(buf) > max_buf_bytes:
            del buf[: len(buf) - max_buf_bytes]
        while len(buf) >= 6:
            idx = bytes(buf).find(b"\xFF\xFF")
            if idx < 0:
                # 保留末尾可能截断的单个 0xFF 字节，防止跨块帧头丢失
                if buf and buf[-1] == 0xFF:
                    del buf[:-1]
                else:
                    buf.clear()
                return None
            if idx > 0:
                del buf[:idx]
            if len(buf) < 4:
                return None
            length = buf[3]
            if length < 2 or length > 64:
                # 非法帧长（噪声伪帧头），仅前移 1 字节重同步，避免跳过重叠的 0xFF 0xFF 真实帧头
                del buf[:1]
                continue
            total = 4 + length
            if len(buf) < total:
                return None
            parsed = parse_frame(bytes(buf[:total]), strict=strict)
            if parsed is not None:
                del buf[:total]
                return (parsed[1], parsed[2])
            # Never reinterpret a foreign or corrupt v1 packet's payload as an ACK.
            del buf[:total if strict else 1]
        return None

    def read_positions(self, retries: int = 3) -> list[int]:
        """Read 6 servo positions via CMD 96.

        Retries on timeout to handle firmware debug prints that corrupt the stream,
        and ignores unrelated telemetry frames (such as CMD 11) in the buffer.
        """
        frame = build_frame(SYSTEM_ID, CMD_READ_POS)
        for attempt in range(retries):
            with self._lock:
                result = self._send(
                    frame, reply_timeout=_V1_TIMEOUT if self._v1 else REPLY_TIMEOUT, expected_cmd=CMD_READ_POS
                )
                if self._v1:
                    # No unsolicited retry while AT32 may still be draining the previous request.
                    if result is None:
                        raise TimeoutError("No position reply from NexArm v1")
                    if len(result[1]) != JOINT_COUNT * 2:
                        raise RuntimeError("Invalid NexArm v1 position length")
                    positions = list(struct.unpack("<6h", result[1]))
                    if not all(POSITION_MIN < p < POSITION_MAX for p in positions):
                        raise RuntimeError("NexArm v1 position out of range")
                    return positions
            if result is not None:
                cmd, args = result
                if cmd == CMD_READ_POS and len(args) >= JOINT_COUNT * 2:
                    return [
                        max(POSITION_MIN, min(POSITION_MAX, struct.unpack_from("<h", args, i * 2)[0]))
                        for i in range(JOINT_COUNT)
                    ]
            if attempt < retries - 1:
                time.sleep(0.005)
        raise TimeoutError("No position reply from NexArm")

    def write_positions(self, positions: list[int | float]) -> None:
        """Write 6 servo positions via CMD 97 (no reply)."""
        if len(positions) != JOINT_COUNT:
            raise ValueError(f"Expected exactly {JOINT_COUNT} joint positions, got {len(positions)}")
        with self._lock:
            args = b""
            for idx, p in enumerate(positions):
                if self._v1 and (isinstance(p, bool) or not isinstance(p, Real) or not 1 <= p <= 4094):
                    raise ValueError(f"Invalid NexArm v1 joint position at index {idx}: {p}")
                fp = float(p)
                if not math.isfinite(fp):
                    raise ValueError(f"Non-finite joint position at index {idx}: {p}")
                args += struct.pack("<h", max(POSITION_MIN, min(POSITION_MAX, int(round(fp)))))
            if not self._v1:
                raise RuntimeError("未通过 V1 握手，禁止下发位置")
            frame = build_frame(SYSTEM_ID, CMD_WRITE_POS, args)
            self._send(frame, expect_reply=False)

    def set_torque(self, enable: bool) -> None:
        """Enable/disable torque on all 6 servos."""
        with self._lock:
            if not self._v1 and not (self._leader and enable is False):
                raise RuntimeError("仅 V1 从臂可控制力矩，已识别的主臂只可卸力示教")
            if not isinstance(enable, bool):
                raise ValueError("NexArm v1 torque requires a boolean")
            frame = build_frame(SYSTEM_ID, CMD_TORQUE, bytes([1 if enable else 0]))
            self._send(frame, expect_reply=False)
            if self._v1:
                return
        # Allow AT32 co-processor time to finish updating all 6 bus servos.
        time.sleep(0.1)

    def enter_lerobot_mode(self) -> None:
        """Enter LeRobot bridge mode on slave ESP32 (CMD 68)."""
        self._set_bridge(True)

    def exit_lerobot_mode(self) -> None:
        """Exit LeRobot bridge mode on slave ESP32 (CMD 68)."""
        self._set_bridge(False)

    def _set_bridge(self, enable: bool) -> None:
        data = bytes([int(enable)])
        self.v1_command(CMD_LEROBOT_MODE, data)
