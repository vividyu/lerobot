"""Follower ESP32 protocol v1. The caller serializes transactions with the motion bus."""

from __future__ import annotations

import re
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

STATUS, STOP, RESET, PREPARE, CONFIRM, HEARTBEAT = range(0xE0, 0xE6)
MODES = ("locked", "idle", "pc", "listening", "verifying", "following")
MODE_LABELS = dict(zip(MODES, ("已锁定", "已解锁", "电脑控制", "等待主臂", "正在核对姿态", "主从控制"), strict=True))
REASONS = (
    "正常",
    "拒绝",
    "无线不可用",
    "尚未就绪",
    "姿态偏差过大",
    "超时",
    "数据异常",
    "通信错误",
    "停止",
    "忙碌",
    "核验中",
)
HEARTBEAT_INTERVAL = 0.15
UI_TIMEOUT = 1.2
HANDOVER_TIMEOUT = 4.0
FRAME_MAX_AGE = 0.6
PAGE_ID_PATTERN = r"^[0-9a-f]{32}$"


def device_error(error: Exception) -> str:
    """Translate protocol failures without leaking internal version labels into the console."""
    detail = str(error)
    # pyserial may wrap Windows access denial in a SerialException.
    if isinstance(error, PermissionError) or any(
        marker in detail.lower() for marker in ("permissionerror", "access is denied", "拒绝访问", "port busy")
    ):
        return "串口被占用或没有访问权限，请关闭占用串口的程序后重试"
    if "nexarm v1" not in detail.lower():
        return detail
    if "busy" in detail:
        return "从臂正在处理上次读数，请稍后重新读取"
    if "position" in detail:
        return "未取得有效位置，请检查从臂供电和连接"
    if isinstance(error, TimeoutError):
        return "从臂未响应，请核对串口和设备连接"
    return "从臂通信异常，请检查串口和设备状态"


@dataclass
class PulseWindow:
    """Recent frames of one live telemetry socket. Caller holds the bus state lock."""

    page_id: str
    session: int | None = None
    frames: deque[tuple[str, float]] = field(default_factory=lambda: deque(maxlen=24), repr=False)

    def issue(self, session: int) -> str:
        if self.session != session:
            self.frames.clear()
            self.session = session
        token = secrets.token_hex(12)
        # Windows Python 3.12 monotonic() can round an entire 15.6 ms tick
        # together. Use the high-resolution clock for ordering UI receipts.
        self.frames.append((token, time.perf_counter()))
        return token

    def sent_at(self, session: int, token: str) -> float | None:
        if self.session == session:
            for key, sent in reversed(self.frames):
                if key == token:
                    return sent if time.perf_counter() - sent < FRAME_MAX_AGE else None
        return None


@dataclass
class Handover:
    """One confirmed sequence, bound to the original socket across session rotations."""

    key: str
    page: PulseWindow
    wireless: bool
    started: float = field(default_factory=time.perf_counter)
    in_flight: bool = True
    timer: threading.Timer | None = None

    def expired(self, link: FollowerLink) -> bool:
        now = time.perf_counter()
        # Listening without power normally has no lease. A pending confirmation does.
        return now - self.started >= HANDOVER_TIMEOUT or now - max(self.started, link.pulse_at) >= UI_TIMEOUT


def parse_mac(value: str) -> bytes:
    mac = value.strip()
    if not re.fullmatch(
        r"(?:[0-9a-f]{2}:){5}[0-9a-f]{2}|(?:[0-9a-f]{2}-){5}[0-9a-f]{2}|[0-9a-f]{12}", mac, re.I
    ):
        raise ValueError("请输入正确的主臂无线地址，格式如 02:03:04:05:06:07")
    raw = bytes.fromhex(mac.replace(":", "").replace("-", ""))
    if raw[0] & 1 or not any(raw):
        raise ValueError("请使用指定主臂的单播地址")
    return raw


@dataclass(frozen=True)
class BoardStatus:
    mode: str
    fault: int
    radio_ready: bool
    fresh: bool
    authorized: bool
    channel: int
    challenge: bytes = field(repr=False)

    @classmethod
    def read(cls, device: Any, cmd: int = STATUS, data: bytes = b"") -> BoardStatus:
        raw = device.v1_command(cmd, data)
        if len(raw) != 10 or raw[0] != 1:
            raise RuntimeError("无法识别从臂回复，请检查端口和设备是否兼容")
        _, mode, result, fault, flags, channel = raw[:6]
        if (
            mode >= len(MODES)
            or result >= len(REASONS)
            or fault >= len(REASONS)
            or flags & ~7
            or channel != 2
            or (mode != 0 and any(raw[6:]))
            or (mode in (0, 1) and flags & 4)
            or (mode in (4, 5) and not flags & 4)
        ):
            raise RuntimeError("从臂返回的状态异常，请检查连接")
        # An expired lease can reject E5 with a valid locked state. Preserve
        # its original fault instead of masking it with another STOP.
        if (
            result
            and not (cmd == CONFIRM and result == 10 and mode == 4)
            and not (cmd == HEARTBEAT and mode == 0 and result == 1)
        ):
            raise RuntimeError(f"从臂拒绝操作 · {REASONS[result]}")
        return cls(MODES[mode], fault, bool(flags & 1), bool(flags & 2), bool(flags & 4), channel, raw[6:])

    def expect(self, mode: str, authorized: bool = False) -> None:
        if self.mode != mode or self.authorized != authorized:
            detail = f" · {REASONS[self.fault]}" if self.fault else ""
            raise RuntimeError(f"从臂未完成切换，当前状态为{MODE_LABELS.get(self.mode, '未知')}{detail}")


@dataclass
class FollowerLink:
    status: BoardStatus
    session: int = field(default_factory=lambda: secrets.randbits(48))
    mac: str = ""
    pulse_at: float = field(default_factory=time.perf_counter)
    checked_at: float = 0
    heartbeat_at: float | None = None
    page_id: str | None = field(default=None, repr=False)
    last_page_ack: float | None = None

    def expired(self) -> bool:
        return self.status.authorized and time.perf_counter() - self.pulse_at >= UI_TIMEOUT

    def public(self) -> dict[str, Any]:
        s = self.status
        return {
            "version": 1,
            "mode": s.mode,
            "fault": s.fault,
            "radio_ready": s.radio_ready,
            "fresh": s.fresh,
            "authorized": s.authorized,
            "channel": s.channel,
            "session": self.session,
            "mac": self.mac,
            "page_heartbeat_age_ms": (
                int((time.perf_counter() - self.last_page_ack) * 1000) if self.last_page_ack is not None else None
            ),
            "heartbeat_age_ms": (
                int((time.monotonic() - self.heartbeat_at) * 1000) if self.heartbeat_at is not None else None
            ),
        }

    def check(self, device: Any) -> BoardStatus:
        latest = BoardStatus.read(device)
        latest.expect(self.status.mode, self.status.authorized)
        if latest.challenge != self.status.challenge:
            raise RuntimeError("从臂锁定状态已变化，请重新确认")
        return latest

    def change(self, device: Any, action: str, peer: bytes, guard: Callable[[], None]) -> BoardStatus:
        # Never reuse an unlock value after a reset, new stop or power cycle.
        current = self.check(device)
        guard()
        if action == "unlock":
            status = BoardStatus.read(device, RESET, current.challenge)
            status.expect("idle")
        elif action in ("idle", "pc"):
            arg = bytes([action == "pc"])
            if device.v1_command(68, arg) != arg:
                raise RuntimeError("从臂未确认控制方式，请检查连接")
            guard()
            status = BoardStatus.read(device)
            status.expect(action)
        elif action == "listen":
            status = BoardStatus.read(device, PREPARE, peer)
            status.expect("listening")
        else:
            if action != "follow" or not current.fresh or not current.authorized:
                raise RuntimeError("主臂数据已过期或尚未上力矩")
            status = BoardStatus.read(device, CONFIRM)
            # E4 first returns Pending. A coalesced final E4 can be lost during
            # the next request, so confirm using fresh E0 replies.
            deadline = time.monotonic() + 0.25
            while status.mode == "verifying" and time.monotonic() < deadline:
                time.sleep(0.01)
                guard()
                status = BoardStatus.read(device)
            status.expect("following", True)
            if not status.fresh:
                raise RuntimeError("主臂数据已过期")
        return status
