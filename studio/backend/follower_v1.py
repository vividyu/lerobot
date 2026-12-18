"""Follower ESP32 protocol v1. The caller serializes transactions with the motion bus."""

from __future__ import annotations

import re
import secrets
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

STATUS, STOP, RESET, PREPARE, CONFIRM, HEARTBEAT = range(0xE0, 0xE6)
MODES = ("locked", "idle", "pc", "listening", "verifying", "following")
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
FRAME_MAX_AGE = 0.6
PAGE_ID_PATTERN = r"^[0-9a-f]{32}$"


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


def parse_mac(value: str) -> bytes:
    mac = value.strip()
    if not re.fullmatch(
        r"(?:[0-9a-f]{2}:){5}[0-9a-f]{2}|(?:[0-9a-f]{2}-){5}[0-9a-f]{2}|[0-9a-f]{12}", mac, re.I
    ):
        raise ValueError("请输入主臂的 6 字节 MAC 地址")
    raw = bytes.fromhex(mac.replace(":", "").replace("-", ""))
    if raw[0] & 1 or not any(raw):
        raise ValueError("必须指定单个主臂的 MAC 地址")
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
            raise RuntimeError("无法识别从臂 v1 回包")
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
            raise RuntimeError("从臂 v1 状态字段异常")
        # An expired lease can reject E5 with a valid locked state. Preserve
        # its original fault instead of masking it with another STOP.
        if (
            result
            and not (cmd == CONFIRM and result == 10 and mode == 4)
            and not (cmd == HEARTBEAT and mode == 0 and result == 1)
        ):
            raise RuntimeError(f"从臂拒绝 0x{cmd:02X} · {REASONS[result]}")
        return cls(MODES[mode], fault, bool(flags & 1), bool(flags & 2), bool(flags & 4), channel, raw[6:])

    def expect(self, mode: str, authorized: bool = False) -> None:
        if self.mode != mode or self.authorized != authorized:
            raise RuntimeError(f"板端状态与请求不符 · {self.mode} · {REASONS[self.fault]}")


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
            raise RuntimeError("板端锁存已变化，请重新确认")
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
                raise RuntimeError("从臂桥接应答异常")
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
