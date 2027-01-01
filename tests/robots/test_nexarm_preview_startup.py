"""Scripted DirectShow cold starts, without USB, wall-clock delays or reader threads."""

from __future__ import annotations

import threading
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from studio.backend import vision
from studio.backend.camera_health import UsbCounters
from studio.backend.camera_identity import CameraIdentity

pytestmark = pytest.mark.base


@pytest.fixture
def preview(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    rig = SimpleNamespace(
        now=100.0, devices=[], log=[], misses=0, black=False, ignore=0, slow_handles=0, dropout=False,
    )

    class Device:
        def __init__(self, index: int, api: int) -> None:
            assert (index, api) == (1, cv2.CAP_DSHOW)
            self.fmt = "YUY2"
            self.requests = self.grabs = 0
            self.closed = False
            self.number = len(rig.devices) + 1
            rig.devices.append(self)

        def isOpened(self) -> bool:
            return not self.closed

        def release(self) -> None:
            assert not self.closed
            self.closed = True

        def get(self, prop: int) -> int:
            assert prop == cv2.CAP_PROP_FOURCC
            return cv2.VideoWriter_fourcc(*self.fmt)

        def set(self, prop: int, value: float) -> bool:
            if prop == cv2.CAP_PROP_FOURCC:
                self.requests += 1
                if self.requests > rig.ignore:
                    self.fmt = int(value).to_bytes(4, "little").decode("ascii")
            return True

        def grab(self) -> bool:
            self.grabs += 1
            assert self.grabs < 30 and not self.closed
            if rig.reader.timestamp:
                if rig.dropout and self.number == 1:
                    rig.now += 1.1
                else:
                    rig.reader.stop()
                return False
            if self.number == 1 and self.grabs <= rig.misses:
                rig.now += 1.0
                return rig.black
            rig.now += 0.6 if self.number <= rig.slow_handles else 0.06
            return True

        def retrieve(self) -> tuple[bool, np.ndarray]:
            black = self.number == 1 and rig.black and self.grabs <= rig.misses
            return True, np.full((480, 640, 3), 0 if black else self.grabs + 50, np.uint8)

    monkeypatch.setattr(vision, "_DSHOW", True)
    monkeypatch.setattr(vision.cv2, "VideoCapture", Device)
    monkeypatch.setattr(vision, "time", SimpleNamespace(perf_counter=lambda: rig.now))
    keys = {1: "2bdf:029a/1111111111111111", 2: "32e6:9005/2222222222222222"}
    peer = SimpleNamespace(stopped=threading.Event(), format="YUY2", signatures=deque(), timestamp=99.9)
    with patch.object(threading.Thread, "start"):
        rig.reader = vision.Capture(
            1, preview=True, role="front", prefer_yuy2=True, peer=lambda: peer,
            identity=CameraIdentity(None, lambda: keys), indices={"front": 1, "wrist": 2},
            counters=UsbCounters("全局", lambda message, level: rig.log.append(message)),
        )
    monkeypatch.setattr(rig.reader.stopped, "wait", lambda delay: rig.reader.stopped.is_set())
    return rig


def test_mjpg_survives_two_slow_misses_without_reopening(preview: SimpleNamespace) -> None:
    preview.misses = 2
    preview.reader._session()
    assert len(preview.devices) == 1 and preview.devices[0].closed
    assert preview.reader.format == "MJPG" and preview.reader.timestamp
    assert preview.reader.counters.status()["interruptions"] == 0
    assert sum("继续等待 MJPG" in msg for msg in preview.log) == 1
    assert "首帧就绪" in preview.log[-1] and "2300 ms" in preview.log[-1]


@pytest.mark.parametrize(("black", "grabs"), [(False, 3), (True, 1)])
def test_mjpg_fallback_deadline_does_not_extend_invalid_frames(
    preview: SimpleNamespace, black: bool, grabs: int,
) -> None:
    preview.misses = 5
    preview.black = black
    preview.reader._session()
    first, second = preview.devices
    assert first.grabs == grabs and first.closed and second.closed
    assert preview.reader.format == "YUY2" and preview.reader.timestamp
    assert any("切换格式" in msg for msg in preview.log)


@pytest.mark.parametrize(("ignored", "fmt"), [(1, "MJPG"), (2, "YUY2")])
def test_cold_preview_retries_fourcc_once_and_allows_working_raw_pair(
    preview: SimpleNamespace, ignored: int, fmt: str,
) -> None:
    preview.ignore = ignored
    preview.reader._session()
    assert len(preview.devices) == 1 and preview.devices[0].requests == 2
    assert preview.reader.requested == "640x480@15 MJPG"
    assert preview.reader.timestamp and preview.reader.format == fmt


def test_sporadic_frames_fall_back_without_publishing_them(preview: SimpleNamespace) -> None:
    preview.slow_handles = 1
    preview.reader._session()
    assert preview.reader.timestamp and preview.reader.format == "YUY2"
    assert len(preview.reader.recent) == 1
    assert any("预热超时" in msg for msg in preview.log)


@pytest.mark.parametrize(("budget", "limit"), [(10.0, 8.5), (5.0, 5.6)])
def test_sporadic_frames_cannot_extend_warmup_forever(
    preview: SimpleNamespace, budget: float, limit: float,
) -> None:
    preview.reader.first_frame_timeout = budget
    preview.slow_handles = 2
    with pytest.raises(RuntimeError, match="预热超时"):
        preview.reader._session()
    assert len(preview.devices) == 2 and all(device.closed for device in preview.devices)
    assert not preview.reader.timestamp and not preview.reader.recent
    assert preview.now - 100 <= limit


@pytest.mark.parametrize("ignored", [0, 1])
def test_live_dropout_logs_retry_and_recovers_same_transport(preview: SimpleNamespace, ignored: int) -> None:
    preview.dropout = True
    preview.ignore = ignored
    preview.reader._read()
    assert [device.fmt for device in preview.devices] == ["MJPG", "MJPG"]
    assert all(device.closed and device.requests == ignored + 1 for device in preview.devices)
    assert preview.reader.counters.status()["reconnects"] == 1
    for transition in ("画面中断", "准备重连", "画面恢复"):
        assert sum(transition in msg for msg in preview.log) == 1


def test_recovery_cannot_silently_switch_a_reviewed_preview_to_raw(preview: SimpleNamespace) -> None:
    preview.reader._established_mode = "MJPG15"
    preview.reader.format = "MJPG"
    preview.ignore = 2
    with pytest.raises(vision._IncompatibleCamera, match="传输格式已改变"):
        preview.reader._session()
    assert len(preview.devices) == 1 and preview.devices[0].closed
    assert not preview.reader.timestamp and preview.reader.format == "MJPG"


def test_diagnostics_during_index_swap_keep_previous_role(preview: SimpleNamespace) -> None:
    pool = vision.CameraPool(lambda: False)
    preview.reader.users = 1
    preview.reader.open_index = 1
    pool.devices[1] = preview.reader
    status = pool.diagnostics(SimpleNamespace(front_cam=2, wrist_cam=1))
    assert status["front"]["index"] == 1 and status["wrist"]["index"] is None
    assert status["wrist"]["state"] == "idle" and not preview.devices
