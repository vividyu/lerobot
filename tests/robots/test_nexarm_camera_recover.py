"""Explicit paused-sort camera recovery with synthetic DirectShow handles only."""

import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import HTTPException

from studio.backend import sort_camera, vision

pytestmark = pytest.mark.base

YUY2 = cv2.VideoWriter_fourcc(*"YUY2")
MJPG = cv2.VideoWriter_fourcc(*"MJPG")
FOURCC = cv2.CAP_PROP_FOURCC


@pytest.fixture
def camera_pair(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[vision.CameraPool, SimpleNamespace]]:
    hw = SimpleNamespace(
        front_cam="1", wrist_cam="2", fault="", raw=False, opened={1: [], 2: []},
        freeze=threading.Event(), blocked=threading.Event(), resume=threading.Event(),
    )
    original = np.full((480, 640, 3), 25, np.uint8)
    buffered = np.full_like(original, 75)
    good = np.full_like(original, 185)
    original[20:40, 10:20] = good[20:40, 10:20] = 100

    class Device:
        def __init__(self, index: int, backend: int) -> None:
            assert backend == cv2.CAP_DSHOW
            self.owner = threading.get_ident()
            self.index = index
            self.props = {FOURCC: YUY2}
            self.count = 0
            self.released = False
            self.reopened = bool(hw.opened[index])
            assert all(device.released for device in hw.opened[index])
            hw.opened[index].append(self)

        def isOpened(self) -> bool:  # noqa: N802 - OpenCV
            return not (self.reopened and hw.fault == "busy")

        def set(self, key: int, value: float) -> bool:
            if key == FOURCC and self.index == 2 and (hw.raw or (self.reopened and hw.fault == "mode")):
                return True  # Driver silently kept the native transport.
            if self.reopened and hw.fault == "manual" and key == cv2.CAP_PROP_GAIN:
                return False
            self.props[key] = value
            return True

        def get(self, key: int) -> float:
            return self.props.get(key, 0.0)

        def grab(self) -> bool:
            return True

        def retrieve(self) -> tuple[bool, np.ndarray]:
            assert threading.get_ident() == self.owner
            self.count += 1
            if not self.reopened:
                if self.index == 2 and hw.freeze.is_set():
                    hw.blocked.set()
                    assert hw.resume.wait(3)
                return True, original  # A late successful grab on the retiring handle.
            if hw.fault == "stall":
                return False, buffered
            if hw.fault == "resolution":
                return True, buffered[:240]
            return True, buffered if self.count < vision._WARM_FRAMES else good

        def release(self) -> None:
            assert threading.get_ident() == self.owner
            assert not self.released
            self.released = True

    monkeypatch.setattr(vision, "_DSHOW", True)
    monkeypatch.setattr(vision.cv2, "VideoCapture", Device)
    pool = vision.CameraPool(lambda: False, read_hardware=lambda: hw)
    try:
        yield pool, hw
    finally:
        hw.resume.set()
        pool.release()
        assert all(device.released for devices in hw.opened.values() for device in devices)


def test_sort_wait_with_a_blocked_directshow_call_and_shared_preview(
    camera_pair: tuple[vision.CameraPool, SimpleNamespace],
) -> None:
    """The worker queues a reopen, the late old grab is discarded, then both streams must advance."""
    pool, hw = camera_pair
    hw.raw = True
    events: list[str] = []
    reads: list[float] = []

    def publish(message: str) -> None:
        events.append(message)
        assert hw.blocked.is_set()
        hw.resume.set()

    def read_pose() -> list[int]:
        reads.append(time.perf_counter())
        return [2000] * 6

    with pool.acquire(2) as wrist, pool.acquire(2) as preview, pool.acquire(1) as front:
        wrist.next_frame(0)
        front.next_frame(0)
        assert preview is wrist and wrist.format == "YUY2" and front.format == "MJPG"
        hw.freeze.set()
        assert hw.blocked.wait(1)
        with wrist.cv:
            wrist.timestamp -= 1.0
        with pytest.raises(sort_camera.CameraGap, match="夹爪"):
            sort_camera.check_pair(front, wrist)
        sort_camera.wait_for_pair(front, wrist, threading.Event(), lambda: None, read_pose, publish)
        sort_camera.check_pair(front, wrist)
        assert len(reads) > 1 and len(events) == 1 and "夹爪" in events[0]
        assert len(hw.opened[1]) == 1 and len(hw.opened[2]) == 2
        history = preview.snapshot_recent()[0]
        assert len(history) >= 3 and all(int(image[0, 0, 0]) == 185 for _, image in history)


def _stall(wrist: vision.Capture, hw: SimpleNamespace) -> float:
    stamp, _ = wrist.next_frame(0)
    assert not wrist.request_reopen()
    hw.freeze.set()
    assert hw.blocked.wait(1)
    with wrist.cv:
        wrist.timestamp -= 1.0  # Age the frozen frame without delaying every test.
    assert wrist.request_reopen()
    assert not wrist.request_reopen()
    assert wrist.frame is None and wrist.timestamp == 0.0
    assert wrist.latest_before(time.perf_counter()) is None
    assert wrist.snapshot_recent()[0] == []
    with pytest.raises(RuntimeError, match="相机忙"):
        wrist.configure({"gain": 30})
    return stamp


@pytest.mark.parametrize("raw", [False, True])
def test_reopens_only_stale_wrist_in_place_with_manual_settings_and_fresh_frames(
    camera_pair: tuple[vision.CameraPool, SimpleNamespace], raw: bool,
) -> None:
    pool, hw = camera_pair
    hw.raw = raw
    with pool.acquire(2) as wrist, pool.acquire(2) as preview:
        assert preview is wrist
        wrist.next_frame(0)
        with pool.acquire(1) as front:
            front.next_frame(0)
            wrist.configure({"gain": 17})
            wrist.configure({"focus": 50})
            before = _stall(wrist, hw)
            latest = front.timestamp
            assert front.next_frame(latest)[0] > latest
            assert len(hw.opened[2]) == 1
            hw.resume.set()
            stamp, frame = preview.next_frame(before)
            assert stamp > before and int(frame[0, 0, 0]) == 185
            history, stopped, error, _ = wrist.snapshot_recent()
            assert history and not stopped and not error
            assert all(int(image[0, 0, 0]) == 185 for _, image in history)
            assert not wrist.request_reopen()
            assert len(hw.opened[1]) == 1 and not hw.opened[1][0].released
            old, new = hw.opened[2]
            assert old.released and old.owner == new.owner == wrist.thread.ident
            assert old.props == new.props
            assert new.get(FOURCC) == (YUY2 if raw else MJPG)
            assert new.get(cv2.CAP_PROP_GAIN) == 17
            assert new.get(cv2.CAP_PROP_FOCUS) == 50
            assert new.get(cv2.CAP_PROP_AUTOFOCUS) == 0
            assert new.count >= vision._WARM_FRAMES


@pytest.mark.parametrize(
    ("fault", "reason"),
    [("busy", "占用"), ("mode", "格式"), ("manual", "手动设置"), ("stall", "超时"), ("resolution", "超时")],
)
def test_failed_reopen_is_terminal_and_does_not_retry(
    camera_pair: tuple[vision.CameraPool, SimpleNamespace], fault: str, reason: str,
) -> None:
    pool, hw = camera_pair
    hw.fault = fault
    with pool.acquire(2) as wrist:
        wrist.next_frame(0)
        wrist.configure({"gain": 17})
        wrist.first_frame_timeout = 0.2
        _stall(wrist, hw)
        hw.resume.set()
        assert wrist.stopped.wait(1)
        assert reason in wrist.error
        assert not wrist.request_reopen()
        with pytest.raises(HTTPException) as exc:
            wrist.next_frame(0)
        assert exc.value.status_code == 503
        assert wrist.frame is None and wrist.snapshot_recent()[0] == []
    assert len(hw.opened[2]) == 2 and not hw.opened[1]


def test_stop_cancels_pending_reopen_without_touching_a_retiring_handle(
    camera_pair: tuple[vision.CameraPool, SimpleNamespace],
) -> None:
    pool, hw = camera_pair
    with pool.acquire(2) as wrist:
        _stall(wrist, hw)
        wrist.stop()
        hw.resume.set()
        assert not wrist.request_reopen()
    assert len(hw.opened[2]) == 1 and hw.opened[2][0].released


def test_reopen_expires_while_other_camera_negotiates(
    camera_pair: tuple[vision.CameraPool, SimpleNamespace],
) -> None:
    pool, hw = camera_pair
    with pool.acquire(2) as wrist:
        wrist.next_frame(0)
        wrist.first_frame_timeout = 0.2
        with vision._OPEN_LOCK:
            _stall(wrist, hw)
            hw.resume.set()
            assert wrist.stopped.wait(1)
        assert "超时" in wrist.error
    assert len(hw.opened[2]) == 1 and hw.opened[2][0].released


def test_cold_start_waits_but_established_stall_discards_late_old_frame(
    camera_pair: tuple[vision.CameraPool, SimpleNamespace],
) -> None:
    pool, hw = camera_pair
    hw.freeze.set()
    with pool.acquire(2) as wrist:
        assert hw.blocked.wait(1)
        assert not wrist.request_reopen()
        hw.freeze.clear()
        hw.resume.set()
        wrist.next_frame(0)
        hw.resume.clear()
        hw.blocked.clear()
        hw.freeze.set()
        assert hw.blocked.wait(1)
        with wrist.cv:
            wrist.timestamp -= 1.0
        assert pool.stream_status()["2"]["error"]
        hw.resume.set()
        assert int(wrist.next_frame(time.perf_counter())[1][0, 0, 0]) == 185
        assert all(int(img[0, 0, 0]) == 185 for _, img in wrist.snapshot_recent()[0])
    assert len(hw.opened[2]) == 2
