"""Paired DirectShow negotiation with synthetic devices. No physical camera is opened."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from studio.backend import color_sort, vision

pytestmark = pytest.mark.base
YUY2 = cv2.VideoWriter_fourcc(*"YUY2")
MJPG = cv2.VideoWriter_fourcc(*"MJPG")
FPS, FOURCC = cv2.CAP_PROP_FPS, cv2.CAP_PROP_FOURCC


@pytest.fixture
def camera_pair(monkeypatch):
    settings = SimpleNamespace(front_cam="1", wrist_cam="2", fault="", opened={1: [], 2: []})
    good = np.full((480, 640, 3), 75, np.uint8)
    buffered = np.full_like(good, 219)

    class Device:
        def __init__(self, index, backend):
            assert backend == cv2.CAP_DSHOW
            self.index = index
            self.props = {FOURCC: YUY2}
            self.calls = []
            self.count = 0
            self.released = False
            assert all(d.released for d in settings.opened[index])
            settings.opened[index].append(self)

        def isOpened(self):  # noqa: N802 - OpenCV
            return True

        def set(self, key, value):
            self.calls.append((key, value))
            if key == FPS:
                self.props[FOURCC] = YUY2
            if key == FOURCC and value == MJPG and self.index == 2:
                if settings.fault == "raw" or (settings.fault == "low" and self.get(FPS) == 30):
                    return True  # a successful set does not prove negotiation
            self.props[key] = value
            return True

        def get(self, key):
            return self.props.get(key, 0)

        def grab(self):
            return True

        def retrieve(self):
            self.count += 1
            if self.index == 2:
                if settings.fault == "stalled":
                    raise cv2.error("设备已停流")
                if settings.fault in ("three", "timeout") and self.get(FPS) == 30:
                    if self.count <= 3:
                        return True, buffered
                    if settings.fault == "timeout":
                        time.sleep(0.91)
                        return False, buffered
                    raise cv2.error("启动时断流")
            return True, good

        def release(self):
            self.released = True

    monkeypatch.setattr(vision, "_DSHOW", True)
    monkeypatch.setattr(vision.cv2, "VideoCapture", Device)
    pool = vision.CameraPool(lambda: False, read_hardware=lambda: settings)
    try:
        yield pool, settings
    finally:
        pool.release()
        assert all(d.released for devices in settings.opened.values() for d in devices)


def test_sorting_cold_start_establishes_yuy2_before_raw_wrist(camera_pair):
    pool, settings = camera_pair
    settings.fault = "raw"
    task = object.__new__(color_sort.ColorSort)
    task.cameras = pool
    task._guard_auto = lambda: None
    task.cancel = threading.Event()
    with task._capture_pair({"front": 1, "wrist": 2}, {"fixed_drop": {"xy": [0, 0]}}) as (front, wrist):
        assert front.format == wrist.format == "YUY2"
        assert len(settings.opened[1]) == len(settings.opened[2]) == 1
        for cam in (front, wrist):
            assert cam.next_frame(cam.timestamp)[0] > 0


def test_running_front_keeps_yuy2_while_wrist_verifies_compression_at_low_rate(camera_pair):
    pool, settings = camera_pair
    settings.fault = "low"
    with pool.acquire(1) as front:
        first, _ = front.next_frame(0)
        with pool.acquire(2) as wrist:
            wrist.next_frame(0)
            assert front.next_frame(first)[0] > first
            assert (front.format, wrist.format) == ("YUY2", "MJPG")
            assert len(settings.opened[1]) == len(settings.opened[2]) == 1
            assert settings.opened[2][0].calls[-4:] == [
                (FPS, 30), (FOURCC, MJPG), (FPS, 15), (FOURCC, MJPG),
            ]


@pytest.mark.parametrize("warm_wrist", [False, True])
def test_raw_only_wrist_causes_unpublished_front_to_fall_back(camera_pair, warm_wrist):
    pool, settings = camera_pair
    settings.fault = "raw"
    if warm_wrist:
        with pool.acquire(2) as wrist:
            wrist.next_frame(0)
            with pool.acquire(1) as front:
                front.next_frame(0)
                assert front.format == "MJPG" and wrist.format == "YUY2"
                assert len(settings.opened[2]) == 1
    else:
        with pool.acquire(1) as front, pool.acquire(2) as wrist:
            wrist.next_frame(0)
            front.next_frame(0)
            assert front.format == "MJPG" and wrist.format == "YUY2"
            assert all(d.released for d in settings.opened[1][:-1])


@pytest.mark.parametrize("fault", ["three", "timeout"])
def test_three_buffered_frames_do_not_publish_or_enter_teaching_history(camera_pair, fault):
    pool, settings = camera_pair
    settings.fault = fault
    with pool.acquire(1) as front, pool.acquire(2) as wrist:
        first, frame = wrist.next_frame(0)
        front.next_frame(0)
        assert int(frame[0, 0, 0]) == 75
        assert all(int(f[0, 0, 0]) == 75 for _, f in wrist.snapshot_recent()[0])
        assert wrist.next_frame(first)[0] > first
        assert len(settings.opened[2]) == 2
        assert settings.opened[2][0].released
        assert settings.opened[2][1].calls[-2:] == [(FPS, 15), (FOURCC, MJPG)]
        assert front.format == "YUY2" and wrist.format == "MJPG"


def test_running_reader_never_switches_format_on_fault(camera_pair):
    pool, settings = camera_pair
    with pool.acquire(1) as front, pool.acquire(2) as wrist:
        front.next_frame(0)
        wrist.next_frame(0)
        settings.fault = "stalled"
        deadline = time.perf_counter() + 2
        while len(settings.opened[2]) < 2:
            assert time.perf_counter() < deadline
            time.sleep(0.01)
        assert "设备已停流" in wrist.error and wrist.timestamp == 0 and not wrist.recent
        with pool.acquire(2) as shared:
            assert shared is wrist
            settings.fault = ""
            wrist.next_frame(time.perf_counter())
            assert wrist.format == "MJPG" and not wrist.error
        assert all(device.released for device in settings.opened[2][:-1])
        assert len(settings.opened[1]) == 1
        assert not front.stopped.is_set()


def test_reacquire_waits_for_stopped_reader_without_duplicate_handle(camera_pair):
    pool, settings = camera_pair
    with pool.acquire(2) as wrist:
        wrist.next_frame(0)
    pending = threading.Event()
    # Model a driver finishing teardown just after the first release wait.
    wrist.thread = SimpleNamespace(is_alive=lambda: not pending.is_set(), join=lambda _: pending.set())
    with pool.acquire(2) as second:
        second.next_frame(0)
        assert pending.is_set() and second is not wrist and len(settings.opened[2]) == 2


def test_release_wait_rechecks_exclusive_reservation(camera_pair):
    pool, settings = camera_pair
    with pool.acquire(2) as wrist:
        wrist.next_frame(0)
    reserved = threading.Event()
    pool.reserved = reserved.is_set

    def finish(_):
        assert not pool.lock.locked()
        reserved.set()

    retiring = SimpleNamespace(is_alive=lambda: not reserved.is_set(), join=finish)
    with patch.object(wrist, "thread", retiring), pytest.raises(vision.HTTPException) as busy, pool.acquire(2):
        pytest.fail("new owner entered during exclusive job")
    assert busy.value.status_code == 409 and "独占" in busy.value.detail
    assert len(settings.opened[2]) == 1
