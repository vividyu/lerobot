"""Offline DirectShow tests for the calibrated left-hand view of the R1 board."""

import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import HTTPException

from studio.backend import vision

pytestmark = pytest.mark.base

WIDTH, HEIGHT = cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT
FOURCC = cv2.CAP_PROP_FOURCC
YUY2 = cv2.VideoWriter_fourcc(*"YUY2")
MJPG = cv2.VideoWriter_fourcc(*"MJPG")


@pytest.fixture
def wide_camera(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[vision.CameraPool, SimpleNamespace]]:
    # A non-uniform image distinguishes stretching, shifting and interpolation errors.
    pixels = np.random.default_rng(17).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    hw = SimpleNamespace(
        front_cam="1", wrist_cam="2", opened={1: [], 2: []}, fault="", repeats=0,
        expected=cv2.resize(pixels[:, 16:976], (640, 480), interpolation=cv2.INTER_AREA),
        freeze=threading.Event(), blocked=threading.Event(), resume=threading.Event(),
        repeated=threading.Event(),
    )

    class Device:
        def __init__(self, index: int, backend: int) -> None:
            assert backend == cv2.CAP_DSHOW
            self.index = index
            self.props = {WIDTH: 640, HEIGHT: 480, FOURCC: YUY2}
            self.count = 0
            self.released = False
            self.reopened = bool(hw.opened[index])
            assert all(device.released for device in hw.opened[index])
            hw.opened[index].append(self)

        def isOpened(self) -> bool:  # noqa: N802 - OpenCV
            return not self.released

        def set(self, key: int, value: float) -> bool:
            if key == cv2.CAP_PROP_FPS:
                self.props[FOURCC] = YUY2
            if (key == FOURCC and hw.fault == "raw") or (key in (WIDTH, HEIGHT) and hw.fault == "size"):
                return True  # A driver can silently ignore a successful set().
            self.props[key] = value
            return True

        def get(self, key: int) -> float:
            return self.props.get(key, 0.0)

        def grab(self) -> bool:
            time.sleep(0.025)
            return True

        def retrieve(self) -> tuple[bool, np.ndarray]:
            if self.index == 1 and not self.reopened and hw.freeze.is_set():
                hw.blocked.set()
                assert hw.resume.wait(3)
            self.count += 1
            w, h = int(self.get(WIDTH)), int(self.get(HEIGHT))
            if hw.fault == "buffer":
                w, h = 640, 480  # Native buffer contradicts the negotiated format.
            frame = pixels[:h, :w].copy()
            # Encode freshness and handle generation independently of the crop pattern.
            sequence = max(0, self.count - hw.repeats)
            if hw.fault == "frozen":
                sequence = min(sequence, vision._WARM_FRAMES + 2)
                if self.count >= sequence + 5:
                    hw.repeated.set()
            frame[:, :, 2] = (128 if self.reopened else 0) + sequence % 128
            return True, frame

        def release(self) -> None:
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


def _check_crop(frame: np.ndarray, hw: SimpleNamespace) -> None:
    assert frame.shape == (480, 640, 3) and frame.dtype == np.uint8
    np.testing.assert_array_equal(frame[:, :, :2], hw.expected[:, :, :2])


def test_wide_front_shares_only_fresh_cropped_frames_with_preview_and_history(wide_camera):
    pool, hw = wide_camera
    hw.repeats = vision._WARM_FRAMES + 3
    with pool.acquire(1, wide_left=True) as front:
        first, frame = front.next_frame(0)
        assert front.wide_left and front.format == "MJPG"
        assert frame[0, 0, 2] > 0
        _check_crop(frame, hw)
        with pool.acquire(1, wide_left=True) as preview, pool.acquire(2) as wrist:
            assert preview is front and len(hw.opened[1]) == 1
            assert not wrist.wide_left and wrist.next_frame(0)[1].shape == (480, 640, 3)
            stamp, image = preview.next_frame(first)
            assert stamp > first and image[0, 0, 2] != frame[0, 0, 2]
            _check_crop(image, hw)
        assert not hw.opened[1][0].released
        for _, image in front.snapshot_recent()[0]:
            assert image[0, 0, 2] > 0
            _check_crop(image, hw)


@pytest.mark.parametrize("wide", [False, True])
def test_different_view_cannot_replace_active_owner(wide_camera, wide):
    pool, hw = wide_camera
    with pool.acquire(1, wide_left=wide) as owner:
        first, _ = owner.next_frame(0)
        with pytest.raises(HTTPException) as conflict, pool.acquire(1, wide_left=not wide):
            pytest.fail("a different calibration entered the shared stream")
        assert conflict.value.status_code == 409
        assert len(hw.opened[1]) == 1 and owner.next_frame(first)[0] > first
    with pool.acquire(1, wide_left=not wide) as second:
        second.next_frame(0)
        assert second.wide_left is not wide and second is not owner
        assert hw.opened[1][0].released and len(hw.opened[1]) == 2


@pytest.mark.parametrize("case", ["wrist", "unknown", "non_windows"])
def test_wide_view_requires_a_configured_directshow_front(wide_camera, monkeypatch, case):
    pool, hw = wide_camera
    if case == "non_windows":
        monkeypatch.setattr(vision, "_DSHOW", False)
    if case == "unknown":
        pool.read_hardware = None
    with pytest.raises(HTTPException) as refused, pool.acquire(2 if case == "wrist" else 1, wide_left=True):
        pytest.fail("the requested device has no wide-view calibration")
    assert 400 <= refused.value.status_code < 500
    assert not any(hw.opened.values())


@pytest.mark.parametrize("fault", ["raw", "size", "buffer"])
def test_no_native_fallback_or_wrong_size_frame_enters_history(wide_camera, fault):
    pool, hw = wide_camera
    hw.fault = fault
    with pool.acquire(1, wide_left=True) as front:
        front.first_frame_timeout = 1.0
        with pytest.raises(HTTPException) as refused:
            front.next_frame(0)
        assert refused.value.status_code == 503
        assert front.snapshot_recent()[0] == [] and front.frame is None
        assert hw.opened[1]


def test_running_driver_repeats_do_not_refresh_history(wide_camera):
    pool, hw = wide_camera
    hw.fault = "frozen"
    with pool.acquire(1, wide_left=True) as front:
        front.next_frame(0)
        assert hw.repeated.wait(2)
        history, stopped, error, _ = front.snapshot_recent()
        assert history and not stopped and not error
        sequence = [int(image[0, 0, 2]) for _, image in history]
        assert sequence[-1] == vision._WARM_FRAMES + 2
        assert sequence == sorted(set(sequence))


def test_calibrated_wide_request_can_retire_only_a_display_owner(wide_camera):
    pool, hw = wide_camera
    with pool.acquire(1, preview=True) as pip:
        pip.next_frame(0)
        with pool.acquire(1, wide_left=True) as calibrated:
            assert pip.stopped.is_set() and hw.opened[1][0].released
            assert len(hw.opened[1]) == 2
            _check_crop(calibrated.next_frame(0)[1], hw)
            with pytest.raises(HTTPException), pool.acquire(1, preview=True):
                pytest.fail("A display request must not change the view of a calibrated task")
            assert not calibrated.stopped.is_set()


@pytest.mark.parametrize("reopen_fault", ["", "size"])
def test_wide_recovery_discards_stale_handle_and_preserves_crop(wide_camera, reopen_fault):
    pool, hw = wide_camera
    with pool.acquire(1, wide_left=True) as front, pool.acquire(1, wide_left=True) as preview:
        first, _ = front.next_frame(0)
        hw.freeze.set()
        assert hw.blocked.wait(1)
        with front.cv:
            front.timestamp -= 1.0
        try:
            assert front.request_reopen()
            assert not preview.request_reopen()
            assert preview.snapshot_recent()[0] == []
            hw.fault = reopen_fault
        finally:
            hw.resume.set()
        if reopen_fault:
            assert front.stopped.wait(2)
            with pytest.raises(HTTPException) as refused:
                preview.next_frame(first)
            assert refused.value.status_code == 503 and "1280" in refused.value.detail
            assert preview.snapshot_recent()[0] == []
            return
        stamp, image = preview.next_frame(first)
        assert stamp > first and front.wide_left and front.format == "MJPG"
        assert len(hw.opened[1]) == 2 and hw.opened[1][0].released
        _check_crop(image, hw)
        for _, frame in preview.snapshot_recent()[0]:
            assert frame[0, 0, 2] >= 128
            _check_crop(frame, hw)
