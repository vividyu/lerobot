"""Offline transport negotiation for a role-bound Studio camera, with no real USB access."""

import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from studio.backend import vision

pytestmark = pytest.mark.base
YUY2 = cv2.VideoWriter_fourcc(*"YUY2")
MJPG = cv2.VideoWriter_fourcc(*"MJPG")
FPS, FOURCC = cv2.CAP_PROP_FPS, cv2.CAP_PROP_FOURCC


@pytest.fixture
def devices(monkeypatch):
    opened = []
    settings = SimpleNamespace(front_cam="4", wrist_cam="0", native=0, fault="")
    # A black buffer is now a failed camera, not a successful transport.
    frame = np.full((480, 640, 3), 107, dtype=np.uint8)

    class Device:
        def __init__(self, index, backend):
            self.index = index
            self.backend = backend
            self.props = {}
            self.calls = []
            self.released = False
            opened.append(self)

        def isOpened(self):  # noqa: N802 - OpenCV
            return settings.fault != "occupied"

        def release(self):
            self.released = True

        def get(self, key):
            return self.props.get(key, settings.native if key == FOURCC else 0)

        def set(self, key, value):
            self.calls.append((key, value))
            if (key, value) == (FOURCC, YUY2):
                if settings.fault == "negotiate":
                    raise cv2.error("negotiation failed")
                if settings.fault == "ignored":
                    return True
            self.props[key] = value
            return True

        def grab(self):
            return True

        def retrieve(self):
            if self.get(FOURCC) == YUY2:
                if settings.fault == "retrieve":
                    raise cv2.error("invalid transport")
                if settings.fault == "packed":
                    return True, frame[:, :, :2]
            if settings.fault == "empty" and FOURCC in self.props:
                return False, frame
            return True, frame

    monkeypatch.setattr(vision, "_DSHOW", True)
    monkeypatch.setattr(vision.cv2, "VideoCapture", Device)
    pool = vision.CameraPool(lambda: False, read_hardware=lambda: settings)
    try:
        yield pool, opened, settings
    finally:
        pool.release()
        assert all(device.released for device in opened)


def test_front_and_wrist_share_readers_and_follow_rebound_ids(devices):
    pool, opened, settings = devices
    with pool.acquire(4) as front, pool.acquire(4) as preview, pool.acquire(0) as wrist:
        assert preview is front
        front.next_frame(0)
        wrist.next_frame(0)
        assert pool.stream_status()["4"]["format"] == "YUY2"
        assert pool.stream_status()["0"]["format"] == "MJPG"
        assert len(opened) == 2
        by_id = {d.index: d for d in opened}
        assert by_id[4].calls == [
            (cv2.CAP_PROP_FRAME_WIDTH, 640), (cv2.CAP_PROP_FRAME_HEIGHT, 480), (FPS, 15), (FOURCC, YUY2)
        ]
        assert by_id[0].calls[-2:] == [(FPS, 30), (FOURCC, MJPG)]
    settings.front_cam, settings.wrist_cam = "0", "4"
    pool.rebind_preview("front")
    with pool.acquire(0) as front, pool.acquire(4) as wrist:
        front.next_frame(0)
        wrist.next_frame(0)
        assert front.format == "YUY2" and wrist.format == "MJPG"


def test_native_yuy2_does_not_renegotiate_fourcc(devices):
    pool, opened, settings = devices
    settings.native = YUY2
    with pool.acquire(4) as reader:
        reader.next_frame(0)
        assert opened[0].calls[-1] == (FPS, 15)
        assert reader.format == "YUY2" and len(opened) == 1


@pytest.mark.parametrize("misses", [1, 3])
def test_cold_grab_timeouts_do_not_discard_native_format(devices, monkeypatch, misses):
    pool, opened, settings = devices
    settings.native = YUY2
    grab = vision._grab_frame
    calls = []

    def waking(cap):
        calls.append(cap)
        if len(calls) <= misses:
            time.sleep(1.01)
            return None
        return grab(cap)

    monkeypatch.setattr(vision, "_grab_frame", waking)
    with pool.acquire(4) as reader:
        reader.next_frame(0)
        assert reader.first_frame_timeout == 10.0
        assert calls[0] is calls[misses] and len(opened) == 1
        assert reader.format == "YUY2" and not reader.error


def test_persistent_native_timeouts_still_fall_back_before_deadline(devices, monkeypatch):
    pool, opened, settings = devices
    settings.native = YUY2
    grab = vision._grab_frame

    def stalled(cap):
        if cap is opened[0]:
            time.sleep(0.97)
            return None
        return grab(cap)

    monkeypatch.setattr(vision, "_grab_frame", stalled)
    with pool.acquire(4) as reader:
        reader.next_frame(0)
        assert len(opened) == 2 and opened[0].released
        assert reader.format == "MJPG"
        assert not reader.error


@pytest.mark.parametrize("fault", ["ignored", "negotiate", "retrieve", "packed", "empty"])
def test_front_retries_same_id_only_before_publication(devices, fault):
    pool, opened, settings = devices
    settings.fault = fault
    with pool.acquire(4) as reader:
        _, frame = reader.next_frame(0)
        assert frame.shape == (480, 640, 3)
        assert all(d.index == 4 and d.backend == cv2.CAP_DSHOW for d in opened)
        assert all(d.released for d in opened[:-1]) and not opened[-1].released
        assert [v for d in opened for k, v in d.calls if k == FOURCC] == [YUY2, MJPG]
        assert not pool.stream_status()["4"]["error"]
        if fault == "empty":
            assert len(opened) == 3 and opened[-1].calls[-1] == (FPS, 15)
            assert reader.format == ""
        else:
            assert len(opened) == (1 if fault == "ignored" else 2)
            assert reader.format == "MJPG"


def test_busy_camera_does_not_retry(devices):
    pool, opened, settings = devices
    settings.fault = "occupied"
    with pool.acquire(4) as reader, pytest.raises(vision.HTTPException) as exc:
        reader.next_frame(0)
    assert "占用" in exc.value.detail and len(opened) == 1


def test_non_dshow_never_forces_transport(devices, monkeypatch):
    pool, opened, _ = devices
    monkeypatch.setattr(vision, "_DSHOW", False)
    with pool.acquire(4) as reader:
        reader.next_frame(0)
        assert opened[0].backend == cv2.CAP_ANY
        assert FOURCC not in opened[0].props and FPS not in opened[0].props
