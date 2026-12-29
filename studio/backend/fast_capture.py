"""Fast preview capture shared by the native Windows worker and in-process adapters."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Iterator

import cv2
import numpy as np

from .camera_health import FrameHealth

_REOPEN = 1.0
PROFILES = ((320, 240, 15, "MJPG"), (640, 480, 15, "MJPG"), (320, 240, 10, ""))


def negotiate(
    cap: cv2.VideoCapture, start: int, video_format: Callable, check: Callable[[], None],
) -> tuple[int, str, float | None]:
    for i in range(start, len(PROFILES)):
        width, height, fps, fourcc = PROFILES[i]
        check()
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        fmt = video_format(cap)
        actual = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        rate = cap.get(cv2.CAP_PROP_FPS)
        if not fourcc or (fmt == fourcc and actual == (width, height) and 0 < rate <= fps + 1):
            return i, fmt, rate if rate > 0 and math.isfinite(rate) else None
    raise RuntimeError("无可用的摄像头格式")


def images(
    cap: cv2.VideoCapture, grab: Callable, stop: threading.Event, driver_fps: float | None,
) -> Iterator[tuple[float, int, int, int | None, bytes]]:
    health = FrameHealth()
    last_good = time.perf_counter()
    valid = 0
    last_encode = 0.0
    while not stop.is_set():
        before = time.perf_counter()
        frame = grab(cap)
        stamp = time.perf_counter()
        if stop.is_set():
            return
        # A newly negotiated DirectShow graph can take several seconds
        # to wake up. The shorter budget is for an established stream.
        if stamp - last_good >= (_REOPEN if last_encode else 4.0):
            raise RuntimeError((health.error or "画面超时") + "，正在重连")
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            valid = 0
            stop.wait(0.02)
            continue
        # If the UVC driver ignores the requested FPS, drain its buffer
        # promptly and encode only fresh frames at the preview rate.
        if driver_fps and driver_fps > 16 and stamp - last_encode < 1 / 16:
            stop.wait(max(0.0, 0.008 - (stamp - before)))
            continue
        if not health.usable(frame, stamp):
            valid = 0
            stop.wait(0.02)
            continue
        valid += 1
        if valid >= 2 or last_encode:
            last_good = last_encode = stamp
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if not ok:
                raise RuntimeError("JPEG 编码失败")
            yield stamp, frame.shape[1], frame.shape[0], health.signature, bytes(buf)
        delay = 0.008 if driver_fps and driver_fps > 16 else 1 / 15
        stop.wait(max(0.0, delay - (time.perf_counter() - before)))
