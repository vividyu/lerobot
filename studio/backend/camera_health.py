"""Camera health shared by Studio's full-size and low-load capture profiles."""

from __future__ import annotations

import math
import threading
import zlib
from collections import deque
from typing import Any

import cv2
import numpy as np


def camera_format(cap: cv2.VideoCapture) -> str:
    """Report the transport the driver actually selected, never the requested one."""
    code = cap.get(cv2.CAP_PROP_FOURCC)
    if math.isfinite(code) and 0 < code < 2**32:
        raw = int(code).to_bytes(4, "little")
        if all(32 <= b <= 126 for b in raw):
            return raw.decode("ascii").strip()
    return ""


def grab_frame(cap: cv2.VideoCapture) -> np.ndarray | None:
    """Never expose the allocated but unwritten buffer on a DSHOW timeout.

    OpenCV VideoCapture.read() can report success based on !image.empty()
    even when retrieveFrame() failed after allocating the output matrix.
    """
    if not cap.grab():
        return None
    ok, frame = cap.retrieve()
    if not ok or frame is None or not frame.size:
        return None
    return frame


class UsbCounters:
    """Keep counts across page changes. Normal opens and failed retries are not recoveries."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.interrupted = False
        self.interruptions = self.reconnects = 0
        self.last_error = ""

    def gap(self, reason: str) -> None:
        with self.lock:
            if not self.interrupted:
                self.interruptions += 1
            self.last_error = reason
            self.interrupted = True

    def good(self) -> None:
        with self.lock:
            if self.interrupted:
                self.reconnects += 1
                self.interrupted = False

    def status(self) -> dict[str, Any]:
        with self.lock:
            return dict(interruptions=self.interruptions, reconnects=self.reconnects, last_error=self.last_error)


class FrameHealth:
    """Use a small colour signature for cross-camera checks and exact bytes for frozen streams."""

    def __init__(self) -> None:
        self.last_crc: int | None = None
        self.changed = 0.0
        self.error = ""
        self.signature: int | None = None

    def usable(self, frame: np.ndarray, now: float) -> bool:
        thumb = cv2.resize(frame, (48, 36), interpolation=cv2.INTER_AREA)
        if thumb.max() <= 5:
            self.error = "摄像头返回黑帧"
            return False
        # A stationary scene still has sensor noise. Never use the thumbnail or
        # optical movement alone to diagnose a stuck hardware buffer.
        crc = zlib.crc32(np.ascontiguousarray(frame))
        if crc != self.last_crc:
            self.changed, self.last_crc = now, crc
        elif now - self.changed >= 1.6:
            self.error = "摄像头持续重复旧帧"
            return False
        self.signature = zlib.crc32(thumb) if np.ptp(cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)) > 12 else None
        self.error = ""
        return True


def duplicate_frames(
    recent: deque[tuple[float, int | None]], peer: deque[tuple[float, int | None]], now: float,
    previous: bool,
) -> bool:
    """Require three different overlapping images. One still image is inconclusive."""
    keys = {value for t, value in peer if value is not None and now - t < 1.4}
    common = {value for t, value in recent if value in keys and now - t < 1.4}
    return len(common) >= 3 or (previous and bool(common))


def mjpeg_packet(role: str, generation: int, seq: int, jpeg: bytes) -> bytes:
    header = (
        f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n"
        f"X-Role: {role}\r\nX-Generation: {generation}\r\nX-Seq: {seq}\r\n\r\n"
    ).encode("ascii")
    return header + jpeg + b"\r\n"
