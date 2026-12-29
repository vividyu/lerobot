"""Low-load MJPEG streams used only by the teaching demo.

There is one capture thread per role, independent of the command stream. Only
that thread opens, reads, encodes or closes the handle. Subscribers share a
single latest JPEG. They never queue frames or reopen the driver themselves.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import threading
import time
import zlib
from collections import deque
from collections.abc import AsyncIterator, Callable
from typing import Any

import cv2
import numpy as np

from examples.nexarm import jade_sorting as jade

_LOG = logging.getLogger(__name__)
_STALE = 0.5
_REOPEN = 1.0
_STAGGER = 0.15
_PROFILES = ((320, 240, 15, "MJPG"), (640, 480, 15, "MJPG"), (320, 240, 10, ""))
_ROLES = ("front", "wrist")


def camera_paths() -> dict[int, str]:
    """Index to symbolic link. Simulation never opens the host device enumerator."""
    if os.name != "nt" or getattr(cv2.VideoCapture, "__module__", "") != "cv2":
        return {}
    from .dshow_paths import video_inputs

    return video_inputs()


class _Ambiguous(RuntimeError):
    """Device enumeration cannot currently prove the requested camera's identity."""


class FastPreview:
    def __init__(
        self, negotiation: Callable, grab: Callable, video_format: Callable, paths: Callable,
    ) -> None:
        self.negotiation = negotiation
        self.grab = grab
        self.video_format = video_format
        self.paths = paths
        self.lock = threading.Lock()
        self.readers: dict[str, _Reader] = {}
        self.bindings: dict[str, str] = {}
        self.generation = dict.fromkeys(_ROLES, 0)
        self.epoch = 0
        self.next_open = 0.0
        self.duplicate = False

    def active(self) -> bool:
        with self.lock:
            return any(r.thread.is_alive() for r in self.readers.values())

    def subscribe(self, role: str, indices: dict[str, int], epoch: int) -> _Reader | None:
        with self.lock:
            if epoch != self.epoch:
                return None
            reader = self.readers.get(role)
            if reader is None or not reader.thread.is_alive():
                reader = self.readers[role] = _Reader(self, role, indices, epoch)
                reader.thread.start()
            elif reader.stop.is_set() or reader.indices != indices:
                # Never open a second handle while an old native read is unwinding.
                return None
            reader.users += 1
            return reader

    def unsubscribe(self, reader: _Reader) -> None:
        with self.lock:
            reader.users -= 1
            if not reader.users:
                reader.stop.set()

    def stop(self) -> None:
        with self.lock:
            self.epoch += 1
            self.bindings.clear()
            self.duplicate = False
            for reader in self.readers.values():
                reader.stop.set()

    def release(self) -> None:
        self.stop()
        for reader in self.readers.values():
            reader.thread.join(2)
            if reader.thread.is_alive():
                raise RuntimeError("快速示教摄像头尚未释放，已取消独占任务启动")

    def status(self) -> dict[str, dict[str, Any]]:
        now = time.perf_counter()
        with self.lock:
            return {
                role: reader.status(now) if (reader := self.readers.get(role)) and not reader.stop.is_set()
                else dict(state="idle", error="", age_ms=None, fps=None, format="", width=0, height=0,
                          generation=self.generation[role], seq=0)
                for role in _ROLES
            }

    def resolve(self, reader: _Reader) -> int:
        """Pin a known device across reconnects, even when DirectShow's order changes."""
        paths = self.paths()
        with self.lock:
            reader.check()
            if paths and len(self.bindings) < 2 and all(
                paths.get(reader.indices[role]) == expected for role, expected in self.bindings.items()
            ):
                # DirectShow may renumber both devices between the two opens.
                # Bind the complete pair from one enumeration, never two snapshots.
                # A missing role can join later only if the known role did not move.
                self.bindings = {role: paths[i] for role, i in reader.indices.items() if i in paths}
            identity = self.bindings.get(reader.role)
            if identity:
                matches = [i for i, name in paths.items() if name == identity]
                if len(matches) != 1:
                    raise _Ambiguous("原摄像头尚未找到，正在核对设备来源")
                index = matches[0]
            elif paths or self.bindings:
                raise _Ambiguous("摄像头编号已变化，正在核对设备来源")
            else:
                index = reader.index
            for role, other in self.readers.items():
                if role == reader.role or not other.thread.is_alive() or other.open_index is None:
                    continue
                # A live handle keeps its physical device if another USB camera
                # is unplugged and the enumeration order shifts underneath it.
                same = self.bindings.get(role) == identity if identity else other.open_index == index
                if same:
                    raise _Ambiguous("两路摄像头来源冲突，正在核对设备")
            reader.open_index = index
            return index

    def verify_duplicate(self, reader: _Reader) -> None:
        """Check only a proven index change, never reconnect on pixel evidence alone."""
        try:
            paths = self.paths()
        except Exception:
            # Failing to read metadata is not evidence against a healthy reader.
            return
        with self.lock:
            reader.check()
            peer = self.readers.get("wrist" if reader.role == "front" else "front")
            if not self.duplicate or not peer or peer.stop.is_set() or len(self.bindings) != 2:
                return
            expected = self.bindings[reader.role]
            if (
                paths and peer.open_index is not None and reader.open_index is not None
                and paths.get(peer.open_index) == self.bindings[peer.role]
                and paths.get(reader.open_index) != expected
            ):
                raise _Ambiguous("摄像头来源已改变，正在恢复原设备")

    def compare(self, reader: _Reader, now: float, signature: int | None) -> None:
        """Call under lock. Only multiple *different* common frames indicate replication.

        Never select a faulty role or reset a device from image similarity alone.
        """
        reader.signatures.append((now, signature))
        peer = self.readers.get("wrist" if reader.role == "front" else "front")
        if not peer or peer.stop.is_set() or now - peer.stamp > _STALE:
            self.duplicate = False
            return
        keys = {value for t, value in peer.signatures if value is not None and now - t < 1.4}
        common = {value for t, value in reader.signatures if value in keys and now - t < 1.4}
        if len(common) >= 3:
            self.duplicate = True
        elif not common:
            self.duplicate = False


class _Reader:
    def __init__(self, owner: FastPreview, role: str, indices: dict[str, int], epoch: int) -> None:
        self.owner = owner
        self.role, self.indices, self.epoch = role, indices, epoch
        self.index = indices[role]
        self.open_index: int | None = None
        self.stop = threading.Event()
        self.users = 0
        self.thread = threading.Thread(target=self.run, name=f"teach-camera-{role}", daemon=True)
        self.generation = self.seq = 0
        self.width = self.height = 0
        self.stamp = 0.0
        self.changed = 0.0
        self.state, self.error = "connecting", ""
        self.format = ""
        self.requested = ""
        self.driver_fps: float | None = None
        self.last_error = ""
        self.retries = 0
        self.last_log = 0.0
        self.signatures: deque[tuple[float, int | None]] = deque(maxlen=24)
        self.packet = b""

    def check(self) -> None:
        if self.stop.is_set() or self.owner.epoch != self.epoch:
            raise RuntimeError("快速预览已结束")

    def status(self, now: float) -> dict[str, Any]:
        age = now - self.stamp if self.stamp else None
        state, error = self.state, self.error
        if state == "live":
            if age is None or age >= _STALE:
                state, error = "recovering", "画面停滞，正在恢复"
            elif self.owner.duplicate:
                state, error = "uncertain", "双摄画面重复，正在核对来源"
        fps = None
        if len(self.signatures) >= 2:
            span = max(self.stamp, now) - self.signatures[0][0]
            fps = round((len(self.signatures) - 1) / max(span, 0.001), 1)
        return dict(
            state=state, error=error, age_ms=round(max(0, age) * 1000) if age is not None else None,
            fps=fps, format=self.format, width=self.width, height=self.height,
            requested=self.requested, driver_fps=self.driver_fps, generation=self.generation,
            seq=self.seq, index=self.open_index, last_frame_monotonic=self.stamp or None,
            identity_verified=self.role in self.owner.bindings and self.open_index is not None,
            signature=self.signatures[-1][1] if self.signatures else None,
            unchanged_ms=round(1000 * (self.stamp - self.changed)) if self.changed else 0,
            retries=self.retries, last_error=self.last_error,
        )

    async def frames(self) -> AsyncIterator[bytes]:
        last = (0, 0)
        while not self.stop.is_set():
            with self.owner.lock:
                current = self.generation, self.seq
                fresh = current != last and self.status(time.perf_counter())["state"] == "live"
                packet = self.packet if fresh else None
            if packet:
                last = current
                yield packet
            else:
                await asyncio.sleep(0.02)

    def negotiate(self, cap: cv2.VideoCapture, start: int) -> None:
        for width, height, fps, fourcc in _PROFILES[start:]:
            self.check()
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            if fourcc:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            fmt = self.owner.video_format(cap)
            actual = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            rate = cap.get(cv2.CAP_PROP_FPS)
            if not fourcc or (fmt == fourcc and actual == (width, height) and 0 < rate <= fps + 1):
                with self.owner.lock:
                    self.requested = f"{width}x{height}@{fps} {fourcc or 'native'}"
                    self.format = fmt
                    self.driver_fps = rate if rate > 0 and math.isfinite(rate) else None
                return

    def open(self, start: int) -> cv2.VideoCapture:
        with self.owner.negotiation(self.check):
            self.stop.wait(max(0.0, self.owner.next_open - time.perf_counter()))
            self.check()
            index = self.owner.resolve(self)
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
            try:
                self.check()
                if not cap.isOpened():
                    raise RuntimeError("摄像头不可用或已占用")
                self.negotiate(cap, start)
                # Detect unplug/reordering while the driver negotiated the stream.
                with self.owner.lock:
                    expected = self.owner.bindings.get(self.role)
                if expected and self.owner.paths().get(index) != expected:
                    raise _Ambiguous("摄像头编号已变化，正在核对设备来源")
                with self.owner.lock:
                    self.check()
                    self.owner.generation[self.role] += 1
                    self.generation = self.owner.generation[self.role]
                    self.seq = 0
                    self.width = self.height = 0
                    self.stamp = 0.0
                    self.changed = 0.0
                    self.signatures.clear()
                return cap
            except Exception:
                cap.release()
                raise
            finally:
                self.owner.next_open = time.perf_counter() + _STAGGER

    def read(self, cap: cv2.VideoCapture) -> None:
        last_good = time.perf_counter()
        valid = 0
        last_check = 0.0
        last_encode = 0.0
        while not self.stop.is_set():
            before = time.perf_counter()
            frame = self.owner.grab(cap)
            stamp = time.perf_counter()
            self.check()
            # A newly negotiated DirectShow graph can take several seconds
            # to wake up. The shorter budget is for an established stream.
            if stamp - last_good >= (_REOPEN if self.seq else 4.0):
                raise RuntimeError("画面超时，正在重连")
            if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
                valid = 0
                self.stop.wait(0.02)
                continue
            # If the UVC driver ignores the requested FPS, drain its buffer
            # promptly and encode only fresh frames at the preview rate.
            if self.driver_fps and self.driver_fps > 16 and stamp - last_encode < 1 / 16:
                self.stop.wait(max(0.0, 0.008 - (stamp - before)))
                continue
            thumb = cv2.resize(frame, (48, 36), interpolation=cv2.INTER_AREA)
            if thumb.max() <= 5:
                valid = 0
                self.stop.wait(0.02)
                continue
            valid += 1
            if valid >= 2 or self.seq:
                last_good = last_encode = stamp
                informative = np.ptp(cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)) > 12
                signature = zlib.crc32(thumb.tobytes()) if informative else None
                jpeg = jade.encode_jpeg_bgr(frame, 75)
                header = (
                    f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n"
                    f"X-Role: {self.role}\r\nX-Generation: {self.generation}\r\nX-Seq: {self.seq + 1}\r\n\r\n"
                ).encode("ascii")
                packet = header + jpeg + b"\r\n"
                with self.owner.lock:
                    self.check()
                    self.height, self.width = frame.shape[:2]
                    self.seq += 1
                    self.stamp, self.packet = stamp, packet
                    self.state, self.error = "live", ""
                    if not self.signatures or self.signatures[-1][1] != signature:
                        self.changed = stamp
                    was_duplicate = self.owner.duplicate
                    self.owner.compare(self, stamp, signature)
                    newly_duplicate = self.owner.duplicate and not was_duplicate
                    verify = self.owner.duplicate and stamp - last_check > 1.0
                if newly_duplicate:
                    _LOG.warning("快速示教双摄出现连续相同的动态画面，正在核对来源")
                if verify:
                    last_check = stamp
                    self.owner.verify_duplicate(self)
                if self.seq == 1:
                    _LOG.info("示教 %s #%s 连接 %d · %dx%d %s %s fps", self.role, self.open_index,
                              self.generation, self.width, self.height, self.format, self.driver_fps)
            delay = 0.008 if self.driver_fps and self.driver_fps > 16 else 1 / 15
            self.stop.wait(max(0.0, delay - (time.perf_counter() - before)))

    def run(self) -> None:
        attempt = 0
        profile = 0
        while not self.stop.is_set():
            cap = None
            try:
                cap = self.open(profile)
                self.read(cap)
            except Exception as exc:
                if self.stop.is_set():
                    break
                if cap is not None and self.seq:
                    attempt = 0
                    profile = 0
                elif cap is not None or isinstance(exc, cv2.error):
                    profile = (profile + 1) % len(_PROFILES)
                with self.owner.lock:
                    self.state = "uncertain" if isinstance(exc, _Ambiguous) else "recovering"
                    self.error, self.packet = str(exc), b""
                    self.last_error = self.error
                    self.retries += 1
                    self.signatures.clear()
                    self.owner.duplicate = False
                if time.perf_counter() - self.last_log >= 5.0:
                    self.last_log = time.perf_counter()
                    _LOG.warning("示教 %s #%d · %s", self.role, self.index, exc)
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except cv2.error:
                        _LOG.warning("示教 %s 释放旧连接失败", self.role, exc_info=True)
                with self.owner.lock:
                    self.open_index = None
            self.stop.wait(min(5.0, 0.25 * 2 ** min(attempt, 5)))
            attempt += 1
