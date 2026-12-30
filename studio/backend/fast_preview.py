"""Low-load MJPEG streams used only by the teaching demo.

There is one capture thread per role, independent of the command stream. Only
that thread or its dedicated DirectShow process owns the handle. Subscribers
share a single latest JPEG and never reopen the driver themselves.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from typing import Any

import cv2

from . import fast_camera_worker as driver
from .camera_health import UsbCounters, duplicate_frames, mjpeg_packet
from .camera_identity import CameraIdentity
from .fast_capture import PROFILES, images, negotiate

_LOG = logging.getLogger(__name__)
_STALE = 0.5
_STAGGER = 0.15
_ROLES = ("front", "wrist")


def _native_windows() -> bool:
    return os.name == "nt" and getattr(cv2.VideoCapture, "__module__", "") == "cv2"


def camera_paths() -> dict[int, str]:
    """Index to symbolic link. Simulation never opens the host device enumerator."""
    if not _native_windows():
        return {}
    from .dshow_paths import video_inputs

    return video_inputs()


class _Ambiguous(RuntimeError):
    """Device enumeration cannot currently prove the requested camera's identity."""


class FastPreview:
    def __init__(
        self, negotiation: Callable, grab: Callable, video_format: Callable, identity: CameraIdentity,
        counters: dict[str, UsbCounters],
    ) -> None:
        self.negotiation = negotiation
        self.grab = grab
        self.video_format = video_format
        self.identity = identity
        self.counters = counters
        self.lock = threading.Lock()
        self.readers: dict[str, _Reader] = {}
        self.generation = dict.fromkeys(_ROLES, 0)
        self.epoch = 0
        self.next_open = 0.0
        self.profiles: dict[str, int] = {}
        self.duplicate = False

    def active(self) -> bool:
        with self.lock:
            return any(r.thread.is_alive() for r in self.readers.values())

    def has_subscribers(self) -> bool:
        with self.lock:
            return any(r.thread.is_alive() and not r.stop.is_set() for r in self.readers.values())

    def wait_retiring(self, timeout: float = 1.5) -> None:
        """Join only already-stopping fast readers so page switches avoid transient 409 conflicts."""
        deadline = time.perf_counter() + timeout
        with self.lock:
            retiring = [r for r in self.readers.values() if r.stop.is_set() and r.thread.is_alive()]
        for reader in retiring:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            reader.thread.join(remaining)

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

    def resolve(self, reader: _Reader, paths: dict[int, str] | None = None) -> int:
        """Pin a known device across reconnects, even when DirectShow's order changes."""
        try:
            index = self.identity.resolve(reader.role, reader.indices, paths=paths)
        except RuntimeError as exc:
            raise _Ambiguous(str(exc)) from exc
        with self.lock:
            reader.check()
            reader.open_index = index
            return index

    def verify_duplicate(self, reader: _Reader, paths: dict[int, str] | None = None) -> None:
        with self.lock:
            reader.check()
            peer = self.readers.get("wrist" if reader.role == "front" else "front")
            if not self.duplicate or not peer or peer.stop.is_set():
                return
            current, other = reader.open_index, peer.open_index
        if current is None or other is None:
            return
        if self.identity.moved(reader.role, current, other, paths=paths):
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
        self.duplicate = duplicate_frames(reader.signatures, peer.signatures, now, self.duplicate)


class _Reader:
    def __init__(self, owner: FastPreview, role: str, indices: dict[str, int], epoch: int) -> None:
        self.owner = owner
        self.role, self.indices, self.epoch = role, indices, epoch
        self.index = indices[role]
        self.open_index: int | None = None
        self.identity_verified = False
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
        self.profile = 0
        self.driver_fps: float | None = None
        self.last_error = ""
        self.last_check = 0.0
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
            identity_verified=self.identity_verified and self.open_index is not None,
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

    def _opened(
        self, index: int, profile: int, fmt: str, fps: float | None, paths: dict[int, str] | None = None,
    ) -> None:
        try:
            self.owner.identity.verify(self.role, self.indices, index, paths=paths)
        except RuntimeError as exc:
            raise _Ambiguous(str(exc)) from exc
        verified = bool(self.owner.identity.label(self.role))
        width, height, rate, fourcc = PROFILES[profile]
        with self.owner.lock:
            self.check()
            self.identity_verified = verified
            self.profile, self.format, self.driver_fps = profile, fmt, fps
            self.requested = f"{width}x{height}@{rate} {fourcc or 'native'}"
            self.owner.generation[self.role] += 1
            self.generation = self.owner.generation[self.role]
            self.seq = self.width = self.height = 0
            self.stamp = self.changed = 0.0
            self.packet = b""
            self.signatures.clear()

    def _publish(self, stamp: float, width: int, height: int, signature: int | None, jpeg: bytes) -> bool:
        """Return whether the source needs a fresh device enumeration."""
        self.check()
        if time.perf_counter() - stamp >= _STALE:
            raise RuntimeError("画面传输滞后，正在单独重连")
        packet = mjpeg_packet(self.role, self.generation, self.seq + 1, jpeg)
        with self.owner.lock:
            self.check()
            self.height, self.width = height, width
            self.seq += 1
            self.stamp, self.packet = stamp, packet
            self.state, self.error = "live", ""
            if self.seq == 1:
                # Only remember a negotiated profile after it has delivered a usable frame.
                self.owner.profiles[self.role] = self.profile
            if not self.signatures or self.signatures[-1][1] != signature:
                self.changed = stamp
            was_duplicate = self.owner.duplicate
            self.owner.compare(self, stamp, signature)
            newly_duplicate = self.owner.duplicate and not was_duplicate
            verify = self.owner.duplicate and stamp - self.last_check > 1.0
        if self.owner.duplicate:
            self.owner.counters[self.role].gap("双摄动态画面重复")
        else:
            self.owner.counters[self.role].good()
        if newly_duplicate:
            _LOG.warning("快速示教双摄出现连续相同的动态画面，正在核对来源")
        if verify:
            self.last_check = stamp
        if self.seq == 1:
            _LOG.info("示教 %s #%s 连接 %d · %dx%d %s %s fps", self.role, self.open_index,
                      self.generation, self.width, self.height, self.format, self.driver_fps)
        return verify

    def _in_process(self, profile: int) -> None:
        # Non-Windows drivers and injected camera adapters retain thread affinity.
        cap = None
        try:
            with self.owner.negotiation(self.check):
                self.stop.wait(max(0.0, self.owner.next_open - time.perf_counter()))
                self.check()
                index = self.owner.resolve(self)
                try:
                    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
                    if not cap.isOpened():
                        raise RuntimeError("摄像头不可用或已占用")
                    self._opened(index, *negotiate(cap, profile, self.owner.video_format, self.check))
                finally:
                    self.owner.next_open = time.perf_counter() + _STAGGER
            for frame in images(cap, self.owner.grab, self.stop, self.driver_fps):
                if self._publish(*frame):
                    self.owner.verify_duplicate(self)
        finally:
            if cap is not None:
                cap.release()

    def _isolated(self, profile: int) -> None:
        # No driver operation (including enumeration) holds the shared open lock.
        with driver.isolated_camera(self.stop) as worker:
            devices = worker.receive("设备识别", driver.OPEN_TIMEOUT)
            self.check()
            index = self.owner.resolve(self, {int(i): key for i, key in devices["paths"].items()})
            with self.owner.negotiation(self.check):
                self.stop.wait(max(0.0, self.owner.next_open - time.perf_counter()))
                self.check()
                self.owner.next_open = time.perf_counter() + _STAGGER
            worker.select(index, profile)
            stage = worker.receive("打开", driver.OPEN_TIMEOUT)
            config = worker.receive(stage["stage"], driver.OPEN_TIMEOUT)
            self._opened(
                index, config["profile"], config["format"], config["fps"],
                {int(i): key for i, key in config["paths"].items()},
            )
            while not self.stop.is_set():
                if self.seq:
                    frame = worker.receive("读取", driver.STREAM_TIMEOUT)
                else:
                    frame = worker.receive("首帧", driver.FIRST_FRAME_TIMEOUT)
                if "paths" in frame:
                    self.owner.verify_duplicate(self, {int(i): key for i, key in frame["paths"].items()})
                if self._publish(frame["stamp"], frame["width"], frame["height"], frame["signature"], frame["jpeg"]):
                    worker.request_paths()

    def run(self) -> None:
        attempt = 0
        isolated = _native_windows()
        profile = self.owner.profiles.get(self.role, 0) if isolated else 0
        while not self.stop.is_set():
            previous = self.generation
            try:
                if isolated:
                    self._isolated(profile)
                else:
                    self._in_process(profile)
            except Exception as exc:
                if self.stop.is_set():
                    break
                self.owner.counters[self.role].gap(str(exc))
                if self.generation != previous and self.seq:
                    attempt = 0
                    profile = self.owner.profiles.get(self.role, 0) if isolated else 0
                elif self.generation != previous or isinstance(exc, (TimeoutError, cv2.error, driver.DriverError)):
                    profile = (profile + 1) % len(PROFILES)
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
                with self.owner.lock:
                    self.open_index = None
                    self.identity_verified = False
            self.stop.wait(min(5.0, 0.25 * 2 ** min(attempt, 5)))
            attempt += 1
