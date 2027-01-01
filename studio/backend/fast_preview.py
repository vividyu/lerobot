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
_ROLE_LABELS = {"front": "全局", "wrist": "夹爪"}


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
            return any(r.alive() for r in self.readers.values())

    def has_subscribers(self) -> bool:
        with self.lock:
            return any((r.alive() or (not r.started and r.users > 0)) and not r.stop.is_set() for r in self.readers.values())

    def releasing_roles(self) -> list[tuple[str, float]]:
        now = time.perf_counter()
        with self.lock:
            return [
                (role, max(0.0, now - (r.stopped_at or now)))
                for role, r in self.readers.items()
                if r.stop.is_set() and r.alive()
            ]

    def retiring_elapsed(self, role: str) -> float | None:
        now = time.perf_counter()
        with self.lock:
            reader = self.readers.get(role)
            if reader and reader.stop.is_set() and reader.alive():
                return max(0.0, now - (reader.stopped_at or now))
            return None

    def wait_retiring(self, timeout: float = 1.5, role: str | None = None) -> bool:
        """Join only already-stopping fast readers so page switches avoid transient conflicts."""
        deadline = time.perf_counter() + timeout
        with self.lock:
            if role is not None:
                target = self.readers.get(role)
                retiring = [target] if target and target.stop.is_set() and target.alive() else []
            else:
                retiring = [r for r in self.readers.values() if r.stop.is_set() and r.alive()]
        for reader in retiring:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            reader.thread.join(remaining)
        return all(not reader.alive() for reader in retiring)

    def try_subscribe(
        self, role: str, indices: dict[str, int], epoch: int, *, start: bool = True,
    ) -> tuple[_Reader | None, str, str]:
        with self.lock:
            if epoch != self.epoch:
                return None, "epoch", "快速示教预览已更新，请重新连接。"
            reader = self.readers.get(role)
            if (
                reader is None
                or (reader.started and not reader.thread.is_alive())
                or (not reader.started and reader.stop.is_set())
            ):
                reader = self.readers[role] = _Reader(self, role, indices, epoch)
                reader.users = 1
                if start:
                    reader.started = True
                    reader.thread.start()
                return reader, "ok", ""
            if reader.stop.is_set():
                # Never open a second handle while an old native read is unwinding.
                return None, "retiring", f"快速示教{_ROLE_LABELS[role]}摄像头正在释放，请稍后重试。"
            if reader.indices != indices:
                if not reader.users:
                    reader.request_stop("摄像头配置已变更")
                    return None, "retiring", f"快速示教{_ROLE_LABELS[role]}摄像头配置已变更，正在释放旧连接。"
                return None, "indices_conflict", "摄像头编号已变更，请先关闭当前快速示教预览后再试。"
            reader.users += 1
            if start and not reader.started:
                reader.started = True
                reader.thread.start()
            return reader, "ok", ""

    def subscribe(self, role: str, indices: dict[str, int], epoch: int) -> _Reader | None:
        return self.try_subscribe(role, indices, epoch, start=True)[0]

    def unsubscribe(self, reader: _Reader) -> None:
        with self.lock:
            reader.users = max(0, reader.users - 1)
            if not reader.users:
                reader.request_stop("订阅已关闭")

    def stop(self, reason: str = "快速示教已停止", *, clear_profiles: bool = False) -> None:
        with self.lock:
            self.epoch += 1
            self.duplicate = False
            # _publish checks the epoch under this lock before remembering a
            # working profile. A retiring reader cannot refill the reset cache.
            if clear_profiles:
                self.profiles.clear()
            for reader in self.readers.values():
                reader.request_stop(reason)

    def release(self, timeout: float = 2.0) -> None:
        self.stop("释放摄像头")
        deadline = time.perf_counter() + timeout
        with self.lock:
            readers = [r for r in self.readers.values() if r.started]
        still_alive: list[str] = []
        for reader in readers:
            remaining = deadline - time.perf_counter()
            if remaining > 0 and reader.thread.is_alive():
                reader.thread.join(remaining)
            if reader.thread.is_alive():
                still_alive.append(reader.role)
        if still_alive:
            roles = "、".join(_ROLE_LABELS[r] for r in still_alive)
            raise RuntimeError(f"快速示教{roles}摄像头尚未释放（等待 {timeout:.1f} 秒），已取消独占任务启动")

    def status(self) -> dict[str, dict[str, Any]]:
        now = time.perf_counter()
        with self.lock:
            result: dict[str, dict[str, Any]] = {}
            for role in _ROLES:
                reader = self.readers.get(role)
                if reader and not reader.stop.is_set():
                    result[role] = reader.status(now)
                elif reader and reader.stop.is_set() and reader.alive():
                    rel_ms = round(max(0.0, now - (reader.stopped_at or now)) * 1000)
                    age = now - reader.stamp if reader.stamp else None
                    result[role] = dict(
                        state="idle",
                        releasing=True,
                        releasing_ms=rel_ms,
                        thread_alive=True,
                        subscribers=reader.users,
                        close_reason=reader.close_reason,
                        error=f"正在释放快速示教{_ROLE_LABELS[role]}摄像头（已等待 {rel_ms / 1000:.1f} 秒）",
                        age_ms=round(max(0, age) * 1000) if age is not None else None,
                        fps=None,
                        format=reader.format,
                        timings_ms=reader.timings_ms.copy(),
                        width=reader.width,
                        height=reader.height,
                        generation=reader.generation or self.generation[role],
                        seq=reader.seq,
                        index=reader.open_index,
                        last_frame_monotonic=reader.stamp or None,
                    )
                else:
                    result[role] = dict(
                        state="idle",
                        releasing=False,
                        releasing_ms=None,
                        thread_alive=False,
                        subscribers=0,
                        close_reason=reader.close_reason if reader else "",
                        error="",
                        age_ms=None,
                        fps=None,
                        format="",
                        timings_ms={},
                        width=0,
                        height=0,
                        generation=self.generation[role],
                        seq=0,
                        index=None,
                    )
            return result

    def resolve(self, reader: _Reader, paths: dict[int, str] | None = None) -> int:
        """Pin a known device across reconnects, even when DirectShow's order changes."""
        try:
            index = self.identity.resolve(reader.role, reader.indices, paths=paths, persist=False)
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
        self.stopped_at: float | None = None
        self.close_reason = ""
        self.started = False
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
        self.timings_ms: dict[str, int] = {}
        self._startup_at = self._warmup_at = 0.0
        self.last_error = ""
        self.last_check = 0.0
        self.retries = 0
        self.last_log = 0.0
        self.signatures: deque[tuple[float, int | None]] = deque(maxlen=24)
        self.packet = b""

    def request_stop(self, reason: str = "") -> None:
        if not self.stop.is_set():
            self.stopped_at = time.perf_counter()
            if reason:
                self.close_reason = reason
            self.stop.set()
            # The owner lock also guards publication. Release the last JPEG and
            # transient duplicate-detection window even if the USB driver stalls.
            self.packet = b""
            self.signatures.clear()

    def ensure_started(self) -> None:
        with self.owner.lock:
            if not self.started and not self.stop.is_set():
                self.started = True
                self.thread.start()

    def alive(self) -> bool:
        return self.started and self.thread.is_alive()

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
            timings_ms=self.timings_ms.copy(),
            seq=self.seq, index=self.open_index, last_frame_monotonic=self.stamp or None,
            identity_verified=self.identity_verified and self.open_index is not None,
            signature=self.signatures[-1][1] if self.signatures else None,
            unchanged_ms=round(1000 * (self.stamp - self.changed)) if self.changed else 0,
            retries=self.retries, last_error=self.last_error,
            subscribers=self.users, thread_alive=self.alive(),
            releasing=False, releasing_ms=None, close_reason="",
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

    def _finish_stage(self, stage: str, start: float) -> float:
        """Measure completed setup stages on the gateway clock, outside the capture loop."""
        now = time.perf_counter()
        with self.owner.lock:
            self.check()
            self.timings_ms[stage] = round((now - start) * 1000)
        return now

    def _opened(
        self, index: int, profile: int, fmt: str, fps: float | None, paths: dict[int, str] | None = None,
        *, negotiating_since: float,
    ) -> None:
        try:
            self.owner.identity.verify(self.role, self.indices, index, paths=paths)
        except RuntimeError as exc:
            raise _Ambiguous(str(exc)) from exc
        verified = bool(self.owner.identity.label(self.role))
        width, height, rate, fourcc = PROFILES[profile]
        with self.owner.lock:
            self.check()
            self._warmup_at = time.perf_counter()
            self.timings_ms["negotiate"] = round((self._warmup_at - negotiating_since) * 1000)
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
                now = time.perf_counter()
                self.timings_ms["warmup"] = round((now - self._warmup_at) * 1000)
                self.timings_ms["total"] = round((now - self._startup_at) * 1000)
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
            self.owner.counters[self.role].event(
                f"快速示教首帧 · 请求 {self.requested} · 实际 {self.width}×{self.height} "
                f"{self.format or '驱动未报告格式'} · {self.timings_ms['total']} ms"
            )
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
                start = time.perf_counter()
                index = self.owner.resolve(self)
                opening = self._finish_stage("enumerate", start)
                try:
                    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
                    if not cap.isOpened():
                        raise RuntimeError("摄像头不可用或已占用")
                    negotiating = self._finish_stage("open", opening)
                    self._opened(
                        index, *negotiate(cap, profile, self.owner.video_format, self.check),
                        negotiating_since=negotiating,
                    )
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
        # Include process launch in enumeration. The stagger belongs only to total.
        start = time.perf_counter()
        with driver.isolated_camera(self.stop) as worker:
            devices = worker.receive("设备识别", driver.OPEN_TIMEOUT)
            self.check()
            index = self.owner.resolve(self, {int(i): key for i, key in devices["paths"].items()})
            self._finish_stage("enumerate", start)
            with self.owner.negotiation(self.check):
                self.stop.wait(max(0.0, self.owner.next_open - time.perf_counter()))
                self.check()
                self.owner.next_open = time.perf_counter() + _STAGGER
            opening = time.perf_counter()
            worker.select(index, profile)
            stage = worker.receive("打开", driver.OPEN_TIMEOUT)
            negotiating = self._finish_stage("open", opening)
            config = worker.receive(stage["stage"], driver.OPEN_TIMEOUT)
            self._opened(
                index, config["profile"], config["format"], config["fps"],
                {int(i): key for i, key in config["paths"].items()},
                negotiating_since=negotiating,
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
        self._startup_at = time.perf_counter()
        attempt = 0
        isolated = _native_windows()
        profile = self.owner.profiles.get(self.role, 0) if isolated else 0
        while not self.stop.is_set():
            previous = self.generation
            # Stages describe the current attempt. Total also includes any
            # failed setup attempts and backoff before the first usable frame.
            with self.owner.lock:
                self.timings_ms.clear()
            try:
                if isolated:
                    self._isolated(profile)
                else:
                    self._in_process(profile)
            except Exception as exc:
                if self.stop.is_set():
                    break
                self.owner.counters[self.role].gap(str(exc), startup=not self.seq)
                if self.generation != previous and self.seq:
                    self._startup_at = time.perf_counter()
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
            delay = min(5.0, 0.25 * 2 ** min(attempt, 5))
            if not self.stop.is_set():
                self.owner.counters[self.role].event(
                    f"快速示教准备重连 · {delay:.2f} 秒后重试", "warn", key="fast-retry",
                )
            self.stop.wait(delay)
            attempt += 1
