"""Shared camera acquisition and one-shot classification for Studio."""

from __future__ import annotations

import asyncio
import math
import os
import threading
import time
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from datetime import datetime
from functools import partial
from itertools import count
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import uuid4

import cv2
import numpy as np
import requests
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from examples.nexarm import jade_sorting as jade

from .camera_health import FrameHealth, UsbCounters, duplicate_frames, mjpeg_packet
from .camera_health import camera_format as _camera_format
from .camera_health import grab_frame as _grab_frame
from .camera_identity import CameraIdentity
from .fast_preview import FastPreview
from .fast_preview import camera_paths as _camera_paths

Camera = Literal["wrist", "front"]

# DirectShow shares its device manager between instances. Only serialize camera
# negotiation, never frame delivery (a timeout on one USB device can take 1 s).
_OPEN_LOCK = threading.Lock()
_DSHOW = os.name == "nt"
_PREVIEW_STALE_S = 0.5
_REOPEN_STALE_S = 0.65
_RAW_FORMATS = frozenset({"YUY2", "YUYV", "UYVY", "NV12", "I420"})
_WARM_FRAMES = 5
_MJPG_WAKE_S = 2.9  # Allow two slow DirectShow misses on a confirmed MJPG preview.
_PREVIEW_WARMUP_S = 4.0  # Per transport, including valid but sporadic frames.
_GENERATIONS = count(1)
_ROLE_LABELS = {"front": "全局", "wrist": "夹爪"}


@contextmanager
def _negotiation_lock(check: Callable[[], None] | None) -> Iterator[None]:
    """Allow a queued recovery to expire while a different device negotiates."""
    if check is None:
        with _OPEN_LOCK:
            yield
        return
    while not _OPEN_LOCK.acquire(timeout=0.05):
        check()
    try:
        check()
        yield
    finally:
        _OPEN_LOCK.release()


def _open_camera(
    index: int, *, mode: str, check: Callable[[], None] | None = None,
    retry_mjpg15: bool = False,
) -> tuple[cv2.VideoCapture, str]:
    """Negotiate a transport on the supplied physical device. Empty mode leaves FOURCC alone."""
    with _negotiation_lock(check):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if _DSHOW else cv2.CAP_ANY)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"相机 {index} 不可用或已被占用")
            if mode == "R1_MJPG":
                # The R1 wide view is a different optical crop. Falling back to
                # VGA here would pair the image with the wrong principal point.
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 15)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                size = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                if size != (1280, 720) or _camera_format(cap) != "MJPG":
                    raise _IncompatibleCamera("全局摄像头未能启用 1280 × 720 MJPG，无法使用 底板宽幅取景。")
                return cap, "MJPG"
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if not _DSHOW:
                return cap, ""
            # DSHOW may reopen the device in its default format on an FPS
            # change. Select FOURCC last. A driver can ignore either request.
            if mode == "YUY2":
                cap.set(cv2.CAP_PROP_FPS, 15)
                # Some cameras are already in native YUY2 at 15 Hz. Avoid
                # resetting their exposure by forcing a second negotiation.
                if _camera_format(cap) != "YUY2":
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUY2"))
                if _camera_format(cap) == "YUY2":
                    return cap, "YUY2"
                # A driver may ignore set() or return a different format.
                # Negotiate MJPG on this handle before considering a reopen.
                mode = "MJPG"
            cap.set(cv2.CAP_PROP_FPS, 30 if mode == "MJPG" else 15)
            if mode:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                if (mode == "MJPG" or retry_mjpg15) and _camera_format(cap) in _RAW_FORMATS:
                    # A 30 Hz request may require 15 Hz instead. A new overhead
                    # preview handle can need a second FOURCC even on recovery.
                    if mode == "MJPG":
                        cap.set(cv2.CAP_PROP_FPS, 15)
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            return cap, _camera_format(cap)
        except Exception:
            cap.release()
            raise


_PROPERTIES = {
    "exposure": (cv2.CAP_PROP_EXPOSURE, cv2.CAP_PROP_AUTO_EXPOSURE),
    "white_balance": (cv2.CAP_PROP_WB_TEMPERATURE, cv2.CAP_PROP_AUTO_WB),
    "focus": (cv2.CAP_PROP_FOCUS, cv2.CAP_PROP_AUTOFOCUS),
    "gain": (cv2.CAP_PROP_GAIN, None),
}


def _manual_settings(cap: cv2.VideoCapture, requested: dict[str, float]) -> dict[str, float]:
    """Set explicit values once and reject unsupported or silently ignored settings."""
    updates = []
    for name, goal in requested.items():
        prop, auto = _PROPERTIES[name]
        if auto is not None:
            # The V4L2 backend uses 1 for manual exposure. DSHOW uses 0.
            manual = 1.0 if auto == cv2.CAP_PROP_AUTO_EXPOSURE and cap.getBackendName() == "V4L2" else 0.0
            updates.append((auto, manual, f"{name} 自动调节"))
        updates.append((prop, goal, name))
    previous = {key: cap.get(key) for key, _, _ in updates}
    applied = []
    result = {}
    try:
        for key, goal, label in updates:
            if not cap.set(key, goal):
                raise RuntimeError(f"相机不支持手动设置 {label}，请改用软件复核")
            applied.append(key)
        # Setting gain can affect exposure. Read the entire group back after the final change.
        for key, goal, label in updates:
            actual = cap.get(key)
            if not math.isclose(actual, goal, rel_tol=0.01, abs_tol=0.01):
                raise RuntimeError(f"相机 {label} 设置未生效，读回 {actual}，目标 {goal}")
            if label in requested:
                result[label] = actual
    except (RuntimeError, cv2.error) as error:
        # A failed check must not silently leave a preview in a partly manual state.
        restored = True
        for key in reversed(applied):
            try:
                if not math.isfinite(previous[key]) or not cap.set(key, previous[key]):
                    restored = False
            except cv2.error:
                restored = False
        if not restored:
            raise RuntimeError(f"{error}。请手动复核相机原参数。") from error
        raise
    return result


class _IncompatibleCamera(RuntimeError):
    """A previously validated optical profile can no longer be guaranteed."""


class Capture:
    """A single reader owns the device. Consumers never queue stale frames."""

    def __init__(
        self, index: int, *, prefer_yuy2: bool = False, peer: Callable[[], Capture | None] | None = None,
        wide_left: bool = False, preview: bool = False, identity: CameraIdentity | None = None,
        role: str = "", indices: dict[str, int] | None = None, counters: UsbCounters | None = None,
    ) -> None:
        """Start the sole reader for an open device."""
        self.index = index
        self.open_index: int | None = None
        self.role, self.indices, self.identity = role, indices or {}, identity
        self.counters = counters or UsbCounters()
        self.preview = preview
        self.generation = 0
        self.signatures: deque[tuple[float, int | None]] = deque(maxlen=32)
        self.duplicate = False
        self.last_check = 0.0
        self.width = self.height = 0
        self._manual: dict[str, float] = {}
        self._established_mode: str | None = None
        self._jpeg_lock = threading.Lock()
        self._jpeg: tuple[float, bytes] = (0.0, b"")
        self.prefer_yuy2 = prefer_yuy2
        self.wide_left = wide_left
        self._peer = peer
        # On Windows the same camera can take several seconds to wake and
        # negotiate up to three formats. Never give a running stream this grace.
        self.first_frame_timeout = (10.0 if prefer_yuy2 else 8.0) if _DSHOW else 4.0
        self.cv = threading.Condition()
        self.stopped = threading.Event()
        self.stopped_at: float | None = None
        self.close_reason = ""
        self.users = 0
        self.preview_users = 0
        self.error = ""
        self.fatal_error = ""
        self.format = ""
        self.requested = ""
        self._requested: tuple[dict[str, float], Future[dict[str, float]]] | None = None
        self._reopen_deadline = 0.0
        self.frame: np.ndarray | None = None
        self.timestamp = 0.0
        # Keep a bounded short history (<=24 frames, ~0.8s @ 30Hz) so the
        # background teaching sampler can resolve jitter without unbounded RAM.
        self.recent: deque[tuple[float, np.ndarray]] = deque(maxlen=24)
        self.thread = threading.Thread(target=self._read, name=f"camera-{index}", daemon=True)
        self.thread.start()

    def _companion(self) -> Capture | None:
        """Observe only a currently open peer. Never acquire it or wait on its lock."""
        peer = self._peer() if self._peer else None
        return peer if peer and not peer.stopped.is_set() else None

    def request_reopen(self) -> bool:
        """Queue one recovery after the sorting owner has paused; never touch the driver here."""
        with self.cv:
            now = time.perf_counter()
            if (
                self.stopped.is_set()
                or self._requested is not None
                or self._reopen_deadline
                or not self.timestamp
                or now - self.timestamp < _REOPEN_STALE_S
            ):
                return False
            self.counters.gap(self.error or "画面停滞")
            self._reopen_deadline = now + self.first_frame_timeout
            self.error = f"相机 {self.index} 画面已中断，正在重新取帧"
            self.frame = None
            self.timestamp = 0.0
            self.recent.clear()
            self.cv.notify_all()
            return True

    def _check_reopen(self) -> None:
        if self.stopped.is_set() or time.perf_counter() >= self._reopen_deadline:
            raise RuntimeError(f"相机 {self.index} 恢复已取消或超时")

    def _open(self, mode: str, check: Callable[[], None] | None = None) -> tuple[cv2.VideoCapture, str]:
        began = time.perf_counter()
        index = self.identity.resolve(self.role, self.indices) if self.identity else self.index
        if self.stopped.is_set():
            raise RuntimeError("预览已结束")
        cap, actual = _open_camera(
            index, mode=mode, check=check,
            retry_mjpg15=(
                self.preview and self.prefer_yuy2 and mode == "MJPG15"
                and (self._established_mode is None or self.format == "MJPG")
            ),
        )
        try:
            if self.identity:
                self.identity.verify(self.role, self.indices, index)
            if self.stopped.is_set():
                raise RuntimeError("预览已结束")
        except Exception:
            cap.release()
            raise
        self.open_index = index
        self.requested = {
            "R1_MJPG": "1280x720@15 MJPG",
            "MJPG": "640x480@30 MJPG",
            "MJPG15": "640x480@15 MJPG",
            "YUY2": "640x480@15 YUY2",
        }.get(mode, "640x480@15 native" if _DSHOW else "640x480 native")
        self.generation = next(_GENERATIONS)
        self.signatures.clear()
        self.duplicate = False
        self.counters.event(
            f"打开设备 {index} · 请求 {self.requested} · 回报 {actual or '驱动未报告格式'}"
            f" · {(time.perf_counter() - began) * 1000:.0f} ms", key=f"open:{mode}",
        )
        return cap, actual

    def _log_fallback(self, mode: str, next_mode: str, reason: str) -> None:
        self.counters.event(
            f"切换格式 {mode} → {next_mode or '驱动默认'} · {reason}", "warn", key=f"fallback:{mode}",
        )

    def _same_source(self, stamp: float, signature: int | None) -> bool:
        self.signatures.append((stamp, signature))
        peer = self._companion()
        if peer is None:
            self.duplicate = False
        else:
            self.duplicate = duplicate_frames(self.signatures, peer.signatures.copy(), stamp, self.duplicate)
            if (self.duplicate and self.identity and self.open_index is not None
                    and peer.open_index is not None and stamp - self.last_check > 1):
                self.last_check = stamp
                if self.identity.moved(self.role, self.open_index, peer.open_index):
                    raise RuntimeError("摄像头来源已变化，正在恢复原设备")
        return self.duplicate

    def jpeg(self, stamp: float, frame: np.ndarray) -> bytes:
        """Subscribers at the same sequence share one encode, outside the camera lock."""
        with self._jpeg_lock:
            if self._jpeg[0] != stamp:
                self._jpeg = stamp, jade.encode_jpeg_bgr(frame, 78)
            return self._jpeg[1]

    def _read(self) -> None:
        """Retry only on this reader thread. Never create a second handle behind a blocked driver."""
        attempt = 0
        try:
            while not self.stopped.is_set():
                try:
                    self._session()
                    break
                except Exception as exc:
                    if self.stopped.is_set():
                        break
                    with self.cv:
                        if self.timestamp:
                            attempt = 0
                        self.error = str(exc)
                        self.counters.gap(self.error, startup=self._established_mode is None)
                        self.frame, self.timestamp = None, 0.0
                        self.recent.clear()
                        self.cv.notify_all()
                    # An incompatible transport or failed calibration must never
                    # replace a reviewed frame. Sorting also has its own deadline.
                    delay = min(2.0, 0.25 * 2 ** min(attempt, 3))
                    if not self.identity or isinstance(exc, _IncompatibleCamera):
                        self.fatal_error = str(exc)
                        break
                    if self._reopen_deadline and time.perf_counter() + delay >= self._reopen_deadline:
                        self.fatal_error = str(exc)
                        break
                    if self._established_mode is None and not self.preview:
                        self.fatal_error = str(exc)
                        break
                    self.counters.event(f"准备重连 · {delay:.2f} 秒后重试", "warn", key="retry")
                    self.stopped.wait(delay)
                    attempt += 1
        finally:
            self.stop()

    def _session(self) -> None:
        cap = None
        manual = self._manual
        recovering = self._established_mode is not None
        session_start = time.perf_counter()
        standard_preview = self.preview and not self.wide_left
        health = FrameHealth()
        try:
            modes = ["MJPG", ""] if _DSHOW else [""]
            if self.wide_left:
                modes = ["R1_MJPG"]
            elif self.preview and _DSHOW:
                modes = ["MJPG15", ""]
            elif _DSHOW and self.prefer_yuy2:
                modes.insert(0, "YUY2")
            previous_wide = None
            established = recovering
            mode = self._established_mode or ""
            if recovering:
                cap = self._restore(mode)
                warm = slow = 0
                last = 0.0
                started = time.perf_counter()
            settling = 0
            while not self.stopped.is_set():
                if self._reopen_deadline:
                    self._check_reopen()
                    if not recovering:
                        # Serialize release and reopen on the sole driver thread. A
                        # pending native grab must return before this point.
                        recovering = True
                        assert cap is not None
                        session_start = time.perf_counter()
                        cap.release()
                        cap = None
                        cap = self._restore(mode)
                        health = FrameHealth()
                        previous_wide = None
                        started = time.perf_counter()
                        warm = slow = settling = 0
                        last = 0.0
                if cap is None:
                    self.format = ""
                    self.requested = ""
                    if standard_preview:
                        health = FrameHealth()
                    warm = 0
                    last = 0.0
                    slow = 0
                    peer = self._companion()
                    if modes[0] == "YUY2" and peer and peer.format in _RAW_FORMATS:
                        # An already running raw wrist stream has priority.
                        modes.pop(0)
                    mode = modes.pop(0)
                    try:
                        cap, self.format = self._open(mode)
                    except cv2.error:
                        if not modes:
                            raise
                        self._log_fallback(mode, modes[0], "驱动打开或协商失败")
                        continue
                    if mode == "YUY2" and self.format != "YUY2":
                        modes.pop(0)  # MJPG was negotiated on the same handle.
                        mode = "MJPG"
                    if mode == "MJPG" and self.format == "MJPG" and self._companion():
                        modes.insert(0, "MJPG15")
                    started = time.perf_counter()
                if not established and mode == "YUY2":
                    # While a cold pair negotiates, the wrist may reject MJPG
                    # or fall back to native raw after several failed grabs.
                    # Only the unpublished overhead stream may give up YUY2.
                    peer = self._companion()
                    if peer and peer.format in _RAW_FORMATS:
                        cap.release()
                        cap = None
                        continue
                # VideoCapture is used exclusively from this thread, even if
                # a live preview and a calibration request share a device.
                with self.cv:
                    request = self._requested
                if request is not None and (established or self._peer is None):
                    settings, reply = request
                    # Never reopen and silently lose manual calibration settings.
                    established = True
                    if reply.set_running_or_notify_cancel():
                        try:
                            result = _manual_settings(cap, settings)
                            manual.update(settings)
                            reply.set_result(result)
                            settling = 3
                        except (RuntimeError, cv2.error) as exc:
                            reply.set_exception(RuntimeError(str(exc)))
                    with self.cv:
                        self._requested = None
                        self.recent.clear()
                        self.frame = None
                        self.timestamp = 0.0
                        self.cv.notify_all()
                before = time.perf_counter()
                try:
                    frame = _grab_frame(cap)
                except cv2.error:
                    if established or not modes:
                        raise
                    self._log_fallback(mode, modes[0], "驱动取帧异常")
                    cap.release()
                    cap = None
                    continue
                stamp = time.perf_counter()
                if self.stopped.is_set():
                    break
                # Bound the entire preview attempt, even if intermittent good
                # frames alternate with failures or a fallback renegotiates.
                warming_preview = standard_preview and (not established or recovering) and not self._reopen_deadline
                if warming_preview and stamp - session_start >= self.first_frame_timeout:
                    raise RuntimeError(f"相机 {self.index} 预热超时，未能连续取得稳定画面")
                missed_grab = frame is None
                if self.wide_left and frame is not None:
                    if frame.shape != (720, 1280, 3) or frame.dtype != np.uint8:
                        raise _IncompatibleCamera("全局摄像头宽幅画面尺寸或格式已改变，请检查取景。")
                    # Crop the real left margin and resample isotropically. The
                    # optical axis is now at u=416 instead of 320. DirectShow
                    # may repeat an old frame while the new graph is waking.
                    frame = cv2.resize(frame[:, 16:976], (640, 480), interpolation=cv2.INTER_AREA)
                    if previous_wide is not None and np.array_equal(previous_wide, frame):
                        if stamp - (self.timestamp or started) < 1:
                            self.stopped.wait(0.01)
                            continue
                        frame = None
                    else:
                        previous_wide = frame
                if (
                    frame is not None
                    and (frame.shape != (480, 640, 3) or (recovering and frame.dtype != np.uint8))
                    and (recovering or (self.format and (self.prefer_yuy2 or self._peer is not None)))
                ):
                    # Never feed an unconverted YUV buffer or a different
                    # resolution into the calibrated overhead projection.
                    frame = None
                reason = ""
                if frame is not None and self.identity:
                    if not health.usable(frame, stamp):
                        reason = health.error
                        frame = None
                    elif self._same_source(stamp, health.signature):
                        reason = "双摄动态画面重复，正在核对设备来源"
                        frame = None
                    elif established and not recovering and self.timestamp and stamp - self.timestamp > 1.0:
                        # Discard late returns from before the USB dropout.
                        raise RuntimeError("画面停滞，正在清除旧帧")
                if frame is None:
                    warm = 0
                    slow = 0
                    last = 0.0
                    duration = stamp - before
                    failure = f"取帧超时（{duration * 1000:.0f} ms）" if duration >= 0.9 else "取帧失败"
                    self.error = f"相机 {self.index} {failure}，请检查 USB 连接和设备占用"
                    peer = self._companion()
                    if peer and self.format in _RAW_FORMATS and peer.format in _RAW_FORMATS:
                        self.error = f"相机 {self.index} {failure}，双摄均未压缩，请检查 USB 带宽或分开连接"
                    if reason:
                        self.error = reason
                    if self.identity and (
                        (established and not recovering and stamp - (self.timestamp or started) >= 1.0)
                        or ((recovering or not modes) and stamp - started >= 4.0)
                    ):
                        raise RuntimeError(self.error)
                    # After idle, DirectShow can time out three times before
                    # the first valid native frame. Reopening at 2 s restarts
                    # the wake-up. Use only the existing startup budget, and
                    # keep fast fallback for invalid buffers and busy USB pairs.
                    grace = 1.9 if mode == "YUY2" else 0.9
                    if mode == "YUY2" and not peer and duration >= 0.9:
                        grace = 4.9
                    elif (
                        standard_preview and not established and mode == "MJPG15"
                        and self.format == "MJPG" and missed_grab and duration >= 0.9
                    ):
                        grace = _MJPG_WAKE_S
                        if stamp - started < grace:
                            self.counters.event(f"{self.error} · 继续等待 MJPG 首帧", "warn", key="wake")
                    if modes and not established and stamp - started >= grace:
                        self._log_fallback(mode, modes[0], self.error)
                        cap.release()
                        cap = None
                        continue
                    self.stopped.wait(0.02)
                    continue
                if recovering or (not established and self._peer):
                    # A shared USB link may deliver 1–3 buffered frames then
                    # stall. Do not publish those frames or carry them to the
                    # history of a different transport.
                    interval = stamp - last
                    slow = slow + 1 if last and interval >= _PREVIEW_STALE_S else 0
                    if slow >= 2:
                        # Keep warming up, but distinguish intermittent delivery
                        # from a disconnected camera if the deadline is reached.
                        role = "全局" if self.prefer_yuy2 else "夹爪"
                        self.error = f"{role}摄像头实测仅 {1 / interval:.1f} Hz，请检查双摄 USB 带宽"
                    warm = warm + 1 if interval < _PREVIEW_STALE_S else 1
                    last = stamp
                    peer = self._companion()
                    if warm < _WARM_FRAMES or (
                        not recovering
                        and mode == "YUY2"
                        and peer
                        and (not peer.timestamp or peer.format in _RAW_FORMATS)
                    ):
                        if warming_preview and stamp - started >= _PREVIEW_WARMUP_S:
                            reason = f"相机 {self.index} 预热超时，未连续取得 {_WARM_FRAMES} 帧"
                            if recovering or not modes:
                                raise RuntimeError(reason)
                            self._log_fallback(mode, modes[0], reason)
                            cap.release()
                            cap = None
                            continue
                        self.stopped.wait(max(0.0, 0.008 - (stamp - before)))
                        continue
                established = True
                if settling:
                    settling -= 1
                    continue
                with self.cv:
                    if self._reopen_deadline:
                        if not recovering:
                            continue  # An old-handle grab finished after request_reopen().
                        self._check_reopen()
                        self._reopen_deadline = 0.0
                    first_frame = recovering or self._established_mode is None
                    recovering = False
                    self._established_mode = mode
                    self.counters.good()
                    self.height, self.width = (720, 1280) if self.wide_left else frame.shape[:2]
                    self.error = ""
                    self.frame = frame
                    self.timestamp = stamp
                    self.recent.append((self.timestamp, frame))
                    self.cv.notify_all()
                if first_frame:
                    self.counters.event(
                        f"首帧就绪 · {self.width}×{self.height} {self.format or '驱动未报告格式'}"
                        f" · {(stamp - session_start) * 1000:.0f} ms", "ok",
                    )
                # Prevent a busy loop for non-blocking drivers without adding
                # a fixed delay to every real, blocking camera read.
                self.stopped.wait(max(0.0, 0.008 - (stamp - before)))
        finally:
            self.open_index = None
            if cap is not None:
                cap.release()

    def _restore(self, mode: str) -> cv2.VideoCapture:
        reopen_mode = "YUY2" if self.format == "YUY2" and mode else mode
        cap, actual = self._open(reopen_mode, self._check_reopen if self._reopen_deadline else None)
        try:
            if actual != self.format:
                raise _IncompatibleCamera(f"相机 {self.index} 重连后传输格式已改变，请复核相机")
            if self._manual:
                try:
                    _manual_settings(cap, self._manual)
                except (cv2.error, RuntimeError) as exc:
                    raise _IncompatibleCamera(str(exc)) from exc
            return cap
        except Exception:
            cap.release()
            raise

    def stop(self, reason: str = "") -> None:
        """Wake all consumers and request device release."""
        if not self.stopped.is_set():
            self.stopped_at = time.perf_counter()
            if reason:
                self.close_reason = reason
            self.stopped.set()
        with self.cv:
            self.cv.notify_all()

    def configure(self, settings: dict[str, float]) -> dict[str, float]:
        """Apply controls on the reader and report device feedback before the next grab."""
        with self.cv:
            if self._requested is not None or self.stopped.is_set() or self._reopen_deadline:
                raise RuntimeError("相机忙或已关闭，无法设置拍摄参数")
            reply: Future[dict[str, float]] = Future()
            self._requested = dict(settings), reply
            timeout = self.first_frame_timeout if self._peer and not self.timestamp else 4.0
            if not self.cv.wait_for(lambda: reply.done() or self.stopped.is_set(), timeout=timeout):
                if not reply.cancel():
                    self.stop()
                raise RuntimeError("等待相机参数回读超时")
            if self.stopped.is_set():
                raise RuntimeError(self.error or "相机已关闭")
            return reply.result()

    def next_frame(
        self, after: float, *, cancel: threading.Event | None = None
    ) -> tuple[float, np.ndarray]:
        """Wait for a fresh image. Allow cancelling a teaching probe during USB initialization."""
        with self.cv:
            deadline = time.perf_counter() + (self.first_frame_timeout if not self.timestamp else 4.0)
            while self.timestamp <= after and not self.stopped.is_set():
                if cancel is not None and cancel.is_set():
                    raise HTTPException(409, "已取消相机检查")
                # A shared preview may already be waiting on the failed handle.
                remaining = (self._reopen_deadline or deadline) - time.perf_counter()
                if remaining <= 0:
                    break
                self.cv.wait(min(0.1, remaining) if cancel is not None else remaining)
            if self.timestamp <= after or self.stopped.is_set() or self.frame is None:
                raise HTTPException(503, self.error or "相机已释放或获取新画面超时")
            return self.timestamp, self.frame

    def latest_before(self, timestamp: float, *, raise_on_stop: bool = True) -> tuple[float, np.ndarray] | None:
        """Nonblocking read for teaching. A preview must never delay a motor command."""
        with self.cv:
            if self.stopped.is_set():
                if raise_on_stop:
                    raise RuntimeError(self.error or f"摄像头 {self.index} 已停止")
                return None
            return next((pair for pair in reversed(self.recent) if pair[0] <= timestamp), None)

    def snapshot_recent(self) -> tuple[list[tuple[float, np.ndarray]], bool, str, float]:
        """Return a bounded shallow view of recent frames plus camera health (background worker only)."""
        with self.cv:
            return list(self.recent), self.stopped.is_set(), self.error, self.timestamp

    def latest_causal(
        self, deadline: float
    ) -> tuple[tuple[float, np.ndarray] | None, bool, bool, str, float]:
        """Zero-allocation lookup of newest frame with ts <= deadline (background worker only)."""
        with self.cv:
            stopped = self.stopped.is_set()
            err = self.error
            latest_ts = self.timestamp
            if stopped and not self.recent:
                return None, False, True, err, latest_ts
            saw_future = False
            for pair in reversed(self.recent):
                if pair[0] > deadline:
                    saw_future = True
                    continue
                return pair, saw_future, stopped, err, latest_ts
            return None, saw_future, stopped, err, latest_ts


class CameraPool:
    """Share a configured role's reader even when its physical USB index changes."""

    def __init__(
        self, reserved: Callable[[], bool], *, read_hardware: Callable | None = None, teach_fast: bool = False,
        identity_path: Path | None = None, preferred_usb: dict[str, str] | None = None,
        camera_log: Callable[[str, str], None] | None = None,
    ) -> None:
        """Use a reservation predicate shared with exclusive external jobs."""
        self.devices: dict[int, Capture] = {}
        self.lock = threading.Lock()
        self._releasing_count = 0
        self.reserved = reserved
        self.read_hardware = read_hardware
        self.identity = CameraIdentity(identity_path, lambda: _camera_paths(), preferred_usb=preferred_usb)
        self.counters = {role: UsbCounters(label, camera_log) for role, label in _ROLE_LABELS.items()}
        self.fast = (
            FastPreview(_negotiation_lock, _grab_frame, _camera_format, self.identity, self.counters)
            if teach_fast else None
        )
        # Existing MJPEG requests outlive the settings page. Only re-read YAML
        # when the role changes, never on the frame acquisition path.
        self.preview_revision: dict[Camera, int] = {"front": 0, "wrist": 0}

    def rebind_preview(self, camera: Camera) -> None:
        """Tell subscribers to leave their old reader without stopping other users."""
        with self.lock:
            self.preview_revision[camera] += 1
            self.stop_fast("预览配置变更")

    def rebind(self, indices: dict[str, int], *, manual: bool = True) -> None:
        """Invalidate both subscriptions together. Never reinterpret an old handle as the opposite role."""
        with self.lock:
            if self.fast:
                self.fast.stop("双摄重新绑定", clear_profiles=True)
            for cap in self.devices.values():
                cap.stop("双摄重新绑定")
            for role in self.preview_revision:
                self.preview_revision[role] += 1
            self.identity.reset(indices, manual=manual)

    def diagnostics(self, hardware: Any) -> dict[str, dict[str, Any]]:
        """Snapshots only. No camera/driver calls from the diagnostic API."""
        now = time.perf_counter()
        fast = self.fast_status()
        with self.lock:
            devices = dict(self.devices)
        result = {}
        for role, totals in self.counters.items():
            value = getattr(hardware, f"{role}_cam", None)
            device = int(value) if str(value).isdigit() else None
            role_label = _ROLE_LABELS[role]
            item = dict(
                device=device,
                **self.identity.diagnostics(role),
                state="idle",
                profile="未采集",
                age_ms=None,
                fps=None,
                format="",
                width=0,
                height=0,
                error="",
                index=None,
                subscribers=0,
                thread_alive=False,
                releasing_ms=None,
                close_reason="",
                generation=0,
                **totals.status(),
            )
            quick = fast.get(role)
            cap = devices.get(device) if device is not None else None
            if cap is None or getattr(cap, "role", "") not in ("", role):
                cap = next((c for c in devices.values() if getattr(c, "role", "") == role), None)
            if quick and (quick["state"] != "idle" or quick.get("releasing")):
                item.update({
                    k: quick.get(k)
                    for k in (
                        "age_ms", "fps", "format", "width", "height", "error", "index",
                        "subscribers", "thread_alive", "releasing_ms", "close_reason", "generation",
                        "requested", "driver_fps", "timings_ms",
                    )
                })
                item["profile"] = "快速示教"
                if quick.get("releasing"):
                    item["state"] = "releasing"
                else:
                    item["state"] = {"live": "online", "connecting": "starting"}.get(quick["state"], "recovering")
            elif cap and (cap.users or (getattr(cap, "thread", None) and cap.thread.is_alive())):
                with cap.cv:
                    age = now - cap.timestamp if cap.timestamp else None
                    alive = bool(getattr(cap, "thread", None) and cap.thread.is_alive())
                    stopped = cap.stopped.is_set()
                    if (stopped or not cap.users) and alive:
                        rel_ms = round(max(0.0, now - (getattr(cap, "stopped_at", None) or now)) * 1000)
                        state = "releasing"
                        err = cap.error or f"正在释放{role_label}摄像头（已等待 {rel_ms / 1000:.1f} 秒）"
                    else:
                        rel_ms = None
                        state = "online"
                        if stopped:
                            state = "error"
                        elif cap.error or (age is not None and age > _PREVIEW_STALE_S):
                            state = "recovering"
                        elif age is None:
                            state = "starting"
                        err = cap.error or ("连接停滞，等待新帧" if state == "recovering" else "")
                    item.update(
                        profile="底板宽幅" if cap.wide_left else ("低负载预览" if cap.preview else "标准采集"),
                        width=cap.width,
                        height=cap.height,
                        format=cap.format,
                        requested=getattr(cap, "requested", ""),
                        index=cap.open_index,
                        age_ms=round(max(0, age) * 1000) if age is not None else None,
                        state=state,
                        fps=camera_fps(cap, now),
                        error=err,
                        subscribers=cap.users,
                        thread_alive=alive,
                        releasing_ms=rel_ms,
                        close_reason=getattr(cap, "close_reason", ""),
                        generation=getattr(cap, "generation", 0),
                    )
            result[role] = item
        return result

    def fast_status(self) -> dict[str, dict[str, Any]]:
        """Only snapshots. Neither status requests nor motion workers touch a video driver."""
        return self.fast.status() if self.fast else {}

    def stop_fast(self, reason: str = "快速示教已停止") -> None:
        """End all fast subscriptions without waiting on a native grab."""
        if self.fast:
            self.fast.stop(reason)

    def stop_all(self, reason: str = "网关停机") -> None:
        """Signal all active fast and standard camera readers to stop without blocking."""
        with self.lock:
            if self.fast:
                self.fast.stop(reason)
            for cap in self.devices.values():
                cap.stop(reason)

    def stream_status(self) -> dict[str, dict[str, Any]]:
        """Report only already-open readers. Inspecting status never opens a camera."""
        with self.lock:
            readers = [cap for cap in self.devices.values() if cap.users]
        result = {}
        now = time.perf_counter()
        for cap in readers:
            with cap.cv:
                age = max(0.0, now - cap.timestamp) if cap.timestamp else None
                error = cap.error
                if not error and age is not None and age >= _PREVIEW_STALE_S:
                    error = "画面已停滞，等待新帧"
                result[str(cap.index)] = {
                    "fps": camera_fps(cap, now),
                    "format": cap.format,
                    "error": error,
                    "age_ms": round(age * 1000) if age is not None else None,
                }
        return result

    def _role_for_index(self, index: int) -> str | None:
        hardware = self.read_hardware() if self.read_hardware else None
        if hardware is None:
            return None
        for role in ("front", "wrist"):
            val = getattr(hardware, f"{role}_cam", None)
            if str(val).isdigit() and int(val) == index:
                return role
        return None

    @contextmanager
    def acquire(
        self, index: int, *, wide_left: bool = False, preview: bool = False, share_view: bool = False,
    ) -> Iterator[Capture]:
        """Share the reader until the last consumer leaves."""
        # A stopped DirectShow reader (or fast-teaching reader winding down on page exit)
        # can still be unwinding a blocking grab. Wait outside the pool lock, then recheck
        # reservation and ownership.
        target_role = self._role_for_index(index)
        with self.lock:
            retiring = self.devices.get(index)
            if (
                retiring and not preview and retiring.wide_left != wide_left
                and retiring.users == retiring.preview_users and not self.reserved()
                and not self._releasing_count
            ):
                # A calibrated acquisition may retire a display-only stream,
                # never another calibration, sorter, classifier or recorder.
                retiring.stop("标定/任务切换取景")
            elif (
                not retiring or retiring.users or not retiring.stopped.is_set()
                or self.reserved() or self._releasing_count
            ):
                retiring = None
            wait_fast = bool(
                self.fast and not self.reserved() and not self._releasing_count
                and not self.fast.has_subscribers()
            )
        if retiring and getattr(retiring, "thread", None) and retiring.thread.is_alive():
            retiring.thread.join(2)
        if wait_fast and self.fast:
            self.fast.wait_retiring(1.5, role=target_role)
        with self.lock:
            if self.reserved():
                raise HTTPException(409, "采集或推理任务正在独占相机")
            if self._releasing_count > 0:
                raise HTTPException(503, "相机正在释放，请稍后重试。")
            if self.fast:
                if self.fast.has_subscribers():
                    raise HTTPException(409, "快速示教正在使用摄像头，请先关闭示教预览。")
                releasing = self.fast.releasing_roles()
                blocking_fast = (
                    [(r, sec) for r, sec in releasing if r == target_role]
                    if target_role is not None
                    else releasing
                )
                if blocking_fast:
                    roles = "、".join(_ROLE_LABELS[r] for r, _ in blocking_fast)
                    waited = max(sec for _, sec in blocking_fast)
                    raise HTTPException(
                        503, f"快速示教{roles}摄像头仍在释放（已等待 {waited:.1f} 秒），请稍后重试。"
                    )
            cap = self.devices.get(index)
            if cap and cap.stopped.is_set():
                alive = bool(getattr(cap, "thread", None) and cap.thread.is_alive())
                if alive:
                    cap_role = getattr(cap, "role", "") or (target_role or "")
                    label = _ROLE_LABELS.get(cap_role, f"设备 {index}")
                    waited = max(0.0, time.perf_counter() - (getattr(cap, "stopped_at", None) or time.perf_counter()))
                    raise HTTPException(503, f"{label}摄像头仍在释放（已等待 {waited:.1f} 秒），请稍后重试。")
                if cap.users != cap.preview_users:
                    raise HTTPException(409, "相机正在释放，请稍后重试")
                cap = None
            if cap is not None and cap.wide_left != wide_left:
                if not (preview and share_view):
                    occupant = (
                        ("底板宽幅" if cap.wide_left else "标准 640×480")
                        + ("任务" if cap.users > cap.preview_users else "预览")
                    )
                    raise HTTPException(
                        409, f"全局摄像头正在使用另一种取景（{occupant}），请关闭其他预览后再试。"
                    )
            if cap is None:
                # Resolve the role only on opening. Preview, sorting and
                # teaching share the same reader, even after a USB rebind.
                hardware = self.read_hardware() if self.read_hardware else None
                front = getattr(hardware, "front_cam", None)
                prefer_yuy2 = str(front).isdigit() and int(front) == index
                if wide_left and not (_DSHOW and prefer_yuy2):
                    raise HTTPException(409, "底板宽幅取景仅支持当前全局摄像头的 DirectShow 采集。")
                wrist = getattr(hardware, "wrist_cam", None)
                if str(front).isdigit() and str(wrist).isdigit() and int(front) == int(wrist):
                    raise HTTPException(409, "请为全局和夹爪设置不同的摄像头编号。")
                indices = {r: int(v) for r, v in (("front", front), ("wrist", wrist)) if str(v).isdigit()}
                role = next((r for r, i in indices.items() if i == index), "")
                if indices and not role:
                    raise HTTPException(409, "双摄配置已更新，请刷新预览。")
                other = wrist if prefer_yuy2 else front
                peer = None
                if (
                    str(other).isdigit() and int(other) != index
                    and (prefer_yuy2 or (str(wrist).isdigit() and int(wrist) == index))
                ):
                    # Readers never take the pool lock (release joins them).
                    peer = partial(self.devices.get, int(other))
                cap = self.devices[index] = Capture(
                    index, prefer_yuy2=prefer_yuy2, peer=peer, wide_left=wide_left, preview=preview,
                    identity=self.identity if role else None, role=role, indices=indices, counters=self.counters.get(role),
                )
            cap.users += 1
            cap.preview_users += int(preview)
        try:
            yield cap
        finally:
            with self.lock:
                cap.users = max(0, cap.users - 1)
                cap.preview_users = max(0, cap.preview_users - int(preview))
                if not cap.users:
                    cap.stop("订阅已关闭")
            if cap.stopped.is_set() and getattr(cap, "thread", None):
                cap.thread.join(1)

    def acquire_fast(
        self, role: Camera, pair: dict[str, int], *, timeout: float = 1.5, start: bool = False,
    ) -> tuple[Any, int]:
        """Bounded handoff for fast-teaching streams before sending HTTP 200 headers."""
        fast = self.fast
        if fast is None:
            raise HTTPException(409, "快速示教预览未启用或取景模式不符。")
        role_label = _ROLE_LABELS[role]
        target_index = pair[role]
        deadline = time.perf_counter() + timeout
        token = fast.epoch
        while True:
            wait_std: list[Capture] = []
            wait_fast_role: str | None = None
            with self.lock:
                if self.reserved():
                    raise HTTPException(409, "相机正被独占")
                if self._releasing_count > 0:
                    raise HTTPException(503, "相机正在释放，请稍后重试。")
                if token != fast.epoch:
                    raise HTTPException(409, "快速示教预览已更新，请重新连接。")
                for idx, cap in self.devices.items():
                    alive = bool(getattr(cap, "thread", None) and cap.thread.is_alive())
                    if cap.users or (alive and not cap.stopped.is_set()):
                        occ_role = _ROLE_LABELS.get(getattr(cap, "role", ""), f"设备 {idx}")
                        occ_mode = (
                            "底板宽幅" if cap.wide_left
                            else ("预览" if cap.preview else "标准采集")
                        )
                        raise HTTPException(
                            409, f"{occ_role}摄像头正被{occ_mode}占用，请先关闭后再开启快速示教。"
                        )
                    if alive and cap.stopped.is_set():
                        if idx == target_index or getattr(cap, "role", "") == role or cap.open_index == target_index:
                            wait_std.append(cap)
                if not wait_std:
                    reader, state, reason = fast.try_subscribe(role, pair, token, start=start)
                    if reader is not None:
                        return reader, token
                    if state in ("epoch", "indices_conflict"):
                        raise HTTPException(409, reason)
                    if state == "retiring":
                        wait_fast_role = role
                    else:
                        raise HTTPException(503, reason or f"快速示教{role_label}摄像头暂不可用，请稍后重试。")
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                if wait_std:
                    waited = max(
                        0.0,
                        time.perf_counter() - (getattr(wait_std[0], "stopped_at", None) or (deadline - timeout)),
                    )
                    raise HTTPException(
                        503, f"{role_label}摄像头原采集流仍在释放（已等待 {waited:.1f} 秒），请稍后重试。"
                    )
                waited = fast.retiring_elapsed(role)
                shown = waited if waited is not None else timeout
                raise HTTPException(
                    503, f"快速示教{role_label}摄像头仍在释放（已等待 {shown:.1f} 秒），请稍后重试。"
                )
            if wait_std:
                for cap in wait_std:
                    rem = deadline - time.perf_counter()
                    if rem > 0 and getattr(cap, "thread", None) and cap.thread.is_alive():
                        cap.thread.join(min(0.05, rem))
            elif wait_fast_role:
                fast.wait_retiring(min(0.05, remaining), role=wait_fast_role)

    def release(self, timeout: float = 2.0) -> None:
        """Drain all readers before a job may take exclusive ownership, without holding pool.lock during joins."""
        deadline = time.perf_counter() + timeout
        with self.lock:
            self._releasing_count += 1
            fast = self.fast
            if fast:
                fast.stop("独占任务/停机释放")
            caps = list(self.devices.items())
            for _, cap in caps:
                cap.stop("独占任务/停机释放")
        fast_err = ""
        still_alive: list[str] = []
        try:
            if fast:
                rem = max(0.0, deadline - time.perf_counter())
                try:
                    fast.release(timeout=rem)
                except RuntimeError as exc:
                    fast_err = str(exc)
            for idx, cap in caps:
                thread = getattr(cap, "thread", None)
                if thread is None:
                    continue
                rem = deadline - time.perf_counter()
                if rem > 0 and thread.is_alive():
                    thread.join(rem)
                if thread.is_alive():
                    still_alive.append(_ROLE_LABELS.get(getattr(cap, "role", ""), f"设备 {idx}"))
        finally:
            with self.lock:
                for idx, cap in caps:
                    thread = getattr(cap, "thread", None)
                    if self.devices.get(idx) is cap and (thread is None or not thread.is_alive()):
                        self.devices.pop(idx, None)
                self._releasing_count = max(0, self._releasing_count - 1)
        if fast_err:
            raise RuntimeError(fast_err)
        if still_alive:
            roles = "、".join(still_alive)
            raise RuntimeError(f"{roles}摄像头尚未释放（等待 {timeout:.1f} 秒），已取消独占任务启动")


class ClassifyRequest(BaseModel):
    """Camera selection and optional gem-ai service override."""

    camera: Camera = "wrist"
    backend_url: str = ""


def vision_router(pool: CameraPool, read_hardware: Callable, bus: Any, logs: Any) -> APIRouter:
    """Create the gateway camera and stateless classification endpoints."""
    router = APIRouter()
    snapshots: OrderedDict[str, tuple[float, bytes]] = OrderedDict()
    lock = threading.Lock()

    def device(camera: Camera) -> int:
        idx = getattr(read_hardware(), f"{camera}_cam", None)
        if not str(idx).isdigit():
            raise HTTPException(404, "未配置该相机")
        return int(idx)

    @router.get("/api/cameras/{cam_name}/stream")
    def stream(
        cam_name: Camera,
        wide_left: bool = False,
        teach_fast: bool = False,
        framed: bool = False,
        share_view: bool = False,
    ) -> StreamingResponse:
        if teach_fast:
            fast = pool.fast
            if not fast or wide_left:
                raise HTTPException(409, "快速示教预览未启用或取景模式不符。")
            hw = read_hardware()
            indices = (str(hw.front_cam), str(hw.wrist_cam))
            if not all(i.isdecimal() for i in indices) or int(indices[0]) == int(indices[1]):
                raise HTTPException(409, "请为全局和夹爪设置不同的摄像头编号。")
            pair = {"front": int(indices[0]), "wrist": int(indices[1])}
            reader, _ = pool.acquire_fast(cam_name, pair, start=False)

            async def fast_images() -> AsyncIterator[bytes]:
                try:
                    reader.ensure_started()
                    async for frame in reader.frames():
                        if pool.reserved():
                            break
                        yield frame
                finally:
                    fast.unsubscribe(reader)

            return StreamingResponse(
                fast_images(), media_type="multipart/x-mixed-replace; boundary=frame",
                headers={"Cache-Control": "no-store"},
            )
        if wide_left and cam_name != "front":
            raise HTTPException(422, "只有全局摄像头支持宽幅取景。")
        revision = pool.preview_revision[cam_name]
        index = device(cam_name)
        initial_cm = pool.acquire(index, wide_left=wide_left, preview=True, share_view=share_view)
        initial_cap = initial_cm.__enter__()

        async def _acquire_cap(target_index: int) -> tuple[Any, Capture]:
            cm = pool.acquire(target_index, wide_left=wide_left, preview=True, share_view=share_view)
            task = asyncio.ensure_future(asyncio.to_thread(cm.__enter__))
            try:
                cap = await asyncio.shield(task)
            except BaseException:
                def _release_late(done: asyncio.Future) -> None:
                    if not done.cancelled() and done.exception() is None:
                        threading.Thread(target=cm.__exit__, args=(None, None, None), daemon=True).start()
                task.add_done_callback(_release_late)
                raise
            return cm, cap

        async def images(
            current: int, version: int, first_cm: Any, first_cap: Capture | None,
        ) -> AsyncIterator[bytes]:
            cm, cap = first_cm, first_cap
            while True:
                if pool.reserved():
                    if cm is not None:
                        release_task = asyncio.ensure_future(asyncio.to_thread(cm.__exit__, None, None, None))
                        await asyncio.shield(release_task)
                    return
                try:
                    if cm is None:
                        if version != pool.preview_revision[cam_name]:
                            version = pool.preview_revision[cam_name]
                            current = device(cam_name)
                        cm, cap = await _acquire_cap(current)
                    assert cap is not None
                    active_cm, active_cap = cm, cap
                    cm = cap = None
                    try:
                        stamp = time.perf_counter()
                        seq = 0
                        last_sent = 0.0
                        while version == pool.preview_revision[cam_name]:
                            if pool.reserved():
                                return
                            with active_cap.cv:
                                stopped = active_cap.stopped.is_set()
                                ts = active_cap.timestamp
                                frame = active_cap.frame
                                generation = active_cap.generation
                                duplicate = active_cap.duplicate
                                error = active_cap.error
                            if stopped:
                                if version == pool.preview_revision[cam_name]:
                                    if error and not pool.reserved() and logs is not None:
                                        logs.emit(error, "warn")
                                    return
                                break
                            if ts <= stamp or frame is None or duplicate:
                                await asyncio.sleep(0.02)
                                continue
                            stamp = ts
                            if ts - last_sent < 1 / 16:
                                await asyncio.sleep(0.02)
                                continue
                            last_sent = ts
                            jpeg = await asyncio.to_thread(active_cap.jpeg, ts, frame)
                            if (
                                version == pool.preview_revision[cam_name]
                                and generation == active_cap.generation
                                and not active_cap.stopped.is_set()
                                and active_cap.timestamp
                                and not active_cap.duplicate
                            ):
                                seq += 1
                                if framed:
                                    yield mjpeg_packet(cam_name, generation, seq, jpeg)
                                else:
                                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    finally:
                        release_task = asyncio.ensure_future(asyncio.to_thread(active_cm.__exit__, None, None, None))
                        await asyncio.shield(release_task)
                except HTTPException as exc:
                    # The old USB camera may have gone away while waiting for it.
                    if version == pool.preview_revision[cam_name]:
                        if logs is not None:
                            logs.emit(str(exc.detail), "warn")
                        return

        return StreamingResponse(
            images(index, revision, initial_cm, initial_cap),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    def endpoint(value: str, cfg: dict) -> str:
        url = (value or cfg["backend_url"]).strip().rstrip("/")
        parts = urlsplit(url)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.username
            or parts.query
            or parts.fragment
        ):
            raise HTTPException(422, "请填写有效的分类服务地址")
        return url

    @router.get("/api/vision/health")
    def health(backend_url: str = "") -> dict:
        try:
            result = jade.check_backend_health(
                endpoint(backend_url, jade.load_sorting_config(bus.config_path))
            )
            h = result["health"]
            loaded = bool((h.get("models_loaded") or {}).get("classification"))
            logs.emit("判类后端已连接，模型" + ("已加载" if loaded else "待加载"), "info")
            return {
                "available": True,
                "loaded": loaded,
                "device": h.get("device"),
                "errors": h.get("model_errors"),
            }
        except (requests.RequestException, ValueError, AttributeError) as exc:
            raise HTTPException(502, "分类服务连接失败或响应异常") from exc

    @router.get("/api/vision/snapshots/{key}")
    def snapshot(key: str) -> Response:
        with lock:
            item = snapshots.get(key)
            if not item or time.monotonic() - item[0] > 300:
                raise HTTPException(404, "送检快照已过期")
            return Response(item[1], media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @router.post("/api/vision/classify")
    def classify(req: ClassifyRequest) -> dict:
        cfg = jade.load_sorting_config(bus.config_path)
        url = endpoint(req.backend_url, cfg)
        try:
            with pool.acquire(device(req.camera)) as cap:
                _, frame = cap.next_frame(time.perf_counter())
                stamp = datetime.now().isoformat(timespec="seconds")
                roi = cfg.get("classify_roi") if req.camera == cfg.get("classify_camera", "wrist") else None
                jpeg = jade.encode_jpeg_bgr(jade.crop_roi(frame, jade.parse_roi(roi)))
            result = jade.classify_image_bytes(url, jpeg)
            cls = result["classification"]
            name, score = cls["top1_class_name"], float(cls["top1_confidence"])
            model_name, elapsed = str(result["model_name"]), int(result["inspection_ms"])
            predictions = [
                {"name": n, "confidence": float(v)}
                for n, v in zip(cls["top5_classes"][:5], cls["top5_confidences"][:5], strict=True)
            ]
            if not 0 <= score <= 1 or any(not 0 <= row["confidence"] <= 1 for row in predictions):
                raise ValueError("invalid confidence")
            bin_id, meta, reason = jade.resolve_target_bin(name, score, cfg)
        except requests.Timeout as exc:
            raise HTTPException(504, "判类超时，请检查模型及网络") from exc
        except requests.HTTPError as exc:
            raise HTTPException(
                502,
                "分类模型未加载"
                if exc.response is not None and exc.response.status_code == 503
                else "分类请求失败",
            ) from exc
        except (requests.RequestException, ValueError, TypeError, KeyError, cv2.error, RuntimeError) as exc:
            raise HTTPException(502, f"送检失败：{exc}") from exc
        key = uuid4().hex
        with lock:
            snapshots[key] = (time.monotonic(), jpeg)
            while len(snapshots) > 12 or time.monotonic() - next(iter(snapshots.values()))[0] > 300:
                snapshots.popitem(last=False)
        logs.emit(f"判类 {name} · {score:.1%} · 推荐 {meta['number']} 号筐", "ok")
        return {
            "camera": req.camera,
            "captured_at": stamp,
            "snapshot_url": f"/api/vision/snapshots/{key}",
            "model_name": model_name,
            "top1_class": name,
            "confidence": score,
            "top5": predictions,
            "inspection_ms": elapsed,
            "recommended_bin": {"number": meta["number"], "label": meta["label"]},
            "review_required": bin_id == "review",
            "reason": reason,
            "threshold": cfg.get("confidence_threshold", 0.5),
        }

    return router


def camera_fps(camera: Capture | None, now: float) -> float | None:
    """Measure actual camera deliveries, including images between control samples."""
    if camera is None:
        return None
    try:
        recent, _, _, _ = camera.snapshot_recent()
    except Exception:
        # Health reporting must never stop the capture thread.
        return None
    if not recent:
        return None
    window_s = 2.0
    latest = recent[-1][0]
    if now - latest >= window_s:
        return 0.0
    # Keep one sample just outside the window to measure slow cameras near 1 Hz.
    start = 0
    while start + 1 < len(recent) and recent[start + 1][0] <= max(now, latest) - window_s:
        start += 1
    first = recent[start][0]
    if latest <= first:
        return None
    intervals = len(recent) - start - 1
    # Decay during a stall, without charging for the next frame before it is due.
    rate = intervals / (latest - first)
    if now > latest:
        rate = min(rate, (intervals + 1) / (now - first))
    return round(rate, 1)
