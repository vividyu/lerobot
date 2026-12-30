"""Bounded, read-only camera recovery for one active sorting worker."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from fastapi import HTTPException

from .table_vision import _check_frame

STALE_S = 0.65
_REOPEN_AFTER_S = 0.75
_RECOVERY_S = 10.0
_MIN_FRAMES = 3
_FATAL_HINTS = (
    "已停止",
    "已关闭",
    "已取消",
    "格式已改变",
    "未能启用",
    "尺寸或格式",
    "手动设置",
    "来源",
    "配置已变更",
    "重新绑定",
    "不唯一",
    "损坏",
)


class CameraGap(RuntimeError):
    """Only missing frames from a live capture may interrupt a resumable leg or rest observation."""


def is_recoverable_stall(camera: Any, exc: HTTPException) -> bool:
    """Only a live, non-stopped capture temporarily missing a fresh frame is recoverable."""
    if exc.status_code != 503:
        return False
    stopped = getattr(camera, "stopped", None)
    if stopped is not None and stopped.is_set():
        return False
    if getattr(camera, "fatal_error", ""):
        return False
    detail = str(exc.detail or "")
    if any(hint in detail for hint in _FATAL_HINTS):
        return False
    return True


def _check_identity_pair(front: Any, wrist: Any) -> None:
    """Verify the two cameras are not bound to the same physical input or identity."""
    front_idx = getattr(front, "open_index", None)
    wrist_idx = getattr(wrist, "open_index", None)
    if front_idx is not None and wrist_idx is not None and front_idx == wrist_idx:
        raise RuntimeError("双摄物理来源冲突，已停止抓放，请核对设备。")
    front_ident = getattr(front, "identity", None)
    wrist_ident = getattr(wrist, "identity", None)
    if front_ident is not None and wrist_ident is not None:
        front_label = front_ident.label(getattr(front, "role", "front") or "front")
        wrist_label = wrist_ident.label(getattr(wrist, "role", "wrist") or "wrist")
        if front_label and wrist_label and front_label == wrist_label:
            raise RuntimeError("双摄设备身份冲突，已停止抓放，请核对设备。")


def check_pair(front: Any, wrist: Any) -> None:
    """An explicit camera shutdown always wins over a retryable stall."""
    _check_identity_pair(front, wrist)
    stale = []
    for name, camera in (("全局", front), ("夹爪", wrist)):
        if camera.stopped.is_set() or getattr(camera, "fatal_error", ""):
            raise RuntimeError(
                f"双摄中断 · {name}摄像头画面已中断，"
                f"{getattr(camera, 'fatal_error', '') or getattr(camera, 'error', '') or '相机已停止'}"
            )
        if getattr(camera, "duplicate", False):
            raise CameraGap(f"{name}摄像头画面重复，等待来源核对")
        stamp = camera.timestamp
        age = time.perf_counter() - stamp
        if not stamp or age > STALE_S:
            stale.append((name, age))
    if stale:
        cameras = "、".join(name for name, _ in stale)
        delay = max(age for _, age in stale)
        detail = f"（{delay:.2f} 秒）" if delay < 60 else ""
        raise CameraGap(f"{cameras}摄像头画面已中断{detail}")


def wait_for_pair(
    front: Any, wrist: Any, cancel: threading.Event, control: Callable[[], None],
    read_pose: Callable[[], list[int]], publish: Callable[..., None],
) -> None:
    """Do not hold the bus, camera locks or a running trajectory timer while waiting."""
    start = time.perf_counter()
    last = [start, start]
    counts = [0, 0]
    attempted = set()
    next_read = start
    while True:
        control()
        now = time.perf_counter()
        if now >= start + _RECOVERY_S:
            raise RuntimeError("双摄恢复超时，已停止抓放，请检查相机连接。")
        if now >= next_read:
            read_pose()
            next_read = now + 0.15
        _check_identity_pair(front, wrist)
        for i, (name, camera) in enumerate((("全局", front), ("夹爪", wrist))):
            if camera.stopped.is_set() or getattr(camera, "fatal_error", ""):
                raise RuntimeError(
                    f"{name}摄像头已停止，"
                    f"{getattr(camera, 'fatal_error', '') or getattr(camera, 'error', '') or '无法恢复'}"
                )
            if getattr(camera, "duplicate", False):
                counts[i] = 0
                continue
            # Production captures provide an atomic, nonblocking history. A
            # synchronous source (such as the simulator) has no frame queue.
            if hasattr(camera, "snapshot_recent"):
                samples, stopped, _, stamp = camera.snapshot_recent()
                if stopped:
                    raise RuntimeError(f"{name}摄像头已停止，无法恢复。")
            else:
                try:
                    stamp = camera.timestamp
                    samples = [camera.next_frame(last[i])] if stamp > last[i] else []
                except HTTPException as exc:
                    if not is_recoverable_stall(camera, exc):
                        raise RuntimeError(f"{name}摄像头已停止，{exc.detail or '无法恢复'}") from exc
                    stamp = 0.0
                    samples = []
            now = time.perf_counter()
            if not stamp or now - stamp > STALE_S:
                counts[i] = 0
                if stamp and now - start >= _REOPEN_AFTER_S and i not in attempted:
                    reopen = getattr(camera, "request_reopen", None)
                    control()
                    if reopen and reopen():
                        attempted.add(i)
                        last[i] = time.perf_counter()
                        publish(message=f"运动已暂停，正在重新打开{name}摄像头。")
                continue
            for ts, frame in samples:
                if ts <= last[i] or not 0 <= now - ts < 0.4:
                    continue
                if ts - last[i] > STALE_S:
                    counts[i] = 0
                last[i] = ts
                _check_frame(frame)
                if np.all(frame == frame[0, 0]):
                    counts[i] = 0
                else:
                    counts[i] += 1
        now = time.perf_counter()
        if min(counts) >= _MIN_FRAMES and now - min(last) < 0.4 and now < start + _RECOVERY_S:
            control()
            check_pair(front, wrist)
            return
        cancel.wait(0.025)
