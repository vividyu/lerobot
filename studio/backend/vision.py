"""Shared camera acquisition and one-shot classification for Studio."""

from __future__ import annotations

import math
import os
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from datetime import datetime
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

Camera = Literal["wrist", "front"]

# DirectShow shares its device manager between instances. Only serialize camera
# negotiation, never frame delivery (a timeout on one USB device can take 1 s).
_OPEN_LOCK = threading.Lock()
_DSHOW = os.name == "nt"
_PREVIEW_STALE_S = 0.5


def _open_camera(index: int, *, fallback: bool) -> tuple[cv2.VideoCapture, str]:
    """Try compressed USB transport first, without changing device enumeration."""
    with _OPEN_LOCK:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if _DSHOW else cv2.CAP_ANY)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"相机 {index} 不可用或已被占用")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if not _DSHOW:
                return cap, ""
            # DSHOW may reopen the device in its default format on an FPS
            # change. Select FOURCC last. A driver can ignore either request.
            cap.set(cv2.CAP_PROP_FPS, 15 if fallback else 30)
            if not fallback:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            code = cap.get(cv2.CAP_PROP_FOURCC)
            if math.isfinite(code) and 0 < code < 2**32:
                raw = int(code).to_bytes(4, "little")
                if all(32 <= b <= 126 for b in raw):
                    return cap, raw.decode("ascii").strip()
            return cap, ""
        except Exception:
            cap.release()
            raise


def _grab_frame(cap: cv2.VideoCapture) -> np.ndarray | None:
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


class Capture:
    """A single reader owns the device. Consumers never queue stale frames."""

    def __init__(self, index: int) -> None:
        """Start the sole reader for an open device."""
        self.index = index
        self.cv = threading.Condition()
        self.stopped = threading.Event()
        self.users = 0
        self.error = ""
        self.format = ""
        self._requested: tuple[dict[str, float], Future[dict[str, float]]] | None = None
        self.frame: np.ndarray | None = None
        self.timestamp = 0.0
        # Keep a bounded short history (<=24 frames, ~0.8s @ 30Hz) so the
        # background teaching sampler can resolve jitter without unbounded RAM.
        self.recent: deque[tuple[float, np.ndarray]] = deque(maxlen=24)
        self.thread = threading.Thread(target=self._read, name=f"camera-{index}", daemon=True)
        self.thread.start()

    def _read(self) -> None:
        cap = None
        try:
            fallback = False
            try:
                cap, self.format = _open_camera(self.index, fallback=False)
            except cv2.error:
                if not _DSHOW or self.stopped.is_set():
                    raise
                fallback = True
                cap, self.format = _open_camera(self.index, fallback=True)
            started = time.perf_counter()
            established = False
            settling = 0
            while not self.stopped.is_set():
                # VideoCapture is used exclusively from this thread, even if
                # a live preview and a calibration request share a device.
                with self.cv:
                    request = self._requested
                if request is not None:
                    settings, reply = request
                    # Never reopen and silently lose manual calibration settings.
                    established = True
                    if reply.set_running_or_notify_cancel():
                        try:
                            reply.set_result(_manual_settings(cap, settings))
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
                frame = _grab_frame(cap)
                stamp = time.perf_counter()
                if self.stopped.is_set():
                    break
                if frame is None:
                    duration = stamp - before
                    failure = f"取帧超时（{duration * 1000:.0f} ms）" if duration >= 0.9 else "取帧失败"
                    self.error = f"相机 {self.index} {failure}，请检查 USB 连接和设备占用"
                    if _DSHOW and not established and not fallback and stamp - started >= 0.9:
                        # Some drivers accept MJPG without ever delivering a
                        # sample. Retry once *before* publishing the first frame.
                        fallback = True
                        cap.release()
                        cap = None
                        cap, self.format = _open_camera(self.index, fallback=True)
                        continue
                    self.stopped.wait(0.02)
                    continue
                established = True
                if settling:
                    settling -= 1
                    continue
                with self.cv:
                    self.error = ""
                    self.frame = frame
                    self.timestamp = stamp
                    self.recent.append((self.timestamp, frame))
                    self.cv.notify_all()
                # Prevent a busy loop for non-blocking drivers without adding
                # a fixed delay to every real, blocking camera read.
                self.stopped.wait(max(0.0, 0.008 - (stamp - before)))
        except Exception as exc:
            self.error = str(exc)
        finally:
            if cap is not None:
                cap.release()
            self.stop()

    def stop(self) -> None:
        """Wake all consumers and request device release."""
        self.stopped.set()
        with self.cv:
            self.cv.notify_all()

    def configure(self, settings: dict[str, float]) -> dict[str, float]:
        """Apply controls on the reader and report device feedback before the next grab."""
        with self.cv:
            if self._requested is not None or self.stopped.is_set():
                raise RuntimeError("相机忙或已关闭，无法设置拍摄参数")
            reply: Future[dict[str, float]] = Future()
            self._requested = dict(settings), reply
            if not self.cv.wait_for(lambda: reply.done() or self.stopped.is_set(), timeout=4):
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
            deadline = time.perf_counter() + (8 if _DSHOW and not self.timestamp else 4)
            while self.timestamp <= after and not self.stopped.is_set():
                if cancel is not None and cancel.is_set():
                    raise HTTPException(409, "已取消相机检查")
                remaining = deadline - time.perf_counter()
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
    """Coordinate preview and snapshot ownership by physical device index."""

    def __init__(self, reserved: Callable[[], bool]) -> None:
        """Use a reservation predicate shared with exclusive external jobs."""
        self.devices: dict[int, Capture] = {}
        self.lock = threading.Lock()
        self.reserved = reserved
        # Existing MJPEG requests outlive the settings page. Only re-read YAML
        # when the role changes, never on the frame acquisition path.
        self.preview_revision: dict[Camera, int] = {"front": 0, "wrist": 0}

    def rebind_preview(self, camera: Camera) -> None:
        """Tell subscribers to leave their old reader without stopping other users."""
        with self.lock:
            self.preview_revision[camera] += 1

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

    @contextmanager
    def acquire(self, index: int) -> Iterator[Capture]:
        """Share the reader until the last consumer leaves."""
        with self.lock:
            if self.reserved():
                raise HTTPException(409, "采集或推理任务正在独占相机")
            cap = self.devices.get(index)
            if cap and cap.stopped.is_set():
                if cap.thread.is_alive():
                    raise HTTPException(409, "相机正在释放，请稍后重试")
                cap = None
            if cap is None:
                cap = self.devices[index] = Capture(index)
            cap.users += 1
        try:
            yield cap
        finally:
            with self.lock:
                cap.users -= 1
                if not cap.users:
                    cap.stop()
                    cap.thread.join(1)

    def release(self) -> None:
        """Drain all readers before a job may take exclusive ownership."""
        with self.lock:
            for cap in self.devices.values():
                cap.stop()
            for cap in self.devices.values():
                cap.thread.join(2)
                if cap.thread.is_alive():
                    raise RuntimeError("相机尚未释放，已取消独占任务启动")
            self.devices.clear()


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
    def stream(cam_name: Camera) -> StreamingResponse:
        revision = pool.preview_revision[cam_name]
        index = device(cam_name)
        if pool.reserved():
            raise HTTPException(409, "相机正被独占")

        def images(current: int, version: int) -> Iterator[bytes]:
            while True:
                try:
                    if version != pool.preview_revision[cam_name]:
                        version = pool.preview_revision[cam_name]
                        current = device(cam_name)
                    with pool.acquire(current) as cap:
                        stamp = time.perf_counter()
                        while version == pool.preview_revision[cam_name]:
                            if cap.stopped.is_set():
                                return
                            stamp, frame = cap.next_frame(stamp)
                            jpeg = jade.encode_jpeg_bgr(frame, 78)
                            if version == pool.preview_revision[cam_name]:
                                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                except HTTPException as exc:
                    # The old USB camera may have gone away while waiting for it.
                    if version == pool.preview_revision[cam_name]:
                        logs.emit(str(exc.detail), "warn")
                        return

        return StreamingResponse(
            images(index, revision),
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
