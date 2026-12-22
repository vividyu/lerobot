"""Causal dual-camera sampling for Studio's single-owner wired teaching loop."""

from __future__ import annotations

import importlib.util
import math
import shutil
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any, BinaryIO, overload
from uuid import uuid4

import cv2
import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .bus_manager import NexArmBusManager
from .follower_v1 import PAGE_ID_PATTERN
from .pick_dataset import PickFrame, inspect_dataset, save_episode
from .vision import CameraPool, Capture

SHAPE = (480, 640, 3)
IMAGE_BYTES = math.prod(SHAPE)
MAX_SECONDS = 60
FPS_CHOICES = (5, 10, 15, 20, 25, 30)
BUSY = {"preparing", "recording", "stopping", "saving"}


class PickStart(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    repo_id: str = Field(pattern=r"^local/[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    task: str = Field(min_length=1, max_length=300)
    fps: int = Field(strict=True)
    confirmed: bool = Field(strict=True)
    session: int = Field(strict=True, ge=0)
    page_id: str = Field(pattern=PAGE_ID_PATTERN)
    pulse_token: str = Field(min_length=1, max_length=64)


class PickStop(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recording_id: str = Field(pattern=PAGE_ID_PATTERN)
    save: bool = Field(strict=True)


class EpisodeBuffer(Sequence[PickFrame]):
    """Spool raw pairs off the control thread, with a bounded backlog and no persistent drafts."""

    def __init__(self, file: BinaryIO, writer: ThreadPoolExecutor) -> None:
        self.file = file
        self.writer = writer
        self.pending: deque[Future[None]] = deque()
        self.rows: list[tuple[list[int], list[int], float, float, float, float]] = []

    def _write(self, front: np.ndarray, wrist: np.ndarray) -> None:
        for bgr in (front, wrist):
            if self.file.write(memoryview(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))) != IMAGE_BYTES:
                raise OSError("示教临时文件写入不完整")

    def append(self, pair: PickFrame) -> None:
        while self.pending and self.pending[0].done():
            self.pending.popleft().result()
        if len(self.pending) >= 16:
            raise RuntimeError("临时磁盘写入过慢，请检查剩余空间和磁盘负载")
        self.pending.append(self.writer.submit(self._write, pair.front, pair.wrist))
        self.rows.append((pair.state, pair.action, pair.front_time, pair.wrist_time,
                          pair.state_time, pair.action_time))

    def finish(self) -> None:
        for future in self.pending:
            future.result()
        self.file.flush()

    def __len__(self) -> int:
        return len(self.rows)

    @overload
    def __getitem__(self, index: int) -> PickFrame: ...

    @overload
    def __getitem__(self, index: slice) -> list[PickFrame]: ...

    def __getitem__(self, index: int | slice) -> PickFrame | list[PickFrame]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        row = self.rows[index]
        self.file.seek((index % len(self)) * 2 * IMAGE_BYTES)
        rgb = np.frombuffer(self.file.read(2 * IMAGE_BYTES), dtype=np.uint8).reshape(2, *SHAPE)
        return PickFrame(rgb[0], rgb[1], *row)


class Sampler:
    """Select one real control cycle per fixed time bin, never a repeated image or a future frame."""

    def __init__(self, front: Capture, wrist: Capture, fps: int, buffer: EpisodeBuffer) -> None:
        self.cameras = (front, wrist)
        self.buffer = buffer
        self.period = 1 / fps
        self.started = 0.0
        self.ready_at = 0.0
        self.candidate: PickFrame | None = None
        self.best = math.inf
        self.skew = 0.0
        self.last = (0.0, 0.0)

    def flush(self) -> None:
        pair = self.candidate
        if pair is None:
            raise RuntimeError("本采样周期缺少同步画面或六轴反馈，请检查摄像头、串口或降低帧率")
        self.buffer.append(pair)
        self.last = (pair.front_time, pair.wrist_time)
        self.skew = max(self.skew, abs(pair.front_time - pair.wrist_time))
        self.candidate = None
        self.best = math.inf

    def observe(self, actual: list[int], target: list[int], measured: float, sent: float) -> float:
        front, wrist = (cam.latest_before(measured) for cam in self.cameras)
        if not self.started:
            # The last frames of automatic alignment must not label the human demonstration.
            if front is None or wrist is None or min(front[0], wrist[0]) < self.ready_at:
                if measured - self.ready_at > 2 * self.period:
                    raise RuntimeError("对齐后未收到新的双路画面，已停止示教")
                return 0.0
            self.started = measured
        elapsed = measured - self.started
        while elapsed >= (len(self.buffer) + 1) * self.period:
            self.flush()
        if front is None or wrist is None:
            return elapsed
        ft, fg = front
        wt, wg = wrist
        if any(img.shape != SHAPE or img.dtype != np.uint8 for img in (fg, wg)):
            raise RuntimeError("摄像头画面必须为 640×480 三通道彩色图像")
        if ft <= self.last[0] or wt <= self.last[1] or sent - min(ft, wt) > self.period:
            return elapsed
        # Prefer the middle of each bin, but trade some jitter for fresher, closer images.
        offset = abs(elapsed - (len(self.buffer) + 0.5) * self.period)
        score = offset + sent - min(ft, wt) + abs(ft - wt) * 0.5
        if score < self.best:
            self.candidate = PickFrame(fg, wg, actual, target, ft, wt, measured, sent)
            self.best = score
        return elapsed


def _idle() -> dict[str, Any]:
    return {
        "phase": "idle", "recording_id": "", "repo_id": "", "task": "", "fps": 10,
        "frames": 0, "actual_fps": 0.0, "elapsed_s": 0.0, "max_skew_ms": 0.0,
        "episodes": 0, "total_frames": 0, "root": "", "message": "", "error": "",
    }


class PickRecorder:
    """One episode at a time, including finalization of the training dataset."""

    def __init__(
        self, bus: NexArmBusManager, pool: CameraPool, hardware: Callable[[], Any], base_dir: Path
    ) -> None:
        self.bus = bus
        self.pool = pool
        self.hardware = hardware
        self.base_dir = base_dir
        self.lock = threading.RLock()
        self.status = _idle()
        self.cancel = threading.Event()
        self.save = False
        self.saver: threading.Thread | None = None

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return self.status.copy()

    def update(self, **changes: Any) -> None:
        with self.lock:
            self.status.update(changes)

    def start(self, req: PickStart) -> dict[str, Any]:
        if not req.confirmed or req.fps not in FPS_CHOICES:
            raise ValueError("请确认示教动作并选择支持的采集频率")
        with self.lock:
            if self.status["phase"] in BUSY:
                raise RuntimeError("请先结束当前示教并等待保存完成")
            hw = self.hardware()
            if not all(str(v).isdigit() for v in (hw.front_cam, hw.wrist_cam)):
                raise ValueError("请先设置全局和夹爪摄像头")
            indices = int(hw.front_cam), int(hw.wrist_cam)
            if indices[0] == indices[1]:
                raise ValueError("全局摄像头和夹爪摄像头不能使用同一设备")
            self.cancel = threading.Event()
            self.save = False
            self.bus.launch_pick(req.session, req.page_id, req.pulse_token, self.cancel,
                                 lambda: self._record(req, indices))
            self.status = {**_idle(), "phase": "preparing", "message": "检查数据目录与双路画面",
                           "recording_id": uuid4().hex, "repo_id": req.repo_id, "task": req.task, "fps": req.fps}
            return self.snapshot()

    def stop(self, req: PickStop) -> dict[str, Any]:
        with self.lock:
            if req.recording_id != self.status["recording_id"]:
                raise RuntimeError("本次示教已结束，不能停止其他回合")
            if self.status["phase"] not in ("preparing", "recording"):
                raise RuntimeError("当前没有可以结束的示教")
            if req.save and self.status["phase"] != "recording":
                raise RuntimeError("尚未开始录制，只能取消准备")
            self.save = req.save
            self.cancel.set()
            self.update(phase="stopping", message="正在结束示教")
            return self.snapshot()

    def _failure(self, exc: Exception) -> None:
        detail = exc.detail if isinstance(exc, HTTPException) else str(exc) or type(exc).__name__
        self.bus._emit_log(f"抓取示教未保存 · {detail}", "err")
        self.update(phase="error", error=detail, message=detail)

    def _warmup(self, cap: Capture, label: str, fps: int) -> None:
        start = stamp = time.perf_counter()
        for i in range(5):
            if self.cancel.is_set() or not self.bus.pick_valid(self.cancel):
                return
            stamp, img = cap.next_frame(stamp)
            if img.shape != SHAPE or img.dtype != np.uint8:
                raise RuntimeError(f"{label}需要 640×480 彩色图像")
            if i == 0:
                start = stamp
        rate = 4 / max(0.001, stamp - start)
        if rate < fps * 0.9:
            raise RuntimeError(f"{label}当前约 {rate:.1f} 帧/秒，低于所选 {fps} Hz，请降低采集频率或调整曝光")

    def _record(self, req: PickStart, indices: tuple[int, int]) -> None:
        file = None
        try:
            # start() holds this lock until the browser session and motion slot are both reserved.
            with self.lock:
                cancel = self.cancel
            self.update(**inspect_dataset(req.repo_id, req.task, req.fps, base_dir=self.base_dir))
            for module in ("av", "datasets", "pyarrow", "torch"):
                if importlib.util.find_spec(module) is None:
                    raise RuntimeError(f"采集环境缺少 {module}，请安装 LeRobot 数据集依赖")
            import av

            if "libx264" not in av.codecs_available:
                raise RuntimeError("当前 PyAV 缺少 libx264 编码器，无法保存 H.264 视频")
            space = 2 * IMAGE_BYTES * MAX_SECONDS * req.fps
            if shutil.disk_usage(tempfile.gettempdir()).free < space + (256 << 20):
                raise RuntimeError(f"临时目录空间不足，建议预留 {space / 2**30 + 0.25:.1f} GiB")
            file = tempfile.TemporaryFile()
            with ExitStack() as stack:
                front, wrist = (stack.enter_context(self.pool.acquire(i)) for i in indices)
                with ThreadPoolExecutor(max_workers=2) as probe:
                    checks = [probe.submit(self._warmup, cap, label, req.fps) for cap, label in
                              ((front, "全局摄像头"), (wrist, "夹爪摄像头"))]
                    for check in checks:
                        check.result()
                writer = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="pick-spool"))
                frames = EpisodeBuffer(file, writer)
                sampler = Sampler(front, wrist, req.fps, frames)

                def ready() -> None:
                    with self.lock:
                        if cancel.is_set():
                            return
                        sampler.ready_at = time.perf_counter()
                        self.update(phase="recording", message="正在录制，请示范一次完整取放")
                    self.bus._emit_log(f"抓取示教开始 · {req.repo_id} · {req.fps} Hz", "ok")

                def sample(actual: list[int], target: list[int], measured: float, sent: float) -> tuple[int, float]:
                    elapsed = sampler.observe(actual, target, measured, sent)
                    rate = len(frames) / max(elapsed, sampler.period)
                    with self.lock:
                        self.update(frames=len(frames), actual_fps=round(rate, 1), elapsed_s=round(elapsed, 2),
                                    max_skew_ms=round(sampler.skew * 1000, 1))
                        if elapsed >= MAX_SECONDS and not cancel.is_set():
                            raise RuntimeError(f"达到 {MAX_SECONDS} 秒上限，已停止跟随。未确认完成的示教已舍弃")
                    return len(frames), rate

                if not cancel.is_set() and self.bus.pick_valid(cancel):
                    self.update(message="双路画面就绪，正在核对主臂并对齐")
                    self.bus.follow_pick(cancel, ready, sample)
                if self.save and self.bus.pick_valid(cancel):
                    # Keep a final partial bin only when it represents at least half a time step.
                    if (sampler.candidate and len(frames) < MAX_SECONDS * req.fps
                            and sampler.candidate.state_time - sampler.started >= (len(frames) + 0.5) / req.fps):
                        sampler.flush()
                    frames.finish()
            if not self.bus.pick_valid(cancel) or not cancel.is_set():
                raise RuntimeError("急停、失联或控制中断，未将本次示教加入训练集")
            if not self.save:
                self.update(phase="discarded", message="已舍弃本次示教，原数据不变")
                return
            if len(frames) < req.fps:
                raise RuntimeError("本次示教不足一秒，请完整示范取放动作")
            self.update(phase="saving", frames=len(frames), max_skew_ms=round(sampler.skew * 1000, 1),
                        message="已结束跟随，正在编码两路视频并写入数据集")
            self.saver = threading.Thread(target=self._save, args=(req, frames), name="pick-save", daemon=False)
            self.saver.start()
            file = None  # The save worker now owns the file.
        except Exception as exc:
            if self.cancel.is_set() and not self.save and self.bus.pick_valid(self.cancel):
                self.update(phase="discarded", message="已取消抓取示教")
            else:
                self._failure(exc)
        finally:
            if file is not None:
                file.close()

    def _save(self, req: PickStart, frames: EpisodeBuffer) -> None:
        try:
            with frames.file:
                result = save_episode(req.repo_id, req.task, req.fps, frames, base_dir=self.base_dir)
            message = f"第 {result['episodes']} 条示教已保存，共 {len(frames)} 帧"
            self.bus._emit_log(f"{message} · {result['root']}", "ok")
            self.update(phase="saved", message=message, **result)
        except Exception as exc:
            self._failure(exc)
