"""One disposable DirectShow graph. Only the parent chooses a device index."""

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import cv2

from .camera_health import camera_format, grab_frame
from .dshow_paths import video_inputs
from .fast_capture import images, negotiate

OPEN_TIMEOUT = 9.0
FIRST_FRAME_TIMEOUT = 4.5
STREAM_TIMEOUT = 1.5
KILL_WAIT_TIMEOUT = 1.0
PIPE_JOIN_TIMEOUT = 0.5
_LOG = logging.getLogger(__name__)


class DriverError(RuntimeError):
    """Preserve a native failure so a rejected format can fall back."""


class CameraWorker:
    """Read complete packets on a helper thread. Even a partial pipe write has a deadline."""

    def __init__(self, process: subprocess.Popen[bytes], stop: threading.Event) -> None:
        self.process = process
        self.stop = stop
        self.inbox: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=2)
        self.closing = threading.Event()
        self.thread = threading.Thread(target=self._pump, name="teach-camera-pipe", daemon=True)

    def _pump(self) -> None:
        stream = self.process.stdout
        assert stream is not None
        while not self.closing.is_set():
            try:
                packet = json.loads(stream.readline(4096))
                if "size" in packet:
                    size = packet["size"]
                    if not isinstance(size, int) or not 0 < size <= 1024 * 1024:
                        raise ValueError
                    packet["jpeg"] = stream.read(size)
                    if len(packet["jpeg"]) != size:
                        raise ValueError
            except (ValueError, TypeError, OSError, RuntimeError):
                packet = {"error": "摄像头采集进程已中断"}
            while not self.closing.is_set():
                try:
                    self.inbox.put(packet, timeout=0.05)
                    break
                except queue.Full:
                    continue
            if "error" in packet:
                return

    def receive(self, stage: str, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while not self.stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"摄像头{stage}超时，正在单独重连")
            try:
                packet = self.inbox.get(timeout=min(0.05, remaining))
            except queue.Empty:
                continue
            if "error" in packet:
                if packet.get("driver_error"):
                    raise DriverError(packet["error"])
                raise RuntimeError(packet["error"])
            return packet
        raise RuntimeError("预览已结束")

    def select(self, index: int, profile: int) -> None:
        stream = self.process.stdin
        assert stream is not None
        stream.write(json.dumps([index, profile]).encode("ascii") + b"\n")
        stream.flush()

    def request_paths(self) -> None:
        """Ask for a source check on the next frame without blocking the gateway on COM."""
        stream = self.process.stdin
        assert stream is not None
        stream.write(b"?")
        stream.flush()


def _spawn() -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-m", "studio.backend.fast_camera_worker"],
        cwd=Path(__file__).resolve().parents[2],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


@contextmanager
def isolated_camera(stop: threading.Event) -> Iterator[CameraWorker]:
    # Never open a second handle until the previous process has actually exited.
    process = _spawn()
    worker = CameraWorker(process, stop)
    try:
        worker.thread.start()
        yield worker
    finally:
        worker.closing.set()
        if process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
        exited = False
        try:
            process.wait(timeout=0.65)
            exited = True
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except OSError:
                pass
            try:
                process.wait(timeout=KILL_WAIT_TIMEOUT)
                exited = True
            except subprocess.TimeoutExpired:
                _LOG.warning("快速摄像头采集子进程（PID %s）在终止后仍未退出", process.pid)
        if worker.thread.ident is not None:
            worker.thread.join(timeout=PIPE_JOIN_TIMEOUT)
            if worker.thread.is_alive():
                _LOG.warning("快速摄像头读管线程在超时后仍未退出（PID %s）", process.pid)
        if process.stdout is not None and (worker.thread.ident is None or not worker.thread.is_alive()):
            try:
                process.stdout.close()
            except OSError:
                pass
        if not exited and process.poll() is None and not stop.is_set():
            raise RuntimeError("快速摄像头采集子进程未确认退出，暂不重复打开设备")


def _send(**fields: Any) -> None:
    sys.stdout.buffer.write(json.dumps(fields, separators=(",", ":")).encode("ascii") + b"\n")
    sys.stdout.buffer.flush()


def main() -> None:
    stop = threading.Event()
    done = threading.Event()
    check_paths = threading.Event()

    def watch_parent() -> None:
        # EOF also arrives if Studio dies without running its shutdown hooks.
        try:
            while os.read(0, 1):
                check_paths.set()
        finally:
            stop.set()
            if not done.wait(1.5):
                os._exit(1)  # Only this isolated camera, even if release() is stuck.

    def check() -> None:
        if stop.is_set():
            raise RuntimeError("预览已结束")

    try:
        paths = video_inputs()
        _send(paths=paths)
        command = sys.stdin.buffer.readline()
        if not command:
            return
        index, profile = json.loads(command)
        threading.Thread(target=watch_parent, daemon=True).start()
        if index not in paths or video_inputs().get(index) != paths[index]:
            raise RuntimeError("打开前摄像头编号已变化，正在重新识别")
        check()
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        try:
            if not cap.isOpened():
                raise RuntimeError("摄像头不可用或已占用")
            _send(stage="格式协商")
            selected, fmt, fps = negotiate(cap, profile, camera_format, check)
            _send(paths=video_inputs(), profile=selected, format=fmt, fps=fps)
            for stamp, width, height, signature, jpeg in images(cap, grab_frame, stop, fps):
                packet = dict(stamp=stamp, width=width, height=height, signature=signature, size=len(jpeg))
                if check_paths.is_set():
                    check_paths.clear()
                    packet["paths"] = video_inputs()
                _send(**packet)
                sys.stdout.buffer.write(jpeg)
                sys.stdout.buffer.flush()
        finally:
            cap.release()
    except (cv2.error, RuntimeError) as exc:
        _send(error=str(exc) if isinstance(exc, RuntimeError) else "摄像头驱动错误",
              driver_error=isinstance(exc, cv2.error))
    finally:
        done.set()


if __name__ == "__main__":
    main()
