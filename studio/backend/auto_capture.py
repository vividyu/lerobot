"""Best-effort recording of unannotated printed-board observations. No camera or arm ownership."""

from __future__ import annotations

import os
import queue
import shutil
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing, suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from pydantic import Field

from . import sample_similarity, seg_runtime
from .board_model import is_printed
from .photo_pose import StrictModel, read, store
from .vision_samples import _dir_size

MIB = 1024 * 1024
COUNTERS = ("front", "wrist", "duplicates", "pending", "dropped", "failures")
EVENTS = ("round_start", "before_pick", "after_pick", "wrist", "failure")


class CaptureSettings(StrictModel):
    """Optional local preference. No paths, device handles or labels from clients."""

    enabled: bool = False
    round_start: bool = True
    before_pick: bool = True
    after_pick: bool = True
    wrist: bool = True
    failure: bool = True
    deduplicate: bool = True
    to_yolo: bool = True
    session: str = Field(default="", max_length=48, pattern=r"^[a-zA-Z0-9_\- 一-鿿]*$")

    def group(self, day: str) -> str:
        """Keep a custom field session intact, otherwise group by local date."""
        return self.session.strip() or "auto-" + day.replace("-", "")


@dataclass
class _Frame:
    image: np.ndarray
    settings: CaptureSettings
    table: dict
    board: dict | None
    meta: dict


class CaptureRun:
    """Snapshot a run's settings. Only a bounded copy crosses into the writer."""

    def __init__(self, sink: AutoCapture, settings: CaptureSettings, table: dict, calibration_id: str):
        """Bind immutable run preferences without reading hardware or disk."""
        self.sink, self.settings, self.table = sink, settings, table
        self.context = {
            "source": "auto_sort", "run_id": uuid4().hex, "calibration_id": calibration_id,
            "board_model": table.get("board_model"),
            "session": settings.group(datetime.now().date().isoformat()),
        }
        self.started = False
        self.latest = None
        self.board = None

    def remember(self, frame: np.ndarray) -> None:
        """Temporary reference during a burst, including a rejected focus frame."""
        self.latest, self.board = frame, None

    def observe(self, frame: np.ndarray, board: dict | None) -> None:
        """Offer the first registered overhead image once per round."""
        self.latest, self.board = frame, board
        if not self.started:
            self.started = True
            self("round_start", "front", frame, board=board, step="轮次开始")

    def reject(self, reason: Exception | str) -> None:
        """Retain the latest failed observation when one was available."""
        if self.latest is not None:
            self("failure", "front", self.latest, board=self.board, step="抓取前检查", reason=str(reason))

    def __call__(self, event: str, camera: str, raw_frame: np.ndarray, **info) -> None:
        """Copy an accepted raw frame or drop it without waiting on the writer."""
        try:
            if event == "before_pick" and not self.started:
                # A manually approved cycle can start at the pre-grasp check.
                # One exposure must not consume two slots or inflate the counts.
                self.started = True
                if self.settings.round_start and not self.settings.before_pick:
                    event = "round_start"
            if event not in EVENTS or not getattr(self.settings, event) or camera not in ("front", "wrist"):
                return
            if camera == "wrist" and not self.settings.wrist:
                return
            if self.sink.full():
                return
            meta = {
                **self.context, "camera": camera, "event": event,
                "captured": datetime.now().isoformat(timespec="microseconds"),
                "step": str(info.get("step") or "")[:96], "reason": str(info.get("reason") or "")[:384],
            }
            self.sink.submit(_Frame(raw_frame.copy(), self.settings, self.table, info.get("board"), meta))
        except Exception as exc:
            self.sink.error(f"采集帧已跳过 · {exc}", dropped=1)


class AutoCapture:
    """Keep all similarity checks, encoding, storage and catalog work off the motion thread."""

    def __init__(self, folder: Path, *, capacity=12, max_bytes=5 * 1024 * MIB, min_free=512 * MIB):
        """Load local preferences without starting a writer for idle or simulated work."""
        self.root = folder / "auto_capture"
        self.path = folder / "auto_capture.json"
        self.max_bytes, self.min_free = max_bytes, min_free
        self._used = 0
        self._rescan = threading.Event()
        self._rescan.set()
        self._lock = threading.Lock()  # Never held during I/O, encoding or calls to SegData.
        self._jobs = queue.Queue(maxsize=capacity)
        self._stop = threading.Event()
        self._worker = None
        self._catalog = None
        self._paused = False
        self._error = ""
        self._day = datetime.now().date().isoformat()
        self._today = dict.fromkeys(COUNTERS, 0)
        try:
            self.settings = CaptureSettings.model_validate(read(self.path) if self.path.exists() else {})
            stats = read(self.root / "stats.json") or {}
            if stats.get("day") == self._day:
                self._today = {k: int(stats[k]) for k in COUNTERS}
        except Exception as exc:
            self.settings = CaptureSettings(enabled=False)
            self.error(f"采集配置读取失败，已关闭 · {exc}")

    def bind(self, catalog) -> None:
        """Share the gateway catalog, including custom storage locations."""
        self._catalog = catalog

    def _start(self) -> None:
        if self._worker is None:
            worker = threading.Thread(target=self._loop, name="sort-auto-capture", daemon=True)
            worker.start()
            self._worker = worker

    def configure(self, settings: CaptureSettings) -> dict:
        """Persist settings between jobs. Pending frames keep their original preferences."""
        if settings.enabled:
            if not any(getattr(settings, event) for event in EVENTS):
                raise ValueError("请至少选择一个采集时机。")
            if settings.to_yolo and self._catalog is not None:
                self._catalog.check_training_session(settings.group(datetime.now().date().isoformat()))
            self.root.mkdir(parents=True, exist_ok=True)
        store(self.path, settings.model_dump())
        with self._lock:
            self.settings = settings
            self._error, self._paused = "", False
            self._rescan.set()
        return self.status()

    def open_folder(self) -> dict:
        """Open the fixed local archive root without accepting a path from the browser."""
        self.root.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(self.root)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(self.root)])
        return self.status()

    def begin(self, cfg: dict, calibration_id: str) -> CaptureRun | None:
        """Attach only to live sorting on a printed board."""
        settings = self.settings
        table = cfg.get("table") or {}
        if settings.enabled and not self._paused and is_printed(table):
            self._start()
            return CaptureRun(self, settings, table, calibration_id)
        return None

    def _rollover(self) -> None:
        day = datetime.now().date().isoformat()
        if self._day != day:
            self._day, self._today = day, dict.fromkeys(COUNTERS, 0)

    def status(self) -> dict:
        """Return progress from memory without contending for the archive or sample DB."""
        with self._lock:
            self._rollover()
            return {
                "settings": self.settings.model_dump(), "root": str(self.root), "day": self._day,
                "active_session": self.settings.group(self._day), "today": self._today.copy(),
                "queued": self._jobs.unfinished_tasks, "paused": self._paused, "last_error": self._error,
            }

    def indicator(self) -> str:
        """Expose status in the existing sorting poll, including when the panel is closed."""
        with self._lock:
            if self._paused:
                return "paused"
            if self._error:
                return "warning"
            return "on" if self.settings.enabled else "off"

    def _count(self, **increments) -> None:
        with self._lock:
            self._rollover()
            for key, count in increments.items():
                self._today[key] += count

    def error(self, text: str, *, dropped=0, pause=False) -> None:
        """Report a nonfatal capture problem separately from motion errors."""
        with self._lock:
            self._rollover()
            self._today["dropped"] += dropped
            self._error = text[:240]
            self._paused |= pause

    def full(self) -> bool:
        """Skip the frame copy when a slow writer has filled the buffer."""
        if self._paused or self._stop.is_set():
            return True
        if self._jobs.full():
            self.error("采集队列已满，已跳过新帧。", dropped=1)
            return True
        return False

    def submit(self, job: _Frame) -> None:
        """Never apply writer backpressure to the motion thread."""
        try:
            self._jobs.put_nowait(job)
        except queue.Full:
            self.error("采集队列已满，已跳过新帧。", dropped=1)

    def close(self) -> None:
        """Stop admitting frames, allowing time for a best-effort drain on shutdown."""
        self._stop.set()
        if self._worker:
            self._worker.join(timeout=3)

    def _loop(self) -> None:
        while not self._stop.is_set() or not self._jobs.empty():
            try:
                job = self._jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if self._paused:
                    self._count(dropped=1)
                else:
                    self._save(job)
            except Exception as exc:
                self.error(f"本帧未完成归档 · {exc}", dropped=1)
            finally:
                try:
                    state = self.status()
                    store(self.root / "stats.json", {"day": state["day"], **state["today"]})
                except Exception as exc:
                    self.error(f"采集统计保存失败 · {exc}")
                self._jobs.task_done()
                del job

    def _save(self, job: _Frame) -> None:
        meta = job.meta
        camera, session = meta["camera"], meta["session"]
        mark = sample_similarity.signature(job.image)
        self.root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(self.root).free < self.min_free + job.image.nbytes:
            self.error("可用磁盘空间不足，采集已暂停。请清理后重新保存设置。", dropped=1, pause=True)
            return
        with closing(sqlite3.connect(self.root / "history.sqlite3")) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY, session TEXT, camera TEXT, file TEXT, mark BLOB, indexed INTEGER)""")
            db.execute("CREATE INDEX IF NOT EXISTS recent ON history(session,camera,id)")
            if job.settings.deduplicate:
                rows = db.execute(
                    "SELECT id,file,mark,indexed FROM history WHERE session=? AND camera=? ORDER BY id DESC LIMIT 128",
                    (session, camera),
                )
                for key, name, previous, indexed in rows:
                    if not sample_similarity.similar(mark, previous):
                        continue
                    path = self.root / name
                    if not path.resolve().is_relative_to(self.root.resolve()):
                        continue
                    if not path.is_file() or not path.with_suffix(".json").is_file():
                        continue
                    self._count(duplicates=1)
                    # A failure may refer to the same observation as the initial
                    # scan. Preserve that evidence without a second training image.
                    if meta["event"] == "failure":
                        original = read(path.with_suffix(".json"))
                        original["last_failure"] = {k: meta[k] for k in ("run_id", "captured", "reason", "step")}
                        store(path.with_suffix(".json"), original)
                    if not indexed and camera == "front" and job.settings.to_yolo:
                        raw = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                        if self._index(raw, path, read(path.with_suffix(".json"))):
                            db.execute("UPDATE history SET indexed=1 WHERE id=?", (key,))
                    return

            if self._rescan.is_set():
                self._rescan.clear()
                self._used = _dir_size(self.root)
            ok, encoded = cv2.imencode(".png", job.image)
            if not ok:
                raise ValueError("无法编码原始画面。")
            if self._used + encoded.nbytes + len(mark) + 8192 > self.max_bytes:
                self.error("采集目录已达上限，已暂停。请移走旧归档后重新保存设置。", dropped=1, pause=True)
                return

            captured = datetime.fromisoformat(meta["captured"])
            folder = self.root / captured.date().isoformat() / camera
            folder.mkdir(parents=True, exist_ok=True)
            name = f"{captured:%H%M%S_%f}_{meta['event']}_{uuid4().hex[:8]}.png"
            path = folder / name
            meta["brightness"] = float(cv2.cvtColor(job.image, cv2.COLOR_BGR2GRAY).mean())
            if camera == "front" and job.board:
                # A failed projection does not disqualify a raw image for labeling.
                with suppress(Exception):
                    meta["projection"] = seg_runtime.projection(job.board, job.table)
            try:
                path.write_bytes(encoded.tobytes())
                store(path.with_suffix(".json"), meta)
            except Exception:
                path.unlink(missing_ok=True)
                raise
            self._used += encoded.nbytes + len(mark) + 8192
            self._count(**{camera: 1}, failures=int(meta["event"] == "failure"))
            indexed = camera == "front" and job.settings.to_yolo and self._index(job.image, path, meta)
            db.execute(
                "INSERT INTO history(session,camera,file,mark,indexed) VALUES (?,?,?,?,?)",
                (session, camera, path.relative_to(self.root).as_posix(), mark, int(indexed)),
            )
            db.execute(
                """DELETE FROM history WHERE session=? AND camera=? AND id <= (
                    SELECT id FROM history WHERE session=? AND camera=? ORDER BY id DESC LIMIT 1 OFFSET 128)""",
                (session, camera, session, camera),
            )

    def _index(self, image: np.ndarray, path: Path, meta: dict) -> bool:
        try:
            if self._catalog is None:
                raise RuntimeError("未连接本地样本库。")
            sample = self._catalog.add_pending(image, meta["session"], path.name, meta)
            if sample is not None:
                self._count(pending=1)
            return True  # Includes an exact duplicate already in the shared catalog.
        except Exception as exc:
            self.error(f"全景原图已保存，YOLO 入库失败 · {exc}")
            return False
