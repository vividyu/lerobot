"""Asynchronous, bounded local archive for vision alignment events.

Write failures, full queues, quota limits or missing permissions only pause
archiving; they never block control threads, retry motion or alter task results.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

ALGORITHM_VERSION = "wrist-align-v1"
DEFAULT_MAX_BYTES = 5 * 1024 * 1024 * 1024  # 5 GiB
DEFAULT_MIN_FREE_BYTES = 200 * 1024 * 1024  # 200 MiB
DEFAULT_QUEUE_SIZE = 16


def env_enabled() -> bool:
    """Enabled locally by default unless explicitly opted out."""
    raw = os.environ.get("NEXARM_VISION_SAMPLES", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def _safe_config(cfg: dict | None) -> dict[str, Any]:
    """Whitelist geometric and camera metadata only; never persist secrets or unrelated keys."""
    if not isinstance(cfg, dict):
        return {}
    out: dict[str, Any] = {}
    for key in ("pick_z", "place_z", "hover_mm", "transit_z", "open_tick", "close_tick", "roll_tick"):
        if key in cfg:
            out[key] = cfg[key]
    wrist = cfg.get("wrist")
    if isinstance(wrist, dict):
        out["wrist"] = {k: wrist[k] for k in ("center", "contact_center", "matrix", "yaw_deg", "hold_box") if k in wrist}
    table = cfg.get("table")
    if isinstance(table, dict):
        safe_table: dict[str, Any] = {}
        for key in (
            "fixed_drop",
            "stone_radius_mm",
            "stone_height_mm",
            "marker_size_mm",
            "board_tol_mm",
            "drift_tol_mm",
            "trial_markers",
            "corner",
        ):
            if key in table:
                safe_table[key] = table[key]
        if isinstance(table.get("destinations"), list):
            safe_table["destinations"] = [
                {k: slot[k] for k in ("id", "color", "xy") if k in slot}
                for slot in table["destinations"]
                if isinstance(slot, dict)
            ]
        out["table"] = safe_table
    return out


def _safe_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip non-JSON fields while keeping every candidate's metrics and rejection reasons."""
    cleaned: list[dict[str, Any]] = []
    for entry in candidates:
        item = {k: v for k, v in entry.items() if k != "failed_checks"}
        checks = entry.get("failed_checks") or []
        item["failed_checks"] = [{"code": c, "reason": r} for c, r in checks]
        cleaned.append(item)
    return cleaned


def _render_overlay(image: np.ndarray, mask: np.ndarray | None, candidates: list[dict[str, Any]]) -> np.ndarray:
    """Draw merged contours, bounding boxes and centroids for visual audit."""
    canvas = image.copy()
    if mask is not None and mask.shape[:2] == canvas.shape[:2]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(canvas, contours, -1, (64, 235, 118), 2)
    for item in candidates:
        x, y, w, h = item["bbox"]
        status = item.get("status")
        color = (64, 235, 118) if status == "valid" else (70, 185, 255) if status == "ignored" else (70, 90, 255)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 1)
        cx, cy = map(round, item["center_uv"])
        cv2.drawMarker(canvas, (cx, cy), (255, 240, 80), cv2.MARKER_CROSS, 12, 1)
    return canvas


def _dir_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


class VisionSampleStore:
    """Non-blocking background archiver for wrist alignment and inspection events."""

    def __init__(
        self,
        root: Path,
        *,
        enabled: bool | None = None,
        max_bytes: int = DEFAULT_MAX_BYTES,
        min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
        queue_size: int = DEFAULT_QUEUE_SIZE,
        simulated: bool = False,
    ) -> None:
        self.root = Path(root)
        self.enabled = env_enabled() if enabled is None else bool(enabled)
        self.max_bytes = max(0, int(max_bytes))
        self.min_free_bytes = max(0, int(min_free_bytes))
        self.simulated = bool(simulated)
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=max(1, int(queue_size)))
        self._lock = threading.Lock()
        self._paused = False
        self._last_error = ""
        self._last_event_id = ""
        self._saved_count = 0
        self._dropped_count = 0
        self._bytes_used: int | None = None
        self._worker: threading.Thread | None = None
        self._closed = False
        if self.enabled:
            self._worker = threading.Thread(target=self._run, name="vision-samples", daemon=True)
            self._worker.start()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "paused": self._paused,
                "root": str(self.root),
                "saved_count": self._saved_count,
                "dropped_count": self._dropped_count,
                "bytes_used": self._bytes_used,
                "max_bytes": self.max_bytes,
                "last_error": self._last_error,
                "last_event_id": self._last_event_id,
                "simulated": self.simulated,
            }

    def record_wrist(
        self,
        *,
        step: str,
        frame_role: str,
        color: str,
        raw_frame: np.ndarray | None,
        norm_frame: np.ndarray | None,
        report: dict[str, Any] | None = None,
        outcome: str = "ok",
        reject_code: str = "",
        reject_reason: str = "",
        confirm_captured: bool | None = None,
        delta_mm: list[float] | None = None,
        iteration: int = 0,
        round_info: dict[str, Any] | None = None,
        calibration_id: str = "",
        cfg: dict | None = None,
        wrist_quality: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        front_frame: np.ndarray | None = None,
        front_context: dict[str, Any] | None = None,
    ) -> str | None:
        """Copy required frames and enqueue one event without ever blocking or raising."""
        if not self.enabled or self._closed:
            return None
        with self._lock:
            if self._paused:
                self._dropped_count += 1
                return None

        now = datetime.now()
        event_id = f"{now.strftime('%H%M%S_%f')[:-3]}_{uuid4().hex[:8]}"
        day = now.strftime("%Y-%m-%d")
        masks_src = (report or {}).get("masks") or {}
        masks_copy = {
            name: arr.copy()
            for name, arr in masks_src.items()
            if isinstance(arr, np.ndarray)
        }
        candidates = _safe_candidates((report or {}).get("candidates") or [])
        meta: dict[str, Any] = {
            "event_id": event_id,
            "timestamp": now.isoformat(timespec="milliseconds"),
            "camera_role": "wrist",
            "resolution": list(norm_frame.shape[1::-1]) if isinstance(norm_frame, np.ndarray) else None,
            "algorithm_version": ALGORITHM_VERSION,
            "simulated": self.simulated,
            "task": "fixed_drop_sort",
            "step": step,
            "frame_role": frame_role,
            "iteration": int(iteration),
            "round": round_info,
            "color": color,
            "calibration_id": calibration_id,
            "pick_align": bool((report or {}).get("pick_align", False)),
            "outcome": outcome,
            "reject_code": reject_code or (report or {}).get("reject_code", ""),
            "reject_reason": reject_reason or (report or {}).get("error", ""),
            "confirm_captured": confirm_captured,
            "delta_mm": delta_mm,
            "wrist_quality": wrist_quality,
            "candidates": candidates,
            "config": _safe_config(cfg),
        }
        if extra:
            meta["extra"] = extra
        if front_context and front_frame is not None:
            meta["front"] = front_context

        job = {
            "event_id": event_id,
            "day": day,
            "priority_error": outcome != "ok",
            "raw_frame": raw_frame.copy() if isinstance(raw_frame, np.ndarray) else None,
            "front_frame": front_frame.copy() if isinstance(front_frame, np.ndarray) else None,
            "norm_frame": norm_frame.copy() if isinstance(norm_frame, np.ndarray) else None,
            "masks": masks_copy,
            "meta": meta,
            "candidates": candidates,
        }
        try:
            self._queue.put_nowait(job)
            return event_id
        except queue.Full:
            with self._lock:
                self._dropped_count += 1
            return None

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait for queued writes to finish (for deterministic tests and clean shutdown)."""
        if not self.enabled or self._worker is None:
            return True
        deadline = time.monotonic() + max(0.0, timeout)
        while time.monotonic() < deadline:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.01)
        return self._queue.unfinished_tasks == 0

    def close(self, timeout: float = 2.0) -> None:
        self._closed = True
        if self._worker is None:
            return
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._worker.join(timeout=timeout)

    def _pause(self, reason: str) -> None:
        with self._lock:
            self._paused = True
            self._last_error = reason

    def _ensure_budget(self) -> bool:
        with self._lock:
            if self._paused:
                return False
            used = self._bytes_used
        if used is None:
            used = _dir_size(self.root)
            with self._lock:
                self._bytes_used = used
        if self.max_bytes > 0 and used >= self.max_bytes:
            self._pause(f"样本目录已达容量上限 ({self.max_bytes} bytes)，已暂停采集。")
            return False
        probe = self.root
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            free = shutil.disk_usage(probe).free
        except OSError as exc:
            self._pause(f"无法检查磁盘空间：{exc}")
            return False
        if self.min_free_bytes > 0 and free < self.min_free_bytes:
            self._pause(f"磁盘剩余空间不足 ({free} bytes)，已暂停采集。")
            return False
        return True

    def _write_job(self, job: dict[str, Any]) -> None:
        if not self._ensure_budget():
            with self._lock:
                self._dropped_count += 1
            return
        day_dir = self.root / job["day"]
        tmp_dir = day_dir / f".tmp-{job['event_id']}-{uuid4().hex[:6]}"
        final_dir = day_dir / job["event_id"]
        written_bytes = 0
        try:
            day_dir.mkdir(parents=True, exist_ok=True)
            tmp_dir.mkdir(parents=False, exist_ok=False)
            files: dict[str, str] = {}

            def save_png(key: str, filename: str, arr: np.ndarray | None) -> None:
                nonlocal written_bytes
                if arr is None:
                    return
                ok, buf = cv2.imencode(".png", arr)
                if not ok:
                    raise OSError(f"PNG 编码失败: {filename}")
                target = tmp_dir / filename
                data = buf.tobytes()
                target.write_bytes(data)
                written_bytes += len(data)
                files[key] = filename

            save_png("raw_wrist", "raw_wrist.png", job["raw_frame"])
            save_png("raw_front", "raw_front.png", job.get("front_frame"))
            save_png("norm_wrist", "norm_wrist.png", job["norm_frame"])
            masks = job["masks"]
            save_png("mask_base", "mask_base.png", masks.get("base"))
            save_png("mask_dark", "mask_dark.png", masks.get("dark"))
            save_png("mask_vein", "mask_vein.png", masks.get("vein"))
            save_png("mask_merged", "mask_merged.png", masks.get("merged"))
            if job["norm_frame"] is not None:
                overlay = _render_overlay(job["norm_frame"], masks.get("merged"), job["candidates"])
                save_png("overlay", "overlay.png", overlay)

            meta = dict(job["meta"], files=files)
            meta_bytes = json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8")
            (tmp_dir / "meta.json").write_bytes(meta_bytes)
            written_bytes += len(meta_bytes)

            os.replace(tmp_dir, final_dir)
            with self._lock:
                self._saved_count += 1
                self._last_event_id = job["event_id"]
                self._bytes_used = (self._bytes_used or 0) + written_bytes
        except Exception as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self._pause(f"写入识别样本失败：{exc}")

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                self._write_job(job)
            finally:
                self._queue.task_done()
