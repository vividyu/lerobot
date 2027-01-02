"""Decoupled causal dual-camera recording for Studio's wired teaching loop.

Control continuity is the top priority: `NexArmBusManager.follow_pick` only
enqueues small control records to a bounded queue and never waits on cameras,
resizing, JPEG encoding, disk I/O or LeRobot export. Recording/storage faults
degrade recording state locally and NEVER stop following. Real hardware,
communication, lease and E-stop faults still halt following immediately.
"""

from __future__ import annotations

import math
import queue
import shutil
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .bus_manager import NexArmBusManager
from .follower_v1 import PAGE_ID_PATTERN
from .pick_dataset import (
    ALLOWED_SHAPES,
    RECORD_SHAPE,
    dataset_shape,
    inspect_dataset,
    suggest_repo_id,
)
from .pick_recording import (
    DEFAULT_MIN_FREE_BYTES,
    SOURCE_SHAPE,
    ExportQueue,
    SegmentWriter,
    recover_recordings,
    recordings_root,
)
from .vision import CameraPool, Capture, camera_fps

SHAPE = SOURCE_SHAPE
FPS_CHOICES = (5, 10, 15, 20, 25, 30)
# Only active following/control holds the motion slot; passive background saving/export never does.
FOLLOW_BUSY = {"preparing", "recording", "stopping"}
BUSY = FOLLOW_BUSY
SAMPLE_QUEUE_MAX = 256
MAX_SEGMENT_HISTORY = 30
CONTROL_RATE_WINDOW_S = 2.0
_DIAG_KEYS = (
    "no_new_frame",
    "duplicate_frame",
    "stale_frame",
    "future_or_order",
    "camera_stopped",
    "bad_shape",
    "no_control_sample",
    "control_latency",
    "queue_overflow",
    "disk_error",
    "sampler_error",
)


class _PickAuthorization(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    confirmed: bool = Field(strict=True)
    session: int = Field(strict=True, ge=0)
    page_id: str = Field(pattern=PAGE_ID_PATTERN)
    pulse_token: str = Field(min_length=1, max_length=64)


class FastPickStart(_PickAuthorization):
    """Explicitly opt into the no-recording contract. Never infer it from missing fields."""

    fast_mode: Literal[True]


class PickStart(_PickAuthorization):
    repo_id: str = Field(pattern=r"^local/[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    task: str = Field(min_length=1, max_length=300)
    fps: int = Field(strict=True)
    fast_mode: Literal[False] = False
    follow_only: bool = Field(default=False, strict=True)
    record_shape: tuple[int, int, int] | None = None


class PickSegment(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    recording_id: str = Field(pattern=PAGE_ID_PATTERN)
    segment_id: str = Field(pattern=PAGE_ID_PATTERN)
    request_id: str = Field(min_length=1, max_length=64)
    session: int = Field(strict=True, ge=0)
    page_id: str = Field(pattern=PAGE_ID_PATTERN)


class PickStop(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recording_id: str = Field(pattern=PAGE_ID_PATTERN)
    save: bool = Field(strict=True)
    segment_id: str | None = Field(default=None, pattern=PAGE_ID_PATTERN)


class PickExport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    segment_id: str | None = Field(default=None, pattern=PAGE_ID_PATTERN)


@dataclass(frozen=True, slots=True)
class ControlRecord:
    """Tiny control-thread sample payload (~200 B). Contains zero image references."""

    session: int
    gen: int
    seq: int
    state: list[int]
    action: list[int]
    state_time: float
    action_time: float


@dataclass(frozen=True, slots=True)
class BoundaryCommand:
    """Lossless segment/session lifecycle command sent off the droppable sample queue."""

    kind: Literal["cut", "stop_save", "stop_discard", "abort"]
    cutoff_seq: int
    cutoff_time: float
    old_segment_id: str
    new_segment_id: str = ""
    new_segment_index: int = 0
    request_id: str = ""
    reason: str = ""


class CausalSampler:
    """Jitter-tolerant, gap-aware causal dual-camera sampler running strictly off the control thread.

    Invariants for every emitted trainable pair:
      - max(front_time, wrist_time) <= state_time <= action_time
      - front_time > last_front_time and wrist_time > last_wrist_time
      - action_time - min(front_time, wrist_time) <= 1 / fps
      - Never fabricates or repeats an image; never uses a future frame.
      - Never raises an exception that could terminate following.
    """

    def __init__(
        self,
        front: Capture | None,
        wrist: Capture | None,
        fps: int,
        writer: SegmentWriter | None,
        *,
        ready_at: float = 0.0,
    ) -> None:
        self.cameras = (front, wrist)
        self.fps = int(fps)
        self.period = 1.0 / self.fps
        # Allow a short grace slack past a nominal bin edge (35 ms @ 10 Hz) so a boundary
        # frame arriving 1–20 ms after a readback can still pair causally with the next readback.
        self.grace = min(0.35 * self.period, 0.04)
        self.max_image_age = self.period
        self.writer = writer
        self.ready_at = float(ready_at)

        # Monotonic across segments in the same follow session to prevent cross-segment duplicates.
        self.last_img_times = [0.0, 0.0]
        self.last_emitted_state_time = 0.0
        self.last_emitted_action_time = 0.0
        self._control_history: deque[tuple[int, float]] = deque(maxlen=128)

        # Per-segment state.
        self.started = 0.0
        self.last_state_time = 0.0
        self.slot_index = 0
        self.frames = 0
        self.skew = 0.0
        self.candidate: tuple[float, ControlRecord, tuple[float, np.ndarray], tuple[float, np.ndarray]] | None = None
        self.slot_degraded: tuple[ControlRecord, str, str, tuple[float, np.ndarray] | None, tuple[float, np.ndarray] | None] | None = None
        self.diag: dict[str, int] = {k: 0 for k in _DIAG_KEYS}
        self.camera_health: dict[str, dict[str, Any]] = {
            "front": {"ok": front is not None, "age_ms": None, "reason": "" if front is not None else "follow_only"},
            "wrist": {"ok": wrist is not None, "age_ms": None, "reason": "" if wrist is not None else "follow_only"},
        }
        self._active_gap: dict[str, Any] | None = None
        self.gap_camera = ""
        self.gap_reason = ""

    def reset_for_next_segment(self, writer: SegmentWriter | None) -> None:
        """Start a fresh segment cleanly while keeping cross-segment timestamp monotonicity."""
        self.writer = writer
        self.started = 0.0
        self.last_state_time = 0.0
        self.slot_index = 0
        self.frames = 0
        self.skew = 0.0
        self.candidate = None
        self.slot_degraded = None
        self._active_gap = None
        self.gap_camera = ""
        self.gap_reason = ""

    def live_metrics(self) -> dict[str, Any]:
        """Snapshot rates and loss on the capture thread without flushing an open gap."""
        control_fps = None
        if len(self._control_history) > 1:
            first_seq, first_time = self._control_history[0]
            last_seq, last_time = self._control_history[-1]
            if last_time > first_time and last_seq > first_seq:
                # Sequence numbers include samples dropped from a full recording queue.
                control_fps = round((last_seq - first_seq) / (last_time - first_time), 1)
        health = {
            role: {**self.camera_health[role], "fps": camera_fps(cam, self.last_state_time)}
            for role, cam in zip(("front", "wrist"), self.cameras, strict=True)
        }
        # The writer only counts a gap on recovery or seal. Include it once while still open.
        writer = self.writer
        active = self._active_gap if writer is not None else None
        return {
            "control_fps": control_fps,
            "camera_health": health,
            "gaps": (writer.gap_count if writer is not None else 0) + int(active is not None),
            "missing_frames": (writer.missing_frames if writer is not None else 0)
            + (active["missing_slots"] if active else 0),
            "gap_camera": self.gap_camera if writer is not None else "",
            "gap_reason": self.gap_reason if writer is not None else "",
        }

    def _pick_camera(
        self, index: int, rec: ControlRecord
    ) -> tuple[tuple[float, np.ndarray] | None, str]:
        role = "front" if index == 0 else "wrist"
        cam = self.cameras[index]
        if cam is None:
            self.camera_health[role] = {"ok": False, "age_ms": None, "reason": "follow_only"}
            return None, "camera_stopped"
        chosen: tuple[float, np.ndarray] | None = None
        saw_future = False
        try:
            lookup = getattr(cam, "latest_causal", None)
            if callable(lookup):
                chosen, saw_future, stopped, err, latest_ts = lookup(rec.state_time)
                if stopped and chosen is None and not saw_future:
                    self.camera_health[role] = {"ok": False, "age_ms": None, "reason": err or "camera_stopped"}
                    return None, "camera_stopped"
            else:
                recent, stopped, err, latest_ts = cam.snapshot_recent()
                if stopped and not recent:
                    self.camera_health[role] = {"ok": False, "age_ms": None, "reason": err or "camera_stopped"}
                    return None, "camera_stopped"
                for ts_c, img_c in reversed(recent):
                    if ts_c > rec.state_time:
                        saw_future = True
                        continue
                    chosen = (ts_c, img_c)
                    break
        except Exception as exc:
            self.camera_health[role] = {"ok": False, "age_ms": None, "reason": str(exc)}
            return None, "camera_stopped"

        if chosen is None:
            reason = "future_or_order" if saw_future else ("camera_stopped" if stopped else "no_new_frame")
            age_ms = round((rec.state_time - latest_ts) * 1000.0, 1) if latest_ts > 0 else None
            self.camera_health[role] = {"ok": False, "age_ms": age_ms, "reason": err or reason}
            return None, reason

        ts, img = chosen
        age_ms = round((rec.action_time - ts) * 1000.0, 1)
        if not isinstance(img, np.ndarray) or img.shape != SOURCE_SHAPE or img.dtype != np.uint8:
            self.camera_health[role] = {"ok": False, "age_ms": age_ms, "reason": "bad_shape"}
            return None, "bad_shape"
        # A frozen camera continually returns the last emitted image. Once it is
        # too old, it is no longer a healthy duplicate between two control ticks.
        if rec.action_time - ts > self.max_image_age:
            reason = "camera_stopped" if stopped else "stale_frame"
            self.camera_health[role] = {"ok": False, "age_ms": age_ms, "reason": err or reason}
            return None, reason
        if ts < self.ready_at:
            self.camera_health[role] = {"ok": False, "age_ms": age_ms, "reason": "no_new_frame"}
            return None, "no_new_frame"
        if ts <= self.last_img_times[index]:
            reason = "camera_stopped" if stopped else "duplicate_frame"
            self.camera_health[role] = {"ok": not stopped, "age_ms": age_ms, "reason": err or reason}
            return None, reason

        self.camera_health[role] = {"ok": True, "age_ms": age_ms, "reason": ""}
        return (ts, img), ""

    def _close_gap(self, recovered_at: float | None = None, recovered_seq: int | None = None) -> None:
        if self._active_gap is None:
            return
        gap = dict(self._active_gap)
        if recovered_at is not None:
            gap["recovered_at"] = round(recovered_at, 4)
            gap["recovered_seq"] = recovered_seq
        if self.writer is not None:
            self.writer.record_gap(gap)
        self._active_gap = None

    def _emit_candidate(self) -> None:
        assert self.candidate is not None
        _, rec, (ft, fg), (wt, wg) = self.candidate
        self.candidate = None
        self.slot_degraded = None
        self._close_gap(rec.state_time, rec.seq)
        if self.writer is not None:
            self.writer.append_pair(
                seq=rec.seq,
                front_bgr=fg,
                wrist_bgr=wg,
                state=rec.state,
                action=rec.action,
                front_time=ft,
                wrist_time=wt,
                state_time=rec.state_time,
                action_time=rec.action_time,
            )
            if self.writer.degraded_storage:
                self.diag["disk_error"] += 1
        self.last_img_times = [ft, wt]
        self.last_emitted_state_time = rec.state_time
        self.last_emitted_action_time = rec.action_time
        self.frames += 1
        self.skew = max(self.skew, abs(ft - wt))
        self.slot_index += 1

    def _emit_gap(self, missing_slots: int, end_time: float) -> None:
        if missing_slots <= 0:
            return
        rec = None
        reason = "no_control_sample"
        camera = "control"
        front_opt = wrist_opt = None
        if self.slot_degraded is not None:
            rec, reason, camera, front_opt, wrist_opt = self.slot_degraded
            self.slot_degraded = None
        self.gap_camera, self.gap_reason = camera, reason
        self.diag[reason] = self.diag.get(reason, 0) + missing_slots
        if rec is not None and self.writer is not None:
            self.writer.append_degraded(
                seq=rec.seq,
                state=rec.state,
                action=rec.action,
                state_time=rec.state_time,
                action_time=rec.action_time,
                reason=f"{camera}:{reason}",
                front_bgr=front_opt[1] if front_opt is not None else None,
                front_time=front_opt[0] if front_opt is not None else None,
                wrist_bgr=wrist_opt[1] if wrist_opt is not None else None,
                wrist_time=wrist_opt[0] if wrist_opt is not None else None,
            )
            if self.writer.degraded_storage:
                self.diag["disk_error"] += 1
        if self._active_gap is None:
            self._active_gap = {
                "event": "gap",
                "start_seq": rec.seq if rec is not None else None,
                "end_seq": rec.seq if rec is not None else None,
                "start_time": round(self.started + self.slot_index * self.period, 4),
                "end_time": round(end_time, 4),
                "camera": camera,
                "reason": reason,
                "missing_slots": int(missing_slots),
                "front_age_ms": self.camera_health["front"]["age_ms"],
                "wrist_age_ms": self.camera_health["wrist"]["age_ms"],
            }
        else:
            self._active_gap["end_seq"] = rec.seq if rec is not None else self._active_gap["end_seq"]
            self._active_gap["end_time"] = round(end_time, 4)
            self._active_gap["missing_slots"] += int(missing_slots)
            if self._active_gap["camera"] != camera:
                self._active_gap["camera"] = "both"
        self.slot_index += int(missing_slots)

    def note_queue_overflow(self, dropped: int, seq: int, now: float) -> None:
        self.diag["queue_overflow"] += dropped
        self.gap_camera, self.gap_reason = "control", "queue_overflow"
        if self.writer is not None:
            self.writer.record_gap(
                {
                    "event": "queue_overflow",
                    "start_seq": seq,
                    "end_seq": seq,
                    "start_time": round(now, 4),
                    "end_time": round(now, 4),
                    "camera": "control",
                    "reason": "queue_overflow",
                    "missing_slots": 0,
                    "dropped_samples": int(dropped),
                }
            )

    def observe(self, rec: ControlRecord) -> float:
        """Process one control record in the background capture thread; never raises."""
        if self.started == 0.0:
            self.started = rec.state_time
            self.slot_index = 0
        self.last_state_time = max(self.last_state_time, rec.state_time)
        self._control_history.append((rec.seq, rec.state_time))
        cutoff = rec.state_time - CONTROL_RATE_WINDOW_S
        while len(self._control_history) > 2 and self._control_history[1][1] <= cutoff:
            self._control_history.popleft()
        elapsed = max(0.0, rec.state_time - self.started)

        # 1. Flush an already-captured candidate as soon as its nominal bin ends.
        if self.candidate is not None and elapsed >= (self.slot_index + 1) * self.period:
            self._emit_candidate()

        # 2. Close truly expired empty bins only after the grace window (O(1) even across hours).
        if self.candidate is None:
            expired_threshold = (self.slot_index + 1) * self.period + self.grace
            if elapsed >= expired_threshold:
                # Advance directly to the bin whose grace window has NOT yet expired.
                target_slot = int(math.floor((elapsed - self.grace) / self.period))
                skipped = max(1, target_slot - self.slot_index)
                self._emit_gap(skipped, rec.state_time)

        # 3. Inspect both cameras causally for this real control record.
        front_pair, f_err = self._pick_camera(0, rec)
        wrist_pair, w_err = self._pick_camera(1, rec)

        if (
            front_pair is not None
            and wrist_pair is not None
            and rec.state_time > self.last_emitted_state_time
            and rec.action_time > self.last_emitted_action_time
        ):
            ft, fg = front_pair
            wt, wg = wrist_pair
            offset = abs(elapsed - (self.slot_index + 0.5) * self.period)
            score = offset + (rec.action_time - min(ft, wt)) + abs(ft - wt) * 0.5
            if self.candidate is None or score < self.candidate[0]:
                self.candidate = (score, rec, (ft, fg), (wt, wg))
            # If this slot was held open inside its grace window, commit immediately now that
            # a valid causal pair arrived!
            if elapsed >= (self.slot_index + 1) * self.period:
                self._emit_candidate()
        else:
            if rec.action_time - rec.state_time > self.max_image_age:
                # Even an image arriving exactly at readback would be too old.
                cam_role = "control"
                reason = "control_latency"
            elif f_err and w_err:
                cam_role = "both"
                reason = f_err
            elif f_err:
                cam_role = "front"
                reason = f_err
            elif w_err:
                cam_role = "wrist"
                reason = w_err
            else:
                cam_role = "both"
                reason = "future_or_order"
            if self.candidate is None:
                self.slot_degraded = (rec, reason, cam_role, front_pair, wrist_pair)

        return elapsed

    def finalize_segment(self, cutoff_time: float | None = None, *, max_seq: int | None = None) -> float:
        """Commit the trailing partial bin (respecting cutoff_seq) and account for any completed empty bins."""
        end_t = cutoff_time if cutoff_time is not None else self.last_state_time
        elapsed = max(0.0, end_t - self.started) if self.started > 0 else 0.0
        if self.candidate is not None:
            if max_seq is None or self.candidate[1].seq <= max_seq:
                self._emit_candidate()
            else:
                self.candidate = None
        # Any nominal slot that fully elapsed before cutoff_time without a valid pair is a real gap
        # (only an incomplete trailing partial slot < period is exempt).
        if self.started > 0 and end_t > self.started:
            completed_slots = int(math.floor((end_t - self.started + 1e-9) / self.period))
            if completed_slots > self.slot_index:
                self._emit_gap(completed_slots - self.slot_index, end_t)
        self._close_gap()
        return elapsed


def _empty_diag() -> dict[str, int]:
    return {k: 0 for k in _DIAG_KEYS}


def _idle() -> dict[str, Any]:
    return {
        "phase": "idle",
        "follow_state": "idle",
        "record_state": "idle",
        "follow_only": False,
        "can_follow_only": False,
        "recording_id": "",
        "segment_id": "",
        "segment_index": 0,
        "repo_id": "",
        "suggested_repo_id": "",
        "task": "",
        "fps": 10,
        "source_shape": list(SOURCE_SHAPE),
        "record_shape": list(RECORD_SHAPE),
        "frames": 0,
        "actual_fps": 0.0,
        "control_fps": None,
        "elapsed_s": 0.0,
        "max_skew_ms": 0.0,
        "gaps": 0,
        "missing_frames": 0,
        "gap_camera": "",
        "gap_reason": "",
        "dropped_samples": 0,
        "queue_depth": 0,
        "queue_capacity": SAMPLE_QUEUE_MAX,
        "storage_ok": True,
        "storage_error": "",
        "camera_health": {
            "front": {"ok": True, "age_ms": None, "reason": "", "fps": None},
            "wrist": {"ok": True, "age_ms": None, "reason": "", "fps": None},
        },
        "diagnostics": _empty_diag(),
        "sealed_count": 0,
        "saving_segments": 0,
        "pending_export_count": 0,
        "total_segments_count": 0,
        "exporting": False,
        "segments": [],
        "episodes": 0,
        "existing_episodes": 0,
        "session_exported_episodes": 0,
        "export_receipt": None,
        "total_frames": 0,
        "root": "",
        "message": "",
        "error": "",
    }


class PickRecorder:
    """Continuous wired teaching with decoupled rolling-chunk recording and deferred LeRobot export."""

    def __init__(
        self,
        bus: NexArmBusManager,
        pool: CameraPool,
        hardware: Callable[[], Any],
        base_dir: Path,
        *,
        min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
        fast_mode: bool = False,
    ) -> None:
        self.bus = bus
        self.pool = pool
        self.hardware = hardware
        self.base_dir = Path(base_dir)
        self.recordings_dir = recordings_root(self.base_dir)
        self.min_free_bytes = int(min_free_bytes)
        self.lock = threading.RLock()
        self.status = _idle()
        self.fast_mode = fast_mode
        self._demo_started: float | None = None

        # Active follow session state (separated from background sealing & export!).
        self.cancel = threading.Event()
        self._active_session_id = ""
        self._active_segment_id = ""
        self._active_segment_index = 0
        self._active_page_id = ""
        self._active_fw_session = -1
        self._active_save_on_stop = False
        self._has_cut = False
        self._stop_reason: Literal["none", "user_save", "user_discard", "shutdown"] = "none"
        self._last_seq = 0
        self._last_seq_time = 0.0
        self._dropped_samples = 0
        self._request_ids: dict[str, dict[str, Any]] = {}
        self._request_id_order: deque[str] = deque(maxlen=256)
        self._sample_queue: queue.Queue[ControlRecord] | None = None
        self._cmd_queue: queue.Queue[BoundaryCommand] | None = None
        self._capture_thread: threading.Thread | None = None

        # Background segment sealing and serialized LeRobot export.
        self._sealer = None if fast_mode else ThreadPoolExecutor(max_workers=1, thread_name_prefix="pick-seal")
        self._seal_futures: deque[Any] = deque()
        # Full chronological index kept separate from UI 30-row pagination window (R8).
        self._segments_by_id: dict[str, dict[str, Any]] = {}
        self._segment_order: list[str] = []
        self._exporter = None if fast_mode else ExportQueue(self.base_dir, on_update=self._on_export_update)
        self.saver: threading.Thread | None = None  # Kept for legacy attribute inspection only.

        # Recover any persisted/interrupted local recordings on startup without moving the arm.
        if not fast_mode:
            self._load_recovered()

    def _load_recovered(self) -> None:
        try:
            recovered = recover_recordings(self.recordings_dir, base_dir=self.base_dir)
        except Exception:
            return
        if not recovered:
            return
        with self.lock:
            for item in recovered:
                sid = item.get("segment_id")
                if not sid:
                    continue
                self._segments_by_id[sid] = self._segment_summary(item)
                if sid not in self._segment_order:
                    self._segment_order.append(sid)
            self._refresh_segments_unlocked()

    def _record_request_id_unlocked(self, request_id: str, summary: dict[str, Any]) -> None:
        if not request_id:
            return
        if request_id not in self._request_ids:
            if len(self._request_id_order) == self._request_id_order.maxlen:
                oldest = self._request_id_order.popleft()
                self._request_ids.pop(oldest, None)
            self._request_id_order.append(request_id)
        self._request_ids[request_id] = summary

    def _segment_summary(self, manifest: dict[str, Any]) -> dict[str, Any]:
        return {
            "session_id": manifest.get("session_id", ""),
            "segment_id": manifest.get("segment_id", ""),
            "segment_index": int(manifest.get("segment_index", 0)),
            "request_id": manifest.get("request_id", ""),
            "repo_id": manifest.get("repo_id", ""),
            "task": manifest.get("task", ""),
            "fps": int(manifest.get("fps", 10)),
            "record_shape": manifest.get("record_shape", list(RECORD_SHAPE)),
            "status": manifest.get("status", "saving"),
            "trainable": bool(manifest.get("trainable", False)),
            "export_state": manifest.get("export_state", "pending"),
            "frames": int(manifest.get("frames", 0)),
            "missing_frames": int(manifest.get("missing_frames", 0)),
            "gap_count": int(manifest.get("gap_count", 0)),
            "elapsed_s": float(manifest.get("elapsed_s", 0.0)),
            "max_skew_ms": float(manifest.get("max_skew_ms", 0.0)),
            "review_reason": manifest.get("review_reason", ""),
            "error": manifest.get("error", ""),
            "export_error": manifest.get("export_error", manifest.get("error", "") if manifest.get("export_state") == "failed" else ""),
            "bytes_written": int(manifest.get("bytes_written", 0)),
            "root": manifest.get("root", ""),
            "export_result": manifest.get("export_result"),
        }

    def _refresh_segments_unlocked(self) -> None:
        if self._exporter is None:
            return
        items = [self._segments_by_id[sid] for sid in self._segment_order if sid in self._segments_by_id]
        saving = sum(1 for row in items if row["status"] == "saving")
        sealed = sum(
            1
            for row in items
            if row["session_id"] == self._active_session_id
            and row["status"] in ("committed", "partial")
            and int(row.get("frames", 0)) > 0
        )
        pending_export = sum(
            1
            for row in items
            if row["status"] == "committed"
            and row["trainable"]
            and row["export_state"] in ("pending", "failed")
        )
        self.status["segments"] = list(reversed(items))[:MAX_SEGMENT_HISTORY]
        self.status["saving_segments"] = saving
        self.status["sealed_count"] = sealed
        self.status["pending_export_count"] = pending_export
        self.status["total_segments_count"] = len(items)
        self.status["exporting"] = self._exporter.is_busy()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            self._refresh_segments_unlocked()
            out = self.status.copy()
            out["fast_mode"] = self.fast_mode
            if self.fast_mode:
                out["queue_capacity"] = 0
                if self._demo_started is not None:
                    out["elapsed_s"] = time.perf_counter() - self._demo_started
            out["segments"] = [dict(row) for row in self.status["segments"]]
            out["diagnostics"] = dict(self.status["diagnostics"])
            out["camera_health"] = {k: dict(v) for k, v in self.status["camera_health"].items()}
            return out

    def update(self, **changes: Any) -> None:
        with self.lock:
            self.status.update(changes)
            self._refresh_segments_unlocked()

    def is_following_busy(self) -> bool:
        with self.lock:
            return self.status["phase"] in FOLLOW_BUSY

    def list_recordings(self) -> list[dict[str, Any]]:
        if self.fast_mode:
            return []
        return recover_recordings(self.recordings_dir, base_dir=self.base_dir)

    def _resolve_shape_and_repo(self, req: PickStart) -> tuple[tuple[int, int, int], str, dict[str, Any]]:
        """Keep existing 640x480 datasets appendable while defaulting new datasets to 320x240."""
        existing_shape = dataset_shape(req.repo_id, base_dir=self.base_dir)
        requested_shape = tuple(req.record_shape) if req.record_shape is not None else None
        if requested_shape is not None and requested_shape not in ALLOWED_SHAPES:
            raise ValueError("录制分辨率仅支持 320×240 或 640×480")

        if existing_shape is not None:
            if requested_shape is not None and requested_shape != existing_shape:
                suggested = suggest_repo_id(req.repo_id, requested_shape, base_dir=self.base_dir)
                raise ValueError(
                    f"已有数据集 {req.repo_id} 为 {existing_shape[1]}×{existing_shape[0]}，"
                    f"请更换为建议 ID（如 {suggested}）或按原分辨率追加"
                )
            # Default: keep existing 640x480 datasets readable/appendable at their native shape,
            # while suggesting a distinct 320x240 ID if user wants low-res competition mode.
            target_shape = existing_shape
            suggested = (
                suggest_repo_id(req.repo_id, RECORD_SHAPE, base_dir=self.base_dir)
                if existing_shape != RECORD_SHAPE
                else ""
            )
            info = inspect_dataset(req.repo_id, req.task, req.fps, base_dir=self.base_dir, shape=target_shape)
            return target_shape, suggested, info

        target_shape = requested_shape or RECORD_SHAPE
        info = inspect_dataset(req.repo_id, req.task, req.fps, base_dir=self.base_dir, shape=target_shape)
        return target_shape, "", info

    def start(self, req: PickStart | FastPickStart) -> dict[str, Any]:
        if req.fast_mode != self.fast_mode:
            raise RuntimeError("示教模式已变化，请刷新页面并核对是否保存数据")
        if not req.confirmed:
            raise ValueError("请确认示教动作")
        if isinstance(req, PickStart) and req.fps not in FPS_CHOICES:
            raise ValueError("请确认示教动作并选择支持的采集频率")
        with self.lock:
            if self.status["phase"] in FOLLOW_BUSY:
                raise RuntimeError("当前示教正在运行，请先结束本次跟随")
            if isinstance(req, FastPickStart):
                return self._start_demo(req)
            indices: tuple[int, int] | None = None
            if req.follow_only:
                # R5d / R8: Follow-only bypasses both camera config and training dataset integrity checks.
                target_shape = RECORD_SHAPE
                suggested = ""
                ds_info = {"root": "", "episodes": 0, "total_frames": 0}
            else:
                target_shape, suggested, ds_info = self._resolve_shape_and_repo(req)
                hw = self.hardware()
                if not all(str(v).isdigit() for v in (hw.front_cam, hw.wrist_cam)):
                    raise ValueError("请先设置全局和夹爪摄像头，或选择「仅跟随」模式")
                indices = int(hw.front_cam), int(hw.wrist_cam)
                if indices[0] == indices[1]:
                    raise ValueError("全局摄像头和夹爪摄像头不能使用同一设备")

            session_id = uuid4().hex
            seg_id = uuid4().hex
            cancel = threading.Event()
            self.cancel = cancel
            self._active_session_id = session_id
            self._active_segment_id = seg_id
            self._active_segment_index = 1
            self._active_page_id = req.page_id
            self._active_fw_session = req.session
            self._active_save_on_stop = False
            self._has_cut = False
            self._stop_reason = "none"
            self._last_seq = 0
            self._last_seq_time = 0.0
            self._dropped_samples = 0
            self._request_ids.clear()
            self._request_id_order.clear()

            self.bus.launch_pick(
                req.session,
                req.page_id,
                req.pulse_token,
                cancel,
                lambda: self._record(req, session_id, seg_id, indices, target_shape, ds_info),
            )
            self.status = {
                **_idle(),
                "phase": "preparing",
                "follow_state": "preparing",
                "record_state": "follow_only" if req.follow_only else "idle",
                "follow_only": req.follow_only,
                "recording_id": session_id,
                "segment_id": seg_id,
                "segment_index": 1,
                "repo_id": req.repo_id,
                "suggested_repo_id": suggested,
                "task": req.task,
                "fps": req.fps,
                "record_shape": list(target_shape),
                "message": "正在核对主臂并准备仅跟随" if req.follow_only else "检查存储目录与双路画面",
                "existing_episodes": int(ds_info.get("episodes", 0)),
                "session_exported_episodes": 0,
                "export_receipt": None,
                **ds_info,
            }
            self._refresh_segments_unlocked()
            return self.snapshot()

    def _start_demo(self, req: FastPickStart) -> dict[str, Any]:
        """Called under self.lock. Only the control worker owns this session."""
        cancel = threading.Event()
        session_id = uuid4().hex
        self.bus.launch_pick(
            req.session, req.page_id, req.pulse_token, cancel, lambda: self._run_demo(cancel)
        )
        self.cancel = cancel
        self._active_session_id = session_id
        self._stop_reason = "none"
        self.status = {
            **_idle(),
            "phase": "preparing",
            "follow_state": "preparing",
            "follow_only": True,
            "record_state": "follow_only",
            "recording_id": session_id,
            "message": "正在核对主臂并对齐",
        }
        return self.snapshot()

    def _run_demo(self, cancel: threading.Event) -> None:
        def ready() -> None:
            with self.lock:
                if cancel.is_set() or self.cancel is not cancel:
                    return
                self._demo_started = time.perf_counter()
                self.status.update(phase="recording", follow_state="following", message="主从跟随采集中")

        # Synchronize with launch and allow an immediate stop to cancel before alignment.
        with self.lock:
            run = self.cancel is cancel and not cancel.is_set()
        failure: Exception | None = None
        cancelled_while_preparing = False
        try:
            if run:
                self.bus.follow_pick(cancel, ready, None)
        except Exception as exc:
            # Feedback faults also set cancel during alignment. Keep the original
            # error until we can distinguish a valid user stop from lost control.
            failure = exc
            cancelled_while_preparing = cancel.is_set() and self._demo_started is None

        # Invalidate old preview subscriptions before a new session can enter.
        # Camera cleanup only signals cancellation. Never join a USB reader here.
        try:
            self.pool.stop_fast()
        except Exception as exc:
            self.bus._emit_log(f"预览清理告警 · {exc}", "warn")
        with self.lock:
            if self.cancel is not cancel:
                return
            if self._demo_started is not None:
                self.status["elapsed_s"] = time.perf_counter() - self._demo_started
                self._demo_started = None
            if self._stop_reason == "shutdown":
                message = "工控台正在关闭，示教已结束"
            elif (
                (failure is None or cancelled_while_preparing)
                and cancel.is_set()
                and self._stop_reason == "user_discard"
                and self.bus.pick_valid(cancel)
            ):
                message = "示教已结束"
            else:
                self._failure(failure or RuntimeError("急停、失联或控制中断，示教已停止"))
                return
            self.status.update(phase="discarded", follow_state="stopped", record_state="stopped", message=message)

    def segment(self, req: PickSegment) -> dict[str, Any]:
        """Cut and seal the current segment without stopping following or re-aligning."""
        if self.fast_mode:
            raise RuntimeError("当前示教会话不支持后台分段写入")
        with self.lock:
            if req.recording_id != self._active_session_id:
                raise RuntimeError("本次示教已结束，不能切分其他会话")
            if req.request_id in self._request_ids:
                # Idempotent replay on double-click or network retry: never cut twice.
                return self.snapshot()
            if self.status["follow_state"] != "following" or self.status["phase"] != "recording":
                raise RuntimeError("当前尚未处于录制跟随状态，无法保存本段")
            if req.page_id != self._active_page_id or req.session != self._active_fw_session:
                raise RuntimeError("控制会话或操作页面已变化，请重新确认")
            if req.segment_id != self._active_segment_id:
                raise RuntimeError("该段已提交保存，不能重复切分下一段")
            if self.status["follow_only"] or self._cmd_queue is None:
                raise RuntimeError("当前为仅跟随模式，未写入本地记录")

            old_id = self._active_segment_id
            old_index = self._active_segment_index
            new_id = uuid4().hex
            new_index = old_index + 1
            cutoff_seq = self._last_seq
            cutoff_time = self._last_seq_time or time.perf_counter()

            # Register the sealing segment immediately so UI displays saving progress right away.
            placeholder = {
                "session_id": self._active_session_id,
                "segment_id": old_id,
                "segment_index": old_index,
                "request_id": req.request_id,
                "repo_id": self.status["repo_id"],
                "task": self.status["task"],
                "fps": self.status["fps"],
                "record_shape": list(self.status["record_shape"]),
                "status": "saving",
                "trainable": False,
                "export_state": "pending",
                "frames": self.status["frames"],
                "missing_frames": self.status["missing_frames"],
                "gap_count": self.status["gaps"],
                "elapsed_s": self.status["elapsed_s"],
                "max_skew_ms": self.status["max_skew_ms"],
                "review_reason": "",
                "error": "",
                "root": str(self.recordings_dir / self._active_session_id / old_id),
                "export_result": None,
            }
            self._segments_by_id[old_id] = placeholder
            self._segment_order.append(old_id)
            self._record_request_id_unlocked(req.request_id, placeholder)

            self._has_cut = True
            self._active_segment_id = new_id
            self._active_segment_index = new_index
            self.status.update(
                segment_id=new_id,
                segment_index=new_index,
                frames=0,
                elapsed_s=0.0,
                actual_fps=0.0,
                max_skew_ms=0.0,
                gaps=0,
                missing_frames=0,
                gap_camera="",
                gap_reason="",
                message=f"第 {old_index} 段正在保存 · 已自动开始第 {new_index} 段",
            )
            self._cmd_queue.put(
                BoundaryCommand(
                    kind="cut",
                    cutoff_seq=cutoff_seq,
                    cutoff_time=cutoff_time,
                    old_segment_id=old_id,
                    new_segment_id=new_id,
                    new_segment_index=new_index,
                    request_id=req.request_id,
                )
            )
            self._refresh_segments_unlocked()
            return self.snapshot()

    def stop(self, req: PickStop) -> dict[str, Any]:
        """Explicitly stop following; validate session and active segment atomically before cancelling."""
        if self.fast_mode and req.save:
            raise RuntimeError("当前示教会话请使用结束跟随")
        with self.lock:
            if req.recording_id != self._active_session_id:
                raise RuntimeError("本次示教已结束，不能停止其他回合")
            if self.status["phase"] not in ("preparing", "recording"):
                raise RuntimeError("当前没有可以结束的示教")
            # R1: A late stop/discard carrying an older segment_id (or missing segment_id after a cut)
            # MUST be rejected without disturbing the active follow session or newer segment!
            if req.segment_id is not None and req.segment_id != self._active_segment_id:
                raise RuntimeError("该段已提交或已切入新段，不能用旧段请求停止当前示教")
            if req.segment_id is None and self._has_cut:
                raise RuntimeError("当前会话已切段，请携带活动段编号再结束示教")
            if req.save and self.status["phase"] != "recording":
                raise RuntimeError("尚未开始录制，只能取消准备")
            self._stop_reason = "user_save" if req.save else "user_discard"
            self._active_save_on_stop = req.save
            self.cancel.set()
            self.update(
                phase="stopping",
                follow_state="stopping",
                message="正在结束跟随" if self.fast_mode else (
                    "正在结束跟随并保存当前段" if req.save else "正在结束跟随并舍弃当前段"
                ),
            )
            return self.snapshot()

    def export_segments(self, req: PickExport | None = None) -> dict[str, Any]:
        """Trigger or retry deferred LeRobot v3 export across ALL sealed trainable segments on disk."""
        if self._exporter is None:
            raise RuntimeError("当前会话暂无待导出训练文件")
        with self.lock:
            if self.status["phase"] in FOLLOW_BUSY:
                raise RuntimeError("跟随中暂不执行训练集导出，请在结束跟随后再导出")
            target_id = req.segment_id if req else None
            targets: list[Path] = []
            for sid in list(self._segment_order):
                row = self._segments_by_id.get(sid)
                if not row:
                    continue
                if target_id and sid != target_id:
                    continue
                if row["status"] == "committed" and row["trainable"] and row["export_state"] in ("pending", "failed"):
                    seg_path = Path(row["root"])
                    if (seg_path / "manifest.json").is_file():
                        targets.append(seg_path)
            if target_id and not targets:
                raise RuntimeError("该示教段不存在、尚在保存、不可训练或已完成导出")
        for seg_path in targets:
            self._exporter.submit(seg_path)
        return self.snapshot()

    def stop_for_shutdown(self) -> None:
        with self.lock:
            # R3: Never let gateway shutdown masquerade as an explicit user discard that deletes chunks!
            if self._stop_reason == "none":
                self._stop_reason = "shutdown"
            self.cancel.set()

    def shutdown(self, timeout: float = 5.0) -> None:
        """Stop following first, then flush pending segment seals & exports within timeout."""
        self.stop_for_shutdown()
        deadline = time.monotonic() + max(0.2, timeout)
        cap_thread = self._capture_thread
        if cap_thread is not None and cap_thread.is_alive():
            cap_thread.join(timeout=max(0.1, deadline - time.monotonic()))
        with self.lock:
            futures = list(self._seal_futures)
        for fut in futures:
            rem = max(0.05, deadline - time.monotonic())
            try:
                fut.result(timeout=rem)
            except Exception:
                pass
        if self._exporter is not None:
            self._exporter.close(timeout=max(0.2, deadline - time.monotonic()))
        if self._sealer is not None:
            self._sealer.shutdown(wait=False)

    def _failure(self, exc: Exception, *, can_follow_only: bool = False) -> None:
        detail = exc.detail if isinstance(exc, HTTPException) else str(exc) or type(exc).__name__
        self.bus._emit_log(f"抓取示教未完成 · {detail}", "err")
        self.update(
            phase="error",
            follow_state="error",
            record_state="stopped",
            can_follow_only=can_follow_only,
            error=detail,
            message=detail,
        )

    def _precheck_camera(
        self, cap: Capture, label: str, cancel: threading.Event, target_fps: int = 0
    ) -> None:
        """Open both cameras first, then measure fresh frames while both share the USB bus."""
        stamp = time.perf_counter()
        start = stamp
        # Allow normal jitter and sub-target cameras, but refuse a severely
        # starved source before releasing the leader or aligning the follower.
        intervals = 5 if target_fps else 0
        for step in range(intervals + 1):
            if cancel.is_set() or not self.bus.pick_valid(cancel):
                return
            try:
                previous = stamp
                stamp, img = cap.next_frame(previous, cancel=cancel)
            except HTTPException as exc:
                raise RuntimeError(f"{label}未就绪 · {exc.detail}") from exc
            if img.shape != SOURCE_SHAPE or img.dtype != np.uint8:
                raise RuntimeError(f"{label}需要 640×480 彩色图像")
            if stamp <= previous:
                raise RuntimeError(f"{label}未收到新帧")
            if step == 0:
                start = stamp
            elif stamp - start > intervals / (0.6 * target_fps):
                raise RuntimeError(
                    f"{label}实测仅 {step / (stamp - start):.1f} Hz，目标 {target_fps} Hz。"
                    "请检查双路预览，尝试将两台相机分接到不同 USB 控制器后重试"
                )

    def _new_writer(
        self, req: PickStart, session_id: str, seg_id: str, seg_index: int, target_shape: tuple[int, int, int]
    ) -> SegmentWriter:
        return SegmentWriter(
            self.recordings_dir / session_id / seg_id,
            session_id=session_id,
            segment_id=seg_id,
            segment_index=seg_index,
            repo_id=req.repo_id,
            task=req.task,
            fps=req.fps,
            record_shape=target_shape,
            source_shape=SOURCE_SHAPE,
            min_free_bytes=self.min_free_bytes,
        )

    def _submit_seal(
        self,
        writer: SegmentWriter,
        *,
        status: str,
        request_id: str,
        elapsed_s: float,
        extra_error: str,
        trigger_export: bool,
        session_id: str,
        is_final_stop: bool,
        release_gate: threading.Event | None = None,
        cutoff_seq: int | None = None,
    ) -> None:
        def _do_seal() -> dict[str, Any]:
            manifest = writer.seal(
                status=status,
                request_id=request_id,
                elapsed_s=elapsed_s,
                extra_error=extra_error,
                cutoff_seq=cutoff_seq,
            )
            if release_gate is not None:
                release_gate.wait(timeout=1.5)
            self._on_segment_sealed(
                manifest,
                session_id=session_id,
                trigger_export=trigger_export,
                is_final_stop=is_final_stop,
            )
            return manifest

        assert self._sealer is not None
        fut = self._sealer.submit(_do_seal)
        with self.lock:
            self._seal_futures.append(fut)
            while len(self._seal_futures) > 64:
                self._seal_futures.popleft()

    def _on_segment_sealed(
        self,
        manifest: dict[str, Any],
        *,
        session_id: str,
        trigger_export: bool,
        is_final_stop: bool,
    ) -> None:
        sid = manifest["segment_id"]
        idx = manifest["segment_index"]
        summary = self._segment_summary(manifest)
        seg_status = manifest["status"]
        should_export = bool(trigger_export and manifest.get("trainable") and seg_status == "committed")

        with self.lock:
            self._segments_by_id[sid] = summary
            if sid not in self._segment_order:
                self._segment_order.append(sid)
            if manifest.get("request_id"):
                self._record_request_id_unlocked(manifest["request_id"], summary)
            # A late callback from an older session or older segment must NEVER overwrite
            # an active newer follow session or active segment's phase.
            same_session = self._active_session_id == session_id
            still_following = self.status["follow_state"] == "following"
            if same_session and not still_following and is_final_stop:
                # Sealing may account for trailing losses or roll back an uncommitted chunk.
                elapsed = summary["elapsed_s"]
                self.status.update(
                    gaps=summary["gap_count"],
                    missing_frames=summary["missing_frames"],
                    elapsed_s=elapsed,
                    frames=summary["frames"],
                    actual_fps=round(summary["frames"] / max(elapsed, 1.0 / summary["fps"]), 1),
                    max_skew_ms=summary["max_skew_ms"],
                )
                if seg_status == "failed":
                    self.status.update(
                        phase="error",
                        record_state="storage_error",
                        storage_ok=False,
                        storage_error=manifest.get("error", "保存失败"),
                        error=manifest.get("error", "保存失败"),
                        message=f"保存失败 · {manifest.get('error', '')}",
                    )
                elif should_export:
                    self.status.update(
                        phase="saving",
                        record_state="stopped",
                        frames=manifest["frames"],
                        max_skew_ms=manifest["max_skew_ms"],
                        message=f"第 {idx} 段已本地封存（{manifest['frames']} 帧），正在后台导出至 LeRobot",
                    )
                elif seg_status == "partial":
                    msg = f"部分已保存 · 缺失 {manifest['missing_frames']} 组（本地已保留，需复核，未加入训练集）"
                    self.status.update(
                        phase="saved",
                        record_state="stopped",
                        frames=manifest["frames"],
                        max_skew_ms=manifest["max_skew_ms"],
                        message=msg,
                        error="",
                    )
                elif seg_status == "interrupted":
                    self.status.update(
                        phase="error",
                        record_state="stopped",
                        frames=manifest["frames"],
                        message=manifest.get("review_reason") or "已存为中断草稿",
                    )
                elif not manifest.get("trainable"):
                    # Empty (0 frames) or short (<1s) segment: keep local record, do not enter training dataset.
                    sealed_before = sum(
                        1
                        for row in self._segments_by_id.values()
                        if row["session_id"] == session_id
                        and row["segment_id"] != sid
                        and row["status"] in ("committed", "partial")
                        and int(row.get("frames", 0)) > 0
                    )
                    if sealed_before > 0:
                        self.status.update(
                            phase="saved",
                            record_state="stopped",
                            frames=manifest["frames"],
                            message=(
                                f"已结束示教（本段 {manifest['frames']} 帧未达训练要求；前 {sealed_before} 段已本地保存，待导出）"
                            ),
                        )
                    else:
                        msg = manifest.get("review_reason") or "本次示教不足一秒，已保留本地记录，未加入训练集"
                        self.status.update(
                            phase="error",
                            record_state="stopped",
                            frames=manifest["frames"],
                            error=msg,
                            message=msg,
                        )
                else:
                    self.status.update(
                        phase="saved",
                        record_state="stopped",
                        frames=manifest["frames"],
                        max_skew_ms=manifest["max_skew_ms"],
                        message=f"第 {idx} 段已本地保存（{manifest['frames']} 帧），待导出至训练集",
                    )
            elif same_session and still_following:
                if seg_status == "committed":
                    note = (
                        f"第 {idx} 段已本地保存（{manifest['frames']} 帧）"
                        if manifest.get("trainable")
                        else f"第 {idx} 段已本地保存（{manifest['frames']} 帧，需复核）"
                    )
                elif seg_status == "empty":
                    note = f"第 {idx} 段无有效采样（0 帧，未计入已保存）"
                elif seg_status == "partial":
                    note = f"第 {idx} 段部分已保存 · 缺失 {manifest['missing_frames']} 组"
                else:
                    note = f"第 {idx} 段保存失败 · {manifest.get('error', '')}"
                self.status["message"] = note
            self._refresh_segments_unlocked()

        level = "ok" if seg_status == "committed" else ("warn" if seg_status in ("partial", "empty") else "err")
        self.bus._emit_log(
            f"抓取示教 · 第 {idx} 段 [{seg_status}] {manifest['frames']} 帧 · {manifest.get('root', '')}",
            level,
        )
        if should_export:
            assert self._exporter is not None
            self._exporter.submit(Path(manifest["root"]))

    def _on_export_update(self, manifest: dict[str, Any]) -> None:
        sid = manifest.get("segment_id", "")
        summary = self._segment_summary(manifest)
        exp_state = manifest.get("export_state")
        exp_result = manifest.get("export_result")
        with self.lock:
            if sid:
                self._segments_by_id[sid] = summary
                if sid not in self._segment_order:
                    self._segment_order.append(sid)
            same_session = self._active_session_id == manifest.get("session_id")
            still_following = self.status["follow_state"] == "following"
            if exp_state == "exported" and isinstance(exp_result, dict):
                if not still_following:
                    receipt = {
                        "repo_id": manifest.get("repo_id", self.status.get("repo_id", "")),
                        "task": manifest.get("task", self.status.get("task", "")),
                        "fps": int(manifest.get("fps", self.status.get("fps", 10))),
                        "record_shape": manifest.get("record_shape", list(RECORD_SHAPE)),
                        "segment_id": sid,
                        "root": exp_result["root"],
                        "episodes": int(exp_result["episodes"]),
                        "total_frames": int(exp_result["total_frames"]),
                    }
                    if same_session:
                        self.status["session_exported_episodes"] = int(self.status.get("session_exported_episodes", 0)) + 1
                    msg = f"已加入训练集 · 第 {exp_result['episodes']} 条示教（共 {manifest.get('frames', 0)} 帧）"
                    self.status.update(
                        phase="saved",
                        message=msg,
                        error="",
                        episodes=exp_result["episodes"],
                        total_frames=exp_result["total_frames"],
                        root=exp_result["root"],
                        export_receipt=receipt,
                    )
            elif exp_state == "failed":
                if not still_following:
                    msg = f"本地采集记录已保留，但训练导出失败（可重试）：{manifest.get('error', '')}"
                    if self.status["phase"] == "saving":
                        self.status.update(phase="saved", message=msg, error=manifest.get("error", ""))
                    elif same_session:
                        self.status.update(message=msg, error=manifest.get("error", ""))
            self._refresh_segments_unlocked()
        if exp_state == "exported" and isinstance(exp_result, dict):
            self.bus._emit_log(
                f"第 {exp_result['episodes']} 条示教已导出至 {exp_result['root']}（共 {manifest['frames']} 帧）",
                "ok",
            )
        elif exp_state == "failed":
            self.bus._emit_log(f"LeRobot 导出失败（本地记录已保留）：{manifest.get('error', '')}", "warn")

    def _capture_loop(
        self,
        req: PickStart,
        session_id: str,
        initial_seg_id: str,
        target_shape: tuple[int, int, int],
        sampler: CausalSampler,
        sample_q: queue.Queue[ControlRecord],
        cmd_q: queue.Queue[BoundaryCommand],
        stop_flag: threading.Event,
        cameras_released: threading.Event,
    ) -> None:
        """Background consumer: pairs frames, streams chunks, processes lossless segment boundaries."""
        cur_seg_id = initial_seg_id
        cur_seg_index = 1
        writer: SegmentWriter | None = (
            None if req.follow_only else self._new_writer(req, session_id, cur_seg_id, cur_seg_index, target_shape)
        )
        sampler.reset_for_next_segment(writer)
        pending_overflow = 0
        last_ui_push = 0.0
        buffered: deque[ControlRecord] = deque()

        def next_record(timeout: float) -> ControlRecord | None:
            if buffered:
                return buffered.popleft()
            try:
                return sample_q.get(timeout=timeout)
            except queue.Empty:
                return None

        last_sampler_err_log = 0.0

        def observe_safe(rec: ControlRecord) -> float:
            nonlocal last_sampler_err_log
            if writer is not None and writer.degraded_storage:
                writer.try_recover_storage(rec.seq)
            try:
                return sampler.observe(rec)
            except Exception as exc:
                sampler.diag["sampler_error"] = sampler.diag.get("sampler_error", 0) + 1
                sampler.gap_camera, sampler.gap_reason = "sampler", "sampler_error"
                if writer is not None:
                    writer.record_gap(
                        {
                            "event": "sampler_error",
                            "start_seq": rec.seq,
                            "end_seq": rec.seq,
                            "start_time": round(rec.state_time, 4),
                            "end_time": round(rec.action_time, 4),
                            "camera": "sampler",
                            "reason": str(exc) or type(exc).__name__,
                            "missing_slots": 1,
                        }
                    )
                now_log = time.perf_counter()
                if now_log - last_sampler_err_log >= 2.0:
                    last_sampler_err_log = now_log
                    self.bus._emit_log(f"后台采样异常（跟随继续，已标记缺口）：{exc}", "warn")
                if sampler.started == 0.0:
                    sampler.started = rec.state_time
                sampler.last_state_time = max(sampler.last_state_time, rec.state_time)
                return max(0.0, rec.state_time - sampler.started)

        def drain_up_to(cutoff_seq: int) -> None:
            # Drain all currently queued samples up to cutoff_seq into the outgoing segment.
            while True:
                if buffered:
                    rec = buffered[0]
                    if rec.seq <= cutoff_seq:
                        buffered.popleft()
                        observe_safe(rec)
                        continue
                    break
                try:
                    rec = sample_q.get_nowait()
                except queue.Empty:
                    break
                if rec.seq <= cutoff_seq:
                    observe_safe(rec)
                else:
                    buffered.append(rec)
                    break

        def publish_live(elapsed: float, force: bool = False) -> None:
            nonlocal last_ui_push
            now = time.perf_counter()
            if not force and now - last_ui_push < 0.08:
                return
            last_ui_push = now
            rate = sampler.frames / max(elapsed, sampler.period) if sampler.frames else 0.0
            metrics = sampler.live_metrics()
            storage_ok = not (writer is not None and writer.degraded_storage)
            storage_err = writer.storage_error if writer is not None else ""
            if req.follow_only:
                rec_state = "follow_only"
            elif not storage_ok:
                rec_state = "storage_error"
            elif (
                metrics["gaps"] > 0 or metrics["missing_frames"] > 0
                or not sampler.camera_health["front"]["ok"]
                or not sampler.camera_health["wrist"]["ok"]
            ):
                rec_state = "degraded"
            else:
                rec_state = "recording"
            with self.lock:
                if self._active_session_id != session_id or self._active_segment_id != cur_seg_id:
                    return
                self.status.update(
                    record_state=rec_state,
                    frames=sampler.frames,
                    actual_fps=round(rate, 1),
                    elapsed_s=round(elapsed, 2),
                    max_skew_ms=round(sampler.skew * 1000.0, 1),
                    dropped_samples=self._dropped_samples,
                    queue_depth=sample_q.qsize() + len(buffered),
                    storage_ok=storage_ok,
                    storage_error=storage_err,
                    diagnostics=dict(sampler.diag),
                    **metrics,
                )

        pending_cmds: deque[BoundaryCommand] = deque()

        def pull_cmds() -> None:
            while True:
                try:
                    pending_cmds.append(cmd_q.get_nowait())
                except queue.Empty:
                    return

        def execute_cmd(cmd: BoundaryCommand) -> bool:
            nonlocal cur_seg_id, cur_seg_index, writer
            if cmd.kind == "cut":
                drain_up_to(cmd.cutoff_seq)
                elapsed = sampler.finalize_segment(cmd.cutoff_time, max_seq=cmd.cutoff_seq)
                outgoing = writer
                cur_seg_id = cmd.new_segment_id
                cur_seg_index = cmd.new_segment_index
                writer = self._new_writer(req, session_id, cur_seg_id, cur_seg_index, target_shape)
                sampler.reset_for_next_segment(writer)
                if outgoing is not None:
                    self._submit_seal(
                        outgoing,
                        status="committed",
                        request_id=cmd.request_id,
                        elapsed_s=elapsed,
                        extra_error="",
                        trigger_export=False,  # Deferred until after following ends!
                        session_id=session_id,
                        is_final_stop=False,
                        cutoff_seq=cmd.cutoff_seq,
                    )
                publish_live(0.0, force=True)
                return False

            if cmd.kind == "stop_save":
                drain_up_to(cmd.cutoff_seq)
                elapsed = sampler.finalize_segment(cmd.cutoff_time, max_seq=cmd.cutoff_seq)
                publish_live(elapsed, force=True)
                if writer is not None:
                    self._submit_seal(
                        writer,
                        status="committed",
                        request_id="",
                        elapsed_s=elapsed,
                        extra_error="",
                        # Single-shot run exports automatically after follow ends; multi-segment
                        # competition runs seal fast locally and keep chronological order for export.
                        trigger_export=(cur_seg_index == 1),
                        session_id=session_id,
                        is_final_stop=True,
                        release_gate=cameras_released,
                        cutoff_seq=cmd.cutoff_seq,
                    )
                    writer = None
                else:
                    cameras_released.wait(timeout=1.5)
                    self.update(
                        phase="discarded",
                        follow_state="stopped",
                        record_state="stopped",
                        message="已结束仅跟随模式",
                    )
                return True

            if cmd.kind == "stop_discard":
                if writer is not None:
                    writer.discard()
                    writer = None
                return True

            if cmd.kind == "abort":
                drain_up_to(cmd.cutoff_seq)
                elapsed = sampler.finalize_segment(cmd.cutoff_time, max_seq=cmd.cutoff_seq)
                publish_live(elapsed, force=True)
                if writer is not None:
                    if writer.pair_count > 0 or writer.degraded_count > 0 or writer.chunks_committed:
                        self._submit_seal(
                            writer,
                            status="interrupted",
                            request_id="",
                            elapsed_s=elapsed,
                            extra_error=cmd.reason,
                            trigger_export=False,
                            session_id=session_id,
                            is_final_stop=True,
                            release_gate=cameras_released,
                            cutoff_seq=cmd.cutoff_seq,
                        )
                    else:
                        writer.discard()
                    writer = None
                return True
            return False

        while True:
            # 1. Process any already-queued lossless boundary commands before consuming further records.
            pull_cmds()
            while pending_cmds:
                if execute_cmd(pending_cmds.popleft()):
                    return

            # 2. Consume next control record (short timeout so commands stay responsive).
            rec = next_record(0.02)
            if rec is None:
                pull_cmds()
                if pending_cmds:
                    continue
                if stop_flag.is_set() and cmd_q.empty():
                    if writer is not None:
                        writer.discard()
                    return
                continue

            # R2: Re-check boundary commands AFTER waking from next_record(). If a cut/stop arrived
            # while waiting and rec.seq > cmd.cutoff_seq, put rec back for the NEXT segment!
            pull_cmds()
            if pending_cmds:
                head = pending_cmds[0]
                if head.kind == "stop_discard" or rec.seq > head.cutoff_seq:
                    buffered.appendleft(rec)
                    continue

            # Record any overflow that happened since last check.
            with self.lock:
                dropped_now = self._dropped_samples
            if dropped_now > pending_overflow:
                delta = dropped_now - pending_overflow
                pending_overflow = dropped_now
                sampler.note_queue_overflow(delta, rec.seq, rec.state_time)

            elapsed = observe_safe(rec)
            publish_live(elapsed)

    def _record(
        self,
        req: PickStart,
        session_id: str,
        initial_seg_id: str,
        indices: tuple[int, int] | None,
        target_shape: tuple[int, int, int],
        ds_info: dict[str, Any],
    ) -> None:
        with self.lock:
            cancel = self.cancel
        sample_q: queue.Queue[ControlRecord] = queue.Queue(maxsize=SAMPLE_QUEUE_MAX)
        cmd_q: queue.Queue[BoundaryCommand] = queue.Queue()
        stop_flag = threading.Event()
        cameras_released = threading.Event()
        with self.lock:
            self._sample_queue = sample_q
            self._cmd_queue = cmd_q

        capture_thread: threading.Thread | None = None
        control_error: Exception | None = None
        entered_follow = False
        try:
            with ExitStack() as stack:
                front: Capture | None = None
                wrist: Capture | None = None
                if not req.follow_only:
                    # Verify local storage directory writable & disk space before moving the arm.
                    try:
                        self.recordings_dir.mkdir(parents=True, exist_ok=True)
                        probe_free = shutil.disk_usage(self.recordings_dir).free
                        if self.min_free_bytes > 0 and probe_free < self.min_free_bytes:
                            raise RuntimeError(
                                f"本地磁盘剩余空间不足（{probe_free / (1024**2):.0f} MiB），"
                                "无法保证录制写入；可清理空间或显式选择「仅跟随」模式"
                            )
                    except Exception as exc:
                        self._failure(exc, can_follow_only=True)
                        return

                    # Acquire and verify cameras open BEFORE releasing leader torque or aligning.
                    assert indices is not None
                    try:
                        front, wrist = (stack.enter_context(self.pool.acquire(i)) for i in indices)
                        with ThreadPoolExecutor(max_workers=2) as probe:
                            for target in (0, req.fps):
                                checks = [
                                    probe.submit(self._precheck_camera, cap, label, cancel, target)
                                    for cap, label in ((front, "全局摄像头"), (wrist, "夹爪摄像头"))
                                ]
                                for check in checks:
                                    check.result()
                    except Exception as exc:
                        stack.close()
                        if cancel.is_set() and not self._active_save_on_stop and self.bus.pick_valid(cancel):
                            self.update(
                                phase="discarded",
                                follow_state="stopped",
                                record_state="stopped",
                                message="已取消抓取示教",
                            )
                            return
                        self._failure(
                            RuntimeError(f"{exc}；可检查摄像头后重试，或显式选择「仅跟随」模式"),
                            can_follow_only=True,
                        )
                        return

                if cancel.is_set() or not self.bus.pick_valid(cancel):
                    stack.close()
                    if cancel.is_set() and self.bus.pick_valid(cancel):
                        self.update(
                            phase="discarded",
                            follow_state="stopped",
                            record_state="stopped",
                            message="已取消抓取示教",
                        )
                    else:
                        self._failure(RuntimeError("控制状态已变化，已取消抓取示教"))
                    return

                sampler = CausalSampler(front, wrist, req.fps, None)

                def ready() -> None:
                    nonlocal capture_thread, entered_follow
                    if cancel.is_set():
                        return
                    entered_follow = True
                    sampler.ready_at = time.perf_counter()
                    capture_thread = threading.Thread(
                        target=self._capture_loop,
                        args=(
                            req, session_id, initial_seg_id, target_shape,
                            sampler, sample_q, cmd_q, stop_flag, cameras_released,
                        ),
                        name="pick-capture",
                        daemon=True,
                    )
                    with self.lock:
                        self._capture_thread = capture_thread
                        self.status.update(
                            phase="recording",
                            follow_state="following",
                            record_state="follow_only" if req.follow_only else "recording",
                            message=(
                                "仅跟随中（未写入记录）"
                                if req.follow_only
                                else "正在跟随与录制（不限时，可随时点击「保存本段并继续」）"
                            ),
                        )
                        self._refresh_segments_unlocked()
                    capture_thread.start()
                    self.bus._emit_log(
                        f"抓取示教开始 · {req.repo_id} · {req.fps} Hz · "
                        f"{'仅跟随' if req.follow_only else f'{target_shape[1]}×{target_shape[0]}'}",
                        "ok",
                    )

                def emit_sample(
                    actual: list[int],
                    target: list[int],
                    measured: float,
                    sent: float,
                    seq: int = 0,
                    fw_session: int = 0,
                    gen: int = 0,
                ) -> tuple[int, float]:
                    # Strictly O(1) non-blocking enqueue on control thread. Never acquires camera/disk locks.
                    # R2: Enqueue rec BEFORE advancing _last_seq so cutoff_seq never leads queued samples.
                    rec = ControlRecord(
                        session=fw_session,
                        gen=gen,
                        seq=seq,
                        state=actual,
                        action=target,
                        state_time=measured,
                        action_time=sent,
                    )
                    try:
                        sample_q.put_nowait(rec)
                    except queue.Full:
                        # Prefer keeping newest samples when queue is full.
                        try:
                            sample_q.get_nowait()
                        except queue.Empty:
                            pass
                        try:
                            sample_q.put_nowait(rec)
                        except queue.Full:
                            pass
                        self._dropped_samples += 1
                    self._last_seq = seq
                    self._last_seq_time = sent
                    return self.status["frames"], self.status["actual_fps"]

                self.update(message="双路画面就绪，正在核对主臂并对齐" if not req.follow_only else "正在核对主臂并对齐")
                try:
                    self.bus.follow_pick(cancel, ready, emit_sample)
                except Exception as exc:
                    control_error = exc

                # Follow has exited! Distinguish explicit user save/discard, gateway shutdown, and control abort (R3).
                with self.lock:
                    cur_seg = self._active_segment_id
                    stop_reason = self._stop_reason
                is_user_stop = (
                    control_error is None
                    and self.bus.pick_valid(cancel)
                    and cancel.is_set()
                    and stop_reason in ("user_save", "user_discard")
                )
                is_shutdown = stop_reason == "shutdown"
                cutoff_seq = self._last_seq
                cutoff_time = self._last_seq_time or time.perf_counter()
                if entered_follow and capture_thread is not None:
                    if is_user_stop:
                        save_now = stop_reason == "user_save"
                        cmd_q.put(
                            BoundaryCommand(
                                kind="stop_save" if save_now else "stop_discard",
                                cutoff_seq=cutoff_seq,
                                cutoff_time=cutoff_time,
                                old_segment_id=cur_seg,
                            )
                        )
                        stop_flag.set()
                        # Wait briefly for normal user-requested save to drain in-memory queue
                        # before releasing cameras; never wait on E-stop/control abort.
                        capture_thread.join(timeout=0.5 if save_now else 0.15)
                    else:
                        if is_shutdown:
                            reason = "服务正在关闭，已将当前段已提交分片封存为中断草稿"
                        elif control_error is not None:
                            reason = str(control_error)
                        else:
                            reason = "急停、失联或控制中断，已将未封存段标记为中断草稿"
                        cmd_q.put(
                            BoundaryCommand(
                                kind="abort",
                                cutoff_seq=cutoff_seq,
                                cutoff_time=cutoff_time,
                                old_segment_id=cur_seg,
                                reason=reason,
                            )
                        )
                        stop_flag.set()
                        if is_shutdown:
                            capture_thread.join(timeout=0.5)

            # Outside ExitStack: cameras are released and motion slot is about to free!
            cameras_released.set()
            if control_error is not None:
                self._failure(control_error)
            elif is_shutdown:
                self.update(
                    phase="error",
                    follow_state="stopped",
                    record_state="stopped",
                    error="服务正在关闭，当前段已存为中断草稿",
                    message="服务正在关闭，当前段已存为中断草稿",
                )
            elif not self.bus.pick_valid(cancel) or not cancel.is_set():
                self._failure(RuntimeError("急停、失联或控制中断，未将本次未封存示教加入训练集"))
            elif not entered_follow:
                self.update(
                    phase="discarded",
                    follow_state="stopped",
                    record_state="stopped",
                    message="已取消抓取示教",
                )
            else:
                with self.lock:
                    if self._active_session_id == session_id:
                        self.status["follow_state"] = "stopped"
                        if self.status["phase"] == "stopping":
                            if stop_reason == "user_save":
                                self.status["phase"] = "saving"
                                self.status["message"] = "已结束跟随，正在完成当前段落盘校验"
                            elif stop_reason == "user_discard":
                                sealed = self.status["sealed_count"]
                                self.status["phase"] = "discarded"
                                self.status["record_state"] = "stopped"
                                self.status["message"] = (
                                    f"已舍弃当前段（此前已保存 {sealed} 段未受影响）"
                                    if sealed > 0
                                    else "已舍弃本次示教，原数据不变"
                                )
                        self._refresh_segments_unlocked()
        except Exception as exc:
            if cancel.is_set() and not self._active_save_on_stop and self.bus.pick_valid(cancel):
                self.update(
                    phase="discarded",
                    follow_state="stopped",
                    record_state="stopped",
                    message="已取消抓取示教",
                )
            else:
                self._failure(exc)
        finally:
            stop_flag.set()
            cameras_released.set()
            with self.lock:
                if self._active_session_id == session_id:
                    self._sample_queue = None
                    self._cmd_queue = None
                    if self.status["follow_state"] in ("preparing", "following", "stopping"):
                        self.status["follow_state"] = "stopped"
                    self._refresh_segments_unlocked()
