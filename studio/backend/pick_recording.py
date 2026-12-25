"""Fast rolling-chunk local storage, crash recovery and deferred LeRobot export.

During competition teleoperation, selected frames are resized off the control
thread (default 320x240) and streamed into 1.5s CRC-committed JPEG frame packs.
Sealing a segment only flushes the last short chunk, verifies readability and
atomically publishes manifest.json, keeping RAM bounded and sealing sub-second.
"""

from __future__ import annotations

import importlib.util
import json
import os
import queue
import shutil
import threading
import time
import zlib
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO, overload

import cv2
import numpy as np

from .pick_dataset import ALLOWED_SHAPES, RECORD_SHAPE, PickFrame, get_export_receipt, save_episode

SOURCE_SHAPE = (480, 640, 3)
CHUNK_SECONDS = 1.5
JPEG_QUALITY = 95
DEFAULT_MIN_FREE_BYTES = 256 * 1024 * 1024  # 256 MiB
RECORDINGS_DIR_NAME = ".nexarm_pick_recordings"


def recordings_root(base_dir: Path) -> Path:
    """Keep local competition recordings isolated from published LeRobot datasets."""
    return Path(base_dir).resolve() / RECORDINGS_DIR_NAME


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    try:
        with tmp.open("wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _check_free_space(directory: Path, min_free_bytes: int) -> None:
    if min_free_bytes <= 0:
        return
    probe = directory
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free < min_free_bytes:
        raise OSError(f"磁盘剩余空间不足（剩余 {free / (1024**2):.0f} MiB），已保护历史数据并停止写入")


def resize_bgr_for_record(frame: np.ndarray, record_shape: tuple[int, int, int]) -> np.ndarray:
    """Resize a shared BGR source frame without mutating it, preserving aspect ratio and colours."""
    h, w, c = record_shape
    if frame.shape == (h, w, c):
        return frame.copy()
    if frame.shape[2] != c or frame.dtype != np.uint8:
        raise ValueError(f"图像格式不正确: {frame.shape} {frame.dtype}")
    interp = cv2.INTER_AREA if frame.shape[0] > h or frame.shape[1] > w else cv2.INTER_LINEAR
    return cv2.resize(frame, (w, h), interpolation=interp)


def _encode_jpeg(bgr: np.ndarray, record_shape: tuple[int, int, int]) -> bytes:
    resized = resize_bgr_for_record(bgr, record_shape)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise OSError("JPEG 编码失败")
    return buf.tobytes()


def _decode_rgb(data: bytes, expected_shape: tuple[int, int, int]) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != expected_shape:
        raise ValueError(f"分片图像损坏或分辨率不符: {None if bgr is None else bgr.shape} != {expected_shape}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _chunk_paths(segment_dir: Path, chunk_index: int) -> tuple[Path, Path, Path]:
    stem = segment_dir / "chunks" / f"chunk-{chunk_index:06d}"
    return stem.with_suffix(".bin"), stem.with_suffix(".jsonl"), stem.with_suffix(".commit.json")


class SegmentWriter:
    """Stream one competition segment into short CRC-committed rolling chunks with O(1) RAM."""

    def __init__(
        self,
        segment_dir: Path,
        *,
        session_id: str,
        segment_id: str,
        segment_index: int,
        repo_id: str,
        task: str,
        fps: int,
        record_shape: tuple[int, int, int] = RECORD_SHAPE,
        source_shape: tuple[int, int, int] = SOURCE_SHAPE,
        min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
    ) -> None:
        if record_shape not in ALLOWED_SHAPES:
            raise ValueError(f"不支持的录制分辨率: {record_shape}")
        self.segment_dir = Path(segment_dir)
        self.session_id = session_id
        self.segment_id = segment_id
        self.segment_index = segment_index
        self.repo_id = repo_id
        self.task = task.strip()
        self.fps = int(fps)
        self.record_shape = tuple(int(v) for v in record_shape)
        self.source_shape = tuple(int(v) for v in source_shape)
        self.min_free_bytes = int(min_free_bytes)

        self.chunk_target_pairs = max(5, int(round(self.fps * CHUNK_SECONDS)))
        self.chunk_target_records = max(self.chunk_target_pairs * 2, 60)
        self.created_at = datetime.now().isoformat(timespec="milliseconds")

        self.chunks_committed: list[int] = []
        self.chunk_index = 0
        self._bin_file: BinaryIO | None = None
        self._jsonl_file: BinaryIO | None = None
        self._bin_crc = 0
        self._jsonl_crc = 0
        self._bin_size = 0
        self._jsonl_size = 0
        self._chunk_pairs = 0
        self._chunk_records = 0
        self._chunk_first_seq: int | None = None
        self._chunk_last_seq: int | None = None
        self._chunk_opened_at = 0.0

        self.pair_count = 0
        self.degraded_count = 0
        self.control_records = 0
        self._committed_pairs = 0
        self._committed_degraded = 0
        self._committed_control = 0
        self._committed_end_seq: int | None = None
        self._committed_last_time: float | None = None
        self._lost_on_fault_pairs = 0
        self._lost_on_fault_attempts = 0
        self._skipped_during_storage_fault = 0
        self._aborted_counter = 0
        self.missing_frames = 0
        self.gap_count = 0
        self.max_skew_ms = 0.0
        self.start_seq: int | None = None
        self.end_seq: int | None = None
        self.first_time: float | None = None
        self.last_time: float | None = None
        self.storage_error = ""
        self.degraded_storage = False
        self.storage_fault_at: float | None = None
        self.storage_fault_wall: str = ""
        self.storage_fault_seq: int | None = None
        self._last_space_probe = 0.0
        self.bytes_written = 0
        self._gaps_file: BinaryIO | None = None
        self._closed = False
        self._initialized = False

    def _ensure_open(self) -> None:
        if self._initialized:
            return
        _check_free_space(self.segment_dir, self.min_free_bytes)
        (self.segment_dir / "chunks").mkdir(parents=True, exist_ok=True)
        # Write an initial unsealed draft marker so crash recovery knows segment metadata.
        _atomic_write_json(
            self.segment_dir / "draft.json",
            {
                "format": 2,
                "session_id": self.session_id,
                "segment_id": self.segment_id,
                "segment_index": self.segment_index,
                "repo_id": self.repo_id,
                "task": self.task,
                "fps": self.fps,
                "source_shape": list(self.source_shape),
                "record_shape": list(self.record_shape),
                "created_at": self.created_at,
            },
        )
        self._gaps_file = (self.segment_dir / "gaps.jsonl").open("ab")
        self._initialized = True

    def _open_chunk(self) -> None:
        if self._bin_file is not None:
            return
        self._ensure_open()
        _check_free_space(self.segment_dir, self.min_free_bytes)
        bin_path, jsonl_path, _ = _chunk_paths(self.segment_dir, self.chunk_index)
        self._bin_file = bin_path.open("wb")
        self._jsonl_file = jsonl_path.open("wb")
        self._bin_crc = 0
        self._jsonl_crc = 0
        self._bin_size = 0
        self._jsonl_size = 0
        self._chunk_pairs = 0
        self._chunk_records = 0
        self._chunk_first_seq = None
        self._chunk_last_seq = None
        self._chunk_opened_at = time.perf_counter()

    def _write_bin(self, data: bytes) -> tuple[int, int]:
        assert self._bin_file is not None
        offset = self._bin_size
        written = self._bin_file.write(data)
        if written != len(data):
            raise OSError("媒体分片写入不完整")
        self._bin_crc = zlib.crc32(data, self._bin_crc)
        self._bin_size += written
        self.bytes_written += written
        return offset, written

    def _write_jsonl(self, record: dict[str, Any]) -> None:
        assert self._jsonl_file is not None
        line = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        written = self._jsonl_file.write(line)
        if written != len(line):
            raise OSError("索引分片写入不完整")
        self._jsonl_crc = zlib.crc32(line, self._jsonl_crc)
        self._jsonl_size += written
        self.bytes_written += written

    def _close_open_files(self) -> None:
        for handle_name in ("_bin_file", "_jsonl_file"):
            handle = getattr(self, handle_name)
            if handle is not None:
                try:
                    handle.close()
                except OSError:
                    pass
                setattr(self, handle_name, None)

    def commit_chunk(self) -> bool:
        """Flush, fsync and atomically commit the currently open chunk."""
        if self._bin_file is None or self._jsonl_file is None:
            return False
        if self._chunk_records == 0:
            self._close_open_files()
            bin_path, jsonl_path, _ = _chunk_paths(self.segment_dir, self.chunk_index)
            bin_path.unlink(missing_ok=True)
            jsonl_path.unlink(missing_ok=True)
            return False
        idx = self.chunk_index
        _, _, commit_path = _chunk_paths(self.segment_dir, idx)
        try:
            self._bin_file.flush()
            os.fsync(self._bin_file.fileno())
            self._jsonl_file.flush()
            os.fsync(self._jsonl_file.fileno())
            self._close_open_files()
            _atomic_write_json(
                commit_path,
                {
                    "chunk_index": idx,
                    "pair_count": self._chunk_pairs,
                    "record_count": self._chunk_records,
                    "first_seq": self._chunk_first_seq,
                    "last_seq": self._chunk_last_seq,
                    "bin_size": self._bin_size,
                    "bin_crc32": self._bin_crc & 0xFFFFFFFF,
                    "jsonl_size": self._jsonl_size,
                    "jsonl_crc32": self._jsonl_crc & 0xFFFFFFFF,
                },
            )
            self.chunks_committed.append(idx)
            self.chunk_index += 1
            self._committed_pairs = self.pair_count
            self._committed_degraded = self.degraded_count
            self._committed_control = self.control_records
            self._committed_end_seq = self.end_seq
            self._committed_last_time = self.last_time
            self._chunk_pairs = 0
            self._chunk_records = 0
            self._chunk_first_seq = None
            self._chunk_last_seq = None
            return True
        except BaseException:
            self._close_open_files()
            raise

    def _note_seq_time(self, seq: int, state_time: float, action_time: float) -> None:
        if self.start_seq is None:
            self.start_seq = seq
        self.end_seq = seq
        if self.first_time is None:
            self.first_time = state_time
        self.last_time = action_time
        self.control_records += 1
        if self._chunk_first_seq is None:
            self._chunk_first_seq = seq
        self._chunk_last_seq = seq

    def append_pair(
        self,
        *,
        seq: int,
        front_bgr: np.ndarray,
        wrist_bgr: np.ndarray,
        state: list[int],
        action: list[int],
        front_time: float,
        wrist_time: float,
        state_time: float,
        action_time: float,
    ) -> None:
        """Encode and stream one causal paired frame into the active chunk."""
        if self._closed:
            return
        if self.degraded_storage:
            self._skipped_during_storage_fault += 1
            return
        try:
            self._open_chunk()
            front_jpg = _encode_jpeg(front_bgr, self.record_shape)
            wrist_jpg = _encode_jpeg(wrist_bgr, self.record_shape)
            f_off, f_len = self._write_bin(front_jpg)
            w_off, w_len = self._write_bin(wrist_jpg)
            self._note_seq_time(seq, state_time, action_time)
            skew_ms = abs(front_time - wrist_time) * 1000.0
            if skew_ms > self.max_skew_ms:
                self.max_skew_ms = skew_ms
            self._write_jsonl(
                {
                    "kind": "pair",
                    "frame_index": self.pair_count,
                    "seq": seq,
                    "state": [int(v) for v in state],
                    "action": [int(v) for v in action],
                    "front_time": float(front_time),
                    "wrist_time": float(wrist_time),
                    "state_time": float(state_time),
                    "action_time": float(action_time),
                    "front_off": f_off,
                    "front_len": f_len,
                    "wrist_off": w_off,
                    "wrist_len": w_len,
                }
            )
            self.pair_count += 1
            self._chunk_pairs += 1
            self._chunk_records += 1
            if (
                self._chunk_pairs >= self.chunk_target_pairs
                or self._chunk_records >= self.chunk_target_records
                or (time.perf_counter() - self._chunk_opened_at) >= CHUNK_SECONDS
            ):
                self.commit_chunk()
        except Exception as exc:
            self._enter_storage_fault(exc)

    def append_degraded(
        self,
        *,
        seq: int,
        state: list[int],
        action: list[int],
        state_time: float,
        action_time: float,
        reason: str,
        front_bgr: np.ndarray | None = None,
        front_time: float | None = None,
        wrist_bgr: np.ndarray | None = None,
        wrist_time: float | None = None,
    ) -> None:
        """Persist state, action and any single-camera view during a gap, explicitly tagged."""
        if self._closed or self.degraded_storage:
            return
        try:
            self._open_chunk()
            f_off = f_len = w_off = w_len = 0
            if front_bgr is not None:
                f_off, f_len = self._write_bin(_encode_jpeg(front_bgr, self.record_shape))
            if wrist_bgr is not None:
                w_off, w_len = self._write_bin(_encode_jpeg(wrist_bgr, self.record_shape))
            self._note_seq_time(seq, state_time, action_time)
            self._write_jsonl(
                {
                    "kind": "degraded",
                    "seq": seq,
                    "state": [int(v) for v in state],
                    "action": [int(v) for v in action],
                    "front_time": float(front_time) if front_time is not None else None,
                    "wrist_time": float(wrist_time) if wrist_time is not None else None,
                    "state_time": float(state_time),
                    "action_time": float(action_time),
                    "front_off": f_off,
                    "front_len": f_len,
                    "wrist_off": w_off,
                    "wrist_len": w_len,
                    "reason": reason,
                }
            )
            self.degraded_count += 1
            self._chunk_records += 1
            if (
                self._chunk_records >= self.chunk_target_records
                or (time.perf_counter() - self._chunk_opened_at) >= CHUNK_SECONDS
            ):
                self.commit_chunk()
        except Exception as exc:
            self._enter_storage_fault(exc)

    def record_gap(self, event: dict[str, Any]) -> None:
        """Append one structured gap/diagnostic interval without touching control thread."""
        self.gap_count += 1
        self.missing_frames += int(event.get("missing_slots", 0))
        if self._closed or self.degraded_storage:
            return
        try:
            self._ensure_open()
            assert self._gaps_file is not None
            line = (json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            self._gaps_file.write(line)
            self._gaps_file.flush()
            self.bytes_written += len(line)
        except Exception as exc:
            self._enter_storage_fault(exc)

    def _enter_storage_fault(self, exc: Exception) -> None:
        lost_pairs = self._chunk_pairs
        uncommitted_first_seq = self._chunk_first_seq
        self._close_open_files()
        # Isolate any half-written uncommitted chunk files instead of letting a later retry truncate them.
        if self._initialized:
            bin_p, jsonl_p, commit_p = _chunk_paths(self.segment_dir, self.chunk_index)
            if not commit_p.exists() and (bin_p.exists() or jsonl_p.exists()):
                self._aborted_counter += 1
                tag = f"aborted-chunk-{self.chunk_index:06d}-{self._aborted_counter:03d}"
                for src, ext in ((bin_p, ".bin"), (jsonl_p, ".jsonl")):
                    if src.exists():
                        try:
                            src.rename(src.with_name(tag + ext))
                        except OSError:
                            pass
        # Roll back in-memory counters to the last committed chunk boundary so manifest counts stay truthful.
        self.pair_count = self._committed_pairs
        self.degraded_count = self._committed_degraded
        self.control_records = self._committed_control
        self.end_seq = self._committed_end_seq
        self.last_time = self._committed_last_time
        self._chunk_pairs = 0
        self._chunk_records = 0
        self._chunk_first_seq = None
        self._chunk_last_seq = None
        self._lost_on_fault_pairs += lost_pairs
        self._lost_on_fault_attempts += 1

        if not self.degraded_storage:
            self.storage_fault_at = time.perf_counter()
            self.storage_fault_wall = datetime.now().isoformat(timespec="milliseconds")
            self.storage_fault_seq = (
                uncommitted_first_seq
                if uncommitted_first_seq is not None
                else (self._committed_end_seq + 1 if self._committed_end_seq is not None else self.end_seq)
            )
        self.degraded_storage = True
        self.storage_error = str(exc) or type(exc).__name__
        self._last_space_probe = time.perf_counter()

    def try_recover_storage(self, seq: int | None = None) -> bool:
        """If storage previously failed (e.g. disk full), probe periodically to resume with a gap marker."""
        if self._closed or not self.degraded_storage:
            return not self.degraded_storage
        now = time.perf_counter()
        if now - self._last_space_probe < 1.0:
            return False
        self._last_space_probe = now
        try:
            _check_free_space(self.segment_dir, self.min_free_bytes)
            (self.segment_dir / "chunks").mkdir(parents=True, exist_ok=True)
            probe_file = self.segment_dir / ".space_probe.tmp"
            probe_file.write_bytes(b"ok")
            probe_file.unlink(missing_ok=True)
        except Exception:
            return False
        fault_start = self.storage_fault_at or now
        fault_err = self.storage_error
        lost_total = self._lost_on_fault_pairs + self._lost_on_fault_attempts + self._skipped_during_storage_fault
        self._lost_on_fault_pairs = 0
        self._lost_on_fault_attempts = 0
        self._skipped_during_storage_fault = 0
        self.degraded_storage = False
        self.storage_error = ""
        self.record_gap(
            {
                "event": "storage_recovered",
                "start_seq": self.storage_fault_seq,
                "end_seq": seq,
                "start_time": round(fault_start, 4),
                "end_time": round(now, 4),
                "camera": "storage",
                "reason": fault_err or "storage_error",
                "missing_slots": int(lost_total),
            }
        )
        return True

    def close_handles(self) -> None:
        self._close_open_files()
        if self._gaps_file is not None:
            try:
                self._gaps_file.flush()
                os.fsync(self._gaps_file.fileno())
            except OSError:
                pass
            try:
                self._gaps_file.close()
            except OSError:
                pass
            self._gaps_file = None

    def seal(
        self,
        *,
        status: str = "committed",
        request_id: str = "",
        elapsed_s: float = 0.0,
        extra_error: str = "",
        cutoff_seq: int | None = None,
    ) -> dict[str, Any]:
        """Flush the last short chunk, verify readability and atomically publish manifest.json."""
        self._closed = True
        error = extra_error or self.storage_error
        try:
            if not self.degraded_storage and self._bin_file is not None:
                self.commit_chunk()
        except Exception as exc:
            self._enter_storage_fault(exc)
            error = error or self.storage_error
        finally:
            self.close_handles()

        # Account for any unrecovered storage-fault drops so missing_frames never under-reports.
        pending_lost = self._lost_on_fault_pairs + self._lost_on_fault_attempts + self._skipped_during_storage_fault
        if pending_lost > 0:
            self.missing_frames += pending_lost
            self.gap_count += 1
            self._lost_on_fault_pairs = 0
            self._lost_on_fault_attempts = 0
            self._skipped_during_storage_fault = 0

        if self.degraded_storage and not self.chunks_committed:
            return {
                "format": 2,
                "session_id": self.session_id,
                "segment_id": self.segment_id,
                "segment_index": self.segment_index,
                "request_id": request_id,
                "repo_id": self.repo_id,
                "task": self.task,
                "fps": self.fps,
                "source_shape": list(self.source_shape),
                "record_shape": list(self.record_shape),
                "status": "failed",
                "trainable": False,
                "review_reason": error or "未写入任何分片",
                "export_state": "failed",
                "frames": 0,
                "degraded_records": self.degraded_count,
                "control_records": self.control_records,
                "missing_frames": self.missing_frames,
                "gap_count": self.gap_count,
                "chunks": [],
                "max_skew_ms": round(self.max_skew_ms, 1),
                "elapsed_s": round(elapsed_s, 2),
                "start_seq": self.start_seq,
                "end_seq": self.end_seq,
                "cutoff_seq": cutoff_seq,
                "created_at": self.created_at,
                "sealed_at": datetime.now().isoformat(timespec="milliseconds"),
                "bytes_written": self.bytes_written,
                "storage_fault_wall": self.storage_fault_wall,
                "storage_fault_seq": self.storage_fault_seq,
                "root": str(self.segment_dir),
                "export_result": None,
                "error": error or "本地写入失败",
            }

        # Determine truthful status from actual committed data on disk.
        final_status = status
        if self.degraded_storage or self.gap_count > 0 or self.missing_frames > 0:
            if final_status == "committed":
                final_status = "partial"

        verified_pairs = 0
        verified_records = 0
        review_reason = ""
        if self.chunks_committed:
            try:
                verified = verify_chunks(self.segment_dir, self.chunks_committed, self.record_shape)
                verified_pairs = verified["pair_count"]
                verified_records = verified["record_count"]
            except Exception as exc:
                final_status = "failed"
                error = f"落盘校验失败：{exc}"
                review_reason = error
        else:
            verified_pairs = 0
            verified_records = 0

        # Distinguish truly empty segments (0 records written) from valid committed recordings.
        if final_status == "committed" and verified_pairs == 0:
            if verified_records == 0 and self.degraded_count == 0:
                final_status = "empty"
                review_reason = "本段无有效采样数据（0 帧），未计入已保存示教"
            else:
                final_status = "partial"
                review_reason = "本段仅含降级状态记录，无双摄配对帧，需复核"

        min_trainable_frames = max(2, self.fps)
        trainable = (
            final_status == "committed"
            and verified_pairs >= min_trainable_frames
            and self.gap_count == 0
            and self.missing_frames == 0
            and not self.degraded_storage
            and not error
        )
        if not trainable and not review_reason:
            if final_status == "interrupted":
                review_reason = error or "示教因控制保护中断，已存为中断草稿"
            elif final_status == "empty":
                review_reason = "本段无有效采样数据（0 帧），未计入已保存示教"
            elif final_status == "partial" or self.gap_count > 0 or self.missing_frames > 0:
                review_reason = error or f"存在 {self.gap_count} 处缺口（缺失约 {self.missing_frames} 组），需复核后再导出"
            elif verified_pairs < min_trainable_frames:
                review_reason = f"有效同步帧仅 {verified_pairs} 帧（不足 1 秒），已保留比赛记录，未加入训练集"
            else:
                review_reason = error or "未满足训练导出条件"

        export_state = "pending" if trainable else ("failed" if final_status == "failed" else "needs_review")
        manifest: dict[str, Any] = {
            "format": 2,
            "session_id": self.session_id,
            "segment_id": self.segment_id,
            "segment_index": self.segment_index,
            "request_id": request_id,
            "repo_id": self.repo_id,
            "task": self.task,
            "fps": self.fps,
            "source_shape": list(self.source_shape),
            "record_shape": list(self.record_shape),
            "status": final_status,
            "trainable": trainable,
            "review_reason": review_reason,
            "export_state": export_state,
            "frames": verified_pairs,
            "degraded_records": self.degraded_count,
            "control_records": verified_records if self.chunks_committed else self.control_records,
            "missing_frames": self.missing_frames,
            "gap_count": self.gap_count,
            "chunks": list(self.chunks_committed),
            "max_skew_ms": round(self.max_skew_ms, 1),
            "elapsed_s": round(elapsed_s, 2),
            "start_seq": self.start_seq,
            "end_seq": self.end_seq,
            "cutoff_seq": cutoff_seq,
            "created_at": self.created_at,
            "sealed_at": datetime.now().isoformat(timespec="milliseconds"),
            "bytes_written": self.bytes_written,
            "storage_fault_wall": self.storage_fault_wall,
            "storage_fault_seq": self.storage_fault_seq,
            "root": str(self.segment_dir),
            "export_result": None,
            "error": error,
        }
        try:
            if not self.degraded_storage:
                self._ensure_open()
            _atomic_write_json(self.segment_dir / "manifest.json", manifest)
        except Exception as exc:
            manifest["status"] = "failed"
            manifest["trainable"] = False
            manifest["export_state"] = "failed"
            manifest["error"] = f"清单写入失败：{exc}"
        return manifest

    def discard(self) -> None:
        """Close handles and remove this unsealed segment directory only."""
        self._closed = True
        self.close_handles()
        if self.segment_dir.exists():
            shutil.rmtree(self.segment_dir, ignore_errors=True)


def verify_chunks(
    segment_dir: Path, chunk_indices: Sequence[int], record_shape: tuple[int, int, int]
) -> dict[str, Any]:
    """Independently verify committed chunk sizes, CRC32, sequence ordering and JPEG readability."""
    total_pairs = 0
    total_records = 0
    last_seq: int | None = None
    last_times: tuple[float, float, float, float] | None = None
    for idx in chunk_indices:
        bin_path, jsonl_path, commit_path = _chunk_paths(segment_dir, idx)
        if not (bin_path.is_file() and jsonl_path.is_file() and commit_path.is_file()):
            raise ValueError(f"缺少分片文件 chunk-{idx:06d}")
        commit = json.loads(commit_path.read_text(encoding="utf-8"))
        bin_bytes = bin_path.read_bytes()
        jsonl_bytes = jsonl_path.read_bytes()
        if len(bin_bytes) != commit["bin_size"] or (zlib.crc32(bin_bytes) & 0xFFFFFFFF) != commit["bin_crc32"]:
            raise ValueError(f"媒体分片校验失败 chunk-{idx:06d}")
        if len(jsonl_bytes) != commit["jsonl_size"] or (zlib.crc32(jsonl_bytes) & 0xFFFFFFFF) != commit["jsonl_crc32"]:
            raise ValueError(f"索引分片校验失败 chunk-{idx:06d}")
        rows = [json.loads(line) for line in jsonl_bytes.decode("utf-8").splitlines() if line.strip()]
        if len(rows) != commit["record_count"]:
            raise ValueError(f"分片行数不符 chunk-{idx:06d}")
        pairs_in_chunk = [r for r in rows if r.get("kind") == "pair"]
        if len(pairs_in_chunk) != commit["pair_count"]:
            raise ValueError(f"分片配对帧数不符 chunk-{idx:06d}")
        for row in rows:
            seq = int(row["seq"])
            if last_seq is not None and seq <= last_seq:
                raise ValueError(f"分片控制序号倒序或重复: {seq} <= {last_seq}")
            last_seq = seq
            if row.get("kind") == "pair":
                ft, wt, st, at = (
                    float(row["front_time"]),
                    float(row["wrist_time"]),
                    float(row["state_time"]),
                    float(row["action_time"]),
                )
                if max(ft, wt) > st or st > at:
                    raise ValueError("分片时间戳违反因果顺序")
                if last_times is not None and any(a <= b for a, b in zip((ft, wt, st, at), last_times, strict=True)):
                    raise ValueError("分片配对时间戳存在重复或倒序")
                last_times = (ft, wt, st, at)
        # Spot-decode first and last pair in each chunk to confirm valid JPEG & exact dimensions.
        for sample in (pairs_in_chunk[:1] + pairs_in_chunk[-1:] if len(pairs_in_chunk) > 1 else pairs_in_chunk):
            fo, fl = sample["front_off"], sample["front_len"]
            wo, wl = sample["wrist_off"], sample["wrist_len"]
            _decode_rgb(bin_bytes[fo : fo + fl], record_shape)
            _decode_rgb(bin_bytes[wo : wo + wl], record_shape)
        total_pairs += len(pairs_in_chunk)
        total_records += len(rows)
    return {"pair_count": total_pairs, "record_count": total_records, "chunks": list(chunk_indices)}


class SegmentReader(Sequence[PickFrame]):
    """Independent random/streaming reader over a sealed segment's paired PickFrames."""

    def __init__(self, segment_dir: Path) -> None:
        self.segment_dir = Path(segment_dir)
        manifest_path = self.segment_dir / "manifest.json"
        if not manifest_path.is_file():
            recovery_path = self.segment_dir / "recovery.json"
            if recovery_path.is_file():
                manifest_path = recovery_path
            else:
                raise ValueError("该示教段尚未封存 manifest.json")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.record_shape = tuple(int(v) for v in self.manifest["record_shape"])
        self._index: list[tuple[int, dict[str, Any]]] = []
        for idx in self.manifest.get("chunks", []):
            _, jsonl_path, _ = _chunk_paths(self.segment_dir, idx)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("kind") == "pair":
                    self._index.append((idx, row))
        self._cached_chunk: int | None = None
        self._cached_bin: bytes = b""

    def _chunk_bytes(self, chunk_index: int) -> bytes:
        if self._cached_chunk != chunk_index:
            bin_path, _, _ = _chunk_paths(self.segment_dir, chunk_index)
            self._cached_bin = bin_path.read_bytes()
            self._cached_chunk = chunk_index
        return self._cached_bin

    def __len__(self) -> int:
        return len(self._index)

    @overload
    def __getitem__(self, index: int) -> PickFrame: ...

    @overload
    def __getitem__(self, index: slice) -> list[PickFrame]: ...

    def __getitem__(self, index: int | slice) -> PickFrame | list[PickFrame]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self._index)
        if not 0 <= index < len(self._index):
            raise IndexError(index)
        chunk_index, row = self._index[index]
        blob = self._chunk_bytes(chunk_index)
        front = _decode_rgb(blob[row["front_off"] : row["front_off"] + row["front_len"]], self.record_shape)
        wrist = _decode_rgb(blob[row["wrist_off"] : row["wrist_off"] + row["wrist_len"]], self.record_shape)
        return PickFrame(
            front=front,
            wrist=wrist,
            state=[int(v) for v in row["state"]],
            action=[int(v) for v in row["action"]],
            front_time=float(row["front_time"]),
            wrist_time=float(row["wrist_time"]),
            state_time=float(row["state_time"]),
            action_time=float(row["action_time"]),
        )


def recover_recordings(root: Path, *, base_dir: Path | None = None) -> list[dict[str, Any]]:
    """Inspect local competition recordings after startup/crash; recover verified prefixes & stale export states."""
    root = Path(root)
    if not root.exists():
        return []
    datasets_base = Path(base_dir) if base_dir is not None else root.parent
    results: list[dict[str, Any]] = []
    for session_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for seg_dir in sorted(p for p in session_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            manifest_path = seg_dir / "manifest.json"
            if manifest_path.is_file():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    shape = tuple(int(v) for v in manifest["record_shape"])
                    chunks = manifest.get("chunks", [])
                    if chunks:
                        verified = verify_chunks(seg_dir, chunks, shape)
                        if verified["pair_count"] != int(manifest.get("frames", -1)):
                            raise ValueError(
                                f"清单帧数与分片实数不一致: {manifest.get('frames')} != {verified['pair_count']}"
                            )
                    # Recover any stale in-flight export state left by a previous process crash.
                    if manifest.get("export_state") == "exporting" and manifest.get("repo_id"):
                        exp_key = f"{manifest.get('session_id', session_dir.name)}:{manifest.get('segment_id', seg_dir.name)}"
                        receipt = get_export_receipt(manifest["repo_id"], exp_key, base_dir=datasets_base)
                        if receipt is not None:
                            manifest["export_state"] = "exported"
                            manifest["export_result"] = {
                                "root": receipt["root"],
                                "episodes": receipt["episodes"],
                                "total_frames": receipt["total_frames"],
                            }
                            manifest["error"] = ""
                        else:
                            manifest["export_state"] = "pending" if manifest.get("trainable") else "needs_review"
                        try:
                            _atomic_write_json(manifest_path, manifest)
                        except OSError:
                            pass
                    results.append(manifest)
                    continue
                except Exception as exc:
                    results.append(
                        {
                            "session_id": session_dir.name,
                            "segment_id": seg_dir.name,
                            "status": "corrupt",
                            "trainable": False,
                            "export_state": "needs_review",
                            "root": str(seg_dir),
                            "error": f"清单或分片校验失败：{exc}",
                        }
                    )
                    continue

            # Unsealed directory (e.g. crash/power-loss mid-recording): salvage verified prefix only.
            draft_path = seg_dir / "draft.json"
            draft = {}
            if draft_path.is_file():
                try:
                    draft = json.loads(draft_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    draft = {}
            shape = tuple(int(v) for v in draft.get("record_shape", RECORD_SHAPE))
            chunks_dir = seg_dir / "chunks"
            valid_chunks: list[int] = []
            corrupt_chunks: list[int] = []
            verified_pairs = 0
            if chunks_dir.is_dir():
                idx = 0
                while True:
                    bin_p, jsonl_p, commit_p = _chunk_paths(seg_dir, idx)
                    if not (bin_p.exists() or jsonl_p.exists() or commit_p.exists()):
                        break
                    try:
                        res = verify_chunks(seg_dir, [idx], shape)
                        valid_chunks.append(idx)
                        verified_pairs += res["pair_count"]
                    except Exception:
                        corrupt_chunks.append(idx)
                        break
                    idx += 1
            recovered = {
                "format": 2,
                "session_id": draft.get("session_id", session_dir.name),
                "segment_id": draft.get("segment_id", seg_dir.name),
                "segment_index": int(draft.get("segment_index", 0)),
                "repo_id": draft.get("repo_id", ""),
                "task": draft.get("task", ""),
                "fps": int(draft.get("fps", 10)),
                "source_shape": draft.get("source_shape", list(SOURCE_SHAPE)),
                "record_shape": list(shape),
                "status": "interrupted",
                "trainable": False,
                "review_reason": (
                    f"异常退出恢复 · 已校验 {len(valid_chunks)} 个分片（{verified_pairs} 帧），"
                    f"忽略未封存尾部（{len(corrupt_chunks)} 个不完整分片）"
                ),
                "export_state": "needs_review",
                "frames": verified_pairs,
                "chunks": valid_chunks,
                "corrupt_chunks": corrupt_chunks,
                "root": str(seg_dir),
                "recovered": True,
                "error": "未完成封存（异常退出恢复）",
            }
            try:
                _atomic_write_json(seg_dir / "recovery.json", recovered)
            except OSError:
                pass
            results.append(recovered)
    # Sort chronologically by creation timestamp and segment index (not random UUID order).
    results.sort(
        key=lambda row: (
            str(row.get("created_at", "")),
            int(row.get("segment_index", 0)),
            str(row.get("session_id", "")),
            str(row.get("segment_id", "")),
        )
    )
    return results


def check_export_dependencies() -> str:
    """Lazily verify heavy LeRobot/PyAV export dependencies (never called during competition follow)."""
    for module in ("av", "datasets", "pyarrow", "torch"):
        if importlib.util.find_spec(module) is None:
            return f"导出环境缺少 {module}，比赛记录已安全保存在本地，安装依赖后可重试导出"
    try:
        import av

        if "libx264" not in av.codecs_available:
            return "当前 PyAV 缺少 libx264 编码器，无法导出 H.264 训练视频"
    except Exception as exc:
        return f"视频编码器不可用：{exc}"
    return ""


class ExportQueue:
    """Single-writer serialized LeRobot exporter; never blocks following or races FileLock."""

    def __init__(
        self,
        base_dir: Path,
        *,
        on_update: Callable[[dict[str, Any]], None] | None = None,
        lock_timeout: float = 30.0,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.on_update = on_update
        self.lock_timeout = float(lock_timeout)
        self._queue: queue.Queue[Path | None] = queue.Queue()
        self._lock = threading.Lock()
        self._queued: set[str] = set()
        self._active = False
        self._closed = False
        self._worker = threading.Thread(target=self._run, name="pick-export", daemon=True)
        self._worker.start()

    def is_busy(self) -> bool:
        with self._lock:
            return self._active or bool(self._queued)

    def submit(self, segment_dir: Path) -> bool:
        key = str(Path(segment_dir).resolve())
        with self._lock:
            if self._closed or key in self._queued:
                return False
            self._queued.add(key)
        self._queue.put(Path(segment_dir))
        return True

    def flush(self, timeout: float = 60.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        while time.monotonic() < deadline:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.02)
        return self._queue.unfinished_tasks == 0

    def close(self, timeout: float = 5.0) -> None:
        with self._lock:
            self._closed = True
        self._queue.put(None)
        self._worker.join(timeout=timeout)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                key = str(item.resolve())
                with self._lock:
                    self._active = True
                try:
                    self._export_one(item)
                except Exception as exc:
                    # A single task failure (e.g. disk error writing manifest) must NEVER kill the worker thread.
                    if self.on_update:
                        try:
                            self.on_update(
                                {
                                    "session_id": item.parent.name,
                                    "segment_id": item.name,
                                    "status": "committed",
                                    "export_state": "failed",
                                    "error": str(exc) or type(exc).__name__,
                                    "root": str(item),
                                }
                            )
                        except Exception:
                            pass
                finally:
                    with self._lock:
                        self._queued.discard(key)
                        self._active = False
            finally:
                self._queue.task_done()

    def _export_one(self, segment_dir: Path) -> None:
        manifest_path = segment_dir / "manifest.json"
        if not manifest_path.is_file():
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("export_state") == "exported":
            return
        if not manifest.get("trainable"):
            manifest["export_state"] = "needs_review"
            try:
                _atomic_write_json(manifest_path, manifest)
            except OSError:
                pass
            if self.on_update:
                self.on_update(manifest)
            return

        # Re-verify chunks & manifest counts right before exporting so tampered/corrupt chunks never enter Parquet.
        try:
            shape = tuple(int(v) for v in manifest["record_shape"])
            chunks = manifest.get("chunks", [])
            if not chunks:
                raise ValueError("缺少已提交分片")
            verified = verify_chunks(segment_dir, chunks, shape)
            if verified["pair_count"] != int(manifest.get("frames", -1)):
                raise ValueError(
                    f"清单帧数与分片实数不一致: {manifest.get('frames')} != {verified['pair_count']}"
                )
        except Exception as exc:
            manifest["status"] = "corrupt"
            manifest["trainable"] = False
            manifest["export_state"] = "failed"
            manifest["error"] = f"导出前分片校验失败，已隔离：{exc}"
            try:
                _atomic_write_json(manifest_path, manifest)
            except OSError:
                pass
            if self.on_update:
                self.on_update(manifest)
            return

        try:
            manifest["export_state"] = "exporting"
            manifest["error"] = ""
            _atomic_write_json(manifest_path, manifest)
        except Exception as exc:
            manifest["export_state"] = "failed"
            manifest["error"] = f"无法写入导出状态：{exc}"
            if self.on_update:
                self.on_update(manifest)
            return
        if self.on_update:
            self.on_update(manifest)

        dep_err = check_export_dependencies()
        if dep_err:
            manifest["export_state"] = "failed"
            manifest["error"] = dep_err
            try:
                _atomic_write_json(manifest_path, manifest)
            except OSError:
                pass
            if self.on_update:
                self.on_update(manifest)
            return

        export_key = f"{manifest.get('session_id', segment_dir.parent.name)}:{manifest.get('segment_id', segment_dir.name)}"
        try:
            reader = SegmentReader(segment_dir)
            result = save_episode(
                manifest["repo_id"],
                manifest["task"],
                int(manifest["fps"]),
                reader,
                base_dir=self.base_dir,
                shape=tuple(manifest["record_shape"]),
                lock_timeout=self.lock_timeout,
                export_key=export_key,
            )
            manifest["export_state"] = "exported"
            manifest["export_result"] = result
            manifest["error"] = ""
            _atomic_write_json(manifest_path, manifest)
        except Exception as exc:
            manifest["export_state"] = "failed"
            manifest["error"] = str(exc) or type(exc).__name__
            try:
                _atomic_write_json(manifest_path, manifest)
            except OSError:
                pass
        if self.on_update:
            self.on_update(manifest)
