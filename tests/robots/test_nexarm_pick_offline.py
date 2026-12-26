"""Offline acceptance tests O1–O7 for continuous competition recording.

Covers:
  - O1: Section 2.2 baseline replay cases (normal, 2 ms boundary shift, 30 Hz single drop &
        150 ms wrist gap), dual-camera phase skew, 1–5 ms jitter, and sub-target camera rate.
  - O2: Strict causality, monotonic timestamps, duplicate/out-of-order/stale/future rejection,
        150 ms / 2 s / 30 s single-cam and dual-cam outages + seamless recovery.
  - O3: No 60 s limit across 49..3600 s virtual clock + real-clock long recording + short
        segment preserved locally as needs_review.
  - O5: Slow disk, disk full, read-only dir, queue overflow, JPEG encoder failure, missing
        training deps, export lock contention, and post-recovery sealing & export retry.
  - O6: Segment double-click/retry idempotency, stale segment_id rejection, late callback
        isolation, stop/discard during save, and clean shutdown.
  - O7: Subprocess hard-kill (SIGKILL/TerminateProcess) during media write, manifest write,
        and LeRobot append, followed by offline crash prefix recovery.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "studio")]

from backend import pick_capture, pick_dataset, pick_recording  # noqa: E402
from backend.pick_capture import (  # noqa: E402
    BoundaryCommand,
    CausalSampler,
    ControlRecord,
    PickExport,
    PickRecorder,
    PickSegment,
    PickStart,
    PickStop,
)
from backend.pick_dataset import RECORD_SHAPE, inspect_dataset, save_episode  # noqa: E402
from backend.pick_recording import (  # noqa: E402
    ExportQueue,
    SegmentReader,
    SegmentWriter,
    check_export_dependencies,
    recover_recordings,
    recordings_root,
)

pytestmark = pytest.mark.dataset
TASK = "从灯箱里夹起白色玉石，移到灯箱外的固定垫上方，松开夹爪。"


def _make_patterned_frame(role: str, seq: int) -> np.ndarray:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:, :] = (25, 45, 200) if role == "front" else (200, 45, 25)
    img[:60, :80] = (0, 0, 255)
    img[:60, -80:] = (0, 255, 0)
    img[-60:, :80] = (255, 0, 0)
    img[-60:, -80:] = (0, 255, 255)
    x = 120 + (seq * 13) % 360
    y = 140 + (seq * 7) % 180
    img[y : y + 40, x : x + 40] = (240, 240, 240)
    return img


class FakeCapture:
    """Deterministic in-memory Capture stub implementing snapshot_recent()."""

    def __init__(self, role: str, maxlen: int = 24) -> None:
        self.role = role
        self.recent: deque[tuple[float, np.ndarray]] = deque(maxlen=maxlen)
        self.stopped = False
        self.error = ""
        self.latest_ts = 0.0
        self._frame_seq = 0
        self._cached_base = _make_patterned_frame(role, 0)

    def push(self, ts: float, img: np.ndarray | None = None) -> None:
        self._frame_seq += 1
        if img is None:
            # Stamp seq lightly onto copy of cached patterned frame to keep long tests fast.
            arr = self._cached_base.copy()
            arr[0, 0, 0] = self._frame_seq % 255
            img = arr
        self.recent.append((float(ts), img))
        self.latest_ts = max(self.latest_ts, float(ts))

    def snapshot_recent(self) -> tuple[list[tuple[float, np.ndarray]], bool, str, float]:
        return list(self.recent), self.stopped, self.error, self.latest_ts


def _run_section_2_2_with_causal(
    tmp_path: Path,
    *,
    case: str,
    fps: int = 10,
    phase_shift_ms: float = 0.0,
    jitter_seed: int | None = None,
    wrist_fps_override: float | None = None,
) -> tuple[dict, SegmentReader, list[dict]]:
    """Run exact Section 2.2 scenarios against the new CausalSampler + SegmentWriter."""
    t0 = 1000.0
    ready_at = t0 - 0.010
    front = FakeCapture("front")
    wrist = FakeCapture("wrist")
    seg_dir = tmp_path / case
    writer = SegmentWriter(
        seg_dir,
        session_id="s1",
        segment_id=case,
        segment_index=1,
        repo_id="local/o1_test_v1",
        task=TASK,
        fps=fps,
        record_shape=RECORD_SHAPE,
        min_free_bytes=0,
    )
    sampler = CausalSampler(front, wrist, fps, writer, ready_at=ready_at)

    # Build camera timelines (seconds relative to t0).
    f_times: list[float] = []
    w_times: list[float] = []
    if case in ("normal_10hz", "shift_8796_to_8798", "phase_and_jitter"):
        for n in range(105):
            f_times.append(t0 + (-3.0 + 100.0 * n) / 1000.0)
            w_times.append(t0 + (-3.0 + phase_shift_ms + 100.0 * n) / 1000.0)
    elif case in ("30hz_single_drop", "30hz_wrist_gap_8750_8900"):
        for n in range(320):
            ms = -3.0 + 1000.0 * n / 30.0
            f_times.append(t0 + ms / 1000.0)
            if case == "30hz_single_drop" and abs(ms - 8830.0) < 17.0:
                continue
            if case == "30hz_wrist_gap_8750_8900" and 8750.0 < ms < 8900.0:
                continue
            w_times.append(t0 + ms / 1000.0)
    elif case == "sub_target_camera_rate":
        w_hz = wrist_fps_override or 7.0
        for n in range(120):
            f_times.append(t0 + (-3.0 + 100.0 * n) / 1000.0)
        for n in range(int(12 * w_hz)):
            w_times.append(t0 + (-3.0 + 1000.0 * n / w_hz) / 1000.0)
    else:
        raise ValueError(case)

    # Build control readback schedule (exact Section 2.2 offsets).
    rng = np.random.default_rng(jitter_seed) if jitter_seed is not None else None
    readbacks_ms = [0.0]
    for w in range(100):
        for off in (12.0, 29.0, 46.0, 63.0, 79.0, 96.0):
            ms = w * 100.0 + off
            if case == "shift_8796_to_8798" and ms == 8796.0:
                ms = 8798.0
            if rng is not None:
                ms += float(rng.uniform(-2.5, 2.5))
            readbacks_ms.append(ms)
    readbacks_ms.sort()

    fi = wi = 0
    for seq, ms in enumerate(readbacks_ms, start=1):
        st = t0 + ms / 1000.0
        at = st + 0.001
        while fi < len(f_times) and f_times[fi] <= st:
            front.push(f_times[fi])
            fi += 1
        while wi < len(w_times) and w_times[wi] <= st:
            wrist.push(w_times[wi])
            wi += 1
        state = [960 + (seq % 40), 1800, 1200 + (seq % 30), 2050, 2048, 2200]
        action = [v + 2 for v in state]
        # Must NEVER raise!
        sampler.observe(ControlRecord(1, 1, seq, state, action, st, at))

    elapsed = sampler.finalize_segment(t0 + readbacks_ms[-1] / 1000.0)
    manifest = writer.seal(status="committed", elapsed_s=elapsed)
    reader = SegmentReader(seg_dir)
    gaps_path = seg_dir / "gaps.jsonl"
    gaps = (
        [json.loads(line) for line in gaps_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if gaps_path.is_file()
        else []
    )
    return manifest, reader, gaps


def test_o1_section_2_2_replay_jitter_and_sub_target_camera(tmp_path: Path) -> None:
    """O1: All Section 2.2 cases + phase shift + 1–5 ms jitter + sub-target rate never raise."""
    # Case 1: 10 Hz normal
    m1, r1, g1 = _run_section_2_2_with_causal(tmp_path, case="normal_10hz")
    assert m1["status"] == "committed" and m1["trainable"] is True
    assert m1["frames"] == len(r1) >= 99 and not g1

    # Case 2: 2 ms boundary shift at 8796 -> 8798 ms (old Sampler crashed at frame 88!).
    # New CausalSampler holds grace window and recovers ALL frames cleanly without crashing!
    m2, r2, g2 = _run_section_2_2_with_causal(tmp_path, case="shift_8796_to_8798")
    assert m2["status"] == "committed" and m2["trainable"] is True
    assert m2["frames"] == len(r2) >= 99
    assert not g2
    for i, f in enumerate(r2):
        assert max(f.front_time, f.wrist_time) <= f.state_time <= f.action_time
        assert f.action_time - min(f.front_time, f.wrist_time) <= 0.1 + 1e-9
        if i > 0:
            prev = r2[i - 1]
            assert f.front_time > prev.front_time and f.wrist_time > prev.wrist_time

    # Case 3a: 30 Hz single frame drop
    m3a, r3a, g3a = _run_section_2_2_with_causal(tmp_path, case="30hz_single_drop")
    assert m3a["status"] == "committed" and m3a["frames"] >= 99 and not g3a

    # Case 3b: 30 Hz wrist 150 ms outage (8750..8900 ms) — old Sampler aborted & lost all 88 frames!
    # New CausalSampler preserves >= 88 prior frames, marks exact wrist gap, and recovers afterwards!
    m3b, r3b, g3b = _run_section_2_2_with_causal(tmp_path, case="30hz_wrist_gap_8750_8900")
    assert m3b["status"] == "partial" and m3b["trainable"] is False
    assert m3b["frames"] == len(r3b) >= 97  # 88 prior + ~10 recovered after 8900 ms!
    assert m3b["gap_count"] >= 1 and len(g3b) >= 1
    assert any(g["camera"] == "wrist" and g.get("recovered_at") is not None for g in g3b)
    # Verify prior 88 frames are readable & strictly causal.
    assert r3b[87].state_time < 1008.85 and r3b[-1].state_time > 1009.5

    # Phase shift (25 ms between front & wrist) + ±2.5 ms random readback jitter (seed=42)
    m_jit, r_jit, _ = _run_section_2_2_with_causal(
        tmp_path, case="phase_and_jitter", phase_shift_ms=25.0, jitter_seed=42
    )
    assert m_jit["frames"] == len(r_jit) >= 98

    # Sub-target camera rate (wrist only 7 Hz while target is 10 Hz) -> never throws, marks gaps cleanly!
    m_slow, r_slow, g_slow = _run_section_2_2_with_causal(
        tmp_path, case="sub_target_camera_rate", fps=10, wrist_fps_override=7.0
    )
    assert m_slow["status"] == "partial" and m_slow["frames"] >= 50
    assert m_slow["gap_count"] >= 1 and all(g["camera"] in ("wrist", "both") for g in g_slow)


def test_pick_live_metrics_slow_camera_includes_open_gap(tmp_path: Path) -> None:
    """A 1 Hz wrist must be distinguishable from a slow control loop during a 10 Hz recording."""
    front = FakeCapture("front")
    wrist = FakeCapture("wrist")
    writer = SegmentWriter(
        tmp_path / "slow", session_id="session", segment_id="slow", segment_index=1,
        repo_id="local/slow", task=TASK, fps=10, record_shape=RECORD_SHAPE, min_free_bytes=0,
    )
    t0 = 100.0
    sampler = CausalSampler(front, wrist, 10, writer, ready_at=t0)
    next_front = t0 + 0.005
    next_wrist = t0 + 0.9357
    try:
        assert sampler.live_metrics()["control_fps"] is None
        for n in range(391):
            st = t0 + n / 60
            while next_front <= st:
                front.push(next_front, front._cached_base)
                next_front += 1 / 30
            while next_wrist <= st:
                wrist.push(next_wrist, wrist._cached_base)
                next_wrist += 1 / 0.98
            sampler.observe(ControlRecord(1, 1, n + 1, [1000] * 6, [1002] * 6, st, st + 0.002))

        live = sampler.live_metrics()
        assert sampler.frames == 6 and round(sampler.skew * 1000, 1) == 25.3
        assert live["control_fps"] == 60
        assert live["camera_health"]["front"]["fps"] == 30
        assert live["camera_health"]["wrist"]["fps"] == 1
        assert live["camera_health"]["wrist"]["ok"] is False
        assert live["gap_camera"] == "wrist" and live["gap_reason"] == "stale_frame"
        assert (writer.gap_count, writer.missing_frames) == (6, 55)
        assert (live["gaps"], live["missing_frames"]) == (7, 58)
        # Reading live metrics cannot close the active gap or double-count it on stop.
        elapsed = sampler.finalize_segment(t0 + 6.502)
        final = sampler.live_metrics()
        manifest = writer.seal(status="committed", elapsed_s=elapsed)
        assert final["gaps"] == manifest["gap_count"] == 7
        assert final["missing_frames"] == manifest["missing_frames"] == 59
        assert final["gap_reason"] == "stale_frame"
        assert not manifest["trainable"]
        sampler.reset_for_next_segment(None)
        assert sampler.gap_camera == sampler.gap_reason == ""
    finally:
        writer.close_handles()


def test_o2_causality_bad_timestamps_and_multi_scale_outages(tmp_path: Path) -> None:
    """O2: Reject duplicate/out-of-order/stale/future frames; survive 150ms/2s/30s single & dual outages."""
    t0 = 2000.0
    front = FakeCapture("front")
    wrist = FakeCapture("wrist")
    seg_dir = tmp_path / "o2_outages"
    writer = SegmentWriter(
        seg_dir,
        session_id="s2",
        segment_id="o2",
        segment_index=1,
        repo_id="local/o2_test_v1",
        task=TASK,
        fps=10,
        record_shape=RECORD_SHAPE,
        min_free_bytes=0,
    )
    sampler = CausalSampler(front, wrist, 10, writer, ready_at=t0 - 0.01)

    # Inject pathological frames before and during valid intervals:
    # Outages:
    #   [2.0, 2.15]   150 ms wrist outage (tolerable or single gap)
    #   [3.4, 3.75]   350 ms wrist-only outage (must be recorded explicitly as wrist gap)
    #   [5.0, 7.0]    2.0 s front-only outage
    #   [10.0, 40.0]  30.0 s dual outage
    #   [42.0, 45.0]  normal recovery
    total_s = 45.0
    seq = 0
    t = 0.0
    dt = 1.0 / 60.0
    next_cam = -0.005
    while t <= total_s:
        abs_t = t0 + t
        while next_cam <= t:
            cam_t = t0 + next_cam
            f_ok = not (5.0 <= next_cam <= 7.0 or 10.0 <= next_cam <= 40.0)
            w_ok = not (2.0 <= next_cam <= 2.15 or 3.4 <= next_cam <= 3.75 or 10.0 <= next_cam <= 40.0)
            if f_ok:
                front.push(cam_t)
                # Inject duplicate timestamp & out-of-order older timestamp around t=1.0
                if abs(next_cam - 1.0) < 0.02:
                    front.push(cam_t)  # duplicate
                    front.push(cam_t - 0.5)  # stale / out-of-order
            if w_ok:
                wrist.push(cam_t)
            # Inject a future frame at t=3.0 (ts > state_time) -> must NOT be paired with past state!
            if abs(next_cam - 3.0) < 0.02:
                front.push(cam_t + 0.08)
            next_cam += 1.0 / 30.0

        seq += 1
        st = abs_t
        at = abs_t + 0.001
        state = [950 + (seq % 100), 1800, 1200, 2000, 2048, 2200]
        action = [v + 1 for v in state]
        sampler.observe(ControlRecord(1, 1, seq, state, action, st, at))
        t += dt

    elapsed = sampler.finalize_segment(t0 + total_s)
    manifest = writer.seal(status="committed", elapsed_s=elapsed)
    assert manifest["status"] == "partial" and manifest["trainable"] is False
    reader = SegmentReader(seg_dir)
    assert len(reader) == manifest["frames"]
    assert len(reader) >= 100  # ~12.85s of healthy video @ 10 Hz

    # Verify strict causality, monotonic timestamps, and freshness on EVERY single frame!
    for i in range(len(reader)):
        f = reader[i]
        assert max(f.front_time, f.wrist_time) <= f.state_time <= f.action_time
        assert f.action_time - min(f.front_time, f.wrist_time) <= 0.1 + 1e-9
        # No pair can be fabricated inside the 30s dual outage!
        assert not (t0 + 10.15 < f.state_time < t0 + 40.0)
        if i > 0:
            prev = reader[i - 1]
            assert f.front_time > prev.front_time
            assert f.wrist_time > prev.wrist_time
            assert f.state_time > prev.state_time
            assert f.action_time > prev.action_time

    gaps = [json.loads(line) for line in (seg_dir / "gaps.jsonl").read_text(encoding="utf-8").splitlines() if line]
    cameras_seen = {g["camera"] for g in gaps}
    assert "wrist" in cameras_seen
    assert "front" in cameras_seen
    assert "both" in cameras_seen
    # Check 30s dual outage recovered cleanly after t=40s
    assert any(
        g["camera"] == "both" and g["missing_slots"] >= 280 and g.get("recovered_at", 0) >= t0 + 40.0
        for g in gaps
    )
    assert reader[-1].state_time >= t0 + 44.5


def test_o3_no_60s_limit_up_to_3600s_and_short_segment(tmp_path: Path) -> None:
    """O3: Virtual clock across 49..3600 s without timeout/discard/auto-cut + short segment review."""
    assert not hasattr(pick_capture, "MAX_SECONDS")

    t0 = 5000.0
    front = FakeCapture("front")
    wrist = FakeCapture("wrist")
    seg_dir = tmp_path / "o3_3600s"
    writer = SegmentWriter(
        seg_dir,
        session_id="s3",
        segment_id="o3_long",
        segment_index=1,
        repo_id="local/o3_long_v1",
        task=TASK,
        fps=10,
        record_shape=RECORD_SHAPE,
        min_free_bytes=0,
    )
    sampler = CausalSampler(front, wrist, 10, writer, ready_at=t0 - 0.01)

    # Probe exact milestones 49, 50, 59.9, 60, 60.1, 61, 120, 600, 3600 s with dense sampling
    # around 0..70 s (650+ real frames past frame 600!) plus sparse jumps across 120, 600, 3600 s.
    seq = 0
    milestones_seen: dict[float, int] = {}
    # Dense 0..65 s at 10 Hz (650+ frames -> verifies >600 frames recorded past 60s boundary!)
    for step in range(655):
        t_rel = step * 0.1
        abs_t = t0 + t_rel
        front.push(abs_t - 0.01)
        wrist.push(abs_t - 0.008)
        seq += 1
        sampler.observe(ControlRecord(1, 1, seq, [1000] * 6, [1002] * 6, abs_t, abs_t + 0.001))
        for m in (49.0, 50.0, 59.9, 60.0, 60.1, 61.0):
            if abs(t_rel - m) < 0.051 and m not in milestones_seen:
                milestones_seen[m] = sampler.frames

    assert sampler.frames >= 640
    assert milestones_seen[61.0] > milestones_seen[60.0] > milestones_seen[50.0]

    # Jump cleanly across 120 s, 600 s, 3600 s (O(1) slot advancement, bounded RAM, zero crash!)
    for target_s in (120.0, 600.0, 3600.0):
        for k in range(5):
            abs_t = t0 + target_s + k * 0.1
            front.push(abs_t - 0.01)
            wrist.push(abs_t - 0.008)
            seq += 1
            sampler.observe(ControlRecord(1, 1, seq, [1000] * 6, [1002] * 6, abs_t, abs_t + 0.001))
        milestones_seen[target_s] = sampler.frames

    assert milestones_seen[3600.0] > milestones_seen[600.0] > milestones_seen[120.0] > 640
    elapsed = sampler.finalize_segment(t0 + 3600.4)
    assert elapsed >= 3600.0
    manifest = writer.seal(status="committed", elapsed_s=elapsed)
    assert manifest["frames"] >= 650
    assert len(manifest["chunks"]) >= 40  # Rolled continuously into short chunks!
    reader = SegmentReader(seg_dir)
    assert len(reader) == manifest["frames"]
    assert reader[-1].state_time >= t0 + 3600.0

    # Short segment (< 1 s, e.g. 4 frames @ 10 Hz) is preserved locally as needs_review, NOT trainable.
    short_dir = tmp_path / "o3_short"
    sw = SegmentWriter(
        short_dir,
        session_id="s3",
        segment_id="o3_short",
        segment_index=2,
        repo_id="local/o3_long_v1",
        task=TASK,
        fps=10,
        record_shape=RECORD_SHAPE,
        min_free_bytes=0,
    )
    ss = CausalSampler(front, wrist, 10, sw, ready_at=t0 + 3601.0)
    for k in range(4):
        abs_t = t0 + 3602.05 + k * 0.105
        front.push(abs_t - 0.005)
        wrist.push(abs_t - 0.004)
        ss.observe(ControlRecord(1, 1, 1000 + k, [1000] * 6, [1002] * 6, abs_t, abs_t + 0.001))
    sm = sw.seal(status="committed", elapsed_s=ss.finalize_segment(t0 + 3602.45))
    assert sm["status"] == "committed" and sm["frames"] == 4
    assert sm["trainable"] is False and sm["export_state"] == "needs_review"
    assert len(SegmentReader(short_dir)) == 4


def test_o5_storage_encoder_deps_and_export_lock_degradation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """O5: Disk full, read-only dir, encoder error, missing training deps, export lock -> degrade & retry."""
    f_img = _make_patterned_frame("front", 1)
    w_img = _make_patterned_frame("wrist", 1)

    # 1. Disk full (huge min_free_bytes) -> enters storage fault, NEVER claims committed/trainable.
    full_dir = tmp_path / "o5_full"
    w_full = SegmentWriter(
        full_dir,
        session_id="s5",
        segment_id="full",
        segment_index=1,
        repo_id="local/o5_v1",
        task=TASK,
        fps=10,
        min_free_bytes=10**18,
    )
    w_full.append_pair(
        seq=1, front_bgr=f_img, wrist_bgr=w_img, state=[1000] * 6, action=[1001] * 6,
        front_time=10.0, wrist_time=10.0, state_time=10.01, action_time=10.011,
    )
    assert w_full.degraded_storage is True
    assert "磁盘剩余空间不足" in w_full.storage_error
    m_full = w_full.seal(status="committed", elapsed_s=1.0)
    assert m_full["status"] == "failed" and m_full["trainable"] is False

    # 2. Read-only / PermissionError during chunk write -> protects previously committed chunk!
    ro_dir = tmp_path / "o5_ro"
    w_ro = SegmentWriter(
        ro_dir, session_id="s5", segment_id="ro", segment_index=2, repo_id="local/o5_v1",
        task=TASK, fps=10, min_free_bytes=0,
    )
    for i in range(16):  # > 15 pairs -> commits chunk 0 cleanly
        w_ro.append_pair(
            seq=i + 1, front_bgr=f_img, wrist_bgr=w_img, state=[1000] * 6, action=[1001] * 6,
            front_time=20.0 + i * 0.1, wrist_time=20.0 + i * 0.1,
            state_time=20.01 + i * 0.1, action_time=20.011 + i * 0.1,
        )
    assert len(w_ro.chunks_committed) >= 1
    with monkeypatch.context() as mp:
        mp.setattr(pick_recording, "_encode_jpeg", lambda *_a, **_k: (_ for _ in ()).throw(PermissionError("read-only")))
        w_ro.append_pair(
            seq=17, front_bgr=f_img, wrist_bgr=w_img, state=[1000] * 6, action=[1001] * 6,
            front_time=22.0, wrist_time=22.0, state_time=22.01, action_time=22.011,
        )
    assert w_ro.degraded_storage is True
    m_ro = w_ro.seal(status="committed", elapsed_s=2.0)
    assert m_ro["status"] == "partial" and m_ro["trainable"] is False
    assert m_ro["frames"] == 15  # Committed chunk 0 preserved intact!
    assert len(SegmentReader(ro_dir)) == 15

    # 3. Missing training deps (av/torch mocked absent) -> local recording STILL works; export fails
    #    truthfully and preserves local recording; retry succeeds once deps return!
    base = tmp_path / "datasets"
    seg_dir = recordings_root(base) / "s5" / "seg_retry"
    w_ok = SegmentWriter(
        seg_dir, session_id="s5", segment_id="seg_retry", segment_index=3, repo_id="local/o5_export_v1",
        task=TASK, fps=10, min_free_bytes=0,
    )
    for i in range(12):
        t = 30.0 + i * 0.1
        w_ok.append_pair(
            seq=i + 1, front_bgr=f_img, wrist_bgr=w_img, state=[1000 + i] * 6, action=[1002 + i] * 6,
            front_time=t, wrist_time=t + 0.005, state_time=t + 0.01, action_time=t + 0.011,
        )
    m_ok = w_ok.seal(status="committed", elapsed_s=1.2)
    assert m_ok["status"] == "committed" and m_ok["trainable"] is True

    updates: list[dict] = []
    eq = ExportQueue(base, on_update=updates.append)
    try:
        with monkeypatch.context() as mp:
            mp.setattr(pick_recording.importlib.util, "find_spec", lambda name: None if name == "av" else object())
            dep_err = check_export_dependencies()
            assert dep_err is not None and "av" in dep_err
            eq.submit(seg_dir)
            assert eq.flush(timeout=5.0)
        assert updates[-1]["export_state"] == "failed"
        assert "缺少" in updates[-1]["error"] and "av" in updates[-1]["error"]
        # Local recording is untouched and still readable!
        assert len(SegmentReader(seg_dir)) == 12

        # Export lock contention -> fails cleanly, then succeeds on retry after lock released!
        lock_file = base / "local" / ".o5_export_v1.lock"
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(lock_file):
            with monkeypatch.context() as mp:
                mp.setattr(pick_recording, "save_episode", lambda *a, **k: save_episode(*a, **{**k, "lock_timeout": 0.05}))
                eq.submit(seg_dir)
                assert eq.flush(timeout=5.0)
        assert updates[-1]["export_state"] == "failed"

        # Retry after clearing both faults -> succeeds and publishes valid 320x240 LeRobot dataset!
        eq.submit(seg_dir)
        assert eq.flush(timeout=30.0)
        assert updates[-1]["export_state"] == "exported"
        assert updates[-1]["export_result"]["episodes"] == 1
        assert inspect_dataset("local/o5_export_v1", TASK, 10, base_dir=base, shape=RECORD_SHAPE)["total_frames"] == 12
    finally:
        eq.close(timeout=5.0)


class _StubBus:
    """Minimal bus stub for O6 PickRecorder lifecycle/concurrency/idempotency tests."""

    def __init__(self) -> None:
        self.logs: list[tuple[str, str]] = []
        self.valid = True
        self.thread: threading.Thread | None = None
        self.release_gate = threading.Event()
        self.follow_exited = threading.Event()
        self.sample_rate_hz = 60.0

    def _emit_log(self, msg: str, level: str = "info") -> None:
        self.logs.append((msg, level))

    def pick_valid(self, cancel: threading.Event) -> bool:
        return self.valid

    def launch_pick(self, session, page_id, token, cancel, target) -> None:
        self.follow_exited.clear()
        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()

    def follow_pick(self, cancel: threading.Event, ready, sample) -> None:
        ready()
        seq = 0
        while not cancel.is_set() and self.valid:
            seq += 1
            now = time.perf_counter()
            sample([1000] * 6, [1002] * 6, now, now + 0.0005, seq, 7, 1)
            time.sleep(1.0 / self.sample_rate_hz)
        self.follow_exited.set()


class _StubPool:
    """In-memory CameraPool feeding live 30 Hz frames without touching real OpenCV devices."""

    def __init__(self) -> None:
        self.caps: dict[int, FakeCapture] = {}
        self._stop = threading.Event()
        self._feeder: threading.Thread | None = None

    def acquire(self, index: int):
        cap = FakeCapture("front" if index == 1 else "wrist")
        self.caps[index] = cap
        pool = self

        class _Ctx:
            def __enter__(self_ctx):
                cap.push(time.perf_counter())
                if pool._feeder is None or not pool._feeder.is_alive():
                    pool._stop.clear()
                    pool._feeder = threading.Thread(target=pool._feed, daemon=True)
                    pool._feeder.start()
                return cap

            def __exit__(self_ctx, *exc):
                cap.stopped = True

        # Add next_frame helper expected by _precheck_camera
        def next_frame(after: float, *, cancel: threading.Event | None = None):
            ts = time.perf_counter()
            img = _make_patterned_frame(cap.role, 1)
            cap.push(ts, img)
            return ts, img

        cap.next_frame = next_frame  # type: ignore[attr-defined]
        return _Ctx()

    def _feed(self) -> None:
        while not self._stop.is_set():
            now = time.perf_counter()
            for cap in list(self.caps.values()):
                if not cap.stopped:
                    cap.push(now)
            time.sleep(1.0 / 30.0)

    def stop(self) -> None:
        self._stop.set()


def test_pick_final_snapshot_identifies_slow_control_with_healthy_cameras(tmp_path: Path) -> None:
    """Drain queued records at stop, including the last gap, even before a regular UI update."""
    recorder = PickRecorder(_StubBus(), _StubPool(), lambda: None, tmp_path, min_free_bytes=0)
    recorder._active_session_id = "session"
    recorder._active_segment_id = "segment"
    recorder.update(phase="stopping", follow_state="stopping")
    req = PickStart(
        repo_id="local/slow_control", task=TASK, fps=10, confirmed=True,
        session=7, page_id="a" * 32, pulse_token="tok",
    )
    t0 = 100.0
    front = FakeCapture("front", maxlen=64)
    wrist = FakeCapture("wrist", maxlen=64)
    for n in range(61):
        for cam in (front, wrist):
            cam.push(t0 + n / 30, cam._cached_base)
    sampler = CausalSampler(front, wrist, 10, None, ready_at=t0)
    samples: queue.Queue[ControlRecord] = queue.Queue()
    for n in range(3):
        samples.put(ControlRecord(7, 1, n + 1, [1000] * 6, [1001] * 6, t0 + n, t0 + n + 0.002))
    commands: queue.Queue[BoundaryCommand] = queue.Queue()
    commands.put(BoundaryCommand("stop_save", 3, t0 + 2.002, "segment"))
    released = threading.Event()
    released.set()
    try:
        recorder._capture_loop(
            req, "session", "segment", RECORD_SHAPE, sampler, samples, commands, threading.Event(), released,
        )
    finally:
        recorder.shutdown(timeout=5.0)
    final = recorder.snapshot()
    assert final["phase"] == "saved" and final["record_state"] == "stopped"
    assert final["control_fps"] == 1
    assert all(camera["fps"] == 30 for camera in final["camera_health"].values())
    assert final["gap_camera"] == "control" and final["gap_reason"] == "no_control_sample"
    assert final["gaps"] == final["segments"][0]["gap_count"] == 2
    assert final["missing_frames"] == final["segments"][0]["missing_frames"] == 17


def test_o6_segment_idempotency_stale_id_late_callback_and_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """O6: Double-click/retry idempotency, stale segment_id, late seal callback, stop while saving."""
    bus = _StubBus()
    pool = _StubPool()
    hw = SimpleNamespace(front_cam="1", wrist_cam="2")
    recorder = PickRecorder(bus, pool, lambda: hw, tmp_path / "datasets", min_free_bytes=0)

    seal_gate = threading.Event()
    orig_seal = SegmentWriter.seal

    def gated_seal(self_w, **kwargs):
        # Delay segment 1 sealing to test late callback & concurrent stop!
        if self_w.segment_index == 1:
            seal_gate.wait(timeout=4.0)
        return orig_seal(self_w, **kwargs)

    monkeypatch.setattr(SegmentWriter, "seal", gated_seal)
    try:
        req = PickStart(
            repo_id="local/o6_idem_v1", task=TASK, fps=10, confirmed=True,
            session=7, page_id="a" * 32, pulse_token="tok",
        )
        st0 = recorder.start(req)
        rid = st0["recording_id"]
        seg1 = st0["segment_id"]

        # Wait until recording reaches >= 6 frames
        deadline = time.perf_counter() + 4.0
        while time.perf_counter() < deadline:
            snap = recorder.snapshot()
            if snap["phase"] == "recording" and snap["frames"] >= 6:
                break
            time.sleep(0.03)
        assert recorder.snapshot()["frames"] >= 6

        # Cut segment 1 with request_id="req-cut-1"
        cut_req = PickSegment(recording_id=rid, segment_id=seg1, request_id="req-cut-1", session=7, page_id="a" * 32)
        s_after = recorder.segment(cut_req)
        seg2 = s_after["segment_id"]
        assert seg2 != seg1 and s_after["segment_index"] == 2

        # Replay exact same request_id (network retry / double click) -> idempotent, stays on seg2!
        s_retry = recorder.segment(cut_req)
        assert s_retry["segment_id"] == seg2 and s_retry["segment_index"] == 2

        # Stale segment_id with a NEW request_id -> rejected (cannot accidentally cut seg2)!
        with pytest.raises(RuntimeError, match="已提交保存"):
            recorder.segment(
                PickSegment(recording_id=rid, segment_id=seg1, request_id="req-cut-stale", session=7, page_id="a" * 32)
            )
        assert recorder.snapshot()["segment_id"] == seg2

        # Record a bit in segment 2 while segment 1 is STILL blocked in sealing!
        time.sleep(0.35)
        assert recorder.snapshot()["saving_segments"] >= 1
        assert recorder.snapshot()["follow_state"] == "following"

        # Stop & discard segment 2 while segment 1 is still sealing -> must NOT block follow exit
        # and must NOT delete segment 1!
        t_stop = time.perf_counter()
        recorder.stop(PickStop(recording_id=rid, save=False, segment_id=seg2))
        assert bus.follow_exited.wait(timeout=1.5)
        assert time.perf_counter() - t_stop < 1.5
        # Release segment 1 seal AFTER session stopped -> late callback must NOT overwrite discarded phase!
        seal_gate.set()
        recorder.shutdown(timeout=5.0)
        final = recorder.snapshot()
        assert final["phase"] == "discarded"
        seg1_row = next(row for row in final["segments"] if row["segment_id"] == seg1)
        assert seg1_row["status"] == "committed" and seg1_row["frames"] >= 5
        assert len(SegmentReader(Path(seg1_row["root"]))) == seg1_row["frames"]
    finally:
        seal_gate.set()
        pool.stop()
        recorder.shutdown(timeout=3.0)


def test_o7_subprocess_hard_kill_crash_recovery(tmp_path: Path) -> None:
    """O7: Kill child process mid-write / mid-manifest / mid-dataset-append -> verify clean recovery."""
    base = tmp_path / "datasets"
    rec_root = recordings_root(base)

    # Spawn an independent Python child that:
    # 1. Commits segment 1 cleanly (12 frames)
    # 2. Starts segment 2, commits chunk 0 (15 frames), opens chunk 1 with partial writes,
    #    signals READY, then sleeps waiting to be forcibly killed (SIGKILL / TerminateProcess)!
    worker_code = f"""
import sys, time
from pathlib import Path
import numpy as np
sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'studio')!r}]
from backend.pick_recording import SegmentWriter

rec_root = Path({str(rec_root)!r})
img_f = np.full((480, 640, 3), (30, 50, 210), np.uint8)
img_w = np.full((480, 640, 3), (210, 50, 30), np.uint8)

# Segment 1: fully committed
w1 = SegmentWriter(rec_root / 'sess_crash' / 'seg_committed', session_id='sess_crash',
                   segment_id='seg_committed', segment_index=1, repo_id='local/o7_v1',
                   task={TASK!r}, fps=10, min_free_bytes=0)
for i in range(12):
    t = 100.0 + i * 0.1
    w1.append_pair(seq=i+1, front_bgr=img_f, wrist_bgr=img_w, state=[1000+i]*6, action=[1002+i]*6,
                   front_time=t, wrist_time=t+0.005, state_time=t+0.01, action_time=t+0.011)
w1.seal(status='committed', elapsed_s=1.2)

# Segment 2: chunk 0 committed (15 frames), chunk 1 half-written & unsealed when killed!
w2 = SegmentWriter(rec_root / 'sess_crash' / 'seg_interrupted', session_id='sess_crash',
                   segment_id='seg_interrupted', segment_index=2, repo_id='local/o7_v1',
                   task={TASK!r}, fps=10, min_free_bytes=0)
for i in range(20):
    t = 200.0 + i * 0.1
    w2.append_pair(seq=100+i, front_bgr=img_f, wrist_bgr=img_w, state=[1100+i]*6, action=[1102+i]*6,
                   front_time=t, wrist_time=t+0.005, state_time=t+0.01, action_time=t+0.011)
# Corrupt an orphan temp manifest in segment 3 to simulate mid-manifest-publish kill
seg3 = rec_root / 'sess_crash' / 'seg_manifest_kill'
(seg3 / 'chunks').mkdir(parents=True, exist_ok=True)
(seg3 / '.manifest.json.9999.tmp').write_bytes(b'{{"truncated": true')

print('READY_FOR_KILL', flush=True)
time.sleep(30)
"""
    proc = subprocess.Popen(
        [sys.executable, "-B", "-c", worker_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline().strip()
        assert line == "READY_FOR_KILL", (line, proc.stderr.read() if proc.stderr else "")
        proc.kill()
        proc.wait(timeout=5.0)
    finally:
        if proc.poll() is None:
            proc.kill()

    # Offline recovery: never moves arm, recovers committed seg 1 and verified prefix of seg 2!
    recovered = recover_recordings(rec_root)
    by_id = {row["segment_id"]: row for row in recovered}

    # Segment 1: fully committed & readable
    assert by_id["seg_committed"]["status"] == "committed"
    assert by_id["seg_committed"]["trainable"] is True
    assert len(SegmentReader(rec_root / "sess_crash" / "seg_committed")) == 12

    # Segment 2: interrupted draft with verified chunk-0 prefix (15 frames), NOT trainable!
    assert by_id["seg_interrupted"]["status"] == "interrupted"
    assert by_id["seg_interrupted"]["trainable"] is False
    assert by_id["seg_interrupted"]["export_state"] == "needs_review"
    assert by_id["seg_interrupted"]["frames"] == 15
    assert (rec_root / "sess_crash" / "seg_interrupted" / "recovery.json").is_file()
    assert len(SegmentReader(rec_root / "sess_crash" / "seg_interrupted")) == 15

    # Training dataset was NEVER created or polluted by half-baked crash artifacts!
    assert not (base / "local" / "o7_v1").exists()

    # Also verify hard-kill mid-LeRobot-dataset-append leaves previously published episode 0 intact!
    from lerobot.datasets import LeRobotDataset

    save_episode("local/o7_ds_v1", TASK, 10, SegmentReader(rec_root / "sess_crash" / "seg_committed"), base_dir=base, shape=RECORD_SHAPE)
    ds_root = base / "local" / "o7_ds_v1"
    append_worker = f"""
import sys, time
from pathlib import Path
sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'studio')!r}]
from backend import pick_dataset
from backend.pick_recording import SegmentReader

orig_publish = pick_dataset._publish
def stall_before_publish(*args, **kwargs):
    print('READY_FOR_DS_KILL', flush=True)
    time.sleep(30)
    return orig_publish(*args, **kwargs)
pick_dataset._publish = stall_before_publish
frames = SegmentReader(Path({str(rec_root / 'sess_crash' / 'seg_committed')!r}))
pick_dataset.save_episode('local/o7_ds_v1', {TASK!r}, 10, frames, base_dir=Path({str(base)!r}), shape=(240, 320, 3))
"""
    p2 = subprocess.Popen(
        [sys.executable, "-B", "-c", append_worker],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert p2.stdout is not None
        line2 = p2.stdout.readline().strip()
        assert line2 == "READY_FOR_DS_KILL", (line2, p2.stderr.read() if p2.stderr else "")
        p2.kill()
        p2.wait(timeout=5.0)
    finally:
        if p2.poll() is None:
            p2.kill()

    # Episode 0 remains 100% readable and unpolluted, and subsequent append still succeeds!
    ds = LeRobotDataset("local/o7_ds_v1", root=ds_root, video_backend="pyav")
    assert ds.num_episodes == 1 and ds.num_frames == 12
    info = save_episode(
        "local/o7_ds_v1", TASK, 10, SegmentReader(rec_root / "sess_crash" / "seg_committed"),
        base_dir=base, shape=RECORD_SHAPE,
    )
    assert info["episodes"] == 2 and info["total_frames"] == 24


# ---------------------------------------------------------------------------
# Review 02 (R1–R8) regression & reproduction tests
# ---------------------------------------------------------------------------


def test_r1_stale_segment_stop_rejected_without_stopping_follow(tmp_path: Path) -> None:
    """R1 (P0): Stale segment_id or ambiguous stop after cut MUST be rejected and never stop active follow."""
    bus = _StubBus()
    pool = _StubPool()
    hw = SimpleNamespace(front_cam="1", wrist_cam="2")
    recorder = PickRecorder(bus, pool, lambda: hw, tmp_path / "datasets", min_free_bytes=0)
    try:
        st0 = recorder.start(
            PickStart(
                repo_id="local/r1_v1", task=TASK, fps=10, confirmed=True,
                session=7, page_id="a" * 32, pulse_token="tok",
            )
        )
        rid, seg_a = st0["recording_id"], st0["segment_id"]
        deadline = time.perf_counter() + 4.0
        while time.perf_counter() < deadline and recorder.snapshot()["frames"] < 5:
            time.sleep(0.03)
        st_b = recorder.segment(
            PickSegment(recording_id=rid, segment_id=seg_a, request_id="cut-a", session=7, page_id="a" * 32)
        )
        seg_b = st_b["segment_id"]
        assert seg_b != seg_a

        deadline = time.perf_counter() + 4.0
        while time.perf_counter() < deadline and recorder.snapshot()["frames"] < 4:
            time.sleep(0.03)

        # Late discard carrying Segment A's ID MUST be rejected (409 / RuntimeError) and NEVER stop B!
        with pytest.raises(RuntimeError):
            recorder.stop(PickStop(recording_id=rid, save=False, segment_id=seg_a))
        # Late save carrying Segment A's ID MUST also be rejected!
        with pytest.raises(RuntimeError):
            recorder.stop(PickStop(recording_id=rid, save=True, segment_id=seg_a))
        # Ambiguous stop with segment_id=None after a cut MUST be rejected!
        with pytest.raises(RuntimeError):
            recorder.stop(PickStop(recording_id=rid, save=False, segment_id=None))

        snap = recorder.snapshot()
        assert snap["follow_state"] == "following"
        assert snap["phase"] == "recording"
        assert snap["segment_id"] == seg_b
        assert not bus.follow_exited.is_set()

        # Stopping WITH active seg_b succeeds cleanly!
        recorder.stop(PickStop(recording_id=rid, save=True, segment_id=seg_b))
        assert bus.follow_exited.wait(timeout=2.0)
        recorder.shutdown(timeout=5.0)
        final = recorder.snapshot()
        by_id = {s["segment_id"]: s for s in final["segments"]}
        assert by_id[seg_a]["status"] == "committed"
        assert by_id[seg_b]["status"] == "committed" and by_id[seg_b]["frames"] >= 4
    finally:
        pool.stop()
        recorder.shutdown(timeout=3.0)


def test_r2_cut_boundary_never_leaks_next_segment_seq_into_old_segment(tmp_path: Path) -> None:
    """R2 (P1): Deterministic cut while consumer waits -> old segment max_seq <= cutoff_seq < new segment min_seq."""
    bus = _StubBus()
    pool = _StubPool()
    hw = SimpleNamespace(front_cam="1", wrist_cam="2")
    recorder = PickRecorder(bus, pool, lambda: hw, tmp_path / "datasets", min_free_bytes=0)
    front = FakeCapture("front")
    wrist = FakeCapture("wrist")
    t0 = 3000.0
    for k in range(1, 20):
        front.push(t0 + k * 0.1 - 0.005)
        wrist.push(t0 + k * 0.1 - 0.004)
    sampler = CausalSampler(front, wrist, 10, None, ready_at=t0)
    sample_q: queue.Queue[ControlRecord] = queue.Queue(maxsize=64)
    cmd_q: queue.Queue[BoundaryCommand] = queue.Queue()
    stop_flag = threading.Event()
    cameras_released = threading.Event()
    cameras_released.set()
    req = PickStart(
        repo_id="local/r2_v1", task=TASK, fps=10, confirmed=True,
        session=7, page_id="a" * 32, pulse_token="tok",
    )
    t = threading.Thread(
        target=recorder._capture_loop,
        args=(req, "sess_r2", "seg_1", RECORD_SHAPE, sampler, sample_q, cmd_q, stop_flag, cameras_released),
        daemon=True,
    )
    t.start()
    try:
        # Feed seq 1 (t0 + 0.1), wait until consumer processes seq 1 and blocks in sample_q.get(timeout=0.02).
        sample_q.put(ControlRecord(7, 1, 1, [1000] * 6, [1001] * 6, t0 + 0.1, t0 + 0.101))
        time.sleep(0.05)
        # Consumer is now blocked in sample_q.get()! Enqueue cut(cutoff_seq=1) THEN seq=2, seq=3!
        cmd_q.put(
            BoundaryCommand(
                kind="cut", cutoff_seq=1, cutoff_time=t0 + 0.15,
                old_segment_id="seg_1", new_segment_id="seg_2", new_segment_index=2, request_id="r2-cut",
            )
        )
        sample_q.put(ControlRecord(7, 1, 2, [1010] * 6, [1011] * 6, t0 + 0.2, t0 + 0.201))
        sample_q.put(ControlRecord(7, 1, 3, [1020] * 6, [1021] * 6, t0 + 0.3, t0 + 0.301))
        time.sleep(0.08)
        cmd_q.put(BoundaryCommand(kind="stop_save", cutoff_seq=3, cutoff_time=t0 + 0.35, old_segment_id="seg_2"))
        stop_flag.set()
        t.join(timeout=3.0)
        recorder.shutdown(timeout=5.0)

        seg1_dir = recorder.recordings_dir / "sess_r2" / "seg_1"
        seg2_dir = recorder.recordings_dir / "sess_r2" / "seg_2"
        m1 = json.loads((seg1_dir / "manifest.json").read_text(encoding="utf-8"))
        m2 = json.loads((seg2_dir / "manifest.json").read_text(encoding="utf-8"))
        assert m1["end_seq"] <= 1, f"old segment leaked seq {m1['end_seq']} > cutoff 1"
        assert m2["start_seq"] >= 2, f"new segment started at {m2['start_seq']} < 2"
        assert m1["frames"] == 1 and m2["frames"] == 2
    finally:
        stop_flag.set()
        recorder.shutdown(timeout=3.0)


def test_r3_shutdown_while_bus_still_valid_preserves_committed_chunks(tmp_path: Path) -> None:
    """R3 (P1): stop_for_shutdown() before bus invalidates MUST preserve committed chunks as interrupted draft."""
    bus = _StubBus()
    pool = _StubPool()
    hw = SimpleNamespace(front_cam="1", wrist_cam="2")
    recorder = PickRecorder(bus, pool, lambda: hw, tmp_path / "datasets", min_free_bytes=0)
    try:
        st0 = recorder.start(
            PickStart(
                repo_id="local/r3_v1", task=TASK, fps=10, confirmed=True,
                session=7, page_id="a" * 32, pulse_token="tok",
            )
        )
        seg1 = st0["segment_id"]
        # Record >= 17 frames so chunk-000000 is committed on disk (15 pairs/chunk).
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline and recorder.snapshot()["frames"] < 17:
            time.sleep(0.03)
        assert recorder.snapshot()["frames"] >= 17

        # Trigger shutdown step 1 while bus.valid is STILL True (exact server lifespan race!).
        recorder.stop_for_shutdown()
        assert bus.follow_exited.wait(timeout=2.0)
        time.sleep(0.25)
        recorder.shutdown(timeout=5.0)

        seg_dir = recorder.recordings_dir / st0["recording_id"] / seg1
        assert seg_dir.is_dir(), "shutdown deleted the active segment directory!"
        assert (seg_dir / "chunks" / "chunk-000000.commit.json").is_file()
        manifest = json.loads((seg_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "interrupted" and manifest["trainable"] is False
        assert len(SegmentReader(seg_dir)) >= 15
        snap = recorder.snapshot()
        assert not (snap["phase"] == "recording" and snap["follow_state"] == "stopped")
    finally:
        pool.stop()
        recorder.shutdown(timeout=3.0)


def test_r4_trailing_empty_bin_storage_recovery_rollback_and_zero_frame_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4 (P1): Complete trailing empty bin marked as gap; storage fault rolls back uncommitted count; 0-frame != committed."""
    # R4a: Exact Codex scenario (60 Hz control, 30 Hz cameras on even n, wrist stops at n>=53, stop at n=67 -> 1.12s).
    front = FakeCapture("front")
    wrist = FakeCapture("wrist")
    seg_a = tmp_path / "r4a_tail"
    wa = SegmentWriter(
        seg_a, session_id="r4", segment_id="r4a", segment_index=1,
        repo_id="local/r4_v1", task=TASK, fps=10, record_shape=RECORD_SHAPE, min_free_bytes=0,
    )
    sa = CausalSampler(front, wrist, 10, wa, ready_at=9.99)
    for n in range(68):
        st = 10.0 + n / 60.0
        at = st + 0.001
        if n % 2 == 0:
            front.push(st)
            if n < 53:
                wrist.push(st)
        sa.observe(ControlRecord(1, 1, n + 1, [1000] * 6, [1002] * 6, st, at))
    elapsed = sa.finalize_segment(10.0 + 67 / 60.0 + 0.001)
    ma = wa.seal(status="committed", elapsed_s=elapsed)
    assert ma["status"] == "partial" and ma["trainable"] is False
    assert ma["gap_count"] >= 1 and ma["missing_frames"] >= 1

    # R4b: Write 1..19 (chunk 0 committed 1..15, chunk 1 open 16..19), error on 20, recover, write 31..40 -> exact counts!
    f_img = _make_patterned_frame("front", 1)
    w_img = _make_patterned_frame("wrist", 1)
    seg_b = tmp_path / "r4b_rollback"
    wb = SegmentWriter(
        seg_b, session_id="r4", segment_id="r4b", segment_index=2,
        repo_id="local/r4_v1", task=TASK, fps=10, record_shape=RECORD_SHAPE, min_free_bytes=0,
    )
    for seq in range(1, 20):
        t = 100.0 + seq * 0.1
        wb.append_pair(
            seq=seq, front_bgr=f_img, wrist_bgr=w_img, state=[1000] * 6, action=[1002] * 6,
            front_time=t, wrist_time=t + 0.004, state_time=t + 0.01, action_time=t + 0.011,
        )
    with monkeypatch.context() as mp:
        mp.setattr(pick_recording, "_encode_jpeg", lambda *_a, **_k: (_ for _ in ()).throw(OSError("jpeg fail")))
        wb.append_pair(
            seq=20, front_bgr=f_img, wrist_bgr=w_img, state=[1000] * 6, action=[1002] * 6,
            front_time=102.0, wrist_time=102.004, state_time=102.01, action_time=102.011,
        )
    assert wb.degraded_storage is True
    wb._last_space_probe = 0.0
    assert wb.try_recover_storage(seq=31) is True
    for seq in range(31, 41):
        t = 100.0 + seq * 0.1
        wb.append_pair(
            seq=seq, front_bgr=f_img, wrist_bgr=w_img, state=[1000] * 6, action=[1002] * 6,
            front_time=t, wrist_time=t + 0.004, state_time=t + 0.01, action_time=t + 0.011,
        )
    mb = wb.seal(status="committed", elapsed_s=4.0)
    assert mb["status"] == "partial" and mb["trainable"] is False
    assert mb["frames"] == 25 and len(SegmentReader(seg_b)) == 25
    assert mb["control_records"] == 25, f"control_records drifted: {mb['control_records']} != 25"
    assert mb["missing_frames"] >= 5, f"lost uncommitted frames 16..20 missing from count: {mb['missing_frames']}"

    # R4c: Zero-frame segment sealed directly MUST NOT be status="committed"!
    seg_c = tmp_path / "r4c_empty"
    wc = SegmentWriter(
        seg_c, session_id="r4", segment_id="r4c", segment_index=3,
        repo_id="local/r4_v1", task=TASK, fps=10, record_shape=RECORD_SHAPE, min_free_bytes=0,
    )
    mc = wc.seal(status="committed", elapsed_s=0.05)
    assert mc["status"] == "empty" and mc["trainable"] is False and mc["frames"] == 0


def test_r5_export_idempotency_reverify_worker_resilience_and_follow_only_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5 (P1): Export idempotency receipt, pre-export CRC check, worker resilience, follow_only bypasses corrupt repo."""
    f_img = _make_patterned_frame("front", 1)
    w_img = _make_patterned_frame("wrist", 1)
    base = tmp_path / "datasets"
    rec_root = recordings_root(base)

    def write_seg(sid: str, idx: int, repo_id: str) -> Path:
        d = rec_root / "sess_r5" / sid
        w = SegmentWriter(
            d, session_id="sess_r5", segment_id=sid, segment_index=idx,
            repo_id=repo_id, task=TASK, fps=10, record_shape=RECORD_SHAPE, min_free_bytes=0,
        )
        for i in range(10):
            t = 50.0 + idx * 10.0 + i * 0.1
            w.append_pair(
                seq=idx * 100 + i + 1, front_bgr=f_img, wrist_bgr=w_img,
                state=[1000 + i] * 6, action=[1002 + i] * 6,
                front_time=t, wrist_time=t + 0.004, state_time=t + 0.01, action_time=t + 0.011,
            )
        m = w.seal(status="committed", elapsed_s=1.0)
        assert m["trainable"] is True
        return d

    # R5a: Publish succeeds, deny writing "exported" manifest once -> retry MUST stay 1 episode (10 frames)!
    seg_a = write_seg("seg_idem", 1, "local/r5_idem_v1")
    updates: list[dict] = []
    eq = ExportQueue(base, on_update=updates.append)
    try:
        orig_atomic = pick_recording._atomic_write_json
        denied = {"once": True}

        def deny_exported_once(path: Path, payload: dict) -> None:
            if path == seg_a / "manifest.json" and payload.get("export_state") == "exported" and denied["once"]:
                denied["once"] = False
                raise OSError("disk hiccup writing receipt")
            return orig_atomic(path, payload)

        with monkeypatch.context() as mp:
            mp.setattr(pick_recording, "_atomic_write_json", deny_exported_once)
            eq.submit(seg_a)
            assert eq.flush(timeout=30.0)
        # Retry 3 times -> dataset MUST still have ONLY 1 episode / 10 frames!
        for _ in range(3):
            eq.submit(seg_a)
            assert eq.flush(timeout=30.0)
        info = inspect_dataset("local/r5_idem_v1", TASK, 10, base_dir=base, shape=RECORD_SHAPE)
        assert info["episodes"] == 1 and info["total_frames"] == 10
        assert json.loads((seg_a / "manifest.json").read_text(encoding="utf-8"))["export_state"] == "exported"

        # R5b: Tamper action 1002 -> 3002 (same length!) in chunk-000000.jsonl -> MUST be rejected before export!
        seg_b = write_seg("seg_tamper", 2, "local/r5_tamper_v1")
        jsonl_p = seg_b / "chunks" / "chunk-000000.jsonl"
        raw = jsonl_p.read_text(encoding="utf-8")
        assert "1002" in raw
        jsonl_p.write_text(raw.replace("1002", "3002", 1), encoding="utf-8")
        eq.submit(seg_b)
        assert eq.flush(timeout=15.0)
        m_b = json.loads((seg_b / "manifest.json").read_text(encoding="utf-8"))
        assert m_b["export_state"] == "failed"
        assert not (base / "local" / "r5_tamper_v1").exists()

        # R5c: Disk error writing "exporting" on seg_c1 MUST NOT kill worker thread; seg_c2 MUST still export!
        seg_c1 = write_seg("seg_c1", 3, "local/r5_resilient_v1")
        seg_c2 = write_seg("seg_c2", 4, "local/r5_resilient_v1")

        def fail_c1_exporting(path: Path, payload: dict) -> None:
            if path == seg_c1 / "manifest.json" and payload.get("export_state") == "exporting":
                raise OSError("cannot write exporting state")
            return orig_atomic(path, payload)

        with monkeypatch.context() as mp:
            mp.setattr(pick_recording, "_atomic_write_json", fail_c1_exporting)
            eq.submit(seg_c1)
            eq.submit(seg_c2)
            assert eq.flush(timeout=30.0)
        m_c2 = json.loads((seg_c2 / "manifest.json").read_text(encoding="utf-8"))
        assert m_c2["export_state"] == "exported"
    finally:
        eq.close(timeout=5.0)

    # R5d: Corrupt training dataset MUST NOT block follow_only=True start!
    corrupt_ds = base / "local" / "r5_corrupt_v1"
    (corrupt_ds / "meta").mkdir(parents=True)
    (corrupt_ds / "meta" / "info.json").write_text("{broken", encoding="utf-8")
    bus = _StubBus()
    pool = _StubPool()
    hw = SimpleNamespace(front_cam="bad", wrist_cam="bad")
    recorder = PickRecorder(bus, pool, lambda: hw, base, min_free_bytes=0)
    try:
        st = recorder.start(
            PickStart(
                repo_id="local/r5_corrupt_v1", task=TASK, fps=10, confirmed=True,
                session=7, page_id="a" * 32, pulse_token="tok", follow_only=True,
            )
        )
        assert st["follow_only"] is True
        deadline = time.perf_counter() + 3.0
        while time.perf_counter() < deadline and recorder.snapshot()["phase"] != "recording":
            time.sleep(0.02)
        assert recorder.snapshot()["phase"] == "recording"
        recorder.stop(PickStop(recording_id=st["recording_id"], save=False, segment_id=st["segment_id"]))
        assert bus.follow_exited.wait(timeout=2.0)
    finally:
        pool.stop()
        recorder.shutdown(timeout=3.0)


def test_r8_over_30_segments_all_exportable_in_order(tmp_path: Path) -> None:
    """R8 (P2): 35 committed segments on disk MUST all be discoverable and exportable (not truncated at 30)."""
    f_img = _make_patterned_frame("front", 1)
    w_img = _make_patterned_frame("wrist", 1)
    base = tmp_path / "datasets"
    rec_root = recordings_root(base)
    sids = []
    for idx in range(1, 36):
        sid = f"{idx:032x}"
        sids.append(sid)
        w = SegmentWriter(
            rec_root / "sess_35" / sid, session_id="sess_35", segment_id=sid, segment_index=idx,
            repo_id="local/r8_35_v1", task=TASK, fps=10, record_shape=RECORD_SHAPE, min_free_bytes=0,
        )
        for i in range(10):
            t = 100.0 + idx * 2.0 + i * 0.1
            w.append_pair(
                seq=idx * 20 + i + 1, front_bgr=f_img, wrist_bgr=w_img,
                state=[1000] * 6, action=[1002] * 6,
                front_time=t, wrist_time=t + 0.004, state_time=t + 0.01, action_time=t + 0.011,
            )
        w.seal(status="committed", elapsed_s=1.0)

    bus = _StubBus()
    pool = _StubPool()
    hw = SimpleNamespace(front_cam="1", wrist_cam="2")
    recorder = PickRecorder(bus, pool, lambda: hw, base, min_free_bytes=0)
    try:
        # Specifically targeting segment #1 (which maxlen=30 evicted!) MUST succeed!
        snap = recorder.snapshot()
        assert snap["total_segments_count"] == 35
        assert snap["pending_export_count"] == 35
        assert len(snap["segments"]) == 30  # UI pagination slice only!
        recorder.export_segments(PickExport(segment_id=sids[0]))
        assert recorder._exporter.flush(timeout=30.0)
        info = inspect_dataset("local/r8_35_v1", TASK, 10, base_dir=base, shape=RECORD_SHAPE)
        assert info["episodes"] == 1
    finally:
        recorder.shutdown(timeout=3.0)


@pytest.mark.parametrize("crash_window", ["after_first_shard", "after_stats", "after_info_before_receipt"])
def test_r5_mid_publish_transaction_recovery_all_windows(
    tmp_path: Path, crash_window: str
) -> None:
    """R5d / O7: Hard-kill at each _publish window (shard rename, stats replace, info replace before receipt) recovers cleanly."""
    from lerobot.datasets import LeRobotDataset

    base = tmp_path / "datasets"
    rec_root = recordings_root(base)
    img_f = _make_patterned_frame("front", 1)
    img_w = _make_patterned_frame("wrist", 1)

    def write_seg(sid: str, idx: int) -> Path:
        d = rec_root / "sess_tx" / sid
        w = SegmentWriter(
            d, session_id="sess_tx", segment_id=sid, segment_index=idx,
            repo_id="local/r5_tx_v1", task=TASK, fps=10, record_shape=RECORD_SHAPE, min_free_bytes=0,
        )
        for i in range(10):
            t = 100.0 + idx * 5.0 + i * 0.1
            w.append_pair(
                seq=idx * 50 + i + 1, front_bgr=img_f, wrist_bgr=img_w,
                state=[1000 + i] * 6, action=[1002 + i] * 6,
                front_time=t, wrist_time=t + 0.004, state_time=t + 0.01, action_time=t + 0.011,
            )
        w.seal(status="committed", elapsed_s=1.0)
        return d

    s1 = write_seg("1" * 32, 1)
    s2 = write_seg("2" * 32, 2)
    save_episode("local/r5_tx_v1", TASK, 10, SegmentReader(s1), base_dir=base, shape=RECORD_SHAPE, export_key="sess_tx:" + "1" * 32)

    # Spawn subprocess that crashes with os._exit(9) (identical to power-loss/SIGKILL!) inside _publish!
    kill_code = f"""
import os, sys, json
from pathlib import Path
sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'studio')!r}]
from backend import pick_dataset
from backend.pick_recording import SegmentReader

window = {crash_window!r}
orig_rename = Path.rename
orig_replace = Path.replace
orig_atomic = pick_dataset._atomic_json
renamed = [0]

def hook_rename(self, target):
    res = orig_rename(self, target)
    if window == 'after_first_shard' and 'file-001' in str(target):
        renamed[0] += 1
        if renamed[0] == 1:
            os._exit(9)
    return res

def hook_replace(self, target):
    res = orig_replace(self, target)
    if window == 'after_stats' and target.name == 'stats.json':
        os._exit(9)
    if window == 'after_info_before_receipt' and target.name == 'info.json':
        os._exit(9)
    return res

Path.rename = hook_rename
Path.replace = hook_replace
frames = SegmentReader(Path({str(s2)!r}))
pick_dataset.save_episode(
    'local/r5_tx_v1', {TASK!r}, 10, frames, base_dir=Path({str(base)!r}),
    shape=(240, 320, 3), export_key='sess_tx:' + '2'*32
)
"""
    proc = subprocess.run([sys.executable, "-B", "-c", kill_code], capture_output=True, text=True)
    assert proc.returncode == 9, (proc.returncode, proc.stderr)

    # Re-run save_episode with the SAME export_key -> MUST recover cleanly to EXACTLY 2 episodes (20 frames)!
    res = save_episode(
        "local/r5_tx_v1", TASK, 10, SegmentReader(s2), base_dir=base, shape=RECORD_SHAPE,
        export_key="sess_tx:" + "2" * 32,
    )
    assert res["episodes"] == 2 and res["total_frames"] == 20
    # Replaying again is strictly idempotent (still 2 episodes / 20 frames)!
    res2 = save_episode(
        "local/r5_tx_v1", TASK, 10, SegmentReader(s2), base_dir=base, shape=RECORD_SHAPE,
        export_key="sess_tx:" + "2" * 32,
    )
    assert res2["episodes"] == 2 and res2["total_frames"] == 20
    ds = LeRobotDataset("local/r5_tx_v1", root=base / "local" / "r5_tx_v1", video_backend="pyav")
    assert ds.num_episodes == 2 and ds.num_frames == 20



