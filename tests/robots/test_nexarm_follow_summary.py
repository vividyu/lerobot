"""Synthetic clocks and in-memory V1 buses for pick-follow diagnostics."""

from __future__ import annotations

from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import Mock

import pytest

from tests.robots.test_nexarm_studio_backend import NexArmBusManager, _connect_pc, _FakeBus

pytestmark = pytest.mark.dataset


@pytest.fixture
def manager(tmp_path: Path) -> NexArmBusManager:
    return NexArmBusManager(
        config_path=tmp_path / "cfg.json",
        traj_dir=tmp_path / "traj",
        cal_path=tmp_path / "cal.json",
        lightbox_path=tmp_path / "box.json",
        bus_factory=lambda port, **_: _FakeBus(port, is_leader=port == "SIM_L"),
        fault_log_dir=tmp_path / "faults",
        save_fault_snapshots=True,
    )


def _record(manager: NexArmBusManager, at: float, *, alignment: bool = False, gen: int = 7) -> None:
    actual = [2000] * 6
    previous = [2190 if alignment else 2003, *actual[1:]]
    manager._record_feedback_trace(
        motion_gen=gen,
        stage="平滑对齐" if alignment else "正式跟随",
        actual=actual,
        previous_command=previous,
        command=previous,
        leader_mapped=None if alignment else previous,
        read_ms=40.0 if alignment else 6.0,
        write_ms=9.0 if alignment else 1.0,
        gap_after_write_ms=0.02 if alignment else 17.0,
        tcp={"x_mm": at, "y_mm": 0.0, "z_mm": 100.0},
        recorded_at=at,
    )


def _snapshot(
    manager: NexArmBusManager, *, stage: str = "正式跟随", started_at: float = 99.5
) -> dict[str, Any]:
    return manager._build_fault_snapshot(
        pre_fault_gen=7,
        pre_fault_label="抓取示教",
        pre_fault_port="SIM_F",
        failed_at=100.0,
        read_started=99.994,
        sample=None,
        cause=RuntimeError("NexArm v1 position read failed: result 6"),
        stage=stage,
        started_at=started_at,
        gap_after_write_ms=None,
    )


def test_follow_statistics_exclude_alignment_samples(manager: NexArmBusManager) -> None:
    _record(manager, 99.0, alignment=True)
    for i in range(20):
        _record(manager, 99.5 + i / 40)

    snapshot = _snapshot(manager)
    # The trace preserves context across the transition. The summary describes the fault stage only.
    assert snapshot["frames"][0]["stage"] == "平滑对齐"
    summary = snapshot["summary"]
    assert summary["frame_count"] == 21 and summary["stage_frame_count"] == 20
    assert summary["actual_hz"] == pytest.approx(40)
    assert summary["duration_s"] == pytest.approx(0.5)
    assert summary["read_ms"]["max"] == 6 and summary["write_ms"]["max"] == 1
    assert summary["gap_after_write_ms"]["min"] == 17
    assert summary["max_tracking_error"]["abs_ticks"] == 3
    assert summary["last_tcp"] == snapshot["frames"][-1]["tcp"]


def test_slow_follow_exports_only_last_four_seconds(manager: NexArmBusManager) -> None:
    # At 32 Hz the last 160 observations span five seconds. Avoid real sleeps or timing tolerances.
    for i in range(160):
        _record(manager, 95.01 + i / 32)
    snapshot = _snapshot(manager, started_at=93.0)
    frames = snapshot["frames"]
    assert len(frames) == snapshot["summary"]["stage_frame_count"] == 128
    assert all(-4000 <= row["dt_ms"] <= 0 for row in frames)
    assert frames[0]["dt_ms"] == pytest.approx(-3990)
    assert snapshot["summary"]["actual_hz"] == pytest.approx(32)
    assert snapshot["summary"]["duration_s"] == pytest.approx(7)


def test_first_read_fault_never_reuses_previous_tcp(manager: NexArmBusManager) -> None:
    _record(manager, 95.99)  # Still in the buffer at 99.9, expired by the time the read fails.
    _record(manager, 99.9, gen=6)  # A fresh timestamp from another motion is also ineligible.
    assert manager._snapshot.tcp
    snapshot = _snapshot(manager, stage="初始读位")
    assert not snapshot["frames"]
    summary = snapshot["summary"]
    assert summary["last_tcp"] is None and summary["actual_hz"] is None
    assert summary["max_tracking_error"] is None and summary["gap_after_write_ms"]["min"] is None
    assert snapshot["fault"]["status_code"] == 6


@pytest.mark.parametrize("motion", ["点动", "轨迹录制", "按颜色分拣"])
def test_non_pick_motion_keeps_estop_without_teaching_trace(
    manager: NexArmBusManager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, motion: str
) -> None:
    monkeypatch.setattr(manager, "start_background_poll", lambda: None)
    _connect_pc(manager, connect_leader=motion == "轨迹录制")
    follower = manager._follower_bus
    manager._snapshot.motion_label = motion
    stops = follower.stop_count
    try:
        if motion == "按颜色分拣":
            read = Mock(side_effect=TimeoutError())
            monkeypatch.setattr(follower, "read_positions", read)
            manager.launch_sort(manager.sort_source(), Event(), manager.sort_read)
            worker = manager._motion_thread
            assert worker is not None
            worker.join(timeout=3.0)
            assert not worker.is_alive() and not follower.written_goals
            read.assert_called_once()
        else:
            # Ordinary trajectory recording also aligns to a leader before recording.
            start = list(follower.positions)
            read = Mock(side_effect=[start, TimeoutError()])
            monkeypatch.setattr(follower, "read_positions", read)
            with pytest.raises(RuntimeError, match="失去从臂位置反馈"):
                manager._stream_waypoints(follower, start, start, 0.05, alignment_leader=manager._leader_bus)
            assert read.call_count == 2 and follower.written_goals
        assert manager.get_snapshot()["estop"] and follower.stop_count == stops + 1
        assert not manager._feedback_trace
        assert manager._last_fault_snapshot is None and manager._fault_writer_thread is None
        assert not (tmp_path / "faults").exists()
    finally:
        manager.shutdown()
