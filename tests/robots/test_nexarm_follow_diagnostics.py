"""Offline OEM-simulator tests for 40 Hz follow pacing and observational fault black-box diagnostics."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "studio")]

from backend import bus_manager, server  # noqa: E402

from tests.robots.test_nexarm_pick_capture import STATUS, paired_studio, v1  # noqa: E402

pytestmark = pytest.mark.dataset
KEY = "NEXARM_FAULT_DIAGNOSTICS"


def _gateway_diagnostics(monkeypatch, directory: Path, enabled: bool) -> None:
    """Exercise create_app's real opt-in and injected bus, keeping all files under tmp_path."""
    create = v1.create_app
    monkeypatch.setenv(KEY, "true" if enabled else "false")

    def configured(*args, **kwargs):
        kwargs["audit_log_path"] = directory / "studio_audit.jsonl"
        return create(*args, **kwargs)

    monkeypatch.setattr(v1, "create_app", configured)


@pytest.mark.parametrize(
    "file_value,override,enabled,warn",
    [
        (None, None, False, False),
        ("true", None, True, False),
        ("false", "TRUE", True, False),
        ("true", "false", False, False),
        ("invalid", None, False, True),
    ],
)
def test_fault_diagnostics_env_opt_in(tmp_path, monkeypatch, file_value, override, enabled, warn):
    env = tmp_path / ".env"
    monkeypatch.setattr(server, "PROJECT_ENV", env)
    monkeypatch.delenv(KEY, raising=False)
    if file_value is not None:
        env.write_text(f"\ufeff{KEY}={file_value}\n", encoding="utf-8")
    if override is not None:
        monkeypatch.setenv(KEY, override)
    logs = server.LogHub()
    assert server.read_fault_diagnostics_mode(logs) is enabled
    assert len(logs.recent()) == int(warn)


def test_follow_pick_40hz_and_frozen_motion_constants(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert bus_manager.PICK_FOLLOW_HZ == 40
    assert bus_manager.qt.DEFAULT_SMOOTH_HZ == 60
    assert bus_manager.qt.TELEOP_MAX_STEP_TICKS == 220

    align_hz: list[int] = []
    fault_dir = tmp_path / "fault_logs"
    _gateway_diagnostics(monkeypatch, fault_dir, True)
    with paired_studio(monkeypatch, tmp_path, fast=True) as p:
        assert p.mgr._save_fault_snapshots and p.mgr._fault_log_dir == fault_dir
        before = {f.name: f.read_bytes() for f in fault_dir.iterdir()}
        orig_align = p.mgr._stream_waypoints

        def spy_align(*args, **kwargs):
            align_hz.append(kwargs.get("hz", bus_manager.qt.DEFAULT_SMOOTH_HZ))
            return orig_align(*args, **kwargs)

        monkeypatch.setattr(p.mgr, "_stream_waypoints", spy_align)
        assert p.start().status_code == 200
        p.wait("recording")
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 2.0:
            p.pulse()
            time.sleep(0.03)
        t1 = time.perf_counter()
        assert p.stop(False).status_code == 200
        p.wait("discarded")

        # Alignment remains at original 60 Hz; formal follow runs at ~40 Hz.
        assert align_hz == [60]
        follow_writes = [t for t, _, _ in p.cmd97_events if t0 <= t < t1]
        hz = len(follow_writes) / (t1 - t0)
        assert 32.0 <= hz <= 44.0, f"expected ~40 Hz formal follow, got {hz:.2f} Hz"
        # Normal no-fault run must never write snapshot files even when diagnostics are opted in.
        assert before == {f.name: f.read_bytes() for f in fault_dir.iterdir()}
        assert p.mgr._last_fault_snapshot is None


@pytest.mark.parametrize("fast", [True, False], ids=["fast", "normal"])
@pytest.mark.parametrize("save_snapshots", [False, True], ids=["memory_only", "save_json"])
def test_status6_fault_records_blackbox_causal_tracking_error_and_zero_post_fault_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fast: bool, save_snapshots: bool
) -> None:
    logs: list[tuple[str, str]] = []
    fault_dir = tmp_path / "fault_logs"
    _gateway_diagnostics(monkeypatch, fault_dir, save_snapshots)
    with paired_studio(monkeypatch, tmp_path, fast=fast) as p:
        assert p.mgr._save_fault_snapshots is save_snapshots
        orig_log = p.mgr._log_cb

        def capture_log(msg: str, level: str = "info") -> None:
            logs.append((level, msg))
            if orig_log is not None:
                orig_log(msg, level)

        p.mgr._log_cb = capture_log
        assert p.start().status_code == 200
        p.wait("recording")
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.55:
            p.pulse()
            time.sleep(0.03)
        pre_fault_gen = p.mgr._motion_gen
        # Trigger authentic firmware Result::Invalid (status code 6) via out-of-range AT32 J3 readback on OEM C++ simulator.
        p.sim.step("BIAS 0 0 -4095 0 0 0")
        deadline = time.perf_counter() + 3.0
        while p.api.get(STATUS).json()["phase"] != "error":
            assert time.perf_counter() < deadline
            time.sleep(0.02)
        writer = p.mgr._fault_writer_thread
        if writer is not None:
            writer.join(timeout=3.0)
            assert not writer.is_alive()

        # Immediate estop and zero subsequent CMD 97 writes.
        assert p.mgr.get_snapshot()["estop"] is True
        assert 0xE1 in p.sim.history
        assert 97 not in p.sim.history[p.sim.history.index(0xE1) + 1 :]
        assert p.mgr._motion_gen > pre_fault_gen

        snap = p.mgr._last_fault_snapshot
        assert snap is not None
        assert snap["motion_gen"] == pre_fault_gen
        assert snap["motion_label"] == "抓取示教"
        assert snap["follow_target_hz"] == 40
        assert snap["fault"]["cmd"] == 96
        assert snap["fault"]["category"] == "invalid_data"
        assert snap["fault"]["status_code"] == 6
        assert "状态码 6" in snap["fault"]["reason"]
        assert snap["fault"]["elapsed_ms"] is not None

        summary = snap["summary"]
        assert summary["stage"] == "正式跟随"
        assert summary["stage_frame_count"] >= 8
        assert summary["duration_s"] is not None and summary["duration_s"] > 0
        assert summary["actual_hz"] is not None and 25.0 <= summary["actual_hz"] <= 46.0
        assert summary["read_ms"]["p50"] is not None and summary["read_ms"]["max"] is not None
        assert summary["write_ms"]["p50"] is not None
        assert summary["gap_after_write_ms"]["min"] is not None
        assert summary["max_tracking_error"] is not None
        assert set(summary["last_tcp"]) >= {"x_mm", "y_mm", "z_mm"}

        follow_frames = [f for f in snap["frames"] if f["stage"] == "正式跟随"]
        assert len(follow_frames) >= 8
        for frame in follow_frames:
            assert set(frame) >= {
                "dt_ms",
                "t_mono",
                "stage",
                "leader_mapped",
                "actual",
                "previous_command",
                "command",
                "read_ms",
                "write_ms",
                "gap_after_write_ms",
                "tracking_error",
                "tcp",
            }
            assert frame["dt_ms"] <= 0.0
            assert frame["previous_command"] is not None
            assert frame["tracking_error"] == [
                frame["previous_command"][i] - frame["actual"][i] for i in range(6)
            ]

        raw_json = json.dumps(snap, ensure_ascii=False)
        for forbidden in ("challenge", "pulse_token", "page_id"):
            assert forbidden not in raw_json

        diag_logs = [msg for _, msg in logs if "[诊断现场]" in msg]
        assert diag_logs
        assert any("状态码 6" in msg and "正式跟随" in msg for msg in diag_logs)
        for msg in diag_logs:
            for speculative in ("过载", "堵转", "线束松动"):
                assert speculative not in msg

        if save_snapshots:
            files = list(fault_dir.glob("feedback_fault_*.json"))
            assert len(files) == 1
            persisted = json.loads(files[0].read_text(encoding="utf-8"))
            assert persisted["motion_gen"] == pre_fault_gen
            assert persisted["fault"]["status_code"] == 6
            assert len(persisted["frames"]) == len(snap["frames"])
        else:
            assert not list(fault_dir.glob("feedback_fault_*"))


def test_timeout_fault_classification_and_zero_post_fault_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    logs: list[tuple[str, str]] = []
    with paired_studio(monkeypatch, tmp_path, fast=True) as p:
        orig_log = p.mgr._log_cb
        p.mgr._log_cb = lambda msg, level="info": (
            logs.append((level, msg)),
            orig_log and orig_log(msg, level),
        )
        assert p.start().status_code == 200
        p.wait("recording")
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.35:
            p.pulse()
            time.sleep(0.03)
        pre_fault_gen = p.mgr._motion_gen

        # Drop real CMD 96 serial reply on the OEM simulator so NexArmMotorsBus raises a genuine timeout.
        p.sim.drop = 96
        deadline = time.perf_counter() + 3.0
        while p.api.get(STATUS).json()["phase"] != "error":
            assert time.perf_counter() < deadline
            time.sleep(0.02)

        assert p.mgr.get_snapshot()["estop"] is True
        assert 0xE1 in p.sim.history
        assert 97 not in p.sim.history[p.sim.history.index(0xE1) + 1 :]
        snap = p.mgr._last_fault_snapshot
        assert snap is not None
        assert snap["motion_gen"] == pre_fault_gen
        assert snap["fault"]["category"] == "timeout"
        assert snap["fault"]["status_code"] is None
        assert snap["fault"]["reason"] == "等待有效位置回复超时"
        assert any("[诊断现场]" in msg and "等待有效位置回复超时" in msg for _, msg in logs)


def test_fault_snapshot_disk_failure_never_blocks_estop_or_masks_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    logs: list[tuple[str, str]] = []
    with paired_studio(monkeypatch, tmp_path, fast=True) as p:
        fault_dir = tmp_path / "readonly_logs"
        p.mgr._fault_log_dir = fault_dir
        p.mgr._save_fault_snapshots = True
        orig_log = p.mgr._log_cb
        p.mgr._log_cb = lambda msg, level="info": (
            logs.append((level, msg)),
            orig_log and orig_log(msg, level),
        )
        orig_write_text = Path.write_text

        def fail_fault_write(self, *args, **kwargs):
            if self.parent == fault_dir:
                raise PermissionError("simulated read-only log directory")
            return orig_write_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", fail_fault_write)
        assert p.start().status_code == 200
        p.wait("recording")
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.35:
            p.pulse()
            time.sleep(0.03)

        p.sim.step("BIAS 0 0 -4095 0 0 0")
        deadline = time.perf_counter() + 3.0
        while p.api.get(STATUS).json()["phase"] != "error":
            assert time.perf_counter() < deadline
            time.sleep(0.02)
        writer = p.mgr._fault_writer_thread
        assert writer is not None
        writer.join(timeout=3.0)
        assert not writer.is_alive()

        assert p.mgr.get_snapshot()["estop"] is True
        assert 0xE1 in p.sim.history
        assert 97 not in p.sim.history[p.sim.history.index(0xE1) + 1 :]
        assert "状态码 6" in p.api.get(STATUS).json()["error"]
        assert any("故障快照写入失败" in msg for _, msg in logs)


def test_fault_snapshot_retention_caps_at_30(tmp_path: Path) -> None:
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    unrelated = logs_dir / "feedback_fault_000_manual_backup.json"
    unrelated.write_text("keep", encoding="utf-8")
    for i in range(35):
        (logs_dir / f"feedback_fault_20270101_0000{i:02d}_000.json").write_text("{}", encoding="utf-8")
    mgr = bus_manager.NexArmBusManager(
        config_path=tmp_path / "cfg.json",
        traj_dir=tmp_path / "traj",
        cal_path=tmp_path / "cal.json",
        lightbox_path=tmp_path / "box.json",
        fault_log_dir=logs_dir,
        save_fault_snapshots=True,
    )
    target = logs_dir / "feedback_fault_20270106_160814_576.json"
    mgr._persist_fault_snapshot_async({"ok": True}, target)
    assert mgr._fault_writer_thread is not None
    mgr._fault_writer_thread.join(timeout=3.0)
    assert unrelated.read_text(encoding="utf-8") == "keep"
    remaining = sorted(p.name for p in logs_dir.glob("feedback_fault_*.json") if p != unrelated)
    assert len(remaining) == 30
    assert target.name in remaining
    assert "feedback_fault_20270101_000000_000.json" not in remaining


def test_unknown_driver_message_not_exported():
    failure = OSError("page_id=mock pulse_token=mock challenge=mock")
    category, code, reason = bus_manager._feedback_failure_info(None, failure)
    assert category == "serial_io" and code is None
    assert reason == "串口读写异常"
