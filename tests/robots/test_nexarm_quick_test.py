#!/usr/bin/env python

"""Unit tests for NexArm quick robot motion & test tool (`examples/nexarm/quick_test.py`)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "examples" / "nexarm" / "quick_test.py"
spec = importlib.util.spec_from_file_location("nexarm_quick_test", SCRIPT_PATH)
assert spec is not None and spec.loader is not None
quick_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quick_test)


class _FakeBus:
    """In-memory mock of NexArmMotorsBus recording all commands."""

    def __init__(self, initial_pose: list[int], *, fail_on_write_idx: int | None = None):
        self.connected = False
        self.in_bridge = False
        self.torque_calls: list[bool] = []
        self.writes: list[list[int]] = []
        self.current_pose = list(initial_pose)
        self.fail_on_write_idx = fail_on_write_idx
        self.read_count = 0

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def enter_lerobot_mode(self) -> None:
        self.in_bridge = True

    def exit_lerobot_mode(self) -> None:
        self.in_bridge = False

    def set_torque(self, enable: bool) -> None:
        self.torque_calls.append(bool(enable))

    def read_positions(self, retries: int = 3) -> list[int]:
        self.read_count += 1
        return list(self.current_pose)

    def write_positions(self, positions: list[int]) -> None:
        if self.fail_on_write_idx is not None and len(self.writes) == self.fail_on_write_idx:
            raise RuntimeError("Simulated serial write fault")
        self.writes.append(list(positions))
        self.current_pose = list(positions)


class TestSafetyHelpers:
    def test_clamp_raw_vs_follower_pose(self):
        # Leader raw clamp allows full [0, 4095] on joint 6 (does NOT force [1195, 2833])
        assert quick_test.clamp_raw_pose([-5, 5000, 1000, 2000, 2000, 800]) == [0, 4095, 1000, 2000, 2000, 800]
        # Follower clamp restricts joint 6 to [1195, 2833]
        assert quick_test.clamp_follower_pose([-5, 5000, 1000, 2000, 2000, 800]) == [0, 4095, 1000, 2000, 2000, 1195]
        assert quick_test.clamp_follower_pose([1000, 1000, 1000, 1000, 1000, 3200])[5] == 2833

    def test_read_verified_pose_discards_warmup_and_rejects_spikes(self):
        bus = MagicMock()
        # 1st call = warmup glitch, 2nd call = transient spike, 3rd call = clean pose
        bus.read_positions.side_effect = [
            [934, 3143, 1031, 4095, 544, 4095],
            [934, 3143, 1031, 4095, 2100, 2700],
            [994, 3142, 1012, 2039, 2176, 2715],
        ]
        with patch.object(quick_test.time, "sleep"):
            pos = quick_test.read_verified_pose(bus, warmup_discard=True, retries=3)
        assert pos == [994, 3142, 1012, 2039, 2176, 2715]
        assert bus.read_positions.call_count == 3

        # Persistent spike raises RuntimeError instead of letting robot move
        bad_bus = MagicMock()
        bad_bus.read_positions.return_value = [934, 3143, 1031, 4095, 544, 4095]
        with patch.object(quick_test.time, "sleep"):
            with pytest.raises(RuntimeError, match="极值毛刺"):
                quick_test.read_verified_pose(bad_bus, warmup_discard=True, retries=2)


class TestQuickMotionCommands:
    def test_test_leader_enables_moves_and_always_disables_torque(self, tmp_path):
        start_pose = [995, 738, 1003, 2044, 2178, 2019]
        fake_bus = _FakeBus(start_pose)

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=fake_bus),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["--config", str(tmp_path / "sorting.json"), "test-leader", "--port", "COM6", "-y"])

        assert rc == 0
        assert fake_bus.torque_calls == [True, False]
        assert not fake_bus.connected
        assert len(fake_bus.writes) > 20
        assert fake_bus.writes[-1] == start_pose
        # Verify Leader lifts UP (ID2 increases) BEFORE rotating wrist_roll (index 4)
        first_wrist_idx = next(i for i, wp in enumerate(fake_bus.writes) if wp[4] != start_pose[4])
        assert fake_bus.writes[first_wrist_idx][1] >= start_pose[1] + 200

    def test_test_leader_disables_torque_even_on_exception(self, tmp_path):
        start_pose = [995, 738, 1003, 2044, 2178, 2019]
        fake_bus = _FakeBus(start_pose, fail_on_write_idx=5)

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=fake_bus),
            patch.object(quick_test.time, "sleep"),
        ):
            with pytest.raises(RuntimeError, match="Simulated serial write fault"):
                quick_test.main(["--config", str(tmp_path / "sorting.json"), "test-leader", "--port", "COM6", "-y"])

        # Critical safety invariant: Leader torque MUST be released even after mid-motion fault
        assert fake_bus.torque_calls == [True, False]
        assert not fake_bus.connected

    def test_test_follower_keeps_torque_enabled_on_exit(self, tmp_path):
        start_pose = [994, 3142, 1012, 2039, 2176, 2715]
        fake_bus = _FakeBus(start_pose)

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=fake_bus),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["--config", str(tmp_path / "sorting.json"), "test-follower", "--port", "COM4", "-y"])

        assert rc == 0
        # Critical safety invariant: Follower torque MUST stay ON (never False)
        assert fake_bus.torque_calls == [True]
        assert False not in fake_bus.torque_calls
        assert not fake_bus.connected
        assert fake_bus.writes[-1] == start_pose
        # Verify Follower lifts UP (ID2 decreases) BEFORE rotating wrist_roll (index 4)
        first_wrist_idx = next(i for i, wp in enumerate(fake_bus.writes) if wp[4] != start_pose[4])
        assert fake_bus.writes[first_wrist_idx][1] <= start_pose[1] - 200

    def test_move_pose_lightbox_uncalibrated_returns_2_without_opening_serial(self, tmp_path):
        cfg_path = tmp_path / "sorting.json"
        with patch.object(quick_test, "NexArmMotorsBus") as mock_bus_cls:
            rc = quick_test.main(["--config", str(cfg_path), "move-pose", "--pose", "lightbox", "-y"])
        assert rc == 2
        mock_bus_cls.assert_not_called()

    def test_move_pose_lightbox_calibrated_via_transfer_preserves_gripper(self, tmp_path):
        cfg_path = tmp_path / "sorting.json"
        cfg = quick_test.load_sorting_config(cfg_path)
        cfg["poses"]["transfer"] = [1050, 2900, 1100, 2048, 2100, 1550]
        cfg["poses"]["lightbox"] = [1250, 2650, 1380, 1980, 2150, 1600]
        quick_test.save_sorting_config(cfg, cfg_path)

        start_pose = [994, 3142, 1012, 2039, 2176, 2450]
        fake_bus = _FakeBus(start_pose)

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=fake_bus),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(
                [
                    "--config",
                    str(cfg_path),
                    "move-pose",
                    "--pose",
                    "lightbox",
                    "--via-transfer",
                    "--gripper",
                    "keep",
                    "--port",
                    "COM4",
                    "-y",
                ]
            )

        assert rc == 0
        assert fake_bus.torque_calls == [True]
        # Final waypoint matches lightbox axes 0..4 while keeping original gripper 2450
        assert fake_bus.writes[-1] == [1250, 2650, 1380, 1980, 2150, 2450]

    def test_teach_quick_pose_with_leader_maps_and_saves(self, tmp_path):
        cfg_path = tmp_path / "sorting.json"
        leader_raw = [1100, 1000, 1300, 2000, 2150, 1900]
        fake_bus = _FakeBus(leader_raw)

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=fake_bus),
            patch("builtins.input", side_effect=[""]),
        ):
            rc = quick_test.main(
                [
                    "--config",
                    str(cfg_path),
                    "teach-quick-pose",
                    "--pose",
                    "lightbox",
                    "--use-leader",
                    "--leader-port",
                    "COM6",
                ]
            )

        assert rc == 0
        saved = quick_test.load_sorting_config(cfg_path)
        # ID2 mirrored: 4096 - 1000 = 3096; ID6 mapped: clamp(2833 + (1900-2048)*4) = 2241
        assert saved["poses"]["lightbox"] == [1100, 3096, 1300, 2000, 2150, 2241]

    def test_gripper_only_moves_joint_6(self, tmp_path):
        start_pose = [994, 3142, 1012, 2039, 2176, 2715]
        fake_bus = _FakeBus(start_pose)

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=fake_bus),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(
                ["--config", str(tmp_path / "sorting.json"), "gripper", "--action", "open", "--port", "COM4"]
            )

        assert rc == 0
        assert fake_bus.torque_calls == [True]
        assert all(wp[:5] == start_pose[:5] for wp in fake_bus.writes)
        assert fake_bus.writes[-1][5] == quick_test.DEFAULT_OPEN_GRIPPER

    def test_read_joints_is_strictly_readonly(self, tmp_path):
        leader_bus = _FakeBus([995, 738, 1003, 2044, 2178, 2019])
        follower_bus = _FakeBus([994, 3142, 1012, 2039, 2176, 2715])

        with patch.object(quick_test, "NexArmMotorsBus", side_effect=[leader_bus, follower_bus]):
            rc = quick_test.main(
                [
                    "--config",
                    str(tmp_path / "sorting.json"),
                    "read-joints",
                    "--port",
                    "COM4",
                    "--leader-port",
                    "COM6",
                ]
            )

        assert rc == 0
        assert leader_bus.writes == [] and leader_bus.torque_calls == []
        assert follower_bus.writes == [] and follower_bus.torque_calls == []


class TestTrajectoryRecordAndReplay:
    def test_trim_idle_ends_and_safe_duration(self):
        p0 = [1000, 3000, 1000, 2000, 2000, 2500]
        p1 = [1000, 2500, 1400, 2200, 2000, 2500]
        p2 = [1000, 1750, 1940, 2560, 2000, 2500]
        raw = [p0] * 10 + [p1] + [p2] * 10
        trimmed = quick_test.trim_idle_ends(raw, threshold=4, keep_margin=2)
        assert trimmed[0] == p0
        assert trimmed[-1] == p2
        assert len(trimmed) < len(raw)

        # Large span (~1393 ticks) should auto-scale to ~4s instead of 1.5s
        dur = quick_test.compute_safe_duration([1046, 3142, 1031, 2104, 2009, 2671], [1010, 1749, 1940, 2567, 1970, 2677])
        assert 3.5 <= dur <= 4.5

    def test_record_traj_teleop_and_syncs_lightbox_pose(self, tmp_path):
        cfg_path = tmp_path / "sorting.json"
        traj_dir = tmp_path / "trajs"

        leader_bus = _FakeBus([1047, 739, 1022, 2104, 2010, 2008])
        follower_bus = _FakeBus([1046, 3142, 1031, 2104, 2009, 2671])

        # Simulate leader moving progressively toward lightbox over 4 reads, then KeyboardInterrupt
        leader_seq = [
            [1047, 739, 1022, 2104, 2010, 2008],  # initial alignment read
            [1040, 900, 1150, 2200, 2005, 2008],
            [1030, 1080, 1300, 2320, 2000, 2008],
            [1020, 1250, 1450, 2440, 1990, 2008],
            [1010, 1420, 1600, 2550, 1980, 2008],
        ]
        read_idx = {"i": 0}

        def _leader_read(retries: int = 3) -> list[int]:
            i = read_idx["i"]
            if i >= len(leader_seq):
                raise KeyboardInterrupt()
            read_idx["i"] += 1
            return list(leader_seq[i])

        leader_bus.read_positions = _leader_read  # type: ignore[method-assign]

        with (
            patch.object(quick_test, "NexArmMotorsBus", side_effect=[leader_bus, follower_bus]),
            patch.object(quick_test.time, "sleep"),
            patch.object(quick_test, "_check_stop_key_pressed", return_value=False),
        ):
            rc = quick_test.main(
                [
                    "--config",
                    str(cfg_path),
                    "--traj-dir",
                    str(traj_dir),
                    "record-traj",
                    "--name",
                    "lightbox",
                    "--mode",
                    "teleop",
                    "--port",
                    "COM4",
                    "--leader-port",
                    "COM6",
                    "-y",
                ]
            )

        assert rc == 0
        # Leader stays torque-off; Follower stays torque-on (never False)
        assert leader_bus.torque_calls == [False]
        assert follower_bus.torque_calls == [True]
        # Full range (0..4095) by default: no artificial ID2 soft limit clamping
        assert any(wp[1] > 3120 for wp in follower_bus.writes)
        loaded = quick_test.load_trajectory("lightbox", traj_dir)
        assert loaded["frame_count"] >= 4
        assert loaded["end_pose"][1] < 3000
        cfg = quick_test.load_sorting_config(cfg_path)
        assert cfg["poses"]["lightbox"] == loaded["end_pose"]
        assert cfg["poses"]["home"] == loaded["start_pose"]

    def test_record_traj_follower_restores_torque_on_exit(self, tmp_path):
        cfg_path = tmp_path / "sorting.json"
        traj_dir = tmp_path / "trajs"

        follower_bus = _FakeBus([1046, 3142, 1031, 2104, 2009, 2671])
        seq = [
            [1046, 3142, 1031, 2104, 2009, 2671],
            [1040, 2800, 1200, 2200, 2000, 2671],
            [1020, 2200, 1600, 2400, 1980, 2671],
            [1010, 1749, 1940, 2567, 1970, 2677],
        ]
        idx = {"i": 0}

        def _f_read(retries: int = 3) -> list[int]:
            i = idx["i"]
            if i >= len(seq):
                raise KeyboardInterrupt()
            idx["i"] += 1
            return list(seq[i])

        follower_bus.read_positions = _f_read  # type: ignore[method-assign]

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=follower_bus),
            patch.object(quick_test.time, "sleep"),
            patch.object(quick_test, "_check_stop_key_pressed", return_value=False),
        ):
            rc = quick_test.main(
                [
                    "--config",
                    str(cfg_path),
                    "--traj-dir",
                    str(traj_dir),
                    "record-traj",
                    "--name",
                    "lightbox",
                    "--mode",
                    "follower",
                    "--port",
                    "COM4",
                    "-y",
                ]
            )

        assert rc == 0
        # Released torque during hand-guiding, then MUST restore torque=True in finally
        assert follower_bus.torque_calls == [False, True]
        loaded = quick_test.load_trajectory("lightbox", traj_dir)
        assert loaded["end_pose"] == [1010, 1749, 1940, 2567, 1970, 2677]

    def test_play_traj_forward_and_reverse_with_keep_gripper(self, tmp_path):
        cfg_path = tmp_path / "sorting.json"
        traj_dir = tmp_path / "trajs"
        frames = [
            [1046, 3142, 1031, 2104, 2009, 2671],
            [1030, 2500, 1500, 2300, 1990, 2000],
            [1010, 1749, 1940, 2567, 1970, 1600],
        ]
        quick_test.save_trajectory("lightbox", frames, fps=30, mode="teleop", traj_dir=traj_dir)

        # Forward playback with --gripper keep preserves current gripper 2400
        bus_fwd = _FakeBus([1046, 3142, 1031, 2104, 2009, 2400])
        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus_fwd),
            patch.object(quick_test.time, "sleep"),
        ):
            rc_fwd = quick_test.main(
                [
                    "--config",
                    str(cfg_path),
                    "--traj-dir",
                    str(traj_dir),
                    "play-traj",
                    "--name",
                    "lightbox",
                    "--gripper",
                    "keep",
                    "--port",
                    "COM4",
                    "-y",
                ]
            )
        assert rc_fwd == 0
        assert bus_fwd.torque_calls == [True]
        assert bus_fwd.writes[-1] == [1010, 1749, 1940, 2567, 1970, 2400]

        # Reverse playback starts at end pose and returns to start pose
        bus_rev = _FakeBus([1010, 1749, 1940, 2567, 1970, 1600])
        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus_rev),
            patch.object(quick_test.time, "sleep"),
        ):
            rc_rev = quick_test.main(
                [
                    "--config",
                    str(cfg_path),
                    "--traj-dir",
                    str(traj_dir),
                    "play-traj",
                    "--name",
                    "lightbox",
                    "--reverse",
                    "--port",
                    "COM4",
                    "-y",
                ]
            )
        assert rc_rev == 0
        assert bus_rev.torque_calls == [True]
        assert bus_rev.writes[-1] == [1046, 3142, 1031, 2104, 2009, 2671]

    def test_soft_joint_limits_clamp_leader_desk_overtravel_and_guard_endpoint(self, tmp_path):
        cfg_path = tmp_path / "sorting.json"
        # Explicitly configure an optional custom ID2 limit=3120 to verify custom clamping still works
        cfg_path.write_text(
            json.dumps(
                {
                    "joint_limits": [
                        [0, 4095],
                        [0, 3120],
                        [0, 4095],
                        [0, 4095],
                        [0, 4095],
                        [1195, 2833],
                    ]
                }
            ),
            encoding="utf-8",
        )
        traj_dir = tmp_path / "trajs"

        # Old-style trajectory whose start has Leader desk overtravel ID2=3357 (> Follower limit 3120)
        frames = [
            [1037, 3357, 1172, 2473, 1951, 2617],
            [1037, 3357, 1172, 2473, 1951, 2617],
            [1037, 3357, 1172, 2473, 1951, 2617],
            [1037, 3357, 1172, 2473, 1951, 2617],
            [1020, 2600, 1500, 2480, 1940, 2617],
            [1039, 1710, 1904, 2488, 1926, 2617],
        ]
        quick_test.save_trajectory("lightbox", frames, fps=30, mode="teleop", traj_dir=traj_dir)

        # 1. Replaying from rest pose [1047, 3141, ...] MUST NEVER send ID2 > 3120
        bus_rest = _FakeBus([1047, 3141, 1009, 2029, 1926, 2618])
        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus_rest),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(
                [
                    "--config",
                    str(cfg_path),
                    "--traj-dir",
                    str(traj_dir),
                    "play-traj",
                    "--name",
                    "lightbox",
                    "--port",
                    "COM4",
                    "-y",
                ]
            )
        assert rc == 0
        assert all(wp[1] <= 3120 for wp in bus_rest.writes)
        assert bus_rest.writes[-1] == [1039, 1710, 1904, 2488, 1926, 2617]

        # 2. If arm is ALREADY at end_pose [1039, 1710, ...], forward playback with -y refuses straight pull-back (rc=3)
        bus_at_end = _FakeBus([1039, 1710, 1904, 2488, 1926, 2617])
        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus_at_end),
            patch.object(quick_test.time, "sleep"),
        ):
            rc_guard = quick_test.main(
                [
                    "--config",
                    str(cfg_path),
                    "--traj-dir",
                    str(traj_dir),
                    "play-traj",
                    "--name",
                    "lightbox",
                    "--port",
                    "COM4",
                    "-y",
                ]
            )
        assert rc_guard == 3
        assert bus_at_end.writes == []

    def test_disable_sync_auto_uses_rts_when_in_bridge_and_verifies_reboot(self, tmp_path):
        # First bus is already in bridge mode (read succeeds), post-reset bus is fresh (first read fails, then succeeds after enter_lerobot_mode)
        bus1 = _FakeBus([1023, 3146, 1020, 2059, 2009, 2599])
        bus2 = _FakeBus([1023, 3146, 1020, 2059, 2009, 2599])

        def _bus2_read(retries: int = 3) -> list[int]:
            if not bus2.in_bridge:
                raise TimeoutError("not bridged yet (freshly rebooted!)")
            return list(bus2.current_pose)

        bus2.read_positions = _bus2_read  # type: ignore[method-assign]

        with (
            patch.object(quick_test, "NexArmMotorsBus", side_effect=[bus1, bus2]),
            patch.object(quick_test, "_pulse_esp32_rts_reset") as mock_rts,
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(
                ["--config", str(tmp_path / "sorting.json"), "disable-sync", "--port", "COM4", "--wait-seconds", "1.0"]
            )

        assert rc == 0
        mock_rts.assert_called_once()
        assert bus2.in_bridge is True

    def test_resample_trajectory_upsamples_30hz_to_100hz_smoothly(self):
        # 31 frames at 30Hz = 1.0s duration -> 100Hz should yield ~101 smooth steps
        frames = [
            [1000, 3100 - i * 40, 1000 + i * 20, 2000, 2000, 2500]
            for i in range(31)
        ]
        upsampled = quick_test.resample_trajectory(frames, src_fps=30.0, speed=1.0, play_hz=100)
        assert len(upsampled) == 101
        assert upsampled[0] == frames[0]
        assert upsampled[-1] == frames[-1]
        # Verify per-step delta shrunk significantly compared to raw 30Hz (40 -> ~12)
        max_step = max(abs(upsampled[i][1] - upsampled[i - 1][1]) for i in range(1, len(upsampled)))
        assert max_step <= 15

        # C1: speed=2.0 on 101 frames @ 100Hz (1.0s) must genuinely downsample to 51 frames (0.5s)
        frames_100 = [[1000, 3000 - i * 10, 1000, 2000, 2000, 2500] for i in range(101)]
        fast = quick_test.resample_trajectory(frames_100, src_fps=100.0, speed=2.0, play_hz=100)
        assert len(fast) == 51
        assert fast[0] == frames_100[0]
        assert fast[-1] == frames_100[-1]

    def test_sync_mode_espnow_sends_128_129_33_and_saves_mode(self, tmp_path):
        cfg_path = tmp_path / "sorting.json"
        bus1 = _FakeBus([1014, 3141, 1025, 2053, 2011, 2594])
        bus2 = _FakeBus([1014, 3141, 1025, 2053, 2011, 2594])
        sent_cmds: list[tuple[int, bytes]] = []

        def _bus2_read(retries: int = 3) -> list[int]:
            # After RTS reboot, Follower is no longer in bridge mode so CMD 96 times out
            raise TimeoutError("not in bridge mode")

        def _bus2_send(frame: bytes, expect_reply: bool = True, reply_timeout: float = 0.15, expected_cmd: int | None = None):
            cmd = frame[4]
            args = frame[5:-1]
            sent_cmds.append((cmd, args))
            if expect_reply:
                return (cmd, b"\x01")
            return None

        bus2.read_positions = _bus2_read  # type: ignore[method-assign]
        bus2._send = _bus2_send  # type: ignore[attr-defined]

        with (
            patch.object(quick_test, "NexArmMotorsBus", side_effect=[bus1, bus2]),
            patch.object(quick_test, "_read_arm_snapshot", return_value=(None, "离线")),
            patch.object(quick_test, "_pulse_esp32_rts_reset") as mock_rts,
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(
                ["--config", str(cfg_path), "sync-mode", "--mode", "espnow", "--port", "COM4", "--wait-seconds", "1.0"]
            )

        assert rc == 0
        mock_rts.assert_called_once()
        assert sent_cmds == [(128, b""), (56, b"\x05"), (129, b""), (33, b"\x01"), (56, b"\x00")]
        saved = quick_test.load_sorting_config(cfg_path)
        assert saved["sync_mode"] == "espnow"

    def test_sync_mode_espnow_aborts_when_cmd128_rejected(self, tmp_path):
        """A5: if firmware rejects CMD 128 with payload 0x00, must abort and NOT write sync_mode=espnow."""
        cfg_path = tmp_path / "sorting.json"
        cfg_path.write_text(json.dumps({"sync_mode": "pc"}), encoding="utf-8")
        bus1 = _FakeBus([1014, 3141, 1025, 2053, 2011, 2594])
        bus2 = _FakeBus([1014, 3141, 1025, 2053, 2011, 2594])

        def _bus2_read(retries: int = 3) -> list[int]:
            raise TimeoutError("not in bridge mode")

        def _bus2_send(frame: bytes, expect_reply: bool = True, reply_timeout: float = 0.15, expected_cmd: int | None = None):
            cmd = frame[4]
            if cmd == 128:
                return (128, b"\x00")
            return None

        bus2.read_positions = _bus2_read  # type: ignore[method-assign]
        bus2._send = _bus2_send  # type: ignore[attr-defined]

        with (
            patch.object(quick_test, "NexArmMotorsBus", side_effect=[bus1, bus2]),
            patch.object(quick_test, "_read_arm_snapshot", return_value=(None, "离线")),
            patch.object(quick_test, "_pulse_esp32_rts_reset"),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(
                ["--config", str(cfg_path), "sync-mode", "--mode", "espnow", "--port", "COM4", "--wait-seconds", "1.0"]
            )

        assert rc == 2
        assert quick_test.load_sorting_config(cfg_path).get("sync_mode") == "pc"


class _SimFollowerBus:
    """Offline mock bus with independent initial/commanded/actual feedback states."""

    def __init__(
        self,
        initial_pose: list[int],
        *,
        frozen_axes: set[int] | None = None,
        lag_reads: int = 0,
        timeout_on_read_after_writes: int | None = None,
        return_bias: dict[int, int] | None = None,
    ):
        self.connected = False
        self.torque_calls: list[bool] = []
        self.writes: list[list[int]] = []
        self.start_pose = list(initial_pose)
        self.actual_pose = list(initial_pose)
        self.pending_pose = list(initial_pose)
        self.frozen_axes = set(frozen_axes or ())
        self.lag_reads = int(lag_reads)
        self._reads_since_write = 0
        self.timeout_on_read_after_writes = timeout_on_read_after_writes
        self.return_bias = dict(return_bias or {})

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def enter_lerobot_mode(self) -> None:
        pass

    def set_torque(self, enable: bool) -> None:
        self.torque_calls.append(bool(enable))

    def write_positions(self, positions: list[int]) -> None:
        cmd = [int(v) for v in positions]
        self.writes.append(cmd)
        self._reads_since_write = 0
        next_pose = list(self.actual_pose)
        for i in range(6):
            if i not in self.frozen_axes:
                next_pose[i] = cmd[i]
        # Apply optional bias when returning back to start pose (final stage)
        if self.return_bias and len(self.writes) > 200 and max(abs(cmd[i] - self.start_pose[i]) for i in range(6)) <= 5:
            for ax, delta in self.return_bias.items():
                next_pose[ax] = max(0, min(4095, next_pose[ax] + delta))
        self.pending_pose = next_pose
        if self.lag_reads == 0:
            self.actual_pose = list(next_pose)

    def read_positions(self, retries: int = 3) -> list[int]:
        if self.timeout_on_read_after_writes is not None and len(self.writes) >= self.timeout_on_read_after_writes:
            raise TimeoutError("Simulated readback timeout")
        self._reads_since_write += 1
        if self.lag_reads > 0 and self._reads_since_write >= self.lag_reads:
            self.actual_pose = list(self.pending_pose)
        return list(self.actual_pose)


BASELINE_COM3 = [980, 3140, 1006, 2011, 2116, 2570]


class TestFollowerClosedLoopVerification:
    """Offline regression suite covering all 9 scenarios from NexArm从臂测试专项复核.md."""

    def test_a_all_active_axes_follow_passes_and_marks_j4_untested(self):
        bus = _SimFollowerBus(BASELINE_COM3)
        reports: list[dict] = []
        orig_run = quick_test.run_follower_gentle_test

        def _spy(**kwargs):
            rep = orig_run(**kwargs)
            reports.append(rep)
            return rep

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus),
            patch.object(quick_test, "run_follower_gentle_test", side_effect=_spy),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-follower", "--port", "COM3", "-y"])

        assert rc == 0
        assert len(reports) == 1
        rep = reports[0]
        assert rep["ok"] is True
        assert rep["passed_axes"] == [0, 1, 2, 4, 5]
        # J4 has no motion in self-test and must NEVER be reported as passed
        assert 3 not in rep["passed_axes"]
        assert 3 in rep["untested_axes"]

    def test_b_only_j2_stuck_fails_stage1_and_aborts_before_wrist_or_pan(self):
        bus = _SimFollowerBus(BASELINE_COM3, frozen_axes={1})
        reports: list[dict] = []
        orig_run = quick_test.run_follower_gentle_test

        def _spy(**kwargs):
            rep = orig_run(**kwargs)
            reports.append(rep)
            return rep

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus),
            patch.object(quick_test, "run_follower_gentle_test", side_effect=_spy),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-follower", "--port", "COM3", "-y"])

        assert rc == 1
        rep = reports[0]
        assert rep["ok"] is False
        assert rep["failed_stage"] == "1/5 预抬臂离桌"
        assert rep["failed_axes"] == [1]
        assert "J2" in rep["reason"]
        # Must abort immediately after Stage 1: never send wrist roll (J5) or base pan (J1) motion
        assert all(wp[4] == BASELINE_COM3[4] for wp in bus.writes)
        assert all(wp[0] == BASELINE_COM3[0] for wp in bus.writes)

    def test_c_all_axes_frozen_fails_stage1_no_false_pass(self):
        bus = _SimFollowerBus(BASELINE_COM3, frozen_axes={0, 1, 2, 3, 4, 5})
        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-follower", "--port", "COM3", "-y"])

        assert rc == 1
        # Must stop at Stage 1 and never proceed to wrist/pan
        assert all(wp[4] == BASELINE_COM3[4] for wp in bus.writes)

    def test_d_readback_timeout_fails_cleanly(self):
        bus = _SimFollowerBus(BASELINE_COM3, timeout_on_read_after_writes=5)
        reports: list[dict] = []
        orig_run = quick_test.run_follower_gentle_test

        def _spy(**kwargs):
            rep = orig_run(**kwargs)
            reports.append(rep)
            return rep

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus),
            patch.object(quick_test, "run_follower_gentle_test", side_effect=_spy),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-follower", "--port", "COM3", "-y"])

        assert rc == 1
        assert reports[0]["ok"] is False
        assert reports[0]["failed_stage"] == "1/5 预抬臂离桌"
        assert "超时" in reports[0]["reason"]

    def test_e_delayed_feedback_passes_when_settles_and_fails_when_never_reaches(self):
        # e1: settles within timeout (2 reads lag) -> PASS
        bus_ok = _SimFollowerBus(BASELINE_COM3, lag_reads=2)
        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus_ok),
            patch.object(quick_test.time, "sleep"),
        ):
            rc_ok = quick_test.main(["test-follower", "--port", "COM3", "-y"])
        assert rc_ok == 0

        # e2: lags far beyond settle window -> FAIL in Stage 1
        bus_slow = _SimFollowerBus(BASELINE_COM3, lag_reads=10_000)
        t_clock = {"t": 0.0}

        def _advancing_perf() -> float:
            t_clock["t"] += 0.2
            return t_clock["t"]

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus_slow),
            patch.object(quick_test.time, "sleep"),
            patch.object(quick_test.time, "perf_counter", side_effect=_advancing_perf),
        ):
            rc_slow = quick_test.main(["test-follower", "--port", "COM3", "-y"])
        assert rc_slow == 1

    def test_f_final_return_error_exceeds_tolerance_fails(self):
        bus = _SimFollowerBus(BASELINE_COM3, return_bias={0: 150})
        reports: list[dict] = []
        orig_run = quick_test.run_follower_gentle_test

        def _spy(**kwargs):
            rep = orig_run(**kwargs)
            reports.append(rep)
            return rep

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus),
            patch.object(quick_test, "run_follower_gentle_test", side_effect=_spy),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-follower", "--port", "COM3", "-y"])

        assert rc == 1
        rep = reports[0]
        assert rep["ok"] is False
        assert rep["failed_stage"] == "5/5 回归起点"
        assert rep["failed_axes"] == [0]

    def test_g_j3_skipped_when_start_above_1600_reported_as_untested(self):
        high_j3_start = [980, 3140, 1750, 2011, 2116, 2570]
        bus = _SimFollowerBus(high_j3_start)
        reports: list[dict] = []
        orig_run = quick_test.run_follower_gentle_test

        def _spy(**kwargs):
            rep = orig_run(**kwargs)
            reports.append(rep)
            return rep

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus),
            patch.object(quick_test, "run_follower_gentle_test", side_effect=_spy),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-follower", "--port", "COM3", "-y"])

        assert rc == 0
        rep = reports[0]
        assert rep["ok"] is True
        assert rep["passed_axes"] == [0, 1, 4, 5]
        assert 2 not in rep["passed_axes"]
        assert 2 in rep["untested_axes"]
        assert 3 in rep["untested_axes"]

    def test_i_high_latency_follower_stays_ambiguous_not_leader(self):
        """Scenario (i): reply68=None with avg_ms=25ms must stay 'ambiguous', never 'leader'."""
        import io
        import sys
        import types
        from contextlib import redirect_stdout

        launcher_path = Path(__file__).resolve().parents[2] / "nexarm.py"
        spec_l = importlib.util.spec_from_file_location("nexarm_launcher_probe_test", launcher_path)
        assert spec_l is not None and spec_l.loader is not None
        nexarm_mod = importlib.util.module_from_spec(spec_l)
        sys.modules["nexarm_launcher_probe_test"] = nexarm_mod
        spec_l.loader.exec_module(nexarm_mod)

        captured_code: list[str] = []

        def _fake_subproc_run(cmd, **kwargs):
            captured_code.append(cmd[2])
            # Execute the exact probe script in-process with a mocked high-latency Follower on COM3
            fake_comport = types.SimpleNamespace(device="COM3", description="USB-SERIAL CH340", hwid="USB VID:PID=1A86:7523")

            class _SlowFollowerBus:
                def __init__(self, port: str):
                    self.port = port

                def connect(self) -> None:
                    pass

                def disconnect(self) -> None:
                    pass

                def read_positions(self, retries: int = 1) -> list[int]:
                    return list(BASELINE_COM3)

                def _send(self, frame: bytes, expect_reply: bool = False, **kw):
                    return None  # Follower in bridge mode does not reply to CMD 68=1

            # Mock perf_counter to yield 25.0 ms per read_positions timing measurement
            ticks = iter([0.0, 0.025, 1.0, 1.025, 2.0, 2.025])
            fake_time = types.SimpleNamespace(perf_counter=lambda: next(ticks, 3.0), sleep=lambda _s: None)
            fake_serial_mod = types.ModuleType("serial")
            fake_tools_mod = types.ModuleType("serial.tools")
            fake_lp_mod = types.ModuleType("serial.tools.list_ports")
            fake_lp_mod.comports = lambda: [fake_comport]  # type: ignore[attr-defined]
            fake_tools_mod.list_ports = fake_lp_mod  # type: ignore[attr-defined]
            fake_serial_mod.tools = fake_tools_mod  # type: ignore[attr-defined]

            fake_nexarm_motor_mod = types.ModuleType("lerobot.motors.nexarm")
            fake_nexarm_motor_mod.CMD_LEROBOT_MODE = 68  # type: ignore[attr-defined]
            fake_nexarm_motor_mod.SYSTEM_ID = 0xFD  # type: ignore[attr-defined]
            fake_nexarm_motor_mod.NexArmMotorsBus = _SlowFollowerBus  # type: ignore[attr-defined]
            fake_nexarm_motor_mod.build_frame = lambda *_a, **_kw: b"\xff\xff"  # type: ignore[attr-defined]
            fake_nexarm_motor_mod.map_leader_to_follower = lambda p: list(p)  # type: ignore[attr-defined]

            buf = io.StringIO()
            with (
                patch.dict(
                    sys.modules,
                    {
                        "serial": fake_serial_mod,
                        "serial.tools": fake_tools_mod,
                        "serial.tools.list_ports": fake_lp_mod,
                        "lerobot.motors.nexarm": fake_nexarm_motor_mod,
                    },
                ),
                patch("time.perf_counter", fake_time.perf_counter),
                patch("time.sleep", fake_time.sleep),
                redirect_stdout(buf),
            ):
                exec(compile(cmd[2], "<probe_code>", "exec"), {})

            return types.SimpleNamespace(returncode=0, stdout=buf.getvalue(), stderr="")

        probe_env = nexarm_mod.EnvProbeResult(python_exe=Path(sys.executable), env_name="nexarm", ok=True)
        with patch.object(nexarm_mod.subprocess, "run", side_effect=_fake_subproc_run):
            rows = nexarm_mod.auto_probe_nexarm_ports(probe_env)

        assert len(captured_code) == 1
        assert len(rows) == 1
        assert rows[0]["port"] == "COM3"
        assert rows[0]["avg_ms"] == 25.0
        assert rows[0]["role"] == "ambiguous"
        assert rows[0]["role"] != "leader"






