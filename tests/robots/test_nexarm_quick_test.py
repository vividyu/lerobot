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

    def test_test_leader_keeps_torque_on_mid_air_fault_and_releases_on_preflight_abort(self, tmp_path):
        start_pose = [995, 738, 1003, 2044, 2178, 2019]
        fake_bus = _FakeBus(start_pose, fail_on_write_idx=5)

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=fake_bus),
            patch.object(quick_test.time, "sleep"),
        ):
            with pytest.raises(RuntimeError, match="Simulated serial write fault"):
                quick_test.main(["--config", str(tmp_path / "sorting.json"), "test-leader", "--port", "COM6", "-y"])

        # Safety invariant: once motion has started (arm may be lifted), do NOT suddenly drop torque on fault
        assert fake_bus.torque_calls == [True]
        assert not fake_bus.connected

        # Pre-flight rejection (no motion ever sent) safely releases torque
        bad_pose = [995, 2500, 1003, 2044, 2178, 2019]
        preflight_bus = _FakeBus(bad_pose)
        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=preflight_bus),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["--config", str(tmp_path / "sorting.json"), "test-leader", "--port", "COM6", "-y"])
        assert rc == 1
        assert preflight_bus.writes == []
        assert preflight_bus.torque_calls == [True, False]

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
        # 必须先恢复默认加速度 (56=0)，再 CMD 129 等 AT32 复位彻底完成，最后仅发 CMD 33=1（严禁在 33=1 后发 56 撞包）
        assert sent_cmds == [(128, b""), (56, b"\x00"), (129, b""), (33, b"\x01")]
        saved = quick_test.load_sorting_config(cfg_path)
        assert saved["sync_mode"] == "espnow"

    def test_sync_mode_espnow_gentle_prealign_uses_cmd69_before_cmd33(self, tmp_path):
        """When leader USB is online, must glide follower to leader via CMD 69 (speed=450) AFTER CMD 129 and BEFORE CMD 33=1."""
        import struct

        cfg_path = tmp_path / "sorting.json"
        bus1 = _FakeBus([1014, 3141, 1025, 2053, 2011, 2594])
        bus2 = _FakeBus([1014, 3141, 1025, 2053, 2011, 2594])
        sent_cmds: list[tuple[int, bytes]] = []
        sleeps: list[float] = []

        def _bus2_read(retries: int = 3) -> list[int]:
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
        leader_pose = [1000, 950, 1100, 2040, 2048, 2000]

        with (
            patch.object(quick_test, "NexArmMotorsBus", side_effect=[bus1, bus2]),
            patch.object(quick_test, "_read_arm_snapshot", return_value=(leader_pose, "在线")),
            patch.object(quick_test, "_pulse_esp32_rts_reset"),
            patch.object(quick_test.time, "sleep", side_effect=lambda s: sleeps.append(float(s))),
        ):
            rc = quick_test.main(
                [
                    "--config",
                    str(cfg_path),
                    "sync-mode",
                    "--mode",
                    "espnow",
                    "--port",
                    "COM10",
                    "--leader-port",
                    "COM11",
                    "--wait-seconds",
                    "1.0",
                ]
            )

        assert rc == 0
        expected_p69 = struct.pack("<6hh", *leader_pose, 450)
        assert sent_cmds == [
            (128, b""),
            (56, b"\x00"),
            (129, b""),
            (69, expected_p69),
            (69, expected_p69),
            (33, b"\x01"),
        ]
        # Must wait >= 1.2s after CMD 129 so AT32 finishes arm.move(200,0,200,1000) before any servo/ESP-NOW traffic
        assert any(s >= 1.2 for s in sleeps)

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
        axis_cap_delta: dict[int, int] | None = None,
        slip_axis_when_other_moves: tuple[int, int, int] | None = None,
        return_bias: dict[int, int] | None = None,
        block_id2_return: bool = False,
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
        # axis_cap_delta: {axis_idx: max_abs_delta_from_start}
        self.axis_cap_delta = dict(axis_cap_delta or {})
        # slip_axis_when_other_moves: (trigger_axis, slip_axis, slip_delta)
        self.slip_axis_when_other_moves = slip_axis_when_other_moves
        self.return_bias = dict(return_bias or {})
        self.block_id2_return = block_id2_return
        self._id2_reached_peak = False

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
        if abs(cmd[1] - self.start_pose[1]) >= 280:
            self._id2_reached_peak = True

        next_pose = list(self.actual_pose)
        for i in range(6):
            if i in self.frozen_axes:
                continue
            if self.block_id2_return and i == 1 and self._id2_reached_peak and abs(cmd[1] - self.start_pose[1]) < 260:
                continue
            val = cmd[i]
            if i in self.axis_cap_delta:
                cap = self.axis_cap_delta[i]
                delta = val - self.start_pose[i]
                if abs(delta) > cap:
                    val = self.start_pose[i] + (cap if delta > 0 else -cap)
            next_pose[i] = val

        # Simulate supporting axis slipping (e.g. ID3 drops -70 ticks while ID2 moves)
        if self.slip_axis_when_other_moves is not None:
            trig_ax, slip_ax, slip_delta = self.slip_axis_when_other_moves
            if abs(cmd[trig_ax] - self.start_pose[trig_ax]) >= 100:
                next_pose[slip_ax] = max(0, min(4095, cmd[slip_ax] + slip_delta))

        # Apply optional residual bias on final return to start pose
        if (
            self.return_bias
            and self._id2_reached_peak
            and max(abs(cmd[i] - self.start_pose[i]) for i in range(6)) <= 5
        ):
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
BASELINE_LEADER_COM4 = [981, 920, 1000, 2013, 2120, 1983]


class TestFollowerClosedLoopVerification:
    """Offline regression suite for per-axis staged self-test (Follower & Leader) and port probe."""

    def test_a_follower_full_default_skips_id1_and_executes_id3_before_id2_and_returns_in_order(self):
        bus = _SimFollowerBus(BASELINE_COM3)
        reports: list[dict] = []
        orig_run = quick_test.run_arm_staged_self_test

        def _spy(**kwargs):
            rep = orig_run(**kwargs)
            reports.append(rep)
            return rep

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus),
            patch.object(quick_test, "run_arm_staged_self_test", side_effect=_spy),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-follower", "--port", "COM3", "-y"])

        assert rc == 0
        rep = reports[0]
        assert rep["ok"] is True
        assert len(rep["stages"]) == 16  # full without ID1 base
        # Default skips ID1 -> MUST NOT claim 6 axes passed
        assert rep["passed_axes"] == [1, 2, 3, 4, 5]
        assert rep["axis_status"]["J1"] == "untested"
        assert 0 in rep["untested_axes"]
        assert all(wp[0] == BASELINE_COM3[0] for wp in bus.writes)
        # Strict order: ID3 reaches +160 BEFORE ID2 ever moves from start
        first_id2_idx = next(i for i, wp in enumerate(bus.writes) if wp[1] != BASELINE_COM3[1])
        assert bus.writes[first_id2_idx - 1][2] == BASELINE_COM3[2] + 160
        # Strict return order: ID2 returns to start BEFORE ID3 descends from +160
        last_id2_nonzero = max(i for i, wp in enumerate(bus.writes) if wp[1] != BASELINE_COM3[1])
        assert bus.writes[last_id2_nonzero][2] == BASELINE_COM3[2] + 160
        assert bus.writes[-1] == BASELINE_COM3

    def test_a2_follower_two_axis_and_full_with_base_segment_counts(self):
        # two-axis profile: 8 segments (1->2->7), passes ONLY J2 & J3
        bus_2 = _SimFollowerBus(BASELINE_COM3)
        rep_2: list[dict] = []
        orig_run = quick_test.run_arm_staged_self_test

        def _spy_2(**kwargs):
            r = orig_run(**kwargs)
            rep_2.append(r)
            return r

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus_2),
            patch.object(quick_test, "run_arm_staged_self_test", side_effect=_spy_2),
            patch.object(quick_test.time, "sleep"),
        ):
            rc_2 = quick_test.main(["test-follower", "--port", "COM3", "--profile", "two-axis", "-y"])
        assert rc_2 == 0
        assert len(rep_2[0]["stages"]) == 8
        assert rep_2[0]["passed_axes"] == [1, 2]
        assert set(rep_2[0]["untested_axes"].keys()) == {0, 3, 4, 5}
        assert all(wp[3] == BASELINE_COM3[3] and wp[4] == BASELINE_COM3[4] and wp[5] == BASELINE_COM3[5] for wp in bus_2.writes)

        # full + --include-base: 20 segments, passes all 6 axes
        bus_6 = _SimFollowerBus(BASELINE_COM3)
        rep_6: list[dict] = []

        def _spy_6(**kwargs):
            r = orig_run(**kwargs)
            rep_6.append(r)
            return r

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus_6),
            patch.object(quick_test, "run_arm_staged_self_test", side_effect=_spy_6),
            patch.object(quick_test.time, "sleep"),
        ):
            rc_6 = quick_test.main(["test-follower", "--port", "COM3", "--profile", "full", "--include-base", "-y"])
        assert rc_6 == 0
        assert len(rep_6[0]["stages"]) == 20
        assert rep_6[0]["passed_axes"] == [0, 1, 2, 3, 4, 5]
        assert rep_6[0]["untested_axes"] == {}

    def test_a3_leader_staged_self_test_uses_mirrored_id2_and_scaled_gripper(self):
        bus = _SimFollowerBus(BASELINE_LEADER_COM4)
        reports: list[dict] = []
        orig_run = quick_test.run_arm_staged_self_test

        def _spy(**kwargs):
            r = orig_run(**kwargs)
            reports.append(r)
            return r

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus),
            patch.object(quick_test, "run_arm_staged_self_test", side_effect=_spy),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-leader", "--port", "COM4", "-y"])

        assert rc == 0
        rep = reports[0]
        assert rep["arm_role"] == "leader"
        assert rep["passed_axes"] == [1, 2, 3, 4, 5]
        assert 0 in rep["untested_axes"]
        # Leader ID2 lifts POSITIVE (+300), gripper opens -90 (1/4 of follower -360)
        assert max(wp[1] for wp in bus.writes) == BASELINE_LEADER_COM4[1] + 300
        assert min(wp[5] for wp in bus.writes) == BASELINE_LEADER_COM4[5] - 90
        # Returned cleanly to folded start -> torque safely released
        assert bus.torque_calls == [True, False]

    def test_b1_id3_stuck_has_zero_id2_displacement_commands(self):
        bus = _SimFollowerBus(BASELINE_COM3, frozen_axes={2})
        reports: list[dict] = []
        orig_run = quick_test.run_arm_staged_self_test

        def _spy(**kwargs):
            r = orig_run(**kwargs)
            reports.append(r)
            return r

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus),
            patch.object(quick_test, "run_arm_staged_self_test", side_effect=_spy),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-follower", "--port", "COM3", "-y"])

        assert rc == 1
        rep = reports[0]
        assert rep["ok"] is False
        assert "ID3" in rep["failed_stage"]
        assert rep["failed_axes"] == [2]
        # CRITICAL INVARIANT: when ID3 fails, ZERO ID2 displacement commands are ever sent
        assert all(wp[1] == BASELINE_COM3[1] for wp in bus.writes)
        assert all(wp[4] == BASELINE_COM3[4] for wp in bus.writes)

    def test_b2_id3_under_travel_90_out_of_160_rejected_before_id2(self):
        # Design doc explicitly forbids passing when ID3 target is +160 but actual only reaches +90
        bus = _SimFollowerBus(BASELINE_COM3, axis_cap_delta={2: 90})
        reports: list[dict] = []
        orig_run = quick_test.run_arm_staged_self_test

        def _spy(**kwargs):
            r = orig_run(**kwargs)
            reports.append(r)
            return r

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus),
            patch.object(quick_test, "run_arm_staged_self_test", side_effect=_spy),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-follower", "--port", "COM3", "-y"])

        assert rc == 1
        rep = reports[0]
        assert rep["failed_stage"] == "1/7 ID3 抬升到位 (+160)"
        assert rep["failed_axes"] == [2]
        assert all(wp[1] == BASELINE_COM3[1] for wp in bus.writes)

    def test_b3_only_id2_stuck_fails_stage2_with_zero_wrist_or_gripper_motion(self):
        bus = _SimFollowerBus(BASELINE_COM3, frozen_axes={1})
        reports: list[dict] = []
        orig_run = quick_test.run_arm_staged_self_test

        def _spy(**kwargs):
            r = orig_run(**kwargs)
            reports.append(r)
            return r

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus),
            patch.object(quick_test, "run_arm_staged_self_test", side_effect=_spy),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-follower", "--port", "COM3", "-y"])

        assert rc == 1
        rep = reports[0]
        assert rep["ok"] is False
        assert "ID2" in rep["failed_stage"]
        assert rep["failed_axes"] == [1]
        # Aborted before wrist (J4/J5), gripper (J6), and base (J1)
        assert all(wp[3] == BASELINE_COM3[3] for wp in bus.writes)
        assert all(wp[4] == BASELINE_COM3[4] for wp in bus.writes)
        assert all(wp[5] == BASELINE_COM3[5] for wp in bus.writes)

    def test_b4_id3_slips_down_during_id2_motion_stops_immediately(self):
        # Hold-axis monitor: when ID2 moves >=100 ticks, ID3 slips downward by -90 ticks (> follower hold_tol 65)
        bus = _SimFollowerBus(BASELINE_COM3, slip_axis_when_other_moves=(1, 2, -90))
        reports: list[dict] = []
        orig_run = quick_test.run_arm_staged_self_test

        def _spy(**kwargs):
            r = orig_run(**kwargs)
            reports.append(r)
            return r

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus),
            patch.object(quick_test, "run_arm_staged_self_test", side_effect=_spy),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-follower", "--port", "COM3", "-y"])

        assert rc == 1
        rep = reports[0]
        assert rep["ok"] is False
        assert "ID2" in rep["failed_stage"]
        assert 2 in rep["failed_axes"]
        assert "保持轴" in rep["reason"]
        # Must stop before wrist/gripper and NEVER blindly return
        assert all(wp[3] == BASELINE_COM3[3] and wp[4] == BASELINE_COM3[4] for wp in bus.writes)

    def test_c_all_axes_frozen_fails_stage1_no_false_pass(self):
        bus = _SimFollowerBus(BASELINE_COM3, frozen_axes={0, 1, 2, 3, 4, 5})
        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-follower", "--port", "COM3", "-y"])

        assert rc == 1
        assert all(wp[1] == BASELINE_COM3[1] for wp in bus.writes)

    def test_d_readback_timeout_fails_cleanly(self):
        bus = _SimFollowerBus(BASELINE_COM3, timeout_on_read_after_writes=5)
        reports: list[dict] = []
        orig_run = quick_test.run_arm_staged_self_test

        def _spy(**kwargs):
            r = orig_run(**kwargs)
            reports.append(r)
            return r

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus),
            patch.object(quick_test, "run_arm_staged_self_test", side_effect=_spy),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-follower", "--port", "COM3", "-y"])

        assert rc == 1
        assert reports[0]["ok"] is False
        assert "超时" in reports[0]["reason"]

    def test_e_delayed_feedback_passes_when_settles_and_fails_when_never_reaches(self):
        bus_ok = _SimFollowerBus(BASELINE_COM3, lag_reads=2)
        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus_ok),
            patch.object(quick_test.time, "sleep"),
        ):
            rc_ok = quick_test.main(["test-follower", "--port", "COM3", "--profile", "two-axis", "-y"])
        assert rc_ok == 0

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
            rc_slow = quick_test.main(["test-follower", "--port", "COM3", "--profile", "two-axis", "-y"])
        assert rc_slow == 1

    def test_f_return_stage_failures_prevent_id3_drop_and_fail_overall(self):
        # f1: ID2 fails to return in Step 7a -> ID3 must NEVER descend below +160
        bus_r1 = _SimFollowerBus(BASELINE_COM3, block_id2_return=True)
        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus_r1),
            patch.object(quick_test.time, "sleep"),
        ):
            rc_r1 = quick_test.main(["test-follower", "--port", "COM3", "--profile", "two-axis", "-y"])
        assert rc_r1 == 1
        # Once ID2 moved, ID3 must stay at +160 (never commanded back to +40 or 0 after ID2 return failed)
        first_id2 = next(i for i, wp in enumerate(bus_r1.writes) if wp[1] != BASELINE_COM3[1])
        assert all(wp[2] == BASELINE_COM3[2] + 160 for wp in bus_r1.writes[first_id2:])

        # f2: Final all-axis return drift exceeds 40 ticks -> FAIL
        bus_r2 = _SimFollowerBus(BASELINE_COM3, return_bias={0: 150})
        reports: list[dict] = []
        orig_run = quick_test.run_arm_staged_self_test

        def _spy(**kwargs):
            r = orig_run(**kwargs)
            reports.append(r)
            return r

        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus_r2),
            patch.object(quick_test, "run_arm_staged_self_test", side_effect=_spy),
            patch.object(quick_test.time, "sleep"),
        ):
            rc_r2 = quick_test.main(["test-follower", "--port", "COM3", "--profile", "two-axis", "-y"])
        assert rc_r2 == 1
        assert reports[0]["failed_stage"] == "7/7 回程 ID3 归零 (0)"
        assert 0 in reports[0]["failed_axes"]

    def test_g_preflight_rejects_out_of_limits_or_non_folded_start_with_zero_writes(self):
        # Gripper at 1300 cannot open -360 without violating GRIPPER_MIN (1195) -> MUST refuse without clamping!
        tight_grip = [980, 3140, 1006, 2011, 2116, 1300]
        bus = _SimFollowerBus(tight_grip)
        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-follower", "--port", "COM3", "--profile", "full", "-y"])
        assert rc == 1
        assert bus.writes == []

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

            fake_nexarm_pkg = types.ModuleType("lerobot.motors.nexarm")
            fake_nexarm_motor_mod = types.ModuleType("lerobot.motors.nexarm.nexarm")
            fake_nexarm_motor_mod.CMD_LEROBOT_MODE = 68  # type: ignore[attr-defined]
            fake_nexarm_motor_mod.SYSTEM_ID = 0xFD  # type: ignore[attr-defined]
            fake_nexarm_motor_mod.NexArmMotorsBus = _SlowFollowerBus  # type: ignore[attr-defined]
            fake_nexarm_motor_mod.build_frame = lambda *_a, **_kw: b"\xff\xff"  # type: ignore[attr-defined]
            fake_nexarm_motor_mod.map_leader_to_follower = lambda p: list(p)  # type: ignore[attr-defined]
            fake_nexarm_pkg.nexarm = fake_nexarm_motor_mod  # type: ignore[attr-defined]

            buf = io.StringIO()
            with (
                patch.dict(
                    sys.modules,
                    {
                        "serial": fake_serial_mod,
                        "serial.tools": fake_tools_mod,
                        "serial.tools.list_ports": fake_lp_mod,
                        "lerobot.motors.nexarm": fake_nexarm_pkg,
                        "lerobot.motors.nexarm.nexarm": fake_nexarm_motor_mod,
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

    @pytest.mark.parametrize("delta,expect_stage1a_ok", [(0, False), (1, False), (24, False), (25, True)])
    def test_stage1_exact_displacement_boundaries_0_1_24_25(self, delta: int, expect_stage1a_ok: bool):
        """Strict Stage 1a (+40) boundary verification: +0/+1/+24 MUST FAIL, +25 MUST PASS Stage 1a."""
        start = list(BASELINE_COM3)
        target = list(start)
        target[2] = start[2] + 40

        class _FixedDeltaBus(_SimFollowerBus):
            def read_positions(self, retries: int = 3) -> list[int]:
                pose = list(self.start_pose)
                pose[2] = self.start_pose[2] + delta
                return pose

        bus = _FixedDeltaBus(start)
        t_clock = {"t": 0.0}

        def _advancing_perf() -> float:
            t_clock["t"] += 0.2
            return t_clock["t"]

        with (
            patch.object(quick_test.time, "sleep"),
            patch.object(quick_test.time, "perf_counter", side_effect=_advancing_perf),
        ):
            res = quick_test.verify_motion_stage(
                stage="1/7 ID3 试探抬起 (+40)",
                port="COM3",
                start_pose=start,
                baseline=start,
                target=target,
                active_axes=[2],
                hold_axes=[1],
                min_disp=25,
                max_err=15,
                hold_tol=30,
                read_settled_fn=lambda tgt, **kw: quick_test.wait_and_read_settled_pose(
                    bus, tgt, settle_timeout_s=0.5, reassert_goal=False, **kw
                ),
            )
        assert res["ok"] is expect_stage1a_ok

    @pytest.mark.parametrize("role,baseline", [("follower", BASELINE_COM3), ("leader", BASELINE_LEADER_COM4)])
    def test_stage1_wait_does_not_exit_early_on_plus5_then_plus40_both_roles(self, role: str, baseline: list[int]):
        """First settle read at +5 (err=35) must NOT exit early; second read at +40 MUST PASS for both roles."""
        start = list(baseline)
        target = list(start)
        target[2] = start[2] + 40

        p_plus5 = list(start)
        p_plus5[2] = start[2] + 5
        p_plus40 = list(target)

        reads = iter([p_plus5, p_plus40])

        class _TwoStepBus(_SimFollowerBus):
            def read_positions(self, retries: int = 3) -> list[int]:
                return next(reads, list(p_plus40))

        bus = _TwoStepBus(start)
        with patch.object(quick_test.time, "sleep"):
            res = quick_test.verify_motion_stage(
                stage=f"1/7 ID3 试探抬起 (+40) [{role}]",
                port="COM3" if role == "follower" else "COM4",
                start_pose=start,
                baseline=start,
                target=target,
                active_axes=[2],
                hold_axes=[1],
                min_disp=25,
                max_err=15,
                hold_tol=30,
                read_settled_fn=lambda tgt, **kw: quick_test.wait_and_read_settled_pose(
                    bus, tgt, settle_timeout_s=0.5, reassert_goal=False, **kw
                ),
            )
        assert res["ok"] is True
        assert res["actual"][2] == start[2] + 40

    def test_stage1_disconnect_oserror_fails_cleanly_without_id2_writes(self):
        class _DisconnectBus(_SimFollowerBus):
            def read_positions(self, retries: int = 3) -> list[int]:
                if len(self.writes) > 0:
                    raise OSError("Simulated USB disconnect")
                return list(self.start_pose)

        bus = _DisconnectBus(BASELINE_COM3)
        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-follower", "--port", "COM3", "--profile", "two-axis", "-y"])

        assert rc == 1
        assert all(wp[1] == BASELINE_COM3[1] for wp in bus.writes)


class TestMotionToleranceAndContinuousSemantics:
    """Offline regression suite for ALL 9 cases in NexArm教学臂运动容差与连续控制方案.md."""

    @pytest.mark.parametrize("remaining", [18, 24, 25])
    def test_case1_case2_final_return_no_cliff_at_18_24_25_when_settled_at_start(self, remaining: int):
        """Cases 1 & 2: final return with remaining 18/24/25 settling at 1007 MUST PASS with zero cliff."""
        start = [983, 3140, 1007, 2011, 2116, 2570]
        baseline = list(start)
        baseline[2] = 1007 + remaining
        target = list(start)

        class _SettledBus(_SimFollowerBus):
            def read_positions(self, retries: int = 3) -> list[int]:
                return list(start)

        bus = _SettledBus(start)
        with patch.object(quick_test.time, "sleep"):
            res = quick_test.verify_motion_stage(
                stage="7/7 回程 ID3 归零 (0)",
                port="COM3",
                start_pose=start,
                baseline=baseline,
                target=target,
                active_axes=[2],
                hold_axes=[1],
                min_disp=25,
                max_err=20,
                hold_tol=35,
                is_return_step=True,
                require_stable_samples=3,
                check_all_return_tol=40,
                read_settled_fn=lambda tgt, **kw: quick_test.wait_and_read_settled_pose(
                    bus, tgt, settle_timeout_s=0.5, reassert_goal=False, **kw
                ),
            )
        assert res["ok"] is True
        assert res["outcome"] == "passed"
        assert res["actual"] == start

    def test_case3_case4_point_move_plus15_to_14_passes_and_plus14_to_0_is_unverified(self):
        """Cases 3 & 4: jog +15->+14 passes with 1-tick residual; jog +14->+0 is 'unverified' (NOT passed)."""
        start = [983, 3140, 1007, 2011, 2116, 2570]

        # Case 3: +15 -> actual +14
        t15 = list(start); t15[2] = start[2] + 15
        a14 = list(start); a14[2] = start[2] + 14
        r3 = quick_test.evaluate_point_move(label="点动", port="COM3", start=start, target=t15, actual=a14)
        assert r3["ok"] is True
        assert r3["outcome"] == "passed"
        assert r3["responded"] is True
        assert r3["diffs"][2] == -1

        # Case 4: +14 -> actual +0 (MUST NOT be marked passed!)
        t14 = list(start); t14[2] = start[2] + 14
        r4 = quick_test.evaluate_point_move(label="点动", port="COM3", start=start, target=t14, actual=list(start))
        assert r4["ok"] is False
        assert r4["outcome"] == "unverified"
        assert r4["responded"] is False

    def test_case5_id3_160_114_bias_vs_115_passed_vs_90_stopped(self):
        """Case 5: ID3 +160 from +33: +114 -> completed_with_bias (advances), +115 -> passed, +90 -> stopped."""
        start = [983, 3140, 1007, 2011, 2116, 2570]
        base = list(start); base[2] = start[2] + 33
        tgt = list(start); tgt[2] = start[2] + 160

        def _eval(act_offset: int) -> dict:
            act_pose = list(start); act_pose[2] = start[2] + act_offset

            class _ConstBus(_SimFollowerBus):
                def read_positions(self, retries: int = 3) -> list[int]:
                    return list(act_pose)

            bus = _ConstBus(start)
            t_clock = {"t": 0.0}

            def _perf() -> float:
                t_clock["t"] += 0.2
                return t_clock["t"]

            with (
                patch.object(quick_test.time, "sleep"),
                patch.object(quick_test.time, "perf_counter", side_effect=_perf),
            ):
                return quick_test.verify_motion_stage(
                    stage="1/7 ID3 抬升到位 (+160)",
                    port="COM3",
                    start_pose=start,
                    baseline=base,
                    target=tgt,
                    active_axes=[2],
                    hold_axes=[1],
                    min_disp=65,
                    max_err=45,
                    bias_max_err=60,
                    min_clearance_lift=105,
                    hold_tol=30,
                    require_stable_samples=3,
                    read_settled_fn=lambda t, **kw: quick_test.wait_and_read_settled_pose(
                        bus, t, settle_timeout_s=0.5, reassert_goal=False, **kw
                    ),
                )

        r115 = _eval(115)
        assert r115["outcome"] == "passed" and r115["can_advance"] is True and r115["precision_ok"] is True

        r114 = _eval(114)
        assert r114["outcome"] == "completed_with_bias" and r114["can_advance"] is True and r114["responded"] is True

        r90 = _eval(90)
        assert r90["outcome"] == "stopped" and r90["can_advance"] is False

    def test_case6_hold_axis_distinguishes_stable_bias_94_95_from_active_or_cumulative_slip(self):
        """Case 6: ID3 hold +160 (anchor +127): stable +95 -> passed, stable +94 -> completed_with_bias, active slip -> stopped."""
        start = [983, 3140, 1007, 2011, 2116, 2570]
        base = list(start); base[2] = start[2] + 127
        tgt = list(start); tgt[1] = start[1] - 150; tgt[2] = start[2] + 160
        anchors = {2: start[2] + 127}

        def _run_seq(id3_offsets: list[int]) -> dict:
            seq = []
            for off in id3_offsets:
                p = list(tgt); p[2] = start[2] + off
                seq.append(p)
            it = iter(seq)

            class _SeqBus(_SimFollowerBus):
                def read_positions(self, retries: int = 3) -> list[int]:
                    return next(it, list(seq[-1]))

            bus = _SeqBus(start)
            t_clock = {"t": 0.0}

            def _perf() -> float:
                t_clock["t"] += 0.2
                return t_clock["t"]

            with (
                patch.object(quick_test.time, "sleep"),
                patch.object(quick_test.time, "perf_counter", side_effect=_perf),
            ):
                return quick_test.verify_motion_stage(
                    stage="2/7 ID2 分步抬起 (-150)",
                    port="COM3",
                    start_pose=start,
                    baseline=base,
                    target=tgt,
                    active_axes=[1],
                    hold_axes=[2],
                    hold_anchors=anchors,
                    min_disp=95,
                    max_err=35,
                    hold_tol=65,
                    hard_hold_tol=85,
                    max_cum_slip=45,
                    require_stable_samples=3,
                    read_settled_fn=lambda t, **kw: quick_test.wait_and_read_settled_pose(
                        bus, t, settle_timeout_s=0.5, reassert_goal=False, **kw
                    ),
                )

        # Stable +95 (abs_err=65 <= 65, cum_slip=32 <= 45) -> passed
        r95 = _run_seq([95, 95, 95])
        assert r95["outcome"] == "passed" and r95["can_advance"] is True

        # Stable +94 (abs_err=66 in (65,85], cum_slip=33 <= 45, zero slope) -> completed_with_bias
        r94 = _run_seq([94, 94, 94])
        assert r94["outcome"] == "completed_with_bias" and r94["can_advance"] is True

        # Active downward slip across window (+115 -> +103 -> +91) -> MUST STOP!
        r_slip = _run_seq([115, 103, 91])
        assert r_slip["outcome"] == "stopped" and r_slip["can_advance"] is False
        assert "持续下滑" in r_slip["reason"]

    def test_case7_case8_case9_probe_40_rollback_rejected_converging_passes_zero_or_reverse_stopped(self):
        """Cases 7, 8, 9 + reverse: +26->+2->0 MUST STOP; +7->+19->+31->+31->+31 PASSES; +0 or -35 STOPS."""
        start = [983, 3140, 1007, 2011, 2116, 2570]
        tgt = list(start); tgt[2] = start[2] + 40

        def _probe(offsets: list[int], advance_clock: bool = False) -> dict:
            seq = []
            for off in offsets:
                p = list(start); p[2] = start[2] + off
                seq.append(p)
            it = iter(seq)

            class _SeqBus(_SimFollowerBus):
                def read_positions(self, retries: int = 3) -> list[int]:
                    return next(it, list(seq[-1]))

            bus = _SeqBus(start)
            t_clock = {"t": 0.0}

            def _perf() -> float:
                t_clock["t"] += 0.12 if advance_clock else 0.04
                return t_clock["t"]

            with (
                patch.object(quick_test.time, "sleep"),
                patch.object(quick_test.time, "perf_counter", side_effect=_perf),
            ):
                return quick_test.verify_motion_stage(
                    stage="1/7 ID3 试探抬起 (+40)",
                    port="COM3",
                    start_pose=start,
                    baseline=start,
                    target=tgt,
                    active_axes=[2],
                    hold_axes=[1],
                    min_disp=25,
                    max_err=15,
                    hold_tol=30,
                    require_stable_samples=3,
                    read_settled_fn=lambda t, **kw: quick_test.wait_and_read_settled_pose(
                        bus, t, settle_timeout_s=0.5, reassert_goal=False, **kw
                    ),
                )

        # Case 7: +26, +2, 0 -> rollback detected, MUST NOT pass on frame 1!
        r7 = _probe([26, 2, 0, 0, 0], advance_clock=True)
        assert r7["outcome"] == "stopped" and r7["can_advance"] is False
        assert "回落" in r7["reason"]

        # Case 8: +7, +19, +31, +31, +31 -> converges cleanly & passes
        r8 = _probe([7, 19, 31, 31, 31], advance_clock=False)
        assert r8["outcome"] == "passed" and r8["can_advance"] is True
        assert r8["actual"][2] == start[2] + 31

        # Case 9: sustained +0 -> stopped
        r9 = _probe([0, 0, 0, 0, 0], advance_clock=True)
        assert r9["outcome"] == "stopped" and r9["can_advance"] is False

        # Reverse direction (-35 when target is +40) -> stopped
        r_rev = _probe([-35, -35, -35, -35], advance_clock=True)
        assert r_rev["outcome"] == "stopped" and r_rev["can_advance"] is False

    def test_deployed_follower_stage1a_80_exact_thresholds(self):
        """Pin to deployed build_staged_self_test_plan() Stage 1a (+80): +34 FAIL, +35 PASS, +0/reverse/rollback FAIL."""
        plan = quick_test.build_staged_self_test_plan(arm_role="follower", profile="two_axis")
        seg1a = plan[0]
        assert seg1a["offsets"][2] == 80
        start = [978, 3141, 1060, 2014, 2122, 2598]
        target = [start[i] + seg1a["offsets"][i] for i in range(6)]

        def _run_1a(offsets: list[int], clock_step: float = 0.12) -> dict:
            seq = []
            for off in offsets:
                p = list(start)
                p[2] = start[2] + off
                seq.append(p)
            it = iter(seq)

            class _SeqBus(_SimFollowerBus):
                def read_positions(self, retries: int = 3) -> list[int]:
                    return next(it, list(seq[-1]))

            bus = _SeqBus(start)
            t_clock = {"t": 0.0}

            def _perf() -> float:
                t_clock["t"] += clock_step
                return t_clock["t"]

            with (
                patch.object(quick_test.time, "sleep"),
                patch.object(quick_test.time, "perf_counter", side_effect=_perf),
            ):
                return quick_test.verify_motion_stage(
                    stage=seg1a["stage"],
                    port="COM3",
                    start_pose=start,
                    baseline=start,
                    target=target,
                    active_axes=seg1a["active_axes"],
                    hold_axes=seg1a["hold_axes"],
                    min_disp=seg1a["min_disp"],
                    max_err=seg1a["max_err"],
                    bias_max_err=seg1a.get("bias_max_err"),
                    min_clearance_lift=seg1a.get("min_clearance_lift"),
                    hold_tol=seg1a["hold_tol"],
                    require_stable_samples=seg1a["require_stable_samples"],
                    read_settled_fn=lambda t, **kw: quick_test.wait_and_read_settled_pose(
                        bus, t, settle_timeout_s=0.5, reassert_goal=False, **kw
                    ),
                )

        # +34 -> err=46 > 45 -> FAIL
        r34 = _run_1a([34, 34, 34, 34])
        assert r34["outcome"] == "stopped" and r34["can_advance"] is False

        # +35 -> disp=35 >= 25, err=45 <= 45 -> PASS
        r35 = _run_1a([35, 35, 35], clock_step=0.05)
        assert r35["outcome"] == "passed" and r35["can_advance"] is True

        # +0 -> FAIL
        r0 = _run_1a([0, 0, 0, 0])
        assert r0["outcome"] == "stopped" and r0["can_advance"] is False

        # Reverse -35 -> FAIL
        r_rev = _run_1a([-35, -35, -35, -35])
        assert r_rev["outcome"] == "stopped" and r_rev["can_advance"] is False

        # Rollback +50 -> +5 -> 0 -> FAIL
        r_rb = _run_1a([50, 5, 0, 0, 0])
        assert r_rb["outcome"] == "stopped" and r_rb["can_advance"] is False
        assert "回落" in r_rb["reason"]

    def test_timeout_moving_or_dropping_or_few_samples_blocked_while_stable_bias_passes(self):
        """Timeout-while-moving [+95,+115,+135], dropping [+130,+125,+119], or <3 samples MUST STOP; stable [+105,+105,+105] advances."""
        plan = quick_test.build_staged_self_test_plan(arm_role="follower", profile="two_axis")
        seg1b = plan[1]
        assert seg1b["offsets"][2] == 160
        start = [978, 3141, 1060, 2014, 2122, 2598]
        baseline = list(start)
        baseline[2] = start[2] + 44
        target = [start[i] + seg1b["offsets"][i] for i in range(6)]

        def _run_1b(offsets: list[int], *, settle_timeout_s: float = 0.5, clock_step: float = 0.04) -> dict:
            seq = []
            for off in offsets:
                p = list(start)
                p[2] = start[2] + off
                seq.append(p)
            idx_box = {"i": 0}

            class _ExactSeqBus(_SimFollowerBus):
                def read_positions(self, retries: int = 3) -> list[int]:
                    i = min(idx_box["i"], len(seq) - 1)
                    idx_box["i"] += 1
                    return list(seq[i])

            bus = _ExactSeqBus(start)
            t_clock = {"t": 0.0}

            def _perf() -> float:
                t_clock["t"] += clock_step
                return t_clock["t"]

            with (
                patch.object(quick_test.time, "sleep"),
                patch.object(quick_test.time, "perf_counter", side_effect=_perf),
            ):
                return quick_test.verify_motion_stage(
                    stage=seg1b["stage"],
                    port="COM3",
                    start_pose=start,
                    baseline=baseline,
                    target=target,
                    active_axes=seg1b["active_axes"],
                    hold_axes=seg1b["hold_axes"],
                    min_disp=seg1b["min_disp"],
                    max_err=seg1b["max_err"],
                    bias_max_err=seg1b.get("bias_max_err"),
                    min_clearance_lift=seg1b.get("min_clearance_lift"),
                    hold_tol=seg1b["hold_tol"],
                    require_stable_samples=seg1b["require_stable_samples"],
                    read_settled_fn=lambda t, **kw: quick_test.wait_and_read_settled_pose(
                        bus, t, settle_timeout_s=settle_timeout_s, reassert_goal=False, **kw
                    ),
                )

        # GPT counterexample: 11 frames at +44 then trailing 3 frames [+95, +115, +135] at timeout -> MUST STOP!
        # With clock_step=0.04 and settle_timeout_s=0.56:
        # deadline = 0.08 + 0.56 = 0.64; 14th read (+135) hits t=0.64 >= 0.64 -> tail=[95,115,135], median=+115, spread=40
        r_moving = _run_1b([44] * 11 + [95, 115, 135], settle_timeout_s=0.56, clock_step=0.04)
        assert r_moving["outcome"] == "stopped"
        assert r_moving["can_advance"] is False
        assert r_moving["is_stable"] is False
        assert r_moving["stop_reason"] == "timeout"
        assert r_moving["sample_count"] == 14
        assert r_moving["actual"][2] == start[2] + 115
        assert r_moving["tail_max_spread"] == 40

        # Timeout while dropping: trailing 3 frames [+130, +125, +119] (spread=11 > 6) -> MUST STOP!
        r_dropping = _run_1b([130, 125, 119], settle_timeout_s=0.12, clock_step=0.04)
        assert r_dropping["outcome"] == "stopped"
        assert r_dropping["can_advance"] is False
        assert r_dropping["is_stable"] is False
        assert r_dropping["sample_count"] == 3
        assert r_dropping["tail_max_spread"] == 11

        # Timeout while stably held with bias: [+105, +105, +105] (spread=0 <= 6, lift=105 >= 105, err=55 <= 60) -> completed_with_bias!
        r_stable_bias = _run_1b([105, 105, 105, 105], settle_timeout_s=0.12, clock_step=0.04)
        assert r_stable_bias["outcome"] == "completed_with_bias"
        assert r_stable_bias["can_advance"] is True
        assert r_stable_bias["is_stable"] is True

        # Insufficient samples (< 3) before timeout -> MUST STOP even if pose equals +160!
        r_few = _run_1b([160, 160], settle_timeout_s=0.05, clock_step=0.04)
        assert r_few["outcome"] == "stopped"
        assert r_few["can_advance"] is False
        assert r_few["is_stable"] is False
        assert r_few["sample_count"] < 3

    def test_stage1b_after_full_80_probe_passes_at_125_and_stops_at_90_plus_7b1_bias(self):
        """Stage 1a=+80 -> Stage 1b=+125 (+45 inc, lift=125) PASSES; +90 STOPS; Step 7b1 (+40) tolerates stable -35 bias."""
        plan = quick_test.build_staged_self_test_plan(arm_role="follower", profile="two_axis")
        seg1b = plan[1]
        seg7b1 = plan[-2]
        assert seg1b["offsets"][2] == 160
        assert seg7b1["offsets"][2] == 40
        start = [978, 3141, 1060, 2014, 2122, 2598]

        def _run_seg(seg: dict, base_off: int, actual_off: int) -> dict:
            base = list(start)
            base[2] = start[2] + base_off
            tgt = [start[i] + seg["offsets"][i] for i in range(6)]
            act = list(start)
            act[2] = start[2] + actual_off

            class _ConstBus(_SimFollowerBus):
                def read_positions(self, retries: int = 3) -> list[int]:
                    return list(act)

            bus = _ConstBus(start)
            t_clock = {"t": 0.0}

            def _perf() -> float:
                t_clock["t"] += 0.04
                return t_clock["t"]

            with (
                patch.object(quick_test.time, "sleep"),
                patch.object(quick_test.time, "perf_counter", side_effect=_perf),
            ):
                return quick_test.verify_motion_stage(
                    stage=seg["stage"],
                    port="COM3",
                    start_pose=start,
                    baseline=base,
                    target=tgt,
                    active_axes=seg["active_axes"],
                    hold_axes=seg["hold_axes"],
                    min_disp=seg["min_disp"],
                    max_err=seg["max_err"],
                    bias_max_err=seg.get("bias_max_err"),
                    min_clearance_lift=seg.get("min_clearance_lift"),
                    hold_tol=seg["hold_tol"],
                    is_return_step=bool(seg.get("is_return_step", False)),
                    require_stable_samples=seg["require_stable_samples"],
                    read_settled_fn=lambda t, **kw: quick_test.wait_and_read_settled_pose(
                        bus, t, settle_timeout_s=0.25, reassert_goal=False, **kw
                    ),
                )

        # Stage 1a moved full +80, Stage 1b settles at +125 (+45 increment, lift=+125 >= 105, err=35 <= 45) -> PASS!
        r_125 = _run_seg(seg1b, base_off=80, actual_off=125)
        assert r_125["outcome"] == "passed"
        assert r_125["can_advance"] is True

        # Stage 1a moved +80, Stage 1b only reaches +90 (+10 increment, lift=90 < 105) -> MUST STOP!
        r_90 = _run_seg(seg1b, base_off=80, actual_off=90)
        assert r_90["outcome"] == "stopped"
        assert r_90["can_advance"] is False

        # Intermediate return 7b1 (ID3 +120 -> target +40) settling stably at +5 (-35 bias) -> completed_with_bias (advances to final 7b2)!
        r_7b1 = _run_seg(seg7b1, base_off=120, actual_off=5)
        assert r_7b1["outcome"] == "completed_with_bias"
        assert r_7b1["can_advance"] is True
        assert r_7b1["is_stable"] is True

    def test_leader_smooth_demo_streams_continuously_and_never_exits_nonzero(self):
        """Competition smooth-demo mode for Leader streams continuously without mid-stage read pauses and exits 0 even on fault."""
        read_count = {"n": 0}

        class _CountingLeaderBus(_SimFollowerBus):
            def read_positions(self, retries: int = 3) -> list[int]:
                read_count["n"] += 1
                return super().read_positions(retries=retries)

        bus_ok = _CountingLeaderBus(BASELINE_LEADER_COM4)
        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus_ok),
            patch.object(quick_test.time, "sleep"),
        ):
            rc = quick_test.main(["test-leader", "--port", "COM11", "--profile", "full", "--smooth-demo", "-y"])
        assert rc == 0
        # Only pre-read + post-torque start read + 1 final read (no mid-stage settle polling pauses!)
        assert read_count["n"] <= 3
        assert max(wp[1] for wp in bus_ok.writes) == BASELINE_LEADER_COM4[1] + 300
        assert min(wp[5] for wp in bus_ok.writes) == BASELINE_LEADER_COM4[5] - 90
        assert bus_ok.torque_calls == [True, False]

        # Even if readback throws a hardware TimeoutError, --smooth-demo logs neutrally and exits 0 (never red error!)
        bus_fault = _SimFollowerBus(BASELINE_LEADER_COM4, timeout_on_read_after_writes=0)
        with (
            patch.object(quick_test, "NexArmMotorsBus", return_value=bus_fault),
            patch.object(quick_test.time, "sleep"),
        ):
            rc_fault = quick_test.main(["test-leader", "--port", "COM11", "--profile", "full", "--smooth-demo", "-y"])
        assert rc_fault == 0







