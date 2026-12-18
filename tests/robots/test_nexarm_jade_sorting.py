#!/usr/bin/env python

"""Unit tests for NexArm × gem-ai jade sorting integration (`examples/nexarm/jade_sorting.py`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "examples" / "nexarm" / "jade_sorting.py"
spec = importlib.util.spec_from_file_location("nexarm_jade_sorting", SCRIPT_PATH)
assert spec is not None and spec.loader is not None
jade_sorting = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jade_sorting)


class TestSortingConfigAndRouting:
    @pytest.mark.parametrize("args", [
        ["run"], ["run", "--dry-run"], ["run", "--policy-path", "model"],
        ["teach-poses"], ["test-bin", "--bin", "Jade"],
    ])
    def test_no_standalone_actuation(self, args):
        with (
            patch.object(jade_sorting, "cmd_run") as run,
            patch.object(jade_sorting, "cmd_test_bin") as test_bin,
            patch.object(jade_sorting, "cmd_teach_poses") as teach,
        ):
            assert jade_sorting.main(args) == 2
            run.assert_not_called()
            test_bin.assert_not_called()
            teach.assert_not_called()

    def test_missing_config_does_not_guess_ports(self, tmp_path):
        hw = jade_sorting.resolve_hardware_from_yaml(tmp_path / "missing.yaml")
        assert hw["follower_port"] == hw["leader_port"] == ""

    def test_load_and_save_roundtrip(self, tmp_path):
        cfg_path = tmp_path / "sorting_bins.json"
        cfg = jade_sorting.default_sorting_config()
        cfg["backend_url"] = "http://127.0.0.1:9000"
        cfg["poses"]["home"] = [1000, 3000, 1200, 2048, 2048, 1600]
        cfg["bins"]["Jade"]["drop_pose"] = [1500, 2800, 1400, 2048, 2048, 2600]
        jade_sorting.save_sorting_config(cfg, cfg_path)

        loaded = jade_sorting.load_sorting_config(cfg_path)
        assert loaded["backend_url"] == "http://127.0.0.1:9000"
        assert loaded["poses"]["home"] == [1000, 3000, 1200, 2048, 2048, 1600]
        assert loaded["bins"]["Jade"]["drop_pose"] == [1500, 2800, 1400, 2048, 2048, 2600]

    def test_resolve_target_bin_exact_and_keywords(self):
        cfg = jade_sorting.default_sorting_config()

        bin_id, meta, _ = jade_sorting.resolve_target_bin("翡翠", 0.92, cfg)
        assert bin_id == "Jade"
        assert meta["number"] == "03"

        bin_id, _, _ = jade_sorting.resolve_target_bin("White Jade", 0.88, cfg)
        assert bin_id == "HetianYu"

        bin_id, _, _ = jade_sorting.resolve_target_bin("红玉髓", 0.85, cfg)
        assert bin_id == "Carnelian"

        bin_id, _, _ = jade_sorting.resolve_target_bin("DongLingYu", 0.95, cfg)
        assert bin_id == "DongLingYu"

    def test_resolve_target_bin_low_confidence_routes_to_review(self):
        cfg = jade_sorting.default_sorting_config()
        bin_id, meta, reason = jade_sorting.resolve_target_bin("翡翠", 0.42, cfg)
        assert bin_id == "review"
        assert meta["number"] == "06"
        assert "置信度" in reason

    def test_resolve_target_bin_unknown_class_routes_to_review(self):
        cfg = jade_sorting.default_sorting_config()
        bin_id, _, _ = jade_sorting.resolve_target_bin("紫水晶", 0.95, cfg)
        assert bin_id == "review"


class TestGeometryAndRoi:
    def test_parse_and_crop_roi(self):
        assert jade_sorting.parse_roi("none") is None
        assert jade_sorting.parse_roi("10, 20, 100, 80") == (10, 20, 100, 80)
        with pytest.raises(ValueError):
            jade_sorting.parse_roi("10,20,0,80")

        img = np.zeros((480, 640, 3), dtype=np.uint8)
        cropped = jade_sorting.crop_roi(img, (10, 20, 100, 80))
        assert cropped.shape == (80, 100, 3)

        # Clamped when exceeding bounds
        clamped = jade_sorting.crop_roi(img, (600, 450, 200, 200))
        assert clamped.shape == (30, 40, 3)

    def test_clamp_pose_and_interpolation(self):
        clamped = jade_sorting.clamp_pose([-10, 5000, 2048.4, 2048.6, 100, 500])
        assert clamped == [0, 4095, 2048, 2049, 100, 1195]

        clamped_high = jade_sorting.clamp_pose([1000, 1000, 1000, 1000, 1000, 3500])
        assert clamped_high[5] == 2833

        wps = jade_sorting.interpolate_poses([1000, 2000, 1000, 2000, 2000, 1500], [1200, 2200, 1000, 2000, 2000, 2500], steps=10)
        assert len(wps) == 10
        assert wps[-1] == [1200, 2200, 1000, 2000, 2000, 2500]
        assert wps[0][0] > 1000 and wps[4][0] < 1200


class TestBackendHttpHelpers:
    def test_classify_and_report_helpers(self):
        mock_sess = MagicMock()
        cls_resp = MagicMock()
        cls_resp.json.return_value = {
            "model_name": "convnextv2_large",
            "dataset": "Gemstones (50 classes)",
            "classification": {
                "top1_class_id": 2,
                "top1_class_name": "翡翠",
                "top1_confidence": 0.94,
                "top5_classes": ["翡翠"],
                "top5_confidences": [0.94],
            },
        }
        rep_resp = MagicMock()
        rep_resp.json.return_value = {"success": True, "daily_stats": {"total_sorted": 7}}
        mock_sess.post.side_effect = [cls_resp, rep_resp]

        with patch.object(jade_sorting, "_no_proxy_session", return_value=mock_sess):
            res = jade_sorting.classify_image_bytes("http://127.0.0.1:8000", b"\xff\xd8\xff")
            assert res["classification"]["top1_class_name"] == "翡翠"
            assert "inspection_ms" in res

            rep = jade_sorting.report_sorting_completion("http://127.0.0.1:8000", "Jade", 0.94, 180)
            assert rep["daily_stats"]["total_sorted"] == 7
            called_url = mock_sess.post.call_args_list[1].args[0]
            assert "/api/sorting/tasks/NEXARM-" in called_url
            assert called_url.endswith("/complete")


class TestReviewRegressions:
    def test_config_roundtrip_preserves_joint_limits_sync_mode_and_extra_keys(self, tmp_path):
        """A4: jade_sorting save/load must never strip joint_limits, sync_mode, or unknown fields."""
        cfg_path = tmp_path / "sorting_bins.json"
        original = {
            "backend_url": "http://127.0.0.1:8000",
            "joint_limits": [[0, 4095], [0, 4095], [0, 4095], [0, 4095], [0, 4095], [1195, 2833]],
            "sync_mode": "espnow",
            "custom_flag": "keep_me",
        }
        cfg_path.write_text(__import__("json").dumps(original), encoding="utf-8")
        loaded = jade_sorting.load_sorting_config(cfg_path)
        assert loaded["joint_limits"] == original["joint_limits"]
        assert loaded["sync_mode"] == "espnow"
        assert loaded["custom_flag"] == "keep_me"

        jade_sorting.save_sorting_config(loaded, cfg_path)
        reloaded = __import__("json").loads(cfg_path.read_text(encoding="utf-8"))
        assert reloaded["joint_limits"] == original["joint_limits"]
        assert reloaded["sync_mode"] == "espnow"
        assert reloaded["custom_flag"] == "keep_me"

    def test_vision_only_never_opens_robot_or_reports_ledger(self, tmp_path):
        """A1: --vision-only must perform zero serial opens, zero robot actions, and zero ledger reports."""
        cfg_path = tmp_path / "sorting.json"
        inf_yaml = tmp_path / "inference.yaml"
        inf_yaml.write_text(
            "robot:\n  port: COM3\n  cameras:\n    wrist:\n      index_or_path: 1\n      width: 640\n      height: 480\n      fps: 30\n",
            encoding="utf-8",
        )
        fake_frame = np.zeros((120, 160, 3), dtype=np.uint8)
        with (
            patch.object(jade_sorting, "check_backend_health", return_value={"health": {"status": "ok", "models_loaded": True}}),
            patch.object(jade_sorting, "capture_camera_frame", return_value=fake_frame) as mock_cap,
            patch.object(
                jade_sorting,
                "classify_image_bytes",
                return_value={"classification": {"top1_class_name": "翡翠", "top1_confidence": 0.92}, "inspection_ms": 42},
            ),
            patch.object(jade_sorting, "report_sorting_completion") as mock_report,
            patch.object(jade_sorting, "NexArmMotorsBus") as mock_bus,
            patch.object(jade_sorting, "_load_act_policy_and_processors") as mock_policy,
        ):
            rc = jade_sorting.main(
                [
                    "--config",
                    str(cfg_path),
                    "--inference-config",
                    str(inf_yaml),
                    "run",
                    "--vision-only",
                    "--once",
                ]
            )
        assert rc == 0
        mock_cap.assert_called_once_with(1)
        mock_bus.assert_not_called()
        mock_policy.assert_not_called()
        mock_report.assert_not_called()

    def test_act_pick_phase_imports_feature_utils_and_sends_6dof_action(self):
        """B1: _run_act_pick_phase imports build_dataset_frame & hw_to_dataset_features from feature_utils cleanly."""
        import torch

        class _FakeRobot:
            robot_type = "nexarm_follower"
            observation_features = {f"{n}.pos": float for n in jade_sorting.JOINT_NAMES}

            def __init__(self):
                self.actions = []

            def get_observation(self):
                return {f"{n}.pos": 2048.0 for n in jade_sorting.JOINT_NAMES}

            def send_action(self, action):
                self.actions.append(action)
                return action

        class _FakePolicy:
            def __init__(self):
                self.reset_called = False

            def reset(self):
                self.reset_called = True

        robot = _FakeRobot()
        policy = _FakePolicy()
        policy_cfg = MagicMock(use_amp=False)

        with patch("lerobot.common.control_utils.predict_action", return_value=torch.tensor([[1000.0, 2000.0, 1500.0, 2048.0, 2048.0, 2400.0]])):
            jade_sorting._run_act_pick_phase(
                robot=robot,
                policy=policy,
                policy_cfg=policy_cfg,
                preprocessor=lambda x: x,
                postprocessor=lambda x: x,
                device=torch.device("cpu"),
                task="pick jade",
                duration_s=0.02,
                fps=50,
            )
        assert policy.reset_called is True
        assert len(robot.actions) >= 1
        assert len(robot.actions[0]) == 6

    def test_follower_connect_rolls_back_bus_and_first_camera_on_second_camera_error(self):
        """B1: NexArmFollower.connect must disconnect bus and cam1 if cam2.connect() fails."""
        from lerobot.robots.nexarm_follower import NexArmFollower, NexArmFollowerConfig

        cfg = NexArmFollowerConfig(port="COM3")
        follower = NexArmFollower(cfg)
        follower.bus = MagicMock(is_connected=False)
        follower.bus.v1_command.return_value = bytes.fromhex("01 00 00 08 01 02 11 22 33 44")

        def _bus_connect():
            follower.bus.is_connected = True

        follower.bus.connect.side_effect = _bus_connect
        cam1 = MagicMock()
        cam2 = MagicMock()
        cam2.connect.side_effect = RuntimeError("Camera 2 busy")
        follower.cameras = {"front": cam1, "wrist": cam2}

        with pytest.raises(RuntimeError, match="Camera 2 busy"):
            follower.connect(calibrate=False)

        cam1.disconnect.assert_called_once()
        follower.bus.disconnect.assert_called_once()
        follower.bus.v1_command.assert_called_once_with(0xE0)
        follower.bus.set_torque.assert_not_called()
        follower.bus.enter_lerobot_mode.assert_not_called()

