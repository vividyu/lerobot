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
