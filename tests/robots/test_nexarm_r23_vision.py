"""R23 wrist pickup checks, using local archived exposures when present."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from studio.backend import color_vision, seg_runtime, seg_train, table_config, table_vision

pytestmark = pytest.mark.base
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("layout", ["r1", "r2"])
def test_yolo_selects_largest_eligible_contour_at_every_height(layout) -> None:
    raw = np.zeros((480, 640, 3), np.uint8)
    # A large, narrow, notched silhouette and a smaller high-confidence detection.
    # Its centre is more than 30 mm from the cross. The motion controller
    # limits travel, independently of which eligible mask is the largest.
    points = [[418, 225], [582, 225], [582, 255], [572, 255], [572, 230],
              [428, 230], [428, 255], [418, 255]]
    small = [[310, 230], [330, 230], [330, 250], [310, 250]]
    detections = [
        dict(color="green", score=0.98, points=small),
        dict(color="green", score=0.50, points=points),
        dict(color="green", score=0.499, points=[[250, 170], [390, 170], [390, 310], [250, 310]]),
        dict(color="green", score=0.99, points=[[10, 10], [630, 10], [630, 470], [10, 470]]),
    ]
    engine = SimpleNamespace(
        active_wrist=lambda: "green-pick",
        wrist_pick_colors=lambda key: ("green",),
        predict_wrist=lambda image, key: detections,
    )
    moments = cv2.moments(np.int32(points))
    expected = [moments[k] / moments["m00"] for k in ("m10", "m01")]
    for reference in (None, 13000):
        result = color_vision.inspect_wrist(
            raw, "green", cfg=table_config.template(layout), raw_frame=raw, segmenter=engine,
            pick_align=True, pregrasp=reference is None, descent_reference_area=reference,
        )
        assert result["ok"] and result["detector"] == "yolo"
        center, contour, entry = result["selected"]
        assert center == pytest.approx(expected)
        assert np.array_equal(contour[:, 0], points)
        assert entry["yolo_score"] == 0.50 and not entry["failed_checks"]

    detections.append(dict(color="obstacle", score=0.35, points=points))
    blocked = color_vision.inspect_wrist(
        raw, "green", cfg=table_config.template(layout), raw_frame=raw, segmenter=engine, pick_align=True,
    )
    assert blocked["reject_code"] == "obstacle_overlap" and blocked["selected"] is None


@pytest.mark.parametrize("layout", ["r1", "r2"])
def test_opencv_uses_the_visible_area_of_each_patch_in_the_aim_window(layout) -> None:
    image = np.full((480, 640, 3), 136, np.uint8)
    cv2.circle(image, (270, 240), 40, (37, 160, 15), -1)
    cv2.circle(image, (370, 240), 20, (37, 160, 15), -1)
    cv2.circle(image, (535, 240), 50, (37, 160, 15), -1)
    result = color_vision.inspect_wrist(image, "green", cfg=table_config.template(layout), pick_align=True)
    assert result["ok"] and result["detector"] == "opencv"
    assert result["selected"][0] == pytest.approx((290, 240), abs=1.0)
    assert sum(item["reject_code"] == "out_of_focus" for item in result["candidates"]) == 1


def test_opencv_pick_limits_are_distinct_from_transport() -> None:
    strip = np.int32([[0, 0], [78, 0], [78, 20], [0, 20]])
    assert color_vision._compact_metrics(strip, wrist_pick=True)["compact_ok"]
    assert not color_vision._compact_metrics(strip)["compact_ok"]
    strip[1:3, 0] = 80
    assert not color_vision._compact_metrics(strip, wrist_pick=True)["compact_ok"]
    notch = np.int32([[0, 0], [200, 0], [200, 100], [160, 100], [160, 12], [35, 12], [35, 100], [0, 100]])
    accepted = color_vision._compact_metrics(notch, wrist_pick=True)
    assert accepted["solidity"] == 0.45 and not accepted["fill_ok"] and accepted["compact_ok"]
    notch[3:5, 0] += 1
    assert not color_vision._compact_metrics(notch, wrist_pick=True)["compact_ok"]


@pytest.mark.parametrize("with_model", [False, True])
def test_r23_archived_wrist_exposures(with_model: bool, tmp_path: Path) -> None:
    archive = next((ROOT.parents[1] / "docs/review/附件").glob("23-*.json"), None)
    if archive is None:
        pytest.skip("R23 local archive unavailable")
    data = json.loads(archive.read_text(encoding="utf8"))
    engine = None
    if with_model:
        package = Path(
            os.getenv("NEXARM_WRIST_R17_PACKAGE")
            or ROOT / "outputs/wrist-r17/NexArm-R1-wrist-green-pregrasp-YOLO26n.zip"
        )
        if not package.is_file():
            pytest.skip("R17 wrist model package unavailable")
        engine = seg_runtime.Segmenter(seg_train.SegTrain(tmp_path))
        model = engine.models.import_model(package.read_bytes())
        engine.models.activate(model["id"], engine.prepare_loaded_wrist, target="wrist")
        assert engine.wrist_pick_colors(engine.active_wrist()) == ("green",)
    seen = []
    centers = {}
    for sample in data["wrist_samples"]:
        path = ROOT / sample["file"]
        if not path.is_file():
            pytest.skip("R23 wrist originals unavailable")
        raw = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        cfg = {**data["config"], "wrist": {**data["config"]["wrist"], "center": sample["extra"]["aim_uv"]}}
        norm, _ = table_vision.prepare_wrist(raw, cfg, "wrist_pick")
        hover = sample["step"] == "夹爪视觉纠偏"
        result = color_vision.inspect_wrist(
            norm, sample["color"], cfg=cfg, raw_frame=raw, segmenter=engine, pick_align=True,
            pregrasp=hover, descent_reference_area=None if hover else sample["extra"]["hover_area_px"],
        )
        assert result["ok"], (path, result["error"])
        assert result["detector"] == ("yolo" if with_model and sample["color"] == "green" else "opencv")
        uv, _, entry = result["selected"]
        centers[sample["file"]] = uv
        if sample["color"] == "red":
            assert 18 < entry["focus_dist_mm"] < 19
        if path.parent.name == "173926_451_0eea1d68":
            assert uv == pytest.approx((318.09, 258.06) if with_model else (313.92, 262.64), abs=0.2)
            if with_model:
                assert entry["yolo_score"] == pytest.approx(0.8737, abs=0.002)
            else:
                assert entry["solidity"] == pytest.approx(0.7591, abs=0.001)
        seen.append(path.parent.name)
    assert len(seen) == 10 and "173926_451_0eea1d68" in seen

    if with_model:
        _replay_r23_hover(data, engine, centers)


def _replay_r23_hover(data, engine, centers):
    """Apply the single-shot rules independently at recorded poses, never infer new feedback."""
    from tests.robots.test_nexarm_r13_hover import assert_stock_step, setup

    task, sim, _ = setup()
    task.segmenter = engine
    green, after, rose = (data["wrist_samples"][i] for i in (0, 3, 7))

    def proposal(sample):
        task.color = sample["color"]
        sim.q = sample["extra"]["ticks"]
        sim.wrist.render = lambda: cv2.imdecode(np.fromfile(ROOT / sample["file"], np.uint8), cv2.IMREAD_COLOR)
        _, delta, error, _ = task._align(sim.q, task.scene["stone"]["xy"])
        assert_stock_step(task, sim.q, centers[sample["file"]], delta, error)
        return error

    task.scene["stone"]["xy"] = data["motion_feedback"][5]["nominal_xyz_mm"][:2]
    original = np.subtract(task.scene["stone"]["xy"], green["extra"]["pad_xyz_mm"][:2])
    assert green["delta_mm"] == pytest.approx(original)
    assert np.linalg.norm(green["delta_mm"]) == pytest.approx(11.77, abs=.02)
    assert green["delta_mm"] == pytest.approx([8.76, -7.86], abs=.01)
    assert proposal(green) > 15
    # The second image followed this original partial command, not the 15 mm step.
    leg = data["green_correction"]
    recorded_move = np.subtract(leg["nominal_xyz_mm"][:2], leg["legs"][0]["from_xyz"][:2])
    assert recorded_move == pytest.approx([5.95, -5.34])
    task.corrections.append(recorded_move.tolist())
    assert np.linalg.norm(after["delta_mm"]) < 5
    assert 5 < proposal(after) < 10
    task.corrections.clear()
    task.scene["stone"]["xy"] = data["scene"]["stone"]["xy"]
    assert np.linalg.norm(np.subtract(task.scene["stone"]["xy"], rose["extra"]["pad_xyz_mm"][:2])) < 2
    assert proposal(rose) > 15
    assert not sim.writes
