"""January 1 pickup observations. Recorded frames stop before descent, simulations do not."""

import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from studio.backend import seg_runtime, seg_train, wrist_servo
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _standby
from tests.robots.test_nexarm_r1_tray_joint import _assert_independent_deliveries, _configure_curved_bowls
from tests.robots.test_nexarm_r13_hover import ROOT, setup

pytestmark = pytest.mark.base

# TCP, measured wrist centroid, and the residual on the original controller.
_CAPTURES = {
    "green": [
        ("142247_344_df5f4a5a", [152.1, -95.4, 44.2], [281.96, 121.45], 8.80, 25.20),
        ("142249_143_dd32e367", [157.8, -98.0, 42.4], [281.84, 157.63], 3.66, 19.68),
    ],
    "red": [
        ("142320_772_32376ee5", [222.7, -158.6, 43.8], [315.31, 147.63], 6.29, 19.07),
        ("142322_545_230579f8", [227.9, -161.6, 42.3], [315.17, 182.62], 1.82, 13.60),
    ],
}


@pytest.mark.parametrize("color", ["green", "red"])
def test_recorded_views_give_independent_positions_before_and_after_old_move(tmp_path, color: str) -> None:
    archive = ROOT / "studio/data/vision_samples/2027-01-01"
    if not all((archive / key / "raw_wrist.png").is_file() for key, *_ in _CAPTURES[color]):
        pytest.skip("Local January 1 captures are optional")
    engine = None
    if color == "green":
        package = Path(
            os.environ.get("NEXARM_WRIST_R17_PACKAGE")
            or ROOT / "outputs/wrist-r17/NexArm-R1-wrist-green-pregrasp-YOLO26n.zip"
        )
        if not package.is_file():
            pytest.skip("Local green wrist ONNX package unavailable")
        engine = seg_runtime.Segmenter(seg_train.SegTrain(tmp_path))
        model = engine.models.import_model(package.read_bytes())
        engine.models.activate(model["id"], engine.prepare_loaded_wrist, target="wrist")
    estimates, previous = [], []
    for key, xyz, uv, old_error, expected in _CAPTURES[color]:
        # The first proposed move has changed. Evaluate each archived observation
        # at its own pose without pretending the second was taken after our move.
        task, sim, _ = setup()
        meta = json.loads((archive / key / "meta.json").read_text(encoding="utf-8"))
        frame = cv2.imdecode(np.fromfile(archive / key / "raw_wrist.png", np.uint8), cv2.IMREAD_COLOR)
        assert meta["round"]["id"] == "95da13d65f3b409c8559e9779729a87e"
        assert meta["color"] == color and meta["iteration"] == len(previous) + 1
        assert meta["candidates"][0]["center_uv"] == uv
        assert math.hypot(*meta["delta_mm"]) == pytest.approx(old_error, abs=.02)
        for field in ("wrist", "pick_z", "hover_mm"):
            assert task.cfg[field] == meta["config"][field]
        task.segmenter, task.color = engine, color
        sim.wrist.render = lambda img=frame: img.copy()
        sim.q = meta["extra"]["ticks"]
        assert task.planner.tcp(sim.q) == pytest.approx(xyz, abs=.01)
        if not previous:
            origin = np.add(xyz[:2], meta["delta_mm"]).tolist()
        task.corrections = previous.copy()
        previous.append(meta["delta_mm"])
        task.scene["stone"].update(xy=origin, color=color)
        task.planner.set_scene(task.scene)
        _, step, error, z = task._align(sim.q, origin)
        assert z == xyz[2] and not sim.writes and not sim.grasp_attempts
        assert error == pytest.approx(expected, abs=.2)
        assert wrist_servo.ALIGN_MM < math.hypot(*step) <= 15
        extra = meta["extra"]
        delta = np.array(extra["base_mm_per_px_before_zoom"]) @ np.subtract(uv, task._snapshot_aim["aim_uv"])
        assert np.linalg.norm(delta) == pytest.approx(error, abs=.2)
        assert step == pytest.approx(delta * min(1, 15 / error), abs=.2)
        estimates.append(delta + xyz[:2])
    assert math.dist(*estimates) < .6


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_two_stones_with_camera_offset_reach_both_bowls(rig, fixed, monkeypatch) -> None:  # noqa: F811
    """Independent virtual camera, encoders and 25 mm pinch width, with OEM follower."""
    _standby(rig, fixed)
    _configure_curved_bowls(fixed)
    fixed.cfg["collision_only_mode"] = True
    fixed.tool_offset_mm = [-16.0, 3.0]
    fixed.width_mm = 25.0
    fixed.contact_tick = 2014
    feedback = fixed.fixed_feedback
    closes, descents, hovers = {}, {}, {}

    def observe(step, goal):
        if step == "夹爪视觉纠偏":
            hovers.setdefault(fixed.color, fixed.planner.tcp(fixed.q))
        if step == "合爪":
            closes[fixed.color] = goal[5]
            assert math.dist(np.add(fixed.planner.tcp(goal)[:2], fixed.tool_offset_mm), fixed.pick) < 5
        if step == "下降抓取":
            descents[fixed.color] = fixed.planner.tcp(goal)
        return feedback(step, goal)

    monkeypatch.setattr(fixed, "fixed_feedback", observe)
    stones = [("green", [159, -100]), ("red", [218, -157])]
    _approve(rig, fixed, stones, ["green", "red"], allow_folded_open=True)
    state = _wait(rig)
    assert state["phase"] == "completed", (state["message"], state["batch"])
    assert fixed.grasp_attempts == fixed.release_count == 2
    for color, center in stones:
        assert math.dist(np.add(hovers[color][:2], fixed.tool_offset_mm), center) > 12.5
        assert math.dist(np.add(descents[color][:2], fixed.tool_offset_mm), center) < 5
        assert closes[color] == fixed.cfg["close_tick"] == 2833
    _assert_independent_deliveries(fixed, [1, 2])
    assert not state["possible_load"] and not fixed.grasped
