"""R22 real start pair and all sampled readbacks. No synthetic success beyond the last frame."""
from __future__ import annotations

import math
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from studio.backend import seg_runtime, seg_train, wrist_servo
from tests.robots.test_nexarm_r13_hover import ROOT, assert_stock_step, setup
from tests.robots.test_nexarm_r17_feedback import _archive
from tests.robots.test_nexarm_r19_feedback import _replay

pytestmark = pytest.mark.base


def test_r22_remaining_to_command_is_not_remaining_to_stone():
    data, (task, _, _) = _archive(22), setup()
    trace, measured = data["trace"], data["measured"]
    assert len(trace) == 224
    for row in trace:
        assert task.planner.tcp(row["ticks"]) == pytest.approx(row["pad_mm"], abs=.01)
    start, final = measured["start"], trace[-1]["pad_mm"]
    assert final == measured["final"]
    assert math.dist(start[:2], final[:2]) == pytest.approx(4.134, abs=.001)
    assert final[2] - start[2] == pytest.approx(-.2)
    assert trace[-1]["cmd"][2] - trace[-1]["ticks"][2] == 25
    assert math.dist(final[:2], data["offline_ik"]["goal_pad_mm"][:2]) == pytest.approx(3.92, abs=.01)
    assert math.dist(final[:2], data["global_xy"]) == pytest.approx(6.806, abs=.001)
    assert data["offline_ik"]["residual_mm"] < wrist_servo.ALIGN_MM < measured["global_remaining_mm"]


@pytest.mark.skipif(not os.getenv("NEXARM_WRIST_R17_PACKAGE"), reason="Needs pregrasp ONNX package")
def test_r22_single_smooth_leg_requires_fresh_exposure_at_measured_pose(tmp_path):
    data, (task, sim, _) = _archive(22), setup()
    rows = data["source_samples"]
    paths = [ROOT / row["file"] for row in rows]
    if not all(file.is_file() for file in paths):
        pytest.skip("Original R22 wrist pair absent")
    assert len(rows) == 2 and rows[0]["extra"]["pair_id"] == rows[1]["extra"]["pair_id"]
    task.scene["stone"]["xy"] = task.reviewed["stone"]["xy"] = data["global_xy"]
    task.planner.set_scene(task.scene)
    sim.q = data["offline_ik"]["from_ticks"].copy()
    engine = seg_runtime.Segmenter(seg_train.SegTrain(tmp_path))
    model = engine.models.import_model(Path(os.environ["NEXARM_WRIST_R17_PACKAGE"]).read_bytes())
    engine.models.activate(model["id"], engine.prepare_loaded_wrist, target="wrist")
    task.segmenter = engine
    captures = []
    task.samples = SimpleNamespace(record_wrist=lambda **event: captures.append(event))
    measured = data["measured"]
    readings = [row["ticks"] for row in data["trace"] if row["t"] >= measured["observed_leg_start"]]
    assert len(readings) == 43
    sent = _replay(sim, readings)

    class MissingExposure(Exception):
        pass

    def render():
        if sent:
            assert sim.q == readings[-1]
            raise MissingExposure
        assert not sent
        return cv2.imdecode(np.fromfile(paths.pop(0), np.uint8), cv2.IMREAD_COLOR)

    sim.wrist.render = render
    with pytest.raises(MissingExposure):
        task.align(sim.q)
    assert len(captures) == 1 and not captures[0]["confirm_captured"]
    for event, row in zip(captures, rows[:1], strict=True):
        obj = event["report"]["candidates"][0]
        assert obj["from_yolo"] and obj["center_uv"] == pytest.approx(row["uv"], abs=.2)
        assert obj["yolo_score"] == pytest.approx(row["score"], abs=.002)
        pose = row["extra"]["ticks"]
        assert_stock_step(
            task, pose, obj["center_uv"], task.corrections[0], task._last_hover_error, snapshot=event["extra"]
        )
    # The recorded request belongs to the original global estimate and its supplied readbacks.
    historical = data["correction"]
    assert historical["aim_uv"] == pytest.approx(rows[0]["extra"]["aim_uv"], abs=1)
    assert historical["error_mm"] == pytest.approx(math.dist(data["global_xy"], measured["start"][:2]))
    assert np.add(measured["start"][:2], historical["delta_mm"]) == pytest.approx(data["target_xy"])
    assert len(sent) == 1 and len(sent[0]) > 3
    assert all(q[5] == readings[0][5] for q in sent[0])
    assert task.motion_history[-1]["actual"] == readings[-1]
    assert not sim.grasp_attempts
