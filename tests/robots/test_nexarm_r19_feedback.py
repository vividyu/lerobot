"""R19 wrist handoff, using recorded data only up to the last real observation."""
from __future__ import annotations

import math
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from studio.backend import color_vision, seg_runtime, seg_train, sort_camera, wrist_servo
from studio.backend.motion_feedback import MotionStallError
from studio.backend.sort_paths import ClearanceError
from tests.robots.test_nexarm_r13_hover import ROOT, STEP, setup, stone
from tests.robots.test_nexarm_r17_feedback import _archive
from tests.robots.test_nexarm_wrist_pregrasp import HoverModel, prediction

pytestmark = pytest.mark.base

HOVER = [1391, 1568, 2165, 2723, 2045, 1199]
TAIL = [1391, 1562, 2182, 2725, 2045, 1199]
TARGET = [200.69, -162.86, 43.8]


def _replay(sim, readings):
    """Inject archived polls in order over one new, counterfactual smooth leg.

    Polls are not a servo trace. No missing exposure or physical response to
    new targets is inferred. Preserve the measured endpoints for re-observation.
    """
    sent = []

    def stream(frames, guard, feedback):
        assert not sent, "A correction must not replay or append motion windows"
        sent.append(frames)
        assert len(frames) >= 3
        for index, cmd in enumerate(frames[1:]):
            guard()
            sample = round(index * (len(readings) - 1) / (len(frames) - 2))
            sim.q = readings[sample].copy()
            if index % 3 == 0 or index == len(frames) - 2:
                feedback(cmd, sim.q.copy())

    sim.sort_segment = stream
    return sent


@pytest.mark.skipif(not os.getenv("NEXARM_WRIST_R17_PACKAGE"), reason="Local pregrasp ONNX package required")
def test_logged_pair_and_feedback_stop_at_first_unrecorded_exposure(tmp_path):
    data = _archive(19)
    trace = data["feedback"]
    task, sim, _ = setup()
    xy = data["registered_green_xy_mm"]
    sim.q = trace[0]["ticks"]
    task.scene["stone"]["xy"] = task.reviewed["stone"]["xy"] = xy
    task.planner.set_scene(task.scene)
    assert len(trace) == 44
    for row in trace:
        p = task.planner.tcp(row["ticks"])
        assert p == pytest.approx(row["pad_xyz_mm"], abs=0.01)
        assert math.dist(p[:2], xy) == pytest.approx(row["xy_to_green_mm"], abs=0.001)

    # The old windows provide the measured poses, never the new commands.
    leads = [i for i, row in enumerate(trace) if row["compensation_ticks"] is not None]
    responses = [trace[leads[0] - 1]["ticks"], *(trace[i + 1]["ticks"] for i in leads)]
    sent = _replay(sim, responses)
    files = [(ROOT / r["sample"]).with_name("raw_wrist.png") for r in data["samples"]]
    if not all(path.exists() for path in files):
        pytest.skip("Local R19 raw wrist pair absent")
    images = [cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR) for path in files]
    engine = seg_runtime.Segmenter(seg_train.SegTrain(tmp_path))
    model = engine.models.import_model(Path(os.environ["NEXARM_WRIST_R17_PACKAGE"]).read_bytes())
    engine.models.activate(model["id"], engine.prepare_loaded_wrist, target="wrist")
    task.segmenter = engine
    captures = []
    task.samples = SimpleNamespace(record_wrist=lambda **event: captures.append(event))

    class NoLaterExposure(Exception):
        pass

    def render():
        if not images:
            raise NoLaterExposure
        assert not sent and sim.q == HOVER
        return images.pop(0)

    sim.wrist.render = render
    with pytest.raises(NoLaterExposure):
        task.align(sim.q)
    assert len(captures) == 2
    for event, sample in zip(captures, data["samples"], strict=True):
        value = event["report"]["candidates"][0]
        expected = sample["candidates"][0]
        assert value["from_yolo"] and value["yolo_score"] == pytest.approx(expected["yolo_score"], abs=0.002)
        assert value["center_uv"] == pytest.approx(expected["center_uv"], abs=0.2)
    assert task.corrections == [data["step_request"]["delta_mm"]]
    (report,) = task.motion_history
    assert report["tail_recheck"] and report["actual"] == TAIL
    assert len(sent) == 1 and task._confirm_hover
    assert len(responses) > 10 and sim.q == TAIL
    assert math.dist(task.planner.tcp(TAIL)[:2], xy) < wrist_servo.ALIGN_MM
    assert task._reference is None and not sim.grasp_attempts


def _leg():
    task, sim, events = setup()
    sim.q = HOVER.copy()
    frames = task.planner.segment(sim.q, TARGET, task.cfg["open_tick"], step=STEP, vertical=True)
    return task, sim, events, frames


@pytest.mark.parametrize("elbow", [2165, 2172])
def test_frozen_or_partial_motion_requires_new_measurement_not_more_ticks(elbow):
    task, sim, _, frames = _leg()
    measurement = HOVER if elbow == HOVER[2] else [1391, 1566, elbow, 2723, 2045, 1199]
    sent = _replay(sim, [HOVER] + [measurement] * 10)
    end = task.execute_segment(STEP, frames, TARGET)
    assert end == sim.q and sim.q[2] == elbow
    assert len(sent) == 1 and not sim.grasp_attempts and task._load_recheck
    assert task._reference is None


@pytest.mark.parametrize("fault", ["moving", "sag", "grip", "invalid", "collision", "camera"])
def test_no_replay_of_discarded_path_while_settling(fault, monkeypatch):
    task, sim, events, frames = _leg()
    readings = [
        [1391, 1566, j, 2723, 2045, 1199] for j in (2164, 2164, 2164, 2164, 2164, 2168, 2172)
    ]
    readings += [[1391, 1565, 2176, 2724, 2045, 1199]] + [TAIL] * 8
    sent = _replay(sim, readings)
    read = sim.sort_read
    count = 0

    def settling():
        return events and events[-1][1].get("state") == "retry"

    def sample():
        nonlocal count
        q = read()
        if settling():
            count += 1
            if fault == "moving":
                q[0] += 8 * (count % 2)
            elif fault == "sag":
                q[1] -= 9
            elif fault == "grip":
                q[5] += 90
            elif fault == "invalid":
                q[4] = 0
            elif fault == "collision":
                q[0] += 1
            elif fault == "camera" and count == 1:
                raise sort_camera.CameraGap("模拟短断流")
        return q

    sweep = task.planner._sweep

    def check(a, b):
        if fault == "collision" and settling():
            raise ClearanceError("复读扫掠碰撞")
        sweep(a, b)

    monkeypatch.setattr(task.planner, "_sweep", check)
    sim.sort_read = sample
    if fault == "sag":
        # A stable sag still above clearance transfers to the vertical recovery.
        end = task.execute_segment(STEP, frames, TARGET)
        assert end[1] == TAIL[1] - 9 and task.planner.tcp(end)[2] < 42
        assert task._load_recheck and task._reference is None
    elif fault == "camera":
        monkeypatch.setattr(sort_camera, "wait_for_pair", lambda *args: None)
        assert task.execute_segment(STEP, frames, TARGET) == TAIL
        assert task._camera_pauses == 1 and task._load_recheck
    else:
        error = {"invalid": ValueError, "collision": ClearanceError}.get(fault, MotionStallError)
        with pytest.raises(error):
            task.execute_segment(STEP, frames, TARGET)
    assert count and len(sent) == 1 and not sim.grasp_attempts


def test_tail_never_grants_descent_without_a_consistent_new_pair():
    task, sim, _ = setup()
    sim.q = TAIL.copy()
    task._confirm_hover = True
    task.corrections = [[3.59, -3.56]]
    task.segmenter = HoverModel(*([[]] * 8))
    sim.wrist.render = lambda: stone(320, 230)
    # Even though telemetry alone is inside ALIGN_MM, a missing wrist target
    # after global recovery must not enable the direct descent fallback.
    xy = [201.3284, -163.4899]
    task.scene["stone"]["xy"] = task.reviewed["stone"]["xy"] = xy
    task.planner.set_scene(task.scene)
    assert math.dist(task.planner.tcp(sim.q)[:2], xy) < wrist_servo.ALIGN_MM
    with pytest.raises(color_vision.WristVisionError) as missing:
        task.align(sim.q, global_steps=1)
    assert missing.value.report["reject_code"] == "missing"
    assert task._reference is None and not sim.writes


def test_confirmation_uses_consistent_pair_mean_near_alignment_boundary():
    task, sim, _ = setup()
    sim.q = TAIL.copy()
    x, y, z = task.planner.tcp(sim.q)
    task._confirm_hover = True
    task._last_hover_error = 5.95
    task.corrections = [[3.59, -3.56]]
    task._hover_uv, task._hover_z = [320, 240], z
    task._hover_tilt = task._wrist_tilt(sim.q)
    task.segmenter = HoverModel([prediction(343, 240)], [prediction(346, 240)])
    images = iter([stone(343, 240), stone(346, 240)])
    sim.wrist.render = lambda: next(images)
    # 4.6 and 5.2 mm are consistent views, averaging to 4.9 mm.
    assert task._align(sim.q, [x, y]) is None
    assert len(task.segmenter.frames) == 2 and not sim.writes and task._reference is not None
