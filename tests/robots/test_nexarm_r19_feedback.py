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
    """One bus sample for the entry and one at the end of each short window."""
    sent = []

    def stream(frames, guard, feedback):
        guard()
        cmd = frames[1] if not sent else frames[-1]
        sim.q = readings[len(sent)].copy()
        sent.append(cmd.copy())
        feedback(cmd, sim.q)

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

    # These polls are not a serial trace. Pair each lead with the following
    # measured pose. Verify that the new controller reproduces every lead.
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
    assert [r["compensation_ticks"] for r in report["load_feedback"]] == [
        trace[i]["compensation_ticks"] for i in leads
    ]
    assert len(sent) == len(responses) and task._confirm_hover
    assert task._reference is None and not sim.grasp_attempts


def _leg():
    task, sim, events = setup()
    sim.q = HOVER.copy()
    frames = task.planner.segment(sim.q, TARGET, task.cfg["open_tick"], step=STEP, vertical=True)
    return task, sim, events, frames


@pytest.mark.parametrize("elbow", [2165, 2172])
def test_frozen_from_start_or_far_from_goal_remains_a_stall(elbow):
    task, sim, _, frames = _leg()
    sent = _replay(sim, [HOVER] + [[1391, 1566, elbow, 2723, 2045, 1199]] * 10)
    with pytest.raises(MotionStallError):
        task.execute_segment(STEP, frames, TARGET)
    assert len(sent) <= 9 and not sim.grasp_attempts and not task._load_recheck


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
    if fault == "camera":
        monkeypatch.setattr(sort_camera, "wait_for_pair", lambda *args: None)
        assert task.execute_segment(STEP, frames, TARGET) == TAIL
        assert task._camera_pauses == 1 and task._load_recheck
    else:
        error = {"invalid": ValueError, "collision": ClearanceError}.get(fault, MotionStallError)
        with pytest.raises(error):
            task.execute_segment(STEP, frames, TARGET)
    assert count and len(sent) == len(readings) and not sim.grasp_attempts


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


def test_confirmation_cannot_average_away_a_frame_outside_alignment():
    task, sim, _ = setup()
    sim.q = TAIL.copy()
    x, y, z = task.planner.tcp(sim.q)
    task._confirm_hover = True
    task._last_hover_error = 5.95
    task.corrections = [[3.59, -3.56]]
    task._hover_uv, task._hover_z = [320, 240], z
    task._hover_tilt = task._wrist_tilt(sim.q)
    task.segmenter = HoverModel([prediction(327, 240)], [prediction(332, 240)])
    sim.wrist.render = lambda: stone(330, 240)
    with pytest.raises(wrist_servo.ReobserveError, match="对准判断不一致"):
        task._align(sim.q, [x, y])
    assert len(task.segmenter.frames) == 2 and not sim.writes and task._reference is None
