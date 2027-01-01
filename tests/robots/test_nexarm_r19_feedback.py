"""R19 wrist handoff, using recorded data only up to the last real observation."""
from __future__ import annotations

import math
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from studio.backend import seg_runtime, seg_train, sort_camera, wrist_servo
from studio.backend.sort_paths import ClearanceError
from tests.robots.test_nexarm_r13_hover import ROOT, STEP, assert_stock_step, setup
from tests.robots.test_nexarm_r17_feedback import _archive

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
        if sent:
            raise NoLaterExposure
        assert not sent and sim.q == HOVER
        return images.pop(0)

    sim.wrist.render = render
    with pytest.raises(NoLaterExposure):
        task.align(sim.q)
    assert len(captures) == 1 and len(images) == 1
    for event, sample in zip(captures, data["samples"][:1], strict=True):
        value = event["report"]["candidates"][0]
        expected = sample["candidates"][0]
        assert value["from_yolo"] and value["yolo_score"] == pytest.approx(expected["yolo_score"], abs=0.002)
        assert value["center_uv"] == pytest.approx(expected["center_uv"], abs=0.2)
    request = data["step_request"]
    assert request["delta_mm"] == [3.59, -3.56]
    assert np.add(task.planner.tcp(HOVER)[:2], request["delta_mm"]) == pytest.approx(TARGET[:2])
    assert request["error_mm"] == pytest.approx(math.dist(xy, task.planner.tcp(HOVER)[:2]))
    # The historical polls were injected; they cannot validate the result of this different command.
    uv = captures[0]["report"]["candidates"][0]["center_uv"]
    assert_stock_step(task, HOVER, uv, task.corrections[0], task._last_hover_error, snapshot=captures[0]["extra"])
    (report,) = task.motion_history
    assert report["actual"] == TAIL and report["load_feedback"]
    assert len(sent) == 1 and len(task.corrections) == 1
    assert len(responses) > 10 and sim.q == TAIL
    assert math.dist(task.planner.tcp(TAIL)[:2], xy) < wrist_servo.ALIGN_MM
    assert not sim.grasp_attempts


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
    assert len(sent) == 1 and not sim.grasp_attempts


@pytest.mark.parametrize("fault", ["sag", "invalid", "collision", "camera", "cancel"])
def test_measured_tail_cannot_replay_the_old_path(fault, monkeypatch):
    task, sim, _, frames = _leg()
    sent = _replay(sim, [HOVER, TAIL])
    read = sim.sort_read
    sweep = task.planner._sweep
    sampled = []

    def sample():
        q = read()
        sampled.append(q)
        if fault == "sag":
            q[1] -= 9
        elif fault == "invalid":
            q[1] = -1
        elif fault == "collision":
            q[0] += 1
        elif fault == "camera":
            raise sort_camera.CameraGap("模拟断流")
        elif fault == "cancel":
            sim.cancel.set()
        return q

    def check(a, b):
        if fault == "collision" and sampled:
            raise ClearanceError("复读扫掠碰撞")
        sweep(a, b)

    monkeypatch.setattr(task.planner, "_sweep", check)
    sim.sort_read = sample
    if fault == "sag":
        end = task.execute_segment(STEP, frames, TARGET)
        assert end[1] == TAIL[1] - 9 and task.planner.tcp(end)[2] < 42
    else:
        error = {"invalid": ValueError, "collision": ClearanceError}.get(fault, RuntimeError)
        with pytest.raises(error):
            task.execute_segment(STEP, frames, TARGET)
    assert sampled and len(sent) == 1 and not sim.grasp_attempts
