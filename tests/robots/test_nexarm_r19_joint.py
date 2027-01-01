"""R19 measured tail, using one wrist exposure per stationary pre-grasp pose."""

from __future__ import annotations

import math
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_r13_joint import ALIGN, LOW, _delivered, _exposure, _run, _stop, _stopped
from tests.robots.test_nexarm_r14_joint import STANDBY

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1"], indirect=True)]

HOVER = [1391, 1568, 2165, 2723, 2045, 1199]
TAIL = [1391, 1562, 2182, 2725, 2045, 1199]
GREEN = np.array([201.3284, -163.4899])
# R19 is a telemetry poll, not a trace of individual bus packets. Reproduce
# its dip, recovery and final 2 ticks of play over simulated feedback over a single new smooth trajectory.
JOINTS = [
    (1566, 2164, 2723), (1566, 2164, 2723), (1566, 2164, 2723),
    (1566, 2165, 2723), (1566, 2168, 2723), (1566, 2172, 2723),
    (1565, 2172, 2724), (1565, 2176, 2724), (1562, 2180, 2724),
] + [(1562, 2180, 2724)] * 5 + [(1562, 2181, 2724), (1562, 2182, 2725)]


def _replay_tail(rig, scene, patch, green, hover, tail, readings, camera, case, *, recorded=None):
    def actuate(run, step, q):
        if step == ALIGN and run.leg == 1:
            index = round((len(readings) - 1) * (run.index - 1) / (run.span - 1))
            q = hover.copy()
            sample = readings[index]
            q[1:1 + len(sample)] = sample
        return q

    def eye(run):
        if run.leg and case in {"estop", "serial"}:
            _stop(rig, run, case)
            if recorded is not None:
                raise RuntimeError("No post-correction exposure in the recording")
        if recorded is not None:
            return recorded.copy()
        return camera(run.leg)

    def infer(raw, model):
        mask = cv2.inRange(raw, scene.paint, scene.paint)
        (contour,) = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        return [{"color": "green", "score": 0.96, "points": contour[:, 0].tolist()}]

    if recorded is None:
        engine = rig.task.segmenter
        patch.setattr(engine, "active_wrist", lambda: "b" * 32)
        patch.setattr(engine, "prepare_active_wrist", lambda: None)
        patch.setattr(engine, "wrist_pick_colors", lambda key: ("green",))
        patch.setattr(engine, "predict_wrist", infer)

    state, run = _run(
        rig, scene, patch, green, hover, actuate=actuate, eye=eye, standby=STANDBY, include_rose=case == "two",
    )
    (start, _), (after, measured) = run.views
    assert measured == tail and (after, tail) in run.reads
    assert start < after and all(step == ALIGN for step, _, _ in run.writes[start:after])
    assert all(not report.get("tail_recheck") for report in state["motion_feedback"])
    return state, run


def _round(rig, scene, patch, scenario, *, recorded=None):
    def camera(leg):
        frame = _exposure(scene, decoy=False)
        # A first or second static view can be shifted. There is no duplicate
        # exposure at the same pose to compare against the original image.
        if scenario == "offset" and leg:
            frame = np.roll(frame, (5, 4), axis=(0, 1))
        if scenario == "unstable" and leg:
            frame = np.roll(frame, 16, axis=1)
        return frame

    return _replay_tail(rig, scene, patch, GREEN, HOVER, TAIL, JOINTS, camera, scenario, recorded=recorded)


@pytest.mark.parametrize("scenario", ["aligned", "offset", "unstable", "two"])
def test_r19_one_fresh_view_at_tail_before_descent(rig, fixed, monkeypatch, scenario):  # noqa: F811
    state, run = _round(rig, fixed, monkeypatch, scenario)
    assert math.dist(fixed.planner.tcp(TAIL)[:2], GREEN) < 2
    descent = next(i for i, (step, _, _) in enumerate(run.writes) if step == LOW)
    tail = run.views[1][0]
    assert run.leg == 1 and tail == descent
    _delivered(fixed, state, (1, 2) if scenario == "two" else (1,))


@pytest.mark.parametrize("fault", ["estop", "serial"])
def test_r19_interruption_at_tail_stops_all_writes(rig, fixed, monkeypatch, fault):  # noqa: F811
    state, run = _round(rig, fixed, monkeypatch, fault)
    assert run.views[-1] == (len(run.writes), TAIL)
    _stopped(rig, fixed, state, run)


@pytest.mark.skipif(not os.getenv("NEXARM_WRIST_R17_PACKAGE"), reason="Needs local wrist ONNX package")
def test_r19_field_frame_reaches_new_exposure_without_blind_descent(rig, fixed, monkeypatch):  # noqa: F811
    root = Path(__file__).resolve().parents[2] / "studio/data/vision_samples/2026-12-31"
    first = root / "154153_642_00627ed4/raw_wrist.png"
    if not first.exists():
        pytest.skip("Needs local 15:41:53 pregrasp images")
    frame = cv2.imread(str(first))
    assert frame is not None
    engine = rig.task.segmenter
    model = engine.models.import_model(Path(os.environ["NEXARM_WRIST_R17_PACKAGE"]).read_bytes())
    engine.models.activate(model["id"], engine.prepare_loaded_wrist, target="wrist")
    assert engine.wrist_pick_colors(model["id"]) == ("green",)
    infer = engine.predict_wrist
    seen = []

    def record(image: np.ndarray, key: str) -> list[dict]:
        objects = infer(image, key)
        if any(obj["color"] == "green" for obj in objects):
            seen.append(image.copy())
        return objects

    monkeypatch.setattr(engine, "predict_wrist", record)
    fixed.cfg["table"]["profiles"]["wrist_pick"]["board_neutral"] = True
    result, run = _round(rig, fixed, monkeypatch, "estop", recorded=frame)
    assert len(seen) == 1 and np.array_equal(seen[0], frame)
    assert [q for _, q in run.views] == [HOVER, TAIL], result["message"]
    _stopped(rig, fixed, result, run)
