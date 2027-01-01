"""R1 pregrasp segmentation with the in-memory OEM controller and USB transport."""

import os
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from tests.robots import test_nexarm_r17_joint as joint
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1"], indirect=True)]


def test_model_changed_after_confirmation_does_not_start_round(rig, fixed):  # noqa: F811
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200
    result = rig.post(
        "auto", colors=["green"], confirmed=True, calibration_id=saved.json()["calibration_id"],
        wrist_seg_model_id="a" * 32,
    )
    assert result.status_code == 409 and "夹爪识别版本" in result.text
    assert CMD_WRITE_POS not in rig.sim.history


def test_scope_ends_before_descent_and_next_colour(rig, fixed, monkeypatch):  # noqa: F811
    """Synthetic YOLO contours cover the otherwise unavailable post-correction frames."""
    engine = rig.task.segmenter
    calls = []

    def infer(raw, model):
        calls.append((fixed.result["step"], fixed.release_count))
        mask = cv2.inRange(raw, np.array(fixed.paint, np.uint8), np.array(fixed.paint, np.uint8))
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        contour = max(contours, key=cv2.contourArea)
        return [{"color": "green", "score": .96, "points": contour[:, 0].tolist()}]

    monkeypatch.setattr(engine, "active_wrist", lambda: "b" * 32)
    monkeypatch.setattr(engine, "prepare_active_wrist", lambda: None)
    monkeypatch.setattr(engine, "wrist_pick_colors", lambda key: ("green",))
    monkeypatch.setattr(engine, "predict_wrist", infer)
    result, _ = joint._round(rig, fixed, monkeypatch, joint.R16, replay_slip=False, include_rose=True)
    assert result["phase"] == "completed", (result["step"], result["message"], calls)
    assert calls == [(joint.ALIGN, 0)]
    assert [e["slot_id"] for e in fixed.release_events] == [1, 2]
    assert all(e["detached"] and e["independent_contained"] for e in fixed.release_events)


@pytest.mark.skipif(not os.getenv("NEXARM_WRIST_R17_PACKAGE"), reason="Requires local R17 model and camera pair")
def test_real_r17_exposure_reaches_vertical_descent_then_estop(rig, fixed, monkeypatch):  # noqa: F811
    """Replay one actual exposure before the first descent write."""
    root = Path(__file__).resolve().parents[2]
    paths = sorted((root / "studio/data/auto_capture/2026-12-31/wrist").glob("145502_*.png"))
    assert len(paths) == 2
    images = [cv2.imread(str(p)) for p in paths]
    assert all(img is not None for img in images)
    engine = rig.task.segmenter
    model = engine.models.import_model(Path(os.environ["NEXARM_WRIST_R17_PACKAGE"]).read_bytes())
    engine.models.activate(model["id"], engine.prepare_loaded_wrist, target="wrist")
    assert engine.active() == "opencv" and engine.wrist_pick_colors(model["id"]) == ("green",)
    field = replace(joint.R16, xy=(203.312731, -163.807637), hover=[1388, 1565, 2172, 2727, 2045, 1199])
    fixed.cfg["table"]["profiles"]["wrist_pick"]["board_neutral"] = True
    seen, stop = [], []
    transmit = rig.mgr.sort_segment

    def exposure(scene, *, decoy):
        seen.append(scene.q.copy())
        # Both captured exposures were taken at the same original pose.
        # Simulate a missed detection after the new first correction.
        return images[0].copy() if len(seen) == 1 else np.full_like(images[0], 160)

    def stream(frames, guard, feedback):
        def check(target, actual):
            if rig.task.state["step"] == "下降抓取" and not stop:
                stop.append(len(rig.sim.history))
                rig.mgr.estop()
            feedback(target, actual)

        transmit(frames, guard, check)

    monkeypatch.setattr(joint, "_exposure", exposure)
    monkeypatch.setattr(rig.mgr, "sort_segment", stream)
    # Keep the original synthetic front camera for this wrist-only recording.
    # There is no separately registered global image or post-motion exposure.
    result, run = joint._round(rig, fixed, monkeypatch, field, replay_slip=False, register=False)
    assert len(seen) == 2 and seen[0] == field.hover and seen[1] != field.hover, (seen, result["message"])
    assert joint.LOW in run.streams
    assert len(result["corrections"]) == run.leg == 1
    assert 5 < np.linalg.norm(result["corrections"][0]) <= 15
    assert any(s == joint.ALIGN for s, _, _ in run.writes)
    assert any(w["code"] == "wrist_align" for w in result["warnings"])
    assert stop and rig.mgr.get_snapshot()["estop"], result["message"]
    assert CMD_WRITE_POS not in rig.sim.history[stop[0]:]
    assert not fixed.grasp_attempts and not fixed.release_count
