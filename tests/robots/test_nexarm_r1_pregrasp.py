"""R1 body-frame pre-grasp correction using synthetic cameras and private servo state."""

import math

import cv2
import numpy as np
import pytest

from studio.backend import color_vision
from studio.backend.table_config import fixed_template
from studio.backend.table_sim import TableSimulation

pytestmark = pytest.mark.base


def test_single_pregrasp_frame_compensates_simulated_offset_despite_jitter(monkeypatch):
    """Use the physical offset in the simulator, with opposite jitter before and after the motion."""
    sim = TableSimulation(fixed_template("r1"))
    sim.tool_offset_mm = [-6, 2]  # above the 5 mm window even with the injected jitter
    report = color_vision.correction_report
    observations = []

    def render():
        image = sim.render_wrist()
        if sim.result["step"] == "夹爪视觉纠偏" and len(observations) < 2:
            dx = 4 if not observations else -4
            transform = np.float32([[1, 0, dx], [0, 1, 0]])
            return cv2.warpAffine(image, transform, (640, 480), borderMode=cv2.BORDER_REPLICATE)
        return image

    def observe(*args, **kwargs):
        result, diagnostics = report(*args, **kwargs)
        observations.append(result["delta"])
        return result, diagnostics

    sim.wrist.render = render
    monkeypatch.setattr(color_vision, "correction_report", observe)
    state = sim.run()
    assert state["phase"] == "completed", state["message"]
    first, second = observations
    assert math.hypot(*first) > 5 and math.hypot(*second) <= 5
    assert len(state["corrections"]) == 1
    assert state["corrections"][0] == pytest.approx(first, abs=.01)
    assert sim.grasp_attempts == sim.release_count == 1 and sim.pick_error <= 2.5


@pytest.mark.parametrize("errors, moves", [
    ([0.0], 0), ([5.0], 0), ([5.1, 1.0], 1), ([11.0, -6], 2), ([20, 20], 2), ([-18, 20], 2),
])
def test_single_frame_at_hover_with_bounded_corrections(monkeypatch, errors, moves):
    from tests.robots.test_nexarm_r13_hover import setup, stone
    task, sim, _ = setup()
    task.cfg["wrist"]["matrix"] = [[0, -.2], [-.2, 0]]
    # Test calibrated wrist errors separately from the independent physical pick.
    report = color_vision.correction_report
    images, commands = [], []

    def observe(*args, **kwargs):
        result, diagnostics = report(*args, **kwargs)
        error = errors[len(images)]
        images.append(list(sim.q))
        return {**result, "delta": [error, 0.]}, diagnostics

    def move(step, xyz):
        assert step == "夹爪视觉纠偏"
        before = task.planner.tcp(sim.q)
        assert xyz[2] == before[2] and xyz[2] > 40
        commands.append(math.dist(xyz[:2], before[:2]))
        return sim.q

    sim.wrist.render = lambda: stone(320, 240)
    monkeypatch.setattr(task, "move", move)
    monkeypatch.setattr(color_vision, "correction_report", observe)
    task.align(sim.q)
    assert len(images) == len(errors)
    assert len(task.corrections) == len(commands) == moves
    assert commands == pytest.approx([min(15, abs(d)) for d in errors[:moves]], abs=.02)
    assert sum(commands) <= 30
