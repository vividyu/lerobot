"""R1 body-frame pre-grasp correction using synthetic cameras and private servo state."""

import math

import cv2
import numpy as np
import pytest

from studio.backend import color_vision
from studio.backend.table_config import fixed_template
from studio.backend.table_sim import TableSimulation

pytestmark = pytest.mark.base


def test_two_wrist_frames_compensate_simulated_offset_despite_opposing_jitter(monkeypatch):
    """Use the physical offset in the simulator, with opposite jitter only in the first pair."""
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
    first, second = observations[:2]
    assert 1 < math.dist(first, second) <= 2
    mean = np.mean([first, second], axis=0)
    assert state["corrections"][0] == pytest.approx(0.85 * mean, abs=0.01)
    assert all(math.hypot(*delta) <= 2 for delta in observations[-2:])
    assert sim.grasp_attempts == sim.release_count == 1 and sim.pick_error <= 2.5


@pytest.mark.parametrize(
    "pairs, moves, reason",
    [
        ([(17.0, 18.1)], 0, "超限"),  # Only the confirming frame exceeds 18 mm.
        ([(12.0, 12.0), (0.0, 3.0)], 1, "不一致"),  # Cap a diagonal step even after rounding.
        ([(5.3, 6.8), (2.0, 4.5)], 1, "不一致"),  # Second pair spread is above 2 mm.
        ([(6.0, 6.0), (6.1, 7.2)], 1, "未收敛"),  # Only the worst frame regresses by > 1 mm.
        ([(5.6, 5.6)] * 3, 2, "2 次"),  # Persistent error outside the tolerance exhausts both moves.
        ([(8.0, 8.0), (-8.0, -8.0), (8.0, 8.0)], 2, "2 次"),  # Reversing never resets the budget.
    ],
)
def test_unreliable_r1_correction_never_descends(monkeypatch, pairs, moves, reason):
    """Inject base-frame errors after detection and check actual simulated motion stages."""
    sim = TableSimulation(fixed_template("r1"))
    report = color_vision.correction_report
    # A moderate first disagreement now gets two fresh stationary pairs.
    # Keep the disagreement present on every retry and still require zero further motion.
    readings = iter(value for pair in [*pairs, pairs[-1], pairs[-1]] for value in pair)
    actuate = sim.sort_segment
    stages = []

    def observe(*args, **kwargs):
        result, diagnostics = report(*args, **kwargs)
        component = next(readings) / math.sqrt(2)
        return {**result, "delta": [component, component]}, diagnostics

    def record(frames, guard, feedback):
        stages.append(sim.result["step"])
        actuate(frames, guard, feedback)

    sim.sort_segment = record
    monkeypatch.setattr(color_vision, "correction_report", observe)
    state = sim.run()
    assert state["phase"] == "error" and reason in state["message"], state["message"]
    assert state["step"] == "夹爪视觉纠偏" and len(state["corrections"]) == moves
    assert all(math.hypot(*step) <= 8 for step in state["corrections"])
    assert not {"下降至观察高度", "下降抓取", "合爪"} & set(stages)
    assert not sim.grasp_attempts and not sim.release_count and not sim.grasped
    assert sim.q[5] == sim.cfg["open_tick"]
