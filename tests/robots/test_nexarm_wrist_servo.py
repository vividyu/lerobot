"""End-to-end checks of printed-board hover-to-grasp handoff using a private virtual arm."""

from __future__ import annotations

import math

import numpy as np
import pytest

from studio.backend import color_task, color_vision, r1_tray, table_config, wrist_servo
from studio.backend.sort_paths import ClearanceError
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_r13_hover import setup, stone

pytestmark = pytest.mark.base


@pytest.mark.parametrize("layout", ["r1", "r2"])
@pytest.mark.parametrize("offset", [0, 4, 9, 17, 23])
def test_horizontal_then_single_vertical_with_surveyed_wrist(layout, offset):
    cfg = table_config.template(layout)
    cfg["collision_only_mode"] = True
    cfg["place_z"] = 34.0 + cfg["table"]["corner"]["surface_z_mm"]
    cfg["table"].update(
        surveyed=True, contest_stones=True, contest_third="taupe", colored_trays=True,
        **r1_tray.CURVED_BOWL_PRESET,
    )
    # A calibrated competition wrist uses the link-4 image axes.
    cfg["wrist"]["matrix"] = [[0, -.2], [-.2, 0]]
    sim = TableSimulation(cfg)
    sim.set_stones([("green", [185, -130])])
    sim.tool_offset_mm = [-offset, 0]
    sim.wrist_bias_mm = [0., 15.]  # a low-view parallax that must not trigger another move
    render, send = sim.wrist.render, sim.sort_segment
    exposures, motions = [], []

    def frame():
        step = sim.result["step"]
        assert step not in {"下降至观察高度", "近距复核", "下降抓取", "合爪前预检"}
        if step == "夹爪视觉纠偏":
            exposures.append(sim.writes)
        return render()

    def stream(frames, guard, feedback):
        step = sim.result["step"]
        if step in {"夹爪视觉纠偏", "下降抓取"}:
            path = np.asarray([sim.planner.tcp(q) for q in frames])
            motions.append(step)
            if step == "夹爪视觉纠偏":
                assert len(set(q[5] for q in frames)) == 1
                assert np.ptp(path[:, 2]) < 1.
            else:
                assert np.linalg.norm(path[:, :2] - path[0, :2], axis=1).max() < 1
                assert path[0, 2] > 40 and abs(path[-1, 2] - cfg["pick_z"]) < 1
        send(frames, guard, feedback)

    sim.wrist.render = frame
    sim.sort_segment = stream
    state = sim.run(allow_folded_open=True)
    assert state["phase"] == "completed", state["message"]
    moves = state["corrections"]
    assert len(moves) == (0 if offset <= 5 else 1 if offset <= 20 else 2)
    assert len(exposures) == len(set(exposures)) == min(1 + len(moves), 2)
    assert motions == ["夹爪视觉纠偏"] * len(moves) + ["下降抓取"]
    assert all(math.hypot(*move) <= wrist_servo.HOVER_STEP_MM for move in moves)
    assert sim.grasp_attempts == sim.release_count == 1 and sim.pick_error <= 5
    assert sim.release_events[0]["independent_contained"]


@pytest.mark.parametrize("fault", ["overlap", "cancel", "serial", "camera", "limit"])
def test_global_fallback_does_not_swallow_a_fault(monkeypatch, fault):
    cycle, sim, _ = setup()
    sim.wrist.render = lambda: stone(320, 240)

    def reject(*args, **kwargs):
        if fault == "overlap":
            raise color_vision.WristVisionError("同位置存在障碍物", {"reject_code": "obstacle_overlap"})
        if fault == "cancel":
            sim.cancel.set()
        elif fault == "serial":
            sim.pick_valid = lambda cancel: False
        elif fault == "camera":
            raise color_task.sort_camera.CameraGap("断流")
        else:
            sim.q[2] = -1
        raise color_vision.WristVisionError("未识别到玉石", {"reject_code": "missing"})

    monkeypatch.setattr(color_vision, "correction_report", reject)
    if fault == "camera":
        def timeout(*args):
            raise RuntimeError("断流未恢复")
        monkeypatch.setattr(color_task.sort_camera, "wait_for_pair", timeout)
    expected = {"overlap": ClearanceError, "limit": ValueError}.get(fault, RuntimeError)
    with pytest.raises(expected):
        cycle.align(sim.q.copy())
        cycle._direct_descend_and_close()
    assert sim.writes == sim.grasp_attempts == 0
