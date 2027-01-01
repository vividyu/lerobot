"""Vertical correction with a private virtual arm and synthetic wrist stream."""

from __future__ import annotations

import numpy as np
import pytest

from studio.backend.table_config import template
from studio.backend.table_sim import TableSimulation

pytestmark = pytest.mark.base


def _fast() -> TableSimulation:
    cfg = template("r1")
    cfg["collision_only_mode"] = True
    sim = TableSimulation(cfg)
    sim.set_stones([("green", [185, -130])])
    return sim


@pytest.mark.parametrize("persistent", [False, True])
def test_unfinished_high_turn_is_replanned_before_any_traverse(persistent: bool) -> None:
    sim = _fast()
    sim.q[3] -= 240
    stream, apply = sim.sort_segment, sim.fixed_feedback
    turns = []
    stalled = False

    def segment(frames, guard, feedback):
        nonlocal stalled
        if sim.result["step"] == "接近玉石":
            turn = sim.planner.last_legs[0]
            assert turn["kind"] == "orient" and frames[0] == sim.q
            stalled = not turns or persistent
            turns.append([turn["end"], 0])
        stream(frames, guard, feedback)

    def encoder(step, goal):
        if step == "接近玉石" and stalled:
            turns[-1][1] += 1
            return sim.q.copy()
        return apply(step, goal)

    sim.sort_segment, sim.fixed_feedback = segment, encoder
    result = sim.run()
    assert len(turns) == 2
    assert all(writes <= end for end, writes in turns)
    if persistent:
        assert "仍未摆直" in result["message"]
        assert sim.grasp_attempts == sim.release_count == 0
    else:
        assert result["phase"] == "completed", result["message"]
        assert sim.grasp_attempts == sim.release_count == 1


@pytest.mark.parametrize("offset", [0., 4., 6.])
def test_fast_descent_never_samples_low_or_moves_sideways(offset: float) -> None:
    sim = _fast()
    sim.tool_offset_mm = [-offset, 0.]
    capture, send = sim.wrist.render, sim.sort_segment
    strokes, heights = [], []

    def render():
        assert sim.result["step"] not in {"下降至观察高度", "近距复核", "下降抓取", "合爪前预检"}
        if sim.result["step"] == "夹爪视觉纠偏":
            heights.append(sim.planner.tcp(sim.q)[2])
        return capture()

    def stream(frames, guard, feedback):
        if sim.result["step"] == "下降抓取":
            strokes.append(np.array([sim.planner.tcp(q) for q in frames]))
        send(frames, guard, feedback)

    sim.wrist.render = render
    sim.sort_segment = stream
    result = sim.run()
    assert result["phase"] == "completed", result["message"]
    assert len(heights) == (1 if offset <= 5 else 2)
    assert all(abs(z - 45) < 1 for z in heights)
    assert len(strokes) == sim.grasp_attempts == sim.release_count == 1
    path, = strokes
    assert path[0, 2] > 43 and abs(path[-1, 2] - 5) <= 1
    assert np.linalg.norm(path[:, :2] - path[0, :2], axis=1).max() <= 1
