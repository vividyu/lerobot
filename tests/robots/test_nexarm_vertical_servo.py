"""Vertical correction with a private virtual arm and synthetic wrist stream."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from studio.backend import wrist_servo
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


def test_motion_hint_uses_two_distinct_causal_frames_and_ignores_zoom() -> None:
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[176:304, 256:384] = np.random.default_rng(88).integers(18, 156, (128, 128, 3), np.uint8)
    contour = cv2.ellipse2Poly((320, 240), (55, 55), 0, 0, 360, 5)[:, None, :]
    watch = wrist_servo.DescentWatch.anchored(frame, contour, template("r1"), 0, 0.0)
    assert watch is not None

    def warped(dx: int, scale: float) -> np.ndarray:
        transform = cv2.getRotationMatrix2D((320, 240), 0, scale)
        transform[0, 2] += dx
        return cv2.warpAffine(frame, transform, (640, 480))

    assert not watch.shifted(0.10, warped(0, 1.05), 0.11)
    assert not watch.shifted(0.20, warped(0, 1.10), 0.21)
    assert not watch.shifted(0.25, warped(15, 1), 0.26)  # 3 mm, inside the grasp tolerance
    assert not watch.shifted(0.30, warped(30, 1), 0.31)
    assert not watch.shifted(0.30, warped(30, 1), 0.32)  # same exposure
    assert not watch.shifted(0.41, warped(30, 1), 0.40)  # future
    assert watch.shifted(0.40, warped(30, 1.05), 0.41)
    assert not watch.shifted(0.50, warped(30, 1.05), 0.92)  # stale


@pytest.mark.parametrize("low", [False, True])
def test_fast_descent_pauses_on_drift_then_corrects_at_one_height(low: bool) -> None:
    """The first post-slip write must lift vertically if the jaws flank the stone."""
    sim = _fast()
    legs: list[np.ndarray] = []
    slip: list[int] = []
    reads: list[int] = []
    send, render = sim.sort_segment, sim.wrist.render

    def wrist() -> np.ndarray:
        reads.append(sim.writes)
        return render()

    def inject(frames, guard, feedback) -> None:
        if sim.result["step"] not in {"下降至观察高度", "下降抓取"}:
            return send(frames, guard, feedback)
        path = np.array([sim.planner.tcp(q) for q in frames])
        # Keep the actual recovery legs, independent of the observation waypoint.
        if slip:
            legs.append(path)

        def drift(target, actual) -> None:
            z = sim.planner.tcp(actual)[2]
            if not slip and (z < 16 if low else z > 30):
                sim.q[0] += 15
                slip.append(sim.writes)
                feedback(target, sim.q)
                pytest.fail("The interrupted descent must unwind before issuing another command")
            feedback(target, actual)

        send(frames, guard, drift)

    sim.wrist.render = wrist
    sim.sort_segment = inject
    result = sim.run()
    assert result["phase"] == "completed", result["message"]
    assert len(slip) == 1 and reads.count(slip[0]) >= 2
    assert sim.grasp_attempts == sim.release_count == 1 and sim.pick_error < 2.5
    if low:
        lift = legs[0]
        assert lift[-1, 2] > lift[0, 2] + 8
        assert np.linalg.norm(lift[:, :2] - lift[0, :2], axis=1).max() <= 1
    shift = legs[1 if low else 0]
    assert math.dist(shift[0, :2], shift[-1, :2]) > 2
    assert np.ptp(shift[:, 2]) <= 1
    assert wrist_servo.above_stone(sim.cfg, shift[:, 2].min())
    assert np.linalg.norm(legs[-1][:, :2] - legs[-1][0, :2], axis=1).max() <= 1


@pytest.mark.parametrize("persistent", [False, True])
def test_fast_descent_reobserves_missing_target_before_closure(persistent: bool) -> None:
    """A lost exposure is retried. Persistent loss cannot trigger a blind grasp."""
    sim = _fast()
    render = sim.wrist.render
    reads: list[int] = []

    def blackout() -> np.ndarray:
        if sim.result["step"] == "下降抓取":
            reads.append(sim.writes)
            if persistent or len(reads) == 1:
                return np.full((480, 640, 3), 24, dtype=np.uint8)
        return render()

    sim.wrist.render = blackout
    result = sim.run()
    assert len(reads) >= 3 and len(set(reads)) == 1
    if persistent:
        assert result["phase"] == "error"
        assert result["wrist_servo"]["state"] == "blocked"
        assert sim.grasp_attempts == sim.release_count == 0
    else:
        assert result["phase"] == "completed", result["message"]
        assert sim.grasp_attempts == sim.release_count == 1


def test_cached_motion_frames_pause_but_cannot_command_a_side_step() -> None:
    """Two slipped cached exposures trigger a new stationary check, never blind steering."""
    sim = _fast()
    render = sim.wrist.render
    anchors: list[np.ndarray] = []
    reads: list[int] = []
    cached: list[int] = []

    def wrist() -> np.ndarray:
        reads.append(sim.writes)
        anchors[:] = [render()]
        return anchors[0]

    def latest(now: float) -> tuple:
        cached.append(sim.writes)
        frame = np.roll(anchors[0], 32, axis=1) if len(cached) <= 2 else anchors[0]
        return (now, frame), False, False, "", now

    sim.wrist.render = wrist
    sim.wrist.latest_causal = latest
    result = sim.run()
    assert result["phase"] == "completed", result["message"]
    assert len(cached) > 2 and reads.count(cached[1]) >= 2
    assert len(result["corrections"]) == 1  # the original hand-eye offset at hover
    assert sim.pick_error < 2.5 and sim.grasp_attempts == sim.release_count == 1
