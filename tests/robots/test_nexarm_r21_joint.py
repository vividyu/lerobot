"""R21 descent and reacquisition through Studio, virtual USB and the OEM C++ follower."""

from __future__ import annotations

import math
from collections.abc import Callable

import cv2
import numpy as np
import pytest

from lerobot.motors.nexarm.nexarm import CMD_READ_POS, CMD_WRITE_POS
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_collision_only_mode import _configure_relaxed_sim
from tests.robots.test_nexarm_color_joint import Scene
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _standby
from tests.robots.test_nexarm_r14_joint import _Run
from tests.robots.test_nexarm_vertical_joint import _Replay

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1"], indirect=True)]

MID = "下降至观察高度"
LOW = "下降抓取"
GREEN = [202.246, -163.588]


def _round(rig: Scene, scene: TableSimulation, patch: pytest.MonkeyPatch, case: str) -> tuple[dict, _Run]:
    _standby(rig, scene)
    _configure_relaxed_sim(scene)
    scene.cfg["wrist"].pop("contact_center", None)
    scene.contact_uv = np.array([319.0, 395.0])
    run = _Run()
    move, capture, transmit = scene.fixed_feedback, scene.render_wrist, rig.mgr.sort_segment
    read = rig.mgr.sort_read
    remaining = 0
    slipped = seen_low = retreated = False

    def stream(frames: list[list[int]], guard: Callable, feedback: Callable) -> None:
        nonlocal remaining
        remaining = len(frames) - 1
        transmit(frames, guard, feedback)

    def read_start() -> list[int]:
        # The arm drifted after both good mid-height exposures, just before
        # move() reads its start. No command was sent to cause this change.
        if not run.reads and rig.task.state["step"] == LOW:
            scene.q = scene.q.copy()
            scene.q[0] += 14
            rig.sim.step("POSE " + " ".join(map(str, scene.q)))
            run.reads.append((len(run.writes), scene.q.copy()))
        return read()

    def actuate(step: str, goal: list[int]) -> list[int]:
        nonlocal remaining, slipped
        remaining -= 1
        measured = goal.copy()
        if not slipped and not remaining and (case, step) in {("drift", MID), ("low_drift", LOW), ("reverse_drift", LOW)}:
            # A small turn of the base changes both TCP coordinates by about
            # 6 mm in total, beyond the 5 mm tolerance. The original packet is still the approved target.
            measured[0] += -14 if case == "reverse_drift" else 14
            slipped = True
        if seen_low and case == "stuck":
            measured = scene.q.copy()
        result = move(step, measured)
        run.writes.append((step, goal.copy(), result.copy()))
        if seen_low and case == "serial" and run.stop_at is None:
            # Lose position feedback on the first retreat command.
            run.stop_at = len(rig.sim.history)
            rig.sim.drop = CMD_READ_POS
        return result

    def observe() -> np.ndarray:
        nonlocal seen_low, retreated
        if scene.result["step"] not in {MID, LOW}:
            return capture()
        run.views.append((len(run.writes), scene.q.copy()))
        z = scene.planner.tcp(scene.q)[2]
        if z < 10:
            seen_low = True
            if case == "decoy":
                return cv2.circle(np.full((480, 640, 3), 175, np.uint8), (314, 330), 38, scene.paint, -1)
            if case == "persistent" or (case in {"cross", "estop", "serial", "stuck"} and not retreated):
                # Reproduce the R21 low centroid at (314, 330) with the
                # simulator stone's own scale, through every low retake.
                radius = round(scene.table["stone_radius_mm"] / (0.2 * (1 + (z - 45) / 260)))
                return cv2.circle(np.full((480, 640, 3), 175, np.uint8), (314, 330), radius, scene.paint, -1)
        elif seen_low:
            retreated = True
            if case == "estop" and run.stop_at is None:
                run.stop_at = len(rig.sim.history)
                rig.mgr.estop()
        return capture()

    patch.setattr(scene, "fixed_feedback", actuate)
    patch.setattr(scene, "render_wrist", observe)
    patch.setattr(rig.mgr, "sort_segment", stream)
    if case == "handoff":
        patch.setattr(rig.mgr, "sort_read", read_start)
    _approve(rig, scene, [("green", GREEN)], ["green"], allow_folded_open=True)
    state = _wait(rig)
    rig.mgr._motion_thread.join(4)
    assert not rig.mgr._motion_thread.is_alive()
    assert len(run.writes) == rig.sim.history.count(CMD_WRITE_POS)
    return state, run


def _pairs(run: _Run) -> list[int]:
    """Group stationary camera exposures by the last actual USB write."""
    counts = {}
    for index, q in run.views:
        assert q == run.writes[index - 1][2]
        counts[index] = counts.get(index, 0) + 1
    assert counts and min(counts.values()) >= 2, counts
    return list(counts)


def _path(scene: TableSimulation, run: _Run, start: int, stop: int) -> np.ndarray:
    replay = _Replay(scene)
    return np.asarray([replay.pose(q) for _, _, q in run.writes[start - 1 : stop]])


def _vertical(path: np.ndarray) -> None:
    assert np.linalg.norm(path[:, :2] - path[0, :2], axis=1).max() <= 1.0


def _placed(state: dict, scene: TableSimulation) -> None:
    assert state["phase"] == "completed", state["message"]
    assert scene.grasp_attempts == scene.release_count == 1, (state["message"], state["corrections"], scene.pick_error)
    (event,) = scene.release_events
    assert event["slot_id"] == 1 and event["detached"] and event["independent_contained"]
    assert event["independent_rim_clearance_mm"] > 0


def test_r21_mid_descent_corrects_at_clearance_then_descends(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    state, run = _round(rig, fixed, monkeypatch, "drift")
    _placed(state, fixed)
    before, after, low = _pairs(run)
    side = _path(fixed, run, before, after)
    assert 23 < side[:, 2].min() < 35 and np.ptp(side[:, 2]) < 1
    assert math.dist(side[0, :2], side[-1, :2]) > 1.5
    down = _path(fixed, run, after, low)
    _vertical(down)
    assert down[-1, 2] == pytest.approx(5, abs=0.6)
    assert run.writes[low][0] == "合爪"


def test_r21_drift_after_mid_pair_discards_descent_before_first_write(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    state, run = _round(rig, fixed, monkeypatch, "handoff")
    (slip,) = run.reads
    count, shifted = slip
    prior = run.writes[count - 1][2]
    assert run.views[:2] == [(count, prior)] * 2
    assert shifted[0] == prior[0] + 14
    assert run.views[2:4] == [slip] * 2, (state["message"], run.views)
    _placed(state, fixed)
    new_pair = [(n, q) for n, q in run.views if n > count]
    assert new_pair[0] == new_pair[1] and new_pair[-2] == new_pair[-1]
    corrected, low = new_pair[0][0], new_pair[-1][0]
    side = _path(fixed, run, count, corrected)
    side[0] = _Replay(fixed).pose(shifted)
    assert 23 < side[:, 2].min() < 35 and np.ptp(side[:, 2]) < 1
    assert math.dist(side[0, :2], side[-1, :2]) > 1.5
    down = _path(fixed, run, corrected, low)
    _vertical(down)
    assert down[-1, 2] == pytest.approx(5, abs=0.6)


@pytest.mark.parametrize("case", ["cross", "low_drift", "reverse_drift"])
def test_r21_retract_before_reacquisition_and_new_low_pair(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, case: str,  # noqa: F811
) -> None:
    state, run = _round(rig, fixed, monkeypatch, case)
    _placed(state, fixed)
    _, low, clear, *again = _pairs(run)
    # A clipped frame fails before pairing. Two independent clipped exposures
    # permit a retreat only. A valid cross-view disagreement needs two pairs.
    assert sum(index == low for index, _ in run.views) >= (4 if case == "cross" else 2)
    lift = _path(fixed, run, low, clear)
    assert lift[0, 2] < 10 and lift[-1, 2] > 23
    _vertical(lift)
    assert all(q[5] == fixed.cfg["open_tick"] for _, _, q in run.writes[low : again[-1]])
    if case in {"low_drift", "reverse_drift"}:
        side = _path(fixed, run, clear, again[0])
        assert side[:, 2].min() > 23 and np.ptp(side[:, 2]) < 1
        assert math.dist(side[0, :2], side[-1, :2]) > 1.5
    down = _path(fixed, run, again[-2] if len(again) > 1 else clear, again[-1])
    _vertical(down)
    assert down[-1, 2] == pytest.approx(5, abs=0.6)
    assert run.writes[again[-1]][0] == "合爪"


@pytest.mark.parametrize("case", ["persistent", "decoy", "stuck", "estop", "serial"])
def test_r21_inconsistent_or_interrupted_descent_never_closes(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, case: str,  # noqa: F811
) -> None:
    state, run = _round(rig, fixed, monkeypatch, case)
    if case in {"persistent", "decoy"}:
        assert state["phase"] == "completed" and "跳过 1 项" in state["message"]
        assert not state["possible_load"]
    else:
        assert state["phase"] in {"error", "stopped"}, state["message"]
    assert fixed.grasp_attempts == fixed.release_count == 0
    lows = [index for index, q in run.views if fixed.planner.tcp(q)[2] < 10]
    assert lows and all(q[5] == fixed.cfg["open_tick"] for _, _, q in run.writes[lows[0] :])
    if case == "persistent":
        assert len(set(lows)) == 3
        _vertical(_path(fixed, run, lows[0], lows[-1]))
    elif case == "decoy":
        assert "尺寸" in state["message"] and fixed.planner.tcp(fixed.q)[2] > 23
    elif case == "stuck":
        # Reaching the planned endpoint on paper cannot prove tip clearance.
        replay = _Replay(fixed)
        blocked = run.writes[lows[0] - 1][2]
        lift = run.writes[lows[0] :]
        assert lift and all(actual == blocked for _, _, actual in lift)
        planned = np.asarray([replay.pose(blocked), *(replay.pose(goal) for _, goal, _ in lift)])
        _vertical(planned)
        assert planned[-1, 2] > planned[0, 2]
    else:
        assert run.stop_at is not None and rig.mgr.get_snapshot()["estop"]
        assert CMD_WRITE_POS not in rig.sim.history[run.stop_at:]
