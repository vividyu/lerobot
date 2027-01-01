"""R21 field disturbances during the single direct descent on the OEM simulator."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_r13_joint import (
    ALIGN, LOW, _delivered, _empty, _exposure, _run, _stop, _stopped, _stuck,
)
from tests.robots.test_nexarm_r20_joint import HOVER
from tests.robots.test_nexarm_vertical_joint import _Replay

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1"], indirect=True)]

GREEN = [202.246, -163.588]


def _round(rig, scene, patch, case):
    shifted = []

    def handoff(run):
        # A position change between the final exposure and the first descent
        # command must be reflected in the entire new vertical segment.
        if not shifted:
            scene.q = scene.q.copy()
            scene.q[0] += 14
            rig.sim.step("POSE " + " ".join(map(str, scene.q)))
            shifted.append((len(run.writes), scene.q.copy()))

    def actuate(run, step, q):
        if case == "stuck" and step == LOW:
            return scene.q.copy()
        if run.index == run.span:
            if case == "drift" and step == ALIGN and run.leg == 1:
                q[0] += 14
            if step == LOW and case in {"low_drift", "reverse_drift"}:
                q[0] += 14 if case == "low_drift" else -14
        return q

    def eye(run):
        if run.leg and case in {"persistent", "decoy"}:
            # R21's conflicting centroid must now be exercised at hover;
            # low optical observations are no longer requested.
            radius = 38 if case == "decoy" else round(scene.table["stone_radius_mm"] / 0.2)
            return cv2.circle(np.full((480, 640, 3), 175, np.uint8), (314, 330), radius, scene.paint, -1)
        return _exposure(scene, decoy=False)

    def interrupt(run, step):
        if case in {"estop", "serial"} and step == LOW:
            _stop(rig, run, case)

    state, run = _run(
        rig, scene, patch, GREEN, HOVER, actuate=actuate, eye=eye, interrupt=interrupt,
        handoff=handoff if case == "handoff" else None,
    )
    return state, run, shifted


def _descent(scene, run):
    # Replay the actual USB goals through the independent FK model.
    replay = _Replay(scene)
    rows = [(i, goal, actual) for i, (step, goal, actual) in enumerate(run.writes) if step == LOW]
    assert rows and run.streams.count(LOW) == 1
    first, last = rows[0][0], rows[-1][0]
    assert last - first + 1 == len(rows) and all(n <= first for n, _ in run.views)
    # The recorded aperture starts four ticks away from full open. No
    # descent packet may tighten the fingers before reaching pick height.
    opening = [g[5] for _, g, _ in rows]
    assert max(opening) <= HOVER[5] and np.all(np.diff(opening) <= 0)
    assert opening[-1] == scene.cfg["open_tick"]
    path = np.asarray([replay.pose(q) for _, q, _ in rows])
    assert np.linalg.norm(path[:, :2] - path[0, :2], axis=1).max() <= 1.0
    assert path[0, 2] > 35 and path[-1, 2] == pytest.approx(5, abs=0.6)
    assert run.writes[last + 1][0] == "合爪"
    return first, path, rows[-1][2]


def test_r21_corrects_drift_at_hover_before_direct_descent(rig, fixed, monkeypatch):  # noqa: F811
    state, run, _ = _round(rig, fixed, monkeypatch, "drift")
    _delivered(fixed, state)
    first, path, _ = _descent(fixed, run)
    assert run.leg == 2
    index, q = run.views[1]
    assert q[0] == run.writes[index - 1][1][0] + 14
    assert all(step == ALIGN for step, _, _ in run.writes[index:first])
    assert math.dist(fixed.planner.tcp(q)[:2], path[0, :2]) > 1.5


def test_r21_last_read_before_descent_anchors_actual_vertical(rig, fixed, monkeypatch):  # noqa: F811
    state, run, shifted = _round(rig, fixed, monkeypatch, "handoff")
    first, path, _ = _descent(fixed, run)
    ((at, start),) = shifted
    assert first == at and start[0] == run.writes[at - 1][2][0] + 14
    assert math.dist(path[0, :2], _Replay(fixed).pose(start)[:2]) < 1
    _empty(fixed, state, run)


@pytest.mark.parametrize("case", ["cross", "low_drift", "reverse_drift"])
def test_r21_no_low_view_or_lateral_correction(rig, fixed, monkeypatch, case):  # noqa: F811
    state, run, _ = _round(rig, fixed, monkeypatch, case)
    first, path, actual = _descent(fixed, run)
    # The first move overshoots on this no-load fixture. The final view now
    # measures the residual before the second correction, not the descent pose.
    assert len(run.views) == run.leg == 2
    last_view, pose = run.views[-1]
    assert last_view < first and all(s == ALIGN for s, _, _ in run.writes[last_view:first])
    assert math.dist(_Replay(fixed).pose(pose)[:2], GREEN) > 5
    assert math.dist(path[0, :2], GREEN) < 1
    drift = math.dist(path[-1, :2], _Replay(fixed).pose(actual)[:2])
    if case == "cross":
        assert drift < 1
        _delivered(fixed, state)
    else:
        assert drift > 5
        _empty(fixed, state, run)


@pytest.mark.parametrize("case", ["persistent", "decoy"])
def test_r21_conflicting_centroid_is_bounded_before_descent(rig, fixed, monkeypatch, case):  # noqa: F811
    state, run, _ = _round(rig, fixed, monkeypatch, case)
    assert run.leg == len(state["corrections"]) == 2
    assert 14.9 < math.hypot(*state["corrections"][1]) <= 15
    _descent(fixed, run)
    # The simulated pad still overlaps the real stone despite the bias.
    # Verify contact and containment independently of the controller's status.
    assert fixed.pick_error > 5 and fixed.grasped is False
    _delivered(fixed, state)


@pytest.mark.parametrize("case", ["stuck", "estop", "serial"])
def test_r21_interrupted_descent_never_closes(rig, fixed, monkeypatch, case):  # noqa: F811
    state, run, _ = _round(rig, fixed, monkeypatch, case)
    assert run.streams.count(LOW) == 1
    if case == "stuck":
        # Freeze at the final measured horizontal position, after the last view.
        first = next(i for i, (s, _, _) in enumerate(run.writes) if s == LOW)
        assert run.writes[first - 1][0] == ALIGN and first > run.views[-1][0]
        _stuck(fixed, state, run, run.writes[first - 1][2])
    else:
        _stopped(rig, fixed, state, run)
