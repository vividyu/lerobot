"""R15/R16 measured starts and directional joint play on the virtual AT32."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest

from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_r13_joint import (
    ALIGN, LOW, _delivered, _exposure, _run, _stop, _stopped, _stuck,
)
from tests.robots.test_nexarm_r14_joint import STANDBY

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1"], indirect=True)]


@dataclass(frozen=True)
class _Field:
    xy: tuple[float, float]
    hover: list[int]
    slip: list[int]
    elbow_gap: int
    shoulder_gap: int
    wrist_forward: int
    wrist_reverse: int


# Measured start and slip at 13:39 and 13:45.
R15 = _Field(
    (205.59143563602794, -160.18492509363296),
    [1380, 1565, 2172, 2727, 2045, 1198],
    [1380, 1560, 2172, 2727, 2045, 1199],
    elbow_gap=8, shoulder_gap=17, wrist_forward=1, wrist_reverse=4,
)
R16 = _Field(
    (205.27785465751688, -159.30370985603543),
    [1380, 1563, 2178, 2728, 2044, 1198],
    [1380, 1559, 2177, 2728, 2045, 1199],
    elbow_gap=6, shoulder_gap=18, wrist_forward=2, wrist_reverse=3,
)


def _round(rig, scene, patch, field, *, replay_slip, fault="", include_rose=False, register=True):
    def actuate(run, step, q):
        if fault == "stuck" and step in {ALIGN, LOW}:
            return field.slip.copy()
        if step != ALIGN:
            return q
        if replay_slip and run.leg == 1:
            return field.slip.copy()
        anchor = field.slip if replay_slip else field.hover
        # Directional play is applied only to the first colour's lateral strokes.
        q[1] = max(anchor[1] - 2, q[1] - field.shoulder_gap) if q[1] > anchor[1] else q[1] - 2
        q[2] = max(anchor[2] - (field.hover[2] - field.slip[2]), q[2] - field.elbow_gap)
        q[3] = max(anchor[3], q[3] - field.wrist_forward) if q[3] >= anchor[3] else min(anchor[3], q[3] + field.wrist_reverse)
        return q

    def interrupt(run, step):
        if run.leg == 2 and step == ALIGN and fault in {"serial", "estop"}:
            _stop(rig, run, fault)

    return _run(
        rig, scene, patch, field.xy, field.hover, standby=STANDBY, include_rose=include_rose,
        actuate=actuate, eye=lambda _: _exposure(scene, decoy=False), interrupt=interrupt, register=register,
    )


@pytest.mark.parametrize("field", [R15, R16], ids=["13h39", "13h45"])
@pytest.mark.parametrize("replay_slip", [False, True], ids=["lag", "slip"])
def test_loaded_elbow_and_drifting_wrist_converge_before_descent(
    rig, fixed, monkeypatch, field, replay_slip,  # noqa: F811
):
    state, run = _round(rig, fixed, monkeypatch, field, replay_slip=replay_slip)
    _delivered(fixed, state)
    descent = next(i for i, (step, _, _) in enumerate(run.writes) if step == LOW)
    first = run.views[0][0]
    if field is R16:
        # Measured 4.38 mm residual is inside the 5 mm gate.
        assert run.leg == 0 and run.views == [(descent, field.hover)]
        return
    assert len(run.views) == 2 and 1 <= run.leg <= 2
    assert all(step == ALIGN for step, _, _ in run.writes[first:descent])
    if replay_slip:
        assert run.leg == 2 and run.views[1][1] == field.slip and run.views[1] in run.reads
    assert max(g[2] - q[2] for _, g, q in run.writes[first:descent]) >= field.elbow_gap
    actual = fixed.planner.tcp(run.writes[descent - 1][2])
    assert math.dist(actual[:2], field.xy) <= 5
    assert actual[2] > fixed.table["stone_height_mm"] + 5


@pytest.mark.parametrize("field", [R15, R16], ids=["13h39", "13h45"])
def test_loaded_green_then_rose_without_carrying_over_compensation(rig, fixed, monkeypatch, field):  # noqa: F811
    state, run = _round(rig, fixed, monkeypatch, field, replay_slip=True, include_rose=True)
    assert run.leg == (2 if field is R15 else 0)
    _delivered(fixed, state, (1, 2))


@pytest.mark.parametrize("fault", ["serial", "estop", "stuck"])
def test_no_blind_followup_during_loaded_correction(rig, fixed, monkeypatch, fault):  # noqa: F811
    state, run = _round(rig, fixed, monkeypatch, R15, replay_slip=True, fault=fault)
    assert run.views[-1][1] == R15.slip and run.leg == 2
    if fault == "stuck":
        _stuck(fixed, state, run, R15.slip)
    else:
        _stopped(rig, fixed, state, run)
