"""R14 shoulder sag and directional play during the two bounded pre-grasp strokes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_r13_joint import (
    ALIGN, LOW, _delivered, _exposure, _run, _stop, _stopped, _stuck,
)

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1"], indirect=True)]

STANDBY = [972, 3047, 1072, 2074, 2049, 1198]
HOVER = [1384, 1470, 2397, 2860, 2045, 1199]
SLIP = [1384, 1457, 2406, 2862, 2046, 1199]
DIP = [1384, 1454, 2402, 2862, 2045, 1199]
GREEN = [230.09, -177.46]


def _round(rig, scene, patch, *, shoulder=19, jitter=0, fault=""):
    def actuate(run, step, q):
        if step == ALIGN and run.leg == 1:
            if run.index <= 4:
                q[1] -= shoulder + (0, jitter, 0, -jitter)[run.index % 4]
                return q
            # Inject the field slip, including the dip at the final handoff.
            return (DIP if run.index == run.span else SLIP).copy()
        if fault == "stuck" and step in {ALIGN, LOW}:
            return DIP.copy()
        if step == ALIGN:
            shake = (0, jitter, 0, -jitter)[run.index % 4]
            q[1] = max(DIP[1], q[1] - shoulder + shake)
            q[2] = max(DIP[2] - 3, q[2] - 19 + shake)
        return q

    def interrupt(run, step):
        if run.leg == 2 and step == ALIGN and fault in {"estop", "serial"}:
            _stop(rig, run, fault)

    return _run(
        rig, scene, patch, GREEN, HOVER, standby=STANDBY, actuate=actuate,
        eye=lambda _: _exposure(scene, decoy=False), interrupt=interrupt,
    )


@pytest.mark.parametrize(("shoulder", "jitter"), [(0, 0), (9, 0), (19, 0), (19, 1), (19, 2)])
def test_loaded_shoulder_and_elbow_continue_at_measured_height(
    rig, fixed, monkeypatch, shoulder, jitter,  # noqa: F811
):
    state, run = _round(rig, fixed, monkeypatch, shoulder=shoulder, jitter=jitter)
    (first, _), (second, pose) = run.views
    assert pose == DIP and (second, DIP) in run.reads
    assert any(q == SLIP for _, q in run.reads)
    assert run.leg == len(state["corrections"]) == 2
    descent = next(i for i, (s, _, _) in enumerate(run.writes) if s == LOW)
    assert all(s == ALIGN and q[5] <= 1200 for s, _, q in run.writes[first:descent])
    tcp = fixed.planner.tcp
    # The programmed initial load spike precedes the field slip. From SLIP
    # through DIP and the next stroke the arm must stay above 33 mm.
    assert min(tcp(q)[2] for _, _, q in run.writes[first:first + 4]) > 31
    assert min(tcp(q)[2] for _, _, q in run.writes[first + 4:descent]) > 33
    assert max(g[1] - q[1] for _, g, q in run.writes[first:first + 4]) == shoulder + jitter
    # The second command is level at the actual sagged height, without an
    # intervening rise. Verify the independent virtual encoder lag as well.
    path = run.writes[second:descent]
    reports = [r for r in state["motion_feedback"] if r["step"] == ALIGN]
    assert reports[-1]["nominal_xyz_mm"][2] == tcp(DIP)[2]
    assert abs(tcp(reports[-1]["nominal_ticks"])[2] - tcp(DIP)[2]) <= 1
    assert max(g[2] - q[2] for _, g, q in path) >= 8
    assert math.dist(tcp(path[-1][2])[:2], GREEN) < math.dist(tcp(DIP)[:2], GREEN)
    assert np.ptp([tcp(q)[2] for _, _, q in path]) < 10
    _delivered(fixed, state)


@pytest.mark.parametrize("fault", ["stuck", "serial", "estop"])
def test_r14_no_false_delivery_after_a_fault(rig, fixed, monkeypatch, fault):  # noqa: F811
    state, run = _round(rig, fixed, monkeypatch, fault=fault)
    assert run.views[-1][1] == DIP and run.leg == 2
    if fault == "stuck":
        _stuck(fixed, state, run, DIP)
    else:
        _stopped(rig, fixed, state, run)
