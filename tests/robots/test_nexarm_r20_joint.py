"""R20 measured motion and independent wrist projection on the virtual AT32."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from studio.backend.bus_manager import ticks_to_urdf_joints
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_r13_joint import LOW, PAD_BIAS, _delivered, _empty, _stopped
from tests.robots.test_nexarm_r19_joint import _replay_tail

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1"], indirect=True)]

HOVER = [1390, 1568, 2164, 2721, 2045, 1199]
AFTER = [1390, 1559, 2186, 2725, 2045, 1199]
GREEN = np.array([201.4221621427, -163.7168560606])
# Report 20, feedback[-1].load_feedback: J2..5 before each compensation,
# followed by the settled observation. J1 and the aperture never changed.
READINGS = [
    (1566, 2163, 2721, 2045), (1566, 2163, 2721, 2045), (1566, 2163, 2721, 2045),
    (1566, 2164, 2721, 2045), (1566, 2164, 2721, 2045), (1566, 2164, 2721, 2045),
    (1566, 2170, 2721, 2046), (1565, 2171, 2721, 2045), (1565, 2179, 2722, 2046),
    (1562, 2180, 2723, 2046), (1561, 2180, 2723, 2045), (1561, 2180, 2723, 2045),
    (1561, 2180, 2723, 2046), (1561, 2180, 2723, 2045), (1561, 2183, 2723, 2046),
    (1560, 2184, 2723, 2045), (1560, 2184, 2723, 2045), (1560, 2186, 2723, 2045),
    tuple(AFTER[1:5]),
]


def _camera(scene: TableSimulation, shift_u: int, old_mount: bool) -> np.ndarray:
    """Project the physical stone, without calling any Studio wrist projection."""
    x, y, z = scene.planner.tcp(scene.q)
    joints = ticks_to_urdf_joints(scene.q, scene.cal)
    c, s = math.cos(joints["joint1"]), math.sin(joints["joint1"])
    pitch = joints["joint2"] + joints["joint3"] + joints["joint4"] - math.pi / 2
    dx, dy = scene.pick - [x, y] - PAD_BIAS
    # A radial advance of the camera sends a static stone DOWN the image.
    scale = 0.2 * (1 + (z - 43.6) / 180)
    u = -(s * dx + c * dy) / scale
    v = -(c * dx - s * dy + (z - 5) * math.tan(pitch)) / scale
    # Preserve the offset mount from R20 alongside the standard R1 fixture.
    if old_mount:
        fraction = np.clip((z - 5) / 38.6, 0, 1)
        uv = [319 + u - fraction * 14 + shift_u, 396 + v - fraction * 177]
    else:
        fraction = np.clip((z - 5) / 40, 0, 1)
        uv = [319 + u + fraction + shift_u, 396 + v - fraction * 156]
    frame = np.full((480, 640, 3), 175, np.uint8)
    return cv2.circle(frame, tuple(np.rint(uv).astype(int)), round(12.5 / scale), scene.paint, -1)


def _round(rig, scene, patch, case, *, old_mount=False):
    def camera(leg):
        shift = {"offset": 6, "bias": 37, "decoy": 105}.get(case, 0) if leg else 0
        return _camera(scene, shift, old_mount)

    return _replay_tail(rig, scene, patch, GREEN, HOVER, AFTER, READINGS, camera, case)


@pytest.mark.parametrize("case", ["offset", "two"])
def test_reproject_after_r20_leg_before_descent(rig, fixed, monkeypatch, case):  # noqa: F811
    state, run = _round(rig, fixed, monkeypatch, case)
    descent = next(i for i, (s, _, _) in enumerate(run.writes) if s == LOW)
    assert run.leg == 1 and run.views[1] == (descent, AFTER)
    before = fixed.planner.tcp(run.writes[descent - 1][2])
    assert math.dist(before[:2], GREEN) <= 2.5 and before[2] >= 42
    _delivered(fixed, state, (1, 2) if case == "two" else (1,))


@pytest.mark.parametrize("case", ["bias", "decoy"])
def test_r20_false_match_cannot_be_reported_as_a_delivery(rig, fixed, monkeypatch, case):  # noqa: F811
    state, run = _round(rig, fixed, monkeypatch, case)
    assert run.leg == len(state["corrections"]) == 2
    if case == "decoy":
        assert math.hypot(*state["corrections"][1]) > 14.9
    _empty(fixed, state, run)
    first = next(i for i, (step, _, _) in enumerate(run.writes) if step == "空夹张开")
    clearance = [fixed.planner.tcp(q) for _, _, q in run.writes[first:]]
    assert max(math.dist(p[:2], clearance[0][:2]) for p in clearance) < 1.
    assert clearance[-1][2] > 23 and fixed.q[5] == fixed.cfg["open_tick"]


@pytest.mark.parametrize("case", ["two", "offset", "bias", "decoy"])
def test_r20_offset_mount_requires_real_contact_before_delivery(rig, fixed, monkeypatch, case):  # noqa: F811
    # A (305,219) fixture viewed through the default (320,240) calibration
    # produces another stroke even at the recorded near-target position.
    state, run = _round(rig, fixed, monkeypatch, case, old_mount=True)
    descent = next(i for i, (s, _, _) in enumerate(run.writes) if s == LOW)
    assert run.leg == 2 and run.views[-1][1] == AFTER
    assert run.views[-1][0] < descent
    xy = fixed.planner.tcp(run.writes[descent - 1][2])[:2]
    # The projected stone has a 12.5 mm radius. Check the lateral miss as
    # well as encoder contact and independent containment of each delivery.
    if case == "decoy":
        assert math.dist(xy, GREEN) > 12.5
        _empty(fixed, state, run)
    else:
        assert math.dist(xy, GREEN) < 12.5
        _delivered(fixed, state, (1, 2) if case == "two" else (1,))


@pytest.mark.parametrize("fault", ["estop", "serial"])
def test_r20_retake_fault_never_descends(rig, fixed, monkeypatch, fault):  # noqa: F811
    state, run = _round(rig, fixed, monkeypatch, fault)
    assert run.views[1] == (len(run.writes), AFTER)
    _stopped(rig, fixed, state, run)
