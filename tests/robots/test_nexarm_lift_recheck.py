"""Measured pickup regressions against the offline meshes and dual-camera renderer."""

from __future__ import annotations

import math
from copy import deepcopy

import numpy as np
import pytest

from studio.backend.bus_manager import BASE_RIGHT_MID_X_MM, TICKS_TO_RAD, default_urdf_calibration, v1_joint_limits
from studio.backend.color_planner import ColorPlanner
from studio.backend.color_task import preflight
from studio.backend.photo_planner import mj
from studio.backend.table_config import template
from studio.backend.table_sim import TableSimulation

pytestmark = [pytest.mark.base, pytest.mark.skipif(mj is None, reason="MuJoCo not installed")]


def _setup(*, pick=None):
    cfg = template("corner")
    cfg["table"]["corner"]["surface_z_mm"] = 4
    for name in ("pick_z", "place_z", "transit_z"):
        cfg[name] += 4
    stone = {"kind": "stone", "xy": pick or [187.6, -131.3], "radius_mm": 9}
    tray = {"kind": "tray", "xy": [13.6, -179.3], "outer_radius_mm": 45, "radius_mm": 35}
    scene = {"stone": stone, "tray": tray, "items": [stone, tray]}
    planner = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, cfg)
    planner.set_scene(scene)
    q = planner._ik(np.array([*stone["xy"], cfg["pick_z"]]), math.pi / 2, 2048, 1550, 0)
    return planner, scene, q


@pytest.mark.parametrize("axis", range(6))
@pytest.mark.parametrize("delta", [-6, 6])
def test_measured_pick_replans_all_axes_before_close(axis, delta):
    planner, scene, q = _setup()
    cfg = planner.cfg
    initial = deepcopy(scene)
    q[axis] += delta
    x, y, z = planner.tcp(q)
    if axis in (1, 2) and delta > 0:
        # The higher grasp would hang below the nominal payload and graze the rim.
        assert cfg["place_z"] - z < 12 + 2 + 5
        with pytest.raises(ValueError, match="盘沿"):
            planner.measured_pick(q, scene)
        # A second fixture has 3 mm more release headroom. The measured
        # extension must still be retained on every subsequent leg.
        cfg["place_z"] += 3
    measured = planner.measured_pick(q, scene)
    assert measured["stone"]["xy"] == [x, y]
    assert measured["stone"]["grasp_z_mm"] == z
    assert scene == initial
    preflight(planner, cfg, q, measured, lambda: None, "合爪")
    closed = [*q[:5], 2240]  # obstructed jaws, not an ideal closed setpoint
    frames = planner.segment(closed, [x, y, cfg["transit_z"]], cfg["close_tick"], vertical=True)
    assert frames[0] == closed
    assert all(frame[5] == cfg["close_tick"] for frame in frames[1:])
    assert max(math.dist(planner.tcp(frame)[:2], [x, y]) for frame in frames) < 1
    assert planner.world.grasp_z == z
    # The model spans both heights. A later scene update must keep the envelope.
    planner.set_scene(deepcopy(measured))
    payload = planner.world.model.geom("夹持物")
    assert payload.size[1] * 1000 == pytest.approx(9 + 2 + abs(z - 24) / 2)
    planner.set_scene(scene)
    assert planner.world.grasp_z == cfg["pick_z"] == 24
    assert planner.world.model.geom("夹持物").size[1] * 1000 == pytest.approx(11)


def test_reanchoring_cannot_move_a_pick_out_of_the_zone():
    planner, scene, q = _setup(pick=[183.6, -174.0])
    q[0] += 6
    assert planner.tcp(q)[1] < planner.table["pick_bounds"][1]
    with pytest.raises(ValueError, match="原石超出"):
        planner.measured_pick(q, scene)


@pytest.mark.parametrize("axis,delta,reason", [(0, 25, "横向"), (1, -45, "净距不足"), (1, 55, "高度"), (5, 70, "开度")])
def test_large_preclose_readback_errors_rejected(axis, delta, reason):
    planner, scene, q = _setup()
    q[axis] += delta
    with pytest.raises(ValueError, match=reason):
        planner.measured_pick(q, scene)


def test_measured_pick_accepts_lower_clear_pose_without_chasing_nominal_z():
    planner, scene, q = _setup()
    q[1] -= 38
    actual = planner.tcp(q)
    assert abs(actual[2] - planner.cfg["pick_z"]) > 9
    assert planner.measured_pick(q, scene)["stone"]["grasp_z_mm"] == actual[2]


def test_support_contact_during_lift_does_not_cover_sideways_feedback():
    planner, scene, q = _setup()
    measured = planner.measured_pick(q, scene)
    planner.set_scene(measured)
    closed = [*q[:5], 2500]
    lift = planner.segment(closed, [*measured["stone"]["xy"], 84], 2500, vertical=True)
    planner.check(closed)
    small, large = ([closed[0] + i, *closed[1:]] for i in (9, 80))
    assert math.dist(planner.tcp(small)[:2], planner.tcp(closed)[:2]) < 15
    assert math.dist(planner.tcp(large)[:2], planner.tcp(closed)[:2]) > 15
    planner.check(small)
    with pytest.raises(ValueError, match="夹持物"):
        planner.check(large)
    planner.check([lift[-1][0] + 9, *lift[-1][1:]])


@pytest.mark.parametrize("axis,delta", [(0, 5), (0, 6), (1, 6)])
def test_descent_error_end_to_end(axis, delta):
    """Inject the original offset only at the end of descent, before any close."""
    sim = TableSimulation(template())
    command = sim.sort_segment
    issued = []
    descent = {}

    def inject(frames, guard, feedback):
        step = sim.result["step"]
        issued.append(step)
        command(frames, guard, feedback)
        if step == "下降抓取":
            descent["before"] = sim.planner.tcp(sim.q)[:2]
            sim.q[axis] += delta
            xyz = sim.planner.tcp(sim.q)
            descent.update(xy=xyz[:2], delta=math.dist(xyz[:2], sim.planner._pick))
        if step == "提起核验":
            assert math.dist(sim.planner.tcp(sim.q)[:2], descent["xy"]) < 1

    sim.sort_segment = inject
    result = sim.run()
    if axis == 1:
        assert result["phase"] == "error" and "盘沿" in result["message"]
        assert "合爪" not in issued and sim.pick_error is None and sim.release_count == 0
    else:
        # Check the injected J1 rotation independently of the wrist correction.
        # An earlier simulated centroid is not the arm's measured starting point.
        radius = math.dist(descent["before"], [-BASE_RIGHT_MID_X_MM, 0])
        chord = 2 * radius * math.sin(delta * TICKS_TO_RAD / 2)
        assert math.dist(descent["before"], descent["xy"]) == pytest.approx(chord, abs=0.08)
        assert (descent["delta"] < 2) == (delta == 5)
        assert result["phase"] == "completed", result["message"]
        assert sim.pick_error < 2.5 and sim.release_count == 1
