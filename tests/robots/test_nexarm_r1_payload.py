"""Synthetic R1 readbacks. No serial bus, saved survey or camera is accessed."""

import math
from copy import deepcopy

import numpy as np
import pytest

from studio.backend import color_vision, grasp_angles, photo_planner, table_geometry, table_vision
from studio.backend.color_planner import ColorPlanner
from studio.backend.table_config import template
from studio.backend.table_sim import TableSimulation

pytestmark = [pytest.mark.base, pytest.mark.skipif(photo_planner.mj is None, reason="MuJoCo unavailable")]


def _setup():
    cfg = template("r1")
    sim = TableSimulation(cfg)
    sim.set_stones([("green", [183.6, -129.3])])
    image, runtime = table_vision.prepare_front(sim.render_front(), cfg)[:2]
    scene = color_vision.scan(image, runtime, "green")
    assert not scene["reason"]
    arm = ColorPlanner(sim.cal, sim.limits, None, cfg)
    arm.set_scene(scene)
    return arm, scene


def _pose(arm, xy):
    return arm._ik(np.array([*xy, arm.cfg["pick_z"]]), math.pi / 2, arm.roll, arm.cfg["open_tick"], 0)


def test_large_off_centre_readback_fails_even_on_large_stone():
    arm, scene = _setup()
    point = scene["stone"]["xy"]
    ticks = _pose(arm, [point[0] + 20, point[1]])
    delta = math.dist(arm.tcp(ticks)[:2], point)
    assert 19 < delta < scene["stone"]["radius_mm"] - arm.table["uncertainty_mm"]
    with pytest.raises(ValueError, match="横向偏差"):
        arm.measured_pick(ticks, scene)


def test_selected_offset_and_encoder_residual_survive_close_and_change_drop_clearance():
    arm, scene = _setup()
    offset = [1.0, 0.0]
    command = grasp_angles.planned_scene(scene, {"offset_mm": offset})
    original = deepcopy(command)
    x, y = command["stone"]["xy"]
    ticks = _pose(arm, [x + 1.3, y])
    error = math.dist(arm.tcp(ticks)[:2], [x, y])
    assert 0.5 < error < 2
    opened = arm.measured_pick(ticks, command)
    assert original == command
    baseline = table_geometry.scene_geometry(arm.table, command)[0]
    assert baseline == pytest.approx(arm.world.shape[0] + 1)
    arm.set_scene(opened)
    assert arm.world.shape[0] == pytest.approx(baseline + error)
    # Feedback near the nominal point cannot erase the larger observed offset.
    closed_ticks = _pose(arm, [x, y])
    closed_ticks[5] = 1750
    closed = arm.measured_pick(closed_ticks, opened, require_open=False)
    arm.set_scene(closed)
    assert arm.world.shape[0] == pytest.approx(baseline + error)
    target = closed["destination"]["xy"]
    reserve = table_geometry.DROP_RADIUS_MM - baseline - 5 - arm.table["uncertainty_mm"] - 0.4
    table_geometry.release_target(target, arm.table, command, reserve)
    with pytest.raises(ValueError, match="释放余量"):
        table_geometry.release_target(target, arm.table, closed, reserve)
    # A second small drift must be compared with the initial command as well.
    with pytest.raises(ValueError, match="横向偏差"):
        arm.measured_pick(_pose(arm, [x + 5.8, y]), opened, require_open=False)


@pytest.mark.parametrize("adaptive", [False, True])
def test_measured_axis_rejects_a_grasp_that_was_centered_only_in_the_plan(adaptive):
    arm, scene = _setup()
    arm.cfg["adaptive_pick"] = adaptive
    point = scene["stone"]["xy"]
    ticks = _pose(arm, point)
    center = np.array(arm.tcp(ticks)[:2])
    axis = grasp_angles.closing_axis(arm, ticks)
    cross = np.array([-axis[1], axis[0]])
    angles = np.arange(32) * math.tau / 32
    outline = [center + axis * 20 * math.cos(a) + cross * 12 * math.sin(a) for a in angles]
    stone = dict(scene["stone"], xy=center.tolist(), outline_mm=np.array(outline).tolist(), outer_radius_mm=20)
    if adaptive:
        arm.grasp_plan = {"roll_tick": arm.roll, "width_mm": 40.0, "offset_mm": [0, 0]}
    inputs = {"actual": ticks, "pick": center.tolist(), "before_close": True}
    grasp_angles.recheck(arm, stone, **inputs)
    with pytest.raises(ValueError, match="实测关节"):
        grasp_angles.recheck(arm, stone, pick=center.tolist(), before_close=True)
    shifted = dict(stone, xy=(center - 3.1 * axis).tolist(), outline_mm=(np.array(outline) - 3.1 * axis).tolist())
    with pytest.raises(ValueError, match="夹持余量"):
        grasp_angles.recheck(arm, shifted, **inputs)
