"""R1 placement limits, corrected TCPs and conservative geometry in offline scenes."""

import math
from copy import deepcopy

import numpy as np
import pytest

from studio.backend import (
    color_vision,
    grasp_angles,
    photo_planner,
    stress_scene,
    table_geometry,
    table_unfold,
)
from studio.backend.color_planner import ColorPlanner
from studio.backend.color_task import preflight
from studio.backend.table_config import template
from studio.backend.table_sim import TableSimulation

pytestmark = pytest.mark.base
ENGINE = pytest.mark.skipif(photo_planner.mj is None, reason="MuJoCo unavailable")


def _scene(table, xy):
    stone = {"kind": "stone", "color": "green", "xy": list(xy), "radius_mm": 19, "outer_radius_mm": 19}
    goal = {"kind": "fixed", "xy": list(table["fixed_drop"]["xy"]), "radius_mm": 45, "outer_radius_mm": 45}
    return {"stone": stone, "destination": goal, "items": [stone]}


@ENGINE
@pytest.mark.parametrize(
    "center,outward",
    [
        ([130.4, -125], [-1, 0]),
        ([240.2, -125], [1, 0]),
        ([185, -184.9], [0, -1]),
        ([185, -70.1], [0, 1]),
    ],
)
def test_all_four_printed_edges_check_the_stone_then_the_physical_grasp(center, outward):
    cfg = template("r1")
    sim = TableSimulation(cfg)
    table = cfg["table"]
    scene = _scene(table, center)
    original = deepcopy(scene)
    outside = np.add(center, outward).tolist()
    # A new observation outside the printed line still cannot start a pick.
    arm = ColorPlanner(sim.cal, sim.limits, None, cfg)
    with pytest.raises(ValueError, match="标定中心范围"):
        arm.set_scene(_scene(table, outside))
    arm.set_scene(scene)
    q = arm._ik(np.array([*outside, cfg["pick_z"]]), math.pi / 2, arm.roll, cfg["open_tick"], 0)
    actual = arm.tcp(q)[:2]
    assert 0 < math.dist(actual, center) < 2
    assert table_geometry._edge(actual, table["pick_bounds"]) < 0
    measured = arm.measured_pick(q, scene)
    assert measured["stone"]["observed_xy"] == center
    assert measured["stone"]["xy"] == actual
    preflight(arm, cfg, q, measured, lambda: None, "合爪")

    cfg["adaptive_pick"] = True
    shifted = grasp_angles.planned_scene(scene, {"offset_mm": [2 * d for d in outward]})
    adaptive = ColorPlanner(sim.cal, sim.limits, None, cfg)
    preflight(adaptive, cfg, table["start_ticks"], shifted, lambda: None)
    assert adaptive.world.shape[0] == pytest.approx(table["stone_radius_mm"] + 2)
    assert scene == original


@pytest.mark.parametrize("side", range(4))
def test_guide_precision_is_shared_by_detection_and_planning_only(side):
    table = template("r1")["table"]
    bounds = table["pick_bounds"]
    for overhang in (0.00001, 0.023, 0.05, 0.051, 1.0):
        xy = [185.0, -125.0]
        xy[side % 2] = bounds[side] + (-1 if side < 2 else 1) * overhang
        expected = overhang < 0.05
        assert color_vision.in_pick_guide(table, xy) == expected
        assert not color_vision.in_pick_guide({**table, "board_model": "other"}, xy)
        scene = _scene(table, xy)
        if expected:
            table_geometry.scene_geometry(table, scene)
            assert scene["stone"]["xy"] == xy
        else:
            with pytest.raises(ValueError, match="标定中心范围"):
                table_geometry.scene_geometry(table, scene)


def test_guide_crossing_cannot_disguise_a_bad_observation_or_excess_motion():
    table = template("r1")["table"]
    # A command back inside the rectangle cannot rescue an unapproved stone.
    inside = grasp_angles.planned_scene(_scene(table, [241, -125]), {"offset_mm": [-2, 0]})
    with pytest.raises(ValueError, match="标定中心范围"):
        table_geometry.scene_geometry(table, inside)
    outside = grasp_angles.planned_scene(_scene(table, [240, -125]), {"offset_mm": [2, 0]})
    stone = outside["stone"]
    stone["xy"] = [272.1, -125]
    with pytest.raises(ValueError, match="纠偏超限"):
        table_geometry.scene_geometry(table, outside)
    stone["grasp_command_xy"] = [258, -125]
    stone["xy"] = [263.1, -125]
    with pytest.raises(ValueError, match="横向偏差"):
        table_geometry.scene_geometry(table, outside)


def test_shifted_pick_and_observed_stone_must_both_have_physical_clearance():
    table = template("r1")["table"]
    scene = grasp_angles.planned_scene(_scene(table, [240, -125]), {"offset_mm": [2, 0]})
    # Payload radius 23 + 2 mm shift, 2 mm uncertainty and 5 mm margin.
    # The wall is 33 mm from the observed centre but 31 mm from the TCP.
    table["obstacles"] = [[273, -135, 0, 300, -115, 20]]
    with pytest.raises(ValueError, match="抓取点过于靠近固定障碍物"):
        table_geometry.scene_geometry(table, scene)
    table["obstacles"] = [[194, -135, 0, 209, -115, 20]]
    with pytest.raises(ValueError, match="原石过于靠近固定障碍物"):
        table_geometry.scene_geometry(table, scene)


def test_legacy_bounds_still_apply_to_the_actual_command():
    table = template("corner")["table"]
    x0, _, x1, y1 = table["pick_bounds"]
    center = [(x0 + x1) / 2, y1]
    target = [(a + b) / 2 for a, b in zip(table["place_bounds"][:2], table["place_bounds"][2:], strict=True)]
    with pytest.raises(ValueError, match="标定中心范围"):
        table_geometry.validate_targets(table, [center[0], y1 + 1], target, 10, 45, observed_xy=center)


@ENGINE
def test_numbered_slot_shadow_and_unverified_neighbour_retain_the_whole_safety_volume():
    cfg = template("r1")
    sim = TableSimulation(cfg)
    table = cfg["table"]
    scene = _scene(table, [180, -160])
    _, known, unknown = table["destinations"]
    scene["occupied_slots"] = [
        {**known, "state": "occupied", "observed_xy": [-62, -171], "radius_mm": 22},
        {**unknown, "state": "unknown", "observed_xy": [0, 0], "radius_mm": 6},
    ]
    scene["items"].append({"kind": "stone", "unverified": True, "xy": [230, -80], "radius_mm": 21})
    arm = ColorPlanner(sim.cal, sim.limits, None, cfg)
    arm.set_scene(scene)
    delivered, obscured, neighbor = arm.world.shape[2]
    assert delivered[:2] == (-62, -171)
    assert obscured[:3] == (*unknown["xy"], table_geometry.DROP_RADIUS_MM)
    assert neighbor[:2] == (230, -80)
    for i, (_, _, radius, height) in enumerate(arm.world.shape[2], 1):
        cylinder = arm.world.model.geom(f"邻近物体 {i}")
        assert height == table["stone_height_mm"] + table["uncertainty_mm"]
        assert cylinder.size[1] * 2000 == pytest.approx(height)
        assert cylinder.size[0] * 1000 == pytest.approx(radius + table["uncertainty_mm"])


@ENGINE
def test_unfold_treats_the_selected_stone_as_an_obstacle_including_vertical_uncertainty():
    cfg = template("r1")
    sim = TableSimulation(cfg)
    table = cfg["table"]
    scene = _scene(table, [180, -140])
    # The R1 folded departure now uses the same saved home as manual high standby.
    arm = ColorPlanner(sim.cal, sim.limits, None, cfg, home=[968, 3045, 1071, 2073, 2050, 2599])
    arm.set_scene(scene)
    folded = [972, 3044, 1071, 2078, 2052, 1198]
    departure = table_unfold.plan_departure(arm, folded, scene, lambda: None)
    assert departure.world.shape[2][-1][3] == table["stone_height_mm"] + table["uncertainty_mm"]
    assert arm.world.shape[2] == ()


@ENGINE
def test_fixed_direction_wrist_correction_crosses_guide_and_completes_once():
    sim = TableSimulation(template("r1"))
    sim.set_stones([("green", [185, -184.2])])
    actuate = sim.sort_segment
    descents = []

    def observe(frames, guard, feedback):
        actuate(frames, guard, feedback)
        if sim.result["step"] == "下降抓取":
            descents.append(sim.planner.tcp(sim.q)[:2])

    sim.sort_segment = observe
    report = sim.run()
    assert report["phase"] == "completed", report["message"]
    assert report["grasp_plan"] is None and report["corrections"]
    bounds = sim.table["pick_bounds"]
    assert table_geometry._edge(report["initial"]["scene"]["stone"]["xy"], bounds) >= 0
    assert sim.grasp_attempts == sim.release_count == len(descents) == 1
    assert table_geometry._edge(descents[0], bounds) < 0


@ENGINE
def test_shift_49_finishes_the_edge_stone_in_the_complete_three_colour_simulation():
    report = stress_scene.run_round(template("r1"), "full", "shift", 49)
    red = next(item for item in report["stones"] if item["color"] == "red")
    assert red["xy"] == pytest.approx([185.575, -184.48], abs=0.01)
    assert report["passed"], report
    assert report["recognized"] == report["completed"] == report["first_ok"] == 3
    assert report["retries"] == 0
