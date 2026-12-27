"""Open-table ordering estimates using virtual stones and encoder poses only."""

import math
from copy import deepcopy

import numpy as np
import pytest

from studio.backend import grasp_angles, photo_planner, round_order, stress_scene
from studio.backend.bus_manager import BASE_RIGHT_MID_X_MM
from studio.backend.round_order import plan_order
from tests.robots.test_nexarm_round_order import _arm, _axis, _scene, _shape

pytestmark = pytest.mark.base


@pytest.mark.skipif(photo_planner.mj is None, reason="MuJoCo required for URDF mesh measurements")
def test_screen_dimensions_track_the_installed_urdf_at_touchdown():
    cfg, *_ = _scene()
    arm = _arm(cfg)
    world = photo_planner.CollisionWorld(arm.cal)
    travel = arm.cal["jaw_max_travel_m"] * 1000
    for roll in (1365, 1707, 2048, 2389, 2731):
        ticks = arm._ik(np.array([185, -120, cfg["pick_z"]]), math.pi / 2, roll, cfg["open_tick"], 0)
        axis = grasp_angles.closing_axis(arm, ticks)
        origin = np.array(arm.tcp(ticks)[:2]) + [BASE_RIGHT_MID_X_MM, 0]
        world.pair_bounds(ticks, world.a, world.b)
        model = world.model
        for finger in ("left_jaw_link", "right_jaw_link"):
            i = world.names.index(finger)
            mesh = model.geom_dataid[i]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
            xyz = (vertices @ world.data.geom_xmat[i].reshape(3, 3).T + world.data.geom_xpos[i]) * 1000
            # R1 height + uncertainty + margin = 20 + 2 + 5 mm.
            section = xyz[xyz[:, 2] <= 27, :2] - origin
            along, across = (section @ np.array([axis, [-axis[1], axis[0]]]).T).T
            assert max(abs(along)) - travel == pytest.approx(round_order._FINGER_WALL_MM, abs=0.25)
            assert max(abs(across)) == pytest.approx(round_order._FINGER_HALF_WIDTH_MM, abs=0.25)


@pytest.mark.parametrize("axis", [[1, 0], [0, 1], [0.8, 0.6]])
def test_full_pad_sweep_uses_both_dimensions_in_the_solved_tool_frame(axis):
    origin = np.array([163.0, -118.0])
    basis = np.array([axis, [-axis[1], axis[0]]])

    def gap(along, across):
        xy = origin + np.array([along, across]) @ basis
        return round_order._gap({"xy": xy, "outer_radius_mm": 20}, origin, axis, 25)

    for sign in (-1, 1):
        # Pad outer edge 37 mm, half-width 13.5 mm. The 3-4-5 triangle
        # also verifies distance to a corner and the orientation of J5.
        assert gap(sign * 60, 0) == pytest.approx(3)
        assert gap(0, sign * 33) == pytest.approx(-0.5)
        assert gap(sign * 52, 33.5) == pytest.approx(5)
    tilted = np.array([[37, 33.5], [57, 13.5], [57, 33.5]]) @ basis + origin
    # The bounding box touches the corner but the actual outline does not.
    assert round_order._gap({"outline_mm": tilted.tolist()}, origin, axis, 25) == pytest.approx(
        20 / np.sqrt(2), abs=1e-4
    )


def test_newly_unlocked_targets_determine_the_whole_chain():
    cfg, batch, scene = _scene()
    for item, (xy, radius) in zip(
        scene["items"], [([140, -90], 10), ([185, -125], 14), ([224, -175], 23)], strict=True
    ):
        item.update(xy=xy, radius_mm=radius, outer_radius_mm=radius)
    result = plan_order(batch.items, scene, cfg)
    assert result["order"] == [3, 2, 1]
    assert result["feasible_count"] == 3
    assert [s["unlocked"] for s in result["steps"]] == [[2], [1], []]


def test_choose_the_specific_same_colour_blocker_over_the_easiest_twin():
    cfg, batch, scene = _scene()
    for item, color in zip(scene["items"], ("red", "green", "green"), strict=True):
        item["color"] = color
    # Only the green stone at [199,-80] frees red. The other green has
    # more space and is closer to the start, but cannot unlock the red.
    scene["items"].reverse()
    original = deepcopy(scene)
    result = plan_order(batch.items[:2], scene, cfg, start_xy=[220, -175])
    assert result["order"] == [1, 2]
    assert result["feasible_count"] == 2
    assert result["steps"][0]["stone_xy"] == [199, -80]
    assert result["steps"][0]["unlocked"] == [2]
    assert scene == original


def test_single_roll_keeps_the_measured_opening_without_alternate_angle_penalty(monkeypatch):
    cfg, batch, scene = _scene()
    arm = _arm(cfg)
    xy = [185, -120]
    stone = _shape(xy, _axis(arm, xy), 22, 22, 10)
    scene["items"] = [{**stone, "color": "green"}]
    monkeypatch.setattr(grasp_angles, "measure", lambda *a, **kw: pytest.fail("unexpected profile selection"))
    step = plan_order(batch.items[:1], scene, cfg, planner=arm)["steps"][0]
    assert step["feasible"] and step["spare_mm"] == pytest.approx(1.0)
    assert step["offset_mm"] == [0.0, 0.0] and arm.world is None


@pytest.mark.skipif(photo_planner.mj is None, reason="MuJoCo required for the camera sweep")
def test_rotation_from_actual_start_not_only_the_saved_pick_angle():
    cfg, batch, scene = _scene()
    arm = _arm(cfg)
    xy = [185, -120]
    scene["items"] = [{**_shape(xy, _axis(arm, xy), 15, 15, 10), "color": "green"}]
    assert plan_order(batch.items[:1], scene, cfg, planner=arm)["feasible_count"] == 1
    rejected = plan_order(batch.items[:1], scene, cfg, planner=arm, start_roll=341)
    assert rejected["feasible_count"] == 0 and not rejected["steps"][0]["rolls"]
    assert arm.world is None


def test_an_offset_cannot_spend_the_release_or_footprint_margin(monkeypatch):
    cfg, batch, scene = _scene()
    cfg["adaptive_pick"] = True
    arm = _arm(cfg)
    xy = [185.0, -120.0]
    scene["items"] = [{**_shape(xy, _axis(arm, xy), 13, 13, 14), "color": "green"}]
    # The surveyed radius is 23 and the physical clearance budget 7 mm.
    # At centre the obstruction is 33 mm away. After a +2 mm offset the
    # expanded 25 mm payload needs 32 mm but only 31 mm remain.
    cfg["table"]["obstacles"] = [[218, -125, 0, 225, -115, 35]]
    monkeypatch.setattr(grasp_angles, "point_candidates", lambda *_: [[0, 0]])
    assert plan_order(batch.items[:1], scene, cfg, planner=arm)["feasible_count"] == 1
    monkeypatch.setattr(grasp_angles, "point_candidates", lambda *_: [[2, 0]])
    step = plan_order(batch.items[:1], scene, cfg, planner=arm)["steps"][0]
    assert not step["feasible"] and "障碍" in step["reason"]


def test_combined_51_never_reports_the_two_blocked_neighbours_as_clear():
    cfg, *_ = _scene()
    row = stress_scene.run_round(cfg, "screen", "combined", 51)
    assert row["recognized"] == 3
    assert not row["passed"] and row["completed"] == 1
    assert row["order"][0] == 3 and not row["attempts"]


@pytest.mark.skipif(photo_planner.mj is None, reason="MuJoCo required for the camera sweep")
def test_clear_a_neighbour_before_taking_a_shortcut_with_no_wrist_correction_room():
    cfg, batch, _ = _scene()
    sim = stress_scene.StressScene(cfg, "shadow", 108, stress_scene._Clock())
    scene, _ = sim.observe(batch.items[0]["color"])
    plan = sim.order(batch.items, scene)
    shortest = min(plan["alternatives"], key=lambda option: option["distance_mm"])
    limit = round_order.MOTION_LIMITS["margin_mm"] + 8
    assert plan["feasible_count"] == shortest["feasible_count"] == 3
    assert shortest["distance_mm"] < plan["distance_mm"]
    assert shortest["steps"][0]["gap_mm"] < limit
    assert all(s["gap_mm"] is None or s["gap_mm"] >= limit for s in plan["steps"])
    assert not sim.writes
