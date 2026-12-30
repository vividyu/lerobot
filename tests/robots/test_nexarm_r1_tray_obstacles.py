"""Offline checks for rigid detections on and around R1 trays in collision-only mode."""

import math

import pytest

from studio.backend.bus_manager import default_urdf_calibration, v1_joint_limits
from studio.backend.color_planner import ColorPlanner
from studio.backend.sort_paths import ClearanceError
from tests.robots.test_nexarm_r1_tray_offline import _make_scene, _r1_curved_tray_cfg

pytestmark = pytest.mark.base

_POSE = [1689, 1687, 2080, 2751, 2048, 1195]


def _setup() -> tuple[ColorPlanner, dict]:
    cfg = _r1_curved_tray_cfg()
    cfg["collision_only_mode"] = True
    planner = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, cfg)
    return planner, _make_scene(cfg, [185.0, -130.0])


def _square(scene: dict, offset: float) -> dict:
    tx, y = scene["destination"]["xy"]
    x = tx + offset
    radius = math.hypot(10, 10)
    return {
        "kind": "stone",
        "color": "obstacle",
        "obstacle": True,
        "unverified": True,
        "clipped": False,
        "xy": [x, y],
        "radius_mm": radius,
        "outer_radius_mm": radius,
        "observed_radius_mm": radius,
        "outline_mm": [[x - 10, y - 10], [x + 10, y - 10], [x + 10, y + 10], [x - 10, y + 10]],
        "height_mm": 120.0,
    }


@pytest.mark.parametrize("offset", [41.9, 42.0, 42.1])
def test_rigid_obstacle_at_tray_edge_invalidates_clear_pose(offset: float) -> None:
    planner, scene = _setup()
    planner.set_scene(scene)
    planner.check(_POSE)
    scene["items"].append(_square(scene, offset))
    planner.set_scene(scene)
    with pytest.raises(ClearanceError, match="left_jaw_link.*邻近物体"):
        planner.check(_POSE)
    assert planner.risk["distance_mm"] < 0
    planner.world.carry(True)
    with pytest.raises(ClearanceError, match="夹持物.*邻近物体"):
        planner.check(_POSE)


@pytest.mark.parametrize("height", [10.0, 120.0, None])
def test_independent_obstacle_inside_tray_keeps_its_own_volume(height: float | None) -> None:
    planner, scene = _setup()
    obstacle = _square(scene, 0.0)
    obstacle.pop("obstacle")  # The segmentation class alone also identifies a rigid object.
    if height is None:
        obstacle.pop("height_mm")
    else:
        obstacle["height_mm"] = height
    scene["items"].append(obstacle)
    planner.set_scene(scene)
    (solid,) = planner.world.shape[2]
    assert solid[3] == (1000.0 if height is None else height)


def test_occupied_tray_and_unlabelled_rim_glare_do_not_block() -> None:
    planner, scene = _setup()
    xy = scene["destination"]["xy"]
    scene["occupied_slots"] = [{"id": 1, "state": "occupied", "xy": xy}]
    scene["items"].extend(
        [
            {"kind": "stone", "color": "red", "xy": xy, "radius_mm": 15.0},
            {
                **_square(scene, 40.0),
                "color": "white",
                "obstacle": False,
                "clipped": True,
            },
        ]
    )
    planner.set_scene(scene)
    assert not planner.world.shape[2]
    planner.check(_POSE)
