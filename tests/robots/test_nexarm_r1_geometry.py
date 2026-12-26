"""R1 drawing coordinates and physical support, without using devices or a gateway."""

from __future__ import annotations

import numpy as np
import pytest

from studio.backend.bus_manager import default_urdf_calibration, v1_joint_limits
from studio.backend.color_planner import ColorPlanner
from studio.backend.color_task import check_scene, preflight
from studio.backend.color_vision import DROP_RADIUS_MM
from studio.backend.photo_planner import mj
from studio.backend.table_config import template
from studio.backend.table_geometry import TableWorld, check_footprint, on_board, validate_table_geometry

pytestmark = pytest.mark.base


@pytest.fixture
def r1() -> dict:
    return template("r1", fixed=True)


def _xy(u: float, v: float) -> list[float]:
    """Independent drawing datum, in millimetres from the robot's right-hand edge."""
    return [u - 219.7, 60 - v]


def test_r1_support_includes_wing_but_not_mount_gap_or_slot(r1: dict) -> None:
    board = r1["table"]
    validate_table_geometry(board, r1)
    assert on_board(board, np.array([_xy(0, 0), _xy(79, 120)]))
    assert on_board(board, np.array([_xy(248, 0), _xy(800, 600)]))
    assert on_board(board, np.array([_xy(0, 122.5), _xy(800, 600)]))
    assert not on_board(board, np.array([_xy(79.5, 65)]))
    assert not on_board(board, np.array([_xy(164, 60)]))
    assert not on_board(board, np.array([_xy(65, 5), _xy(300, 140)]))
    assert not on_board(board, np.array([_xy(750, 450), _xy(800.1, 455)]))
    check_footprint(_xy(40, 50), 9, board, "原石")
    with pytest.raises(ValueError, match="卡口"):
        check_footprint(_xy(64, 50), 9, board, "原石")


@pytest.mark.parametrize("u", [81.5, 245.5])
def test_r1_semicircular_relief_limits_rectangles_and_circles(r1: dict, u: float) -> None:
    board = r1["table"]
    assert not on_board(board, np.array([_xy(u, 122.4)]))
    assert on_board(board, np.array([_xy(u + 2, 121.6)]))
    assert not on_board(board, np.array([_xy(u + 2, 121.4)]))
    # Both upper corners lie on material but the rectangle crosses a recess.
    assert not on_board(board, np.array([_xy(u - 3, 121), _xy(u + 3, 131)]))
    # A 9 mm radius plus 5 mm clearance and 2 mm uncertainty needs 16 mm.
    with pytest.raises(ValueError, match="避空"):
        check_footprint(_xy(u, 138), 9, board, "玉石")
    check_footprint(_xy(u, 139), 9, board, "玉石")


@pytest.mark.parametrize(
    "change",
    [
        {"corner": None},
        {"corner": {"width_mm": 169, "depth_mm": 120, "surface_z_mm": 0}},
        {"corner": {"width_mm": 248, "depth_mm": 122.5, "surface_z_mm": 0}},
        {"corner": {"width_mm": 248, "depth_mm": 120, "surface_z_mm": 4}},
        {"board_bounds": [-219.2, -540, 580.8, 60]},
        {"board_bounds": [-219.7, -541, 580.3, 60]},
    ],
)
def test_r1_cannot_silently_use_a_different_mount_or_board(r1: dict, change: dict) -> None:
    r1["table"].update(change)
    with pytest.raises(ValueError, match="R1"):
        validate_table_geometry(r1["table"], r1)


@pytest.mark.skipif(mj is None, reason="MuJoCo not installed")
def test_r1_mujoco_wing_slot_mount_and_clearance(r1: dict) -> None:
    board = r1["table"]
    assert not board["obstacles"]
    world = TableWorld(default_urdf_calibration(), r1, (23, 45, ()), 0)

    def drawing_box(name: str) -> np.ndarray:
        geom = world.model.geom(name)
        center = np.array([164, 60, 0]) + geom.pos * [1000, -1000, 1000]
        return np.concatenate((center - geom.size * 1000, center + geom.size * 1000))

    np.testing.assert_allclose(drawing_box("底板左定位翼"), [0, 0, -4, 79, 120, 0], atol=1e-6)
    np.testing.assert_allclose(drawing_box("固定座"), [80, 0, -4, 248, 120, 0], atol=1e-6)
    np.testing.assert_allclose(drawing_box("底板右侧"), [248, 0, -4, 800, 600, 0], atol=1e-6)
    np.testing.assert_allclose(drawing_box("底板左下侧"), [0, 120, -4, 248, 600, 0], atol=1e-6)
    assert drawing_box("table")[5] == pytest.approx(-4)
    assert "固定障碍物 1" not in world.names

    def wing_pairs() -> set[str]:
        return {
            world.names[j] for i, j in zip(world.a, world.b, strict=True) if world.names[i] == "底板左定位翼"
        }

    world.carry(True)
    assert {"link1", "link4", "camera_link", "left_jaw_link", "right_jaw_link", "夹持物"} <= wing_pairs()
    world.carry(True, lifting=True)
    assert "夹持物" not in wing_pairs()
    assert "left_jaw_link" in wing_pairs()

    # A real stand still participates, even near the board and the stationary base.
    board["obstacles"] = [[-60, -5, 0, -50, 5, 90]]
    blocked = TableWorld(default_urdf_calibration(), r1, (23, 45, ()), 0)
    assert "固定障碍物 1" in blocked.names
    assert blocked.clearance(board["start_ticks"])[0] <= 0


@pytest.mark.skipif(mj is None, reason="MuJoCo not installed")
def test_r1_three_stones_reach_all_printed_drops_with_neighbors(r1: dict) -> None:
    board = r1["table"]
    calibration, limits = default_urdf_calibration(), v1_joint_limits({})
    stones = [
        {"kind": "stone", "xy": _xy(u, v), "uv": [u, v], "radius_mm": board["stone_radius_mm"]}
        for u, v in [(360, 140), (450, 140), (405, 235)]
    ]
    assert len(board["destinations"]) == 3
    for slot in board["destinations"]:
        cfg = {**r1, "table": {**board, "fixed_drop": {"xy": slot["xy"]}}}
        for stone in stones:
            planner = ColorPlanner(calibration, limits, None, cfg)
            scene = {
                "stone": stone,
                "tray": None,
                "destination": {
                    "kind": "fixed",
                    "xy": slot["xy"],
                    "radius_mm": DROP_RADIUS_MM,
                    "outer_radius_mm": DROP_RADIUS_MM,
                },
                "items": stones,
                "reason": "",
            }
            check_scene(scene)
            preflight(planner, cfg, board["start_ticks"], scene, lambda: None)
            assert len(planner.world.shape[2]) == 2
            assert planner.min_mm >= 5
