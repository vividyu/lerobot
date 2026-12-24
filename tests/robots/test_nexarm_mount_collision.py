"""Hardware-free regressions for the NexArm pedestal and its lower mounting plate."""

from __future__ import annotations

import pytest

from studio.backend.bus_manager import default_lightbox_config, default_urdf_calibration, v1_joint_limits
from studio.backend.color_planner import ColorPlanner
from studio.backend.photo_planner import CollisionWorld, mj
from studio.backend.table_config import template
from studio.backend.table_geometry import TableWorld, check_footprint, validate_table_geometry

pytestmark = pytest.mark.base
physics = pytest.mark.skipif(mj is None, reason="MuJoCo not installed")


def _lamp_planner(half_x: float) -> ColorPlanner:
    lamp = dict(default_lightbox_config(), calibrated=True, base_plate_half_x_mm=half_x, base_plate_half_y_mm=55)
    return ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), lamp, template() | {"table": None})


@physics
@pytest.mark.parametrize("layout", ["photo", "lamp", "rect", "corner"])
def test_mount_alignment_and_mobile_link_pairs(layout: str) -> None:
    cal = default_urdf_calibration()
    if layout == "photo":
        world = CollisionWorld(cal)
    elif layout == "lamp":
        world = _lamp_planner(55).world
    else:
        world = TableWorld(cal, template(layout), (9, 45, ()), 0)
    model = world.model
    plate = model.geom("固定座")
    assert model.geom_bodyid[plate.id] == 0
    assert model.body("base_link").pos == pytest.approx([0, 0, 0])
    assert plate.pos * 1000 == pytest.approx([0, 0, -2])
    assert plate.size * 2000 == pytest.approx([168, 120, 4])
    desk = model.geom("table")
    assert (desk.pos[2] + desk.size[2]) * 1000 == pytest.approx(-4 if layout == "corner" else 0)

    def contacts() -> set[str]:
        return {world.names[j] for i, j in zip(world.env_a, world.env_b, strict=True) if i == plate.id}

    assert "base_link" not in contacts()
    assert {"link1", "link2", "link3", "link4", "camera_link", "left_jaw_link", "right_jaw_link"} <= contacts()
    if isinstance(world, TableWorld):
        assert "夹持物" not in contacts()
        for lifting in (True, False):
            world.carry(True, lifting=lifting)
            assert "夹持物" in contacts()


@physics
@pytest.mark.parametrize("surface", [-4, -2, 0, 6])
def test_corner_solids_meet_plate_edges_and_keep_measured_surface(surface: float) -> None:
    cfg = template("corner")
    cfg["table"]["corner"]["surface_z_mm"] = surface
    validate_table_geometry(cfg["table"], cfg)
    model = TableWorld(default_urdf_calibration(), cfg, (9, 45, ()), 0).model
    right, lower = model.geom("底板右侧"), model.geom("底板左下侧")
    assert (right.pos[0] - right.size[0]) * 1000 == pytest.approx(84)
    assert (lower.pos[1] + lower.size[1]) * 1000 == pytest.approx(-60)
    for panel in (right, lower):
        assert (panel.pos[2] + panel.size[2]) * 1000 == pytest.approx(surface)
        assert panel.size[2] > 0
        assert (panel.pos[2] - panel.size[2]) * 1000 == pytest.approx(-4, abs=0.011)


@pytest.mark.parametrize("xy", [[40, 0], [-55.7, 75]])
def test_rectangular_board_rejects_stones_near_new_plate_edges(xy: list[float]) -> None:
    with pytest.raises(ValueError, match="固定座"):
        check_footprint(xy, 9, template()["table"], "玉石")


@physics
def test_lightbox_keepout_covers_mount_without_shrinking_a_larger_survey() -> None:
    legacy = _lamp_planner(55)
    with pytest.raises(ValueError, match="底座"):
        legacy.validate_scene([210, 0], [55, 0], 40)
    legacy.validate_scene([210, 0], [80, 0], 40)
    with pytest.raises(ValueError, match="底座"):
        _lamp_planner(110).validate_scene([210, 0], [80, 0], 40)
