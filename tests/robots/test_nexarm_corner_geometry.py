"""Offline L-shaped panel and fixed mount regressions, in robot millimetres."""

from __future__ import annotations

import json
from itertools import product
from threading import Event

import numpy as np
import pytest

from studio.backend.bus_manager import default_urdf_calibration, v1_joint_limits
from studio.backend.color_planner import ColorPlanner
from studio.backend.color_sort import SortConfig, validate_config
from studio.backend.color_task import check_scene, preflight
from studio.backend.photo_planner import mj
from studio.backend.table_config import template
from studio.backend.table_geometry import (
    TableWorld,
    check_footprint,
    on_board,
    release_target,
    validate_table_geometry,
)
from studio.backend.table_reach import build_map
from tests.robots.test_nexarm_open_table import offline  # noqa: F401

physics = pytest.mark.skipif(mj is None, reason="MuJoCo not installed")


def test_layout_switch_preserves_saved_surveys_and_rejects_unknown_types(offline):  # noqa: F811
    api, sort = offline
    assert api.get("template?layout=unknown").status_code == 422
    saved = {}
    for layout in ("rect", "corner", "rect"):
        config = api.get(f"template?layout={layout}").json()
        config["table"]["surveyed"] = True
        assert api.post("calibrate", json={"config": config, "confirmed": True}).status_code == 200
        saved[layout] = json.loads(sort.path.read_bytes())
    for key, name in (("rect", "table"), ("corner", "corner")):
        backup = sort.path.with_name(f"color_sort_{name}.json")
        assert json.loads(backup.read_bytes()) == saved[key]


def test_new_layout_is_opt_in_and_preserves_rectangular_contract():
    rectangular = template()
    assert rectangular == template("rect")
    assert "corner" not in validate_config(SortConfig(**rectangular))["table"]
    cfg = template("corner")
    table = validate_config(SortConfig(**cfg))["table"]
    assert not table["surveyed"]
    assert table["pick_bounds"] == pytest.approx([148.6, -174.3, 218.6, -84.3])
    assert table["place_bounds"] == pytest.approx([-41.4, -229.3, 68.6, -129.3])
    del table["corner"]
    with pytest.raises(ValueError, match="完整容纳"):
        validate_table_geometry(table, cfg)


@pytest.mark.parametrize(
    "bad",
    [
        {"width_mm": 111.3}, {"depth_mm": 111.3}, {"width_mm": 800}, {"depth_mm": 600},
        {"depth_mm": -1}, {"surface_z_mm": -1}, {"width_mm": float("inf")},
        {"width_mm": True}, {"surface_z_mm": 20}, {"surface_z_mm": 101},
    ],
)
def test_invalid_cutouts_are_rejected_even_in_direct_offline_planning(bad):
    cfg = template("corner")
    table = cfg["table"]
    table["corner"].update(bad)
    with pytest.raises(ValueError):
        validate_table_geometry(table, cfg)


def test_offset_mount_and_resize_must_preserve_full_base_and_both_panel_arms():
    cfg = template("corner")
    table = cfg["table"]
    table["board_bounds"] = [-125.7, -580, 574.3, 70]
    with pytest.raises(ValueError, match="底座"):
        validate_table_geometry(table, cfg)
    table["corner"].update(width_mm=130, depth_mm=130)
    validate_table_geometry(table, cfg)
    assert not on_board(table, np.array([[-30, -80], [120, -10]]))
    assert on_board(table, np.array([[-30, -80], [120, -60]]))
    assert on_board(table, np.array([[5, -80], [120, -10]]))
    table["pick_bounds"] = [-30, -80, 120, -10]
    with pytest.raises(ValueError, match="缺口"):
        validate_table_geometry(table, cfg)


def test_footprints_measure_distance_to_cutout_including_the_concave_vertex():
    table = template("corner")["table"]
    table["corner"].update(width_mm=145, depth_mm=140)
    # The plate's centre is below and to the right of the missing material.
    # 30 mm on each axis leaves less than the required 45 + 5 + 2 mm radially.
    with pytest.raises(ValueError, match="缺口"):
        check_footprint([63.6, -114.3], 45, table, "盘子")
    check_footprint([73.6, -124.3], 45, table, "盘子")
    scene = {"tray": {"xy": [50, -85], "radius_mm": 35}, "stone": {"radius_mm": 9}}
    with pytest.raises(ValueError, match="缺口"):
        release_target([48, -85], table, scene)


def test_elevated_surface_obstacles_use_absolute_mount_z():
    table = template("corner")["table"]
    table["corner"]["surface_z_mm"] = 10
    table["obstacles"] = [[170, -130, 25, 195, -110, 35]]
    with pytest.raises(ValueError, match="固定障碍物"):
        check_footprint([180, -120], 9, table, "玉石")


@physics
def test_contact_exclusions_do_not_disable_moving_links_payload_or_fixture_checks():
    cfg = template("corner")
    table = cfg["table"]
    table["corner"]["surface_z_mm"] = 8
    table["obstacles"] = [[-60, -5, 0, -50, 5, 90]]
    world = TableWorld(default_urdf_calibration(), cfg, (9, 45, ((100, -110, 9, 18),)), 0)
    world.place_tray([10, -180])

    def pairs():
        return {(world.names[i], world.names[j]) for i, j in zip(world.a, world.b, strict=True)}

    world.carry(True)
    checks = pairs()
    for name in ["底板左边界", "底板上边界", "底板左下侧", "底板右侧"]:
        assert (name, "base_link") not in checks
        for body in ("link1", "link2", "link3", "link4", "camera_link", "left_jaw_link", "夹持物"):
            assert (name, body) in checks
    assert ("固定障碍物 1", "base_link") in checks
    for name in ("夹持物", "left_jaw_link", "right_jaw_link", "camera_link", "link4", "link5"):
        assert ("卡口禁入区", name) in checks
    assert world.clearance(table["start_ticks"])[0] <= 0
    for name, z in [("放置盘", 14), ("邻近物体 1", 17)]:
        index = world.model.geom(name).id
        assert world.data.geom_xpos[index, 2] * 1000 == pytest.approx(z)
    world.carry(True, lifting=True)
    assert ("底板右侧", "夹持物") not in pairs()
    assert ("底板右侧", "left_jaw_link") in pairs()
    assert ("卡口禁入区", "夹持物") in pairs()


@physics
def test_nominal_corner_grid_and_blocked_legacy_pose():
    cfg = template("corner")
    cal, limits = default_urdf_calibration(), v1_joint_limits({})
    rows = list(build_map(cfg, cal, limits, 0, Event()))
    assert len(rows) == 81
    assert all(row["ok"] and row["min_mm"] >= 5 for row in rows)
    cfg["table"]["start_ticks"][0] = 1024
    first = next(build_map(cfg, cal, limits, 0, Event()))
    assert not first["ok"] and "底板上边界" in first["reason"]


@physics
def test_three_stones_three_trays_include_four_neighbors_on_each_route():
    cfg = template("corner")
    table = cfg["table"]
    planner = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, cfg)
    colors = ["green", "red", "blue"]

    def item(kind, u, v, i):
        stone = kind == "stone"
        return {
            "kind": kind,
            "xy": [u - 111.4, 55.7 - v],
            "uv": [u * 0.8, v * 0.8],
            "color": colors[i],
            "radius_mm": 9 if stone else 35,
            "outer_radius_mm": 9 if stone else 45,
        }

    stones = [item("stone", *p, i) for i, p in enumerate([(266, 150), (325, 150), (295, 215)])]
    trays = [item("tray", *p, i) for i, p in enumerate([(75, 190), (175, 190), (125, 280)])]
    for i, j in product(range(3), repeat=2):
        for k, tray in enumerate(trays):
            tray["color"] = colors[(k - j + i) % 3]
        scene = {"stone": stones[i], "tray": trays[j], "reason": "", "items": [*stones, *trays]}
        check_scene(scene)
        preflight(planner, cfg, table["start_ticks"], scene, lambda: None)
        assert len(planner.world.shape[2]) == 4
