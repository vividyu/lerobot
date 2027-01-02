"""Static jaw geometry, fixed-point survey validation, plan identity and workspace maps."""

from __future__ import annotations

import math
import threading
from copy import deepcopy

import numpy as np
import pytest

from studio.backend.bus_manager import (
    BASE_RIGHT_MID_X_MM,
    compute_tcp_pose,
    default_urdf_calibration,
    ticks_to_urdf_joints,
    v1_joint_limits,
)
from studio.backend.color_planner import ColorPlanner
from studio.backend.color_task import check_scene
from studio.backend.table_config import fixed_template, template, validate_open
from studio.backend.table_geometry import DROP_RADIUS_MM, TableWorld
from studio.backend.table_reach import build_map, grid
from tests.robots.test_nexarm_open_table import offline  # noqa: F401

pytestmark = pytest.mark.base


def _scene(cfg):
    return {
        "items": [],
        "reason": "",
        "stone": {"xy": [183.6, -129.3], "radius_mm": 23},
        "tray": None,
        "destination": {
            "kind": "fixed",
            "xy": cfg["table"]["fixed_drop"]["xy"].copy(),
            "radius_mm": DROP_RADIUS_MM,
            "outer_radius_mm": DROP_RADIUS_MM,
        },
    }


def test_fixed_tool_center_tracks_roll_and_payload_without_changing_normal_tcp():
    cfg = fixed_template()
    cal, limits = default_urdf_calibration(), v1_joint_limits({})
    fixed = ColorPlanner(cal, limits, None, cfg)
    stock = ColorPlanner(cal, limits, None, template("corner"))
    fixed.set_scene(_scene(cfg))
    world = fixed.world
    assert isinstance(world, TableWorld) and world.model.nmocap == 0
    offsets = []
    for roll in (1850, 2048, 2290):
        xyz = np.array([183.6, -129.3, 80])
        ticks = fixed._ik(xyz, math.pi / 2, roll, cfg["open_tick"], 0)
        pose = compute_tcp_pose(ticks_to_urdf_joints(ticks, cal))
        assert stock.tcp(ticks) == [pose[k] for k in ("x_mm", "y_mm", "z_mm")]
        assert math.dist(fixed.tcp(ticks), xyz) <= 1
        offsets.append(np.subtract(fixed.tcp(ticks), stock.tcp(ticks)))
        assert np.linalg.norm(offsets[-1]) == pytest.approx(12.5, abs=0.16)
        world.pair_bounds(ticks, world.a, world.b)
        geom = world.model.geom("夹持物").id
        payload_xy = world.data.geom_xpos[geom, :2] * 1000 - [BASE_RIGHT_MID_X_MM, 0]
        assert np.linalg.norm(payload_xy - xyz[:2]) < 1
    assert math.dist(offsets[0], offsets[-1]) > 5


def test_measured_height_and_fixed_release_rechecked():
    cfg = fixed_template()
    planner = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, cfg)
    scene = _scene(cfg)
    planner.set_scene(scene)
    low = planner._ik(np.array([*scene["stone"]["xy"], 5]), math.pi / 2, 2048, 1195, 0)
    measured = planner.measured_pick(low, scene)["stone"]
    assert measured["xy"] == pytest.approx(scene["stone"]["xy"], abs=0.5)
    # Keep the encoder result, including sub-millimetre IK rounding. The
    # collision model covers both the measured and nominal attachment heights.
    assert measured["grasp_z_mm"] == planner.tcp(low)[2]
    assert abs(measured["grasp_z_mm"] - 5) < 0.5
    raised = deepcopy(cfg)
    raised["pick_z"] = 20
    with pytest.raises(ValueError, match="指尖"):
        validate_open(raised)
    x, y = scene["destination"]["xy"]
    planner.check_release_target([x, y], scene)
    # A 7 mm misalignment still leaves room on this board.
    planner.check_release_target([x + 7, y], scene)
    with pytest.raises(ValueError, match="B 点"):
        planner.check_release_target([x + 21, y], scene)
    tight = deepcopy(scene)
    tight["stone"]["radius_mm"] = 32
    with pytest.raises(ValueError, match="B 点"):
        planner.check_release_target([x + 7, y], tight)
    moved = deepcopy(scene)
    moved["destination"]["xy"][0] += 1
    with pytest.raises(ValueError, match="B 点"):
        check_scene(moved, scene)
    with pytest.raises(ValueError, match="B 点"):
        planner.set_scene(moved)


@pytest.mark.parametrize("layout", ["rect", "corner"])
def test_fixed_calibration_is_separate_and_never_authorizes_old_plans(offline, layout):  # noqa: F811
    api, service = offline
    tray = template(layout)
    fixed = fixed_template(layout)
    assert api.post("calibrate", json={"confirmed": True, "config": fixed}).status_code == 409
    assert api.get(f"saved-layout?layout={layout}&fixed=true").json() == {"config": None}
    tray["table"]["surveyed"] = fixed["table"]["surveyed"] = True
    for cfg in (tray, fixed):
        result = api.post("calibrate", json={"confirmed": True, "config": cfg})
        assert result.status_code == 200, result.text
    assert api.get(f"saved-layout?layout={layout}&fixed=false").json()["config"] == tray
    assert service.status()["config"] == fixed
    service.state.update(phase="ready", plan_id="c" * 32)
    service.expires = 1e12
    changed = deepcopy(fixed)
    changed["table"]["fixed_drop"]["xy"][0] += 6
    result = api.post("calibrate", json={"confirmed": True, "config": changed})
    assert result.status_code == 200 and not result.json()["plan_id"]
    stale = {"confirmed": True, "plan_id": "c" * 32, "control_version": result.json()["control_version"]}
    assert api.post("start", json=stale).status_code == 409
    assert api.post("calibrate", json={"confirmed": True, "config": tray}).status_code == 200
    assert api.get(f"saved-layout?layout={layout}&fixed=true").json()["config"] == changed
    assert service.status()["config"] == tray


@pytest.mark.parametrize("fault", ["outside", "obstacle", "blocked", "open", "close", "high", "release", "card"])
def test_invalid_fixed_config_does_not_overwrite_an_existing_survey(offline, fault):  # noqa: F811
    api, service = offline
    cfg = fixed_template()
    table = cfg["table"]
    table["surveyed"] = True
    assert api.post("calibrate", json={"confirmed": True, "config": cfg}).status_code == 200
    before = service.path.read_bytes()
    if fault == "outside":
        table["fixed_drop"]["xy"] = [350, -200]
    elif fault == "obstacle":
        table["obstacles"] = [[10, -180, 0, 25, -160, 60]]
    elif fault == "blocked":
        table["fixed_drop"]["xy"] = [float("nan"), 0]
        with pytest.raises(ValueError):
            validate_open(cfg)
        table["fixed_drop"]["xy"] = [10]
    elif fault == "open":
        cfg["open_tick"] = 1550
    elif fault == "close":
        cfg["close_tick"] = 2500
    elif fault == "high":
        cfg["pick_z"] = 20
    elif fault == "release":
        cfg["place_z"] = 10
    else:
        table["profiles"]["front_pick"]["gray_board_mm"] = [489, 282, 72, 72]
    assert api.post("calibrate", json={"confirmed": True, "config": cfg}).status_code in (409, 422)
    assert service.path.read_bytes() == before


def test_fixed_map_probes_only_the_selected_drop():
    cfg = fixed_template()
    cfg["table"]["fixed_drop"]["xy"] = [24, -188]
    cfg["table"]["reserve_mm"] = 2
    picks, places = grid(cfg, 0)
    assert len(picks) == 9 and places == [[24, -188]]
    rows = build_map(cfg, default_urdf_calibration(), v1_joint_limits({}), 0, threading.Event())
    edge = next(rows)
    assert not edge["ok"] and "标定中心范围" in edge["reason"]
    center = next(row for row in rows if row["pick"] == picks[4])
    assert center["place"] == [24, -188] and center["ok"], center
    rows.close()
