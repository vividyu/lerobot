"""No cameras, buses, or servo writes. Test open-table maps against the manufacturer's meshes."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from threading import Event

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "studio"))
from backend import photo_planner as physics  # noqa: E402
from backend.bus_manager import default_urdf_calibration  # noqa: E402
from backend.color_planner import ColorPlanner, validate_table_geometry  # noqa: E402
from backend.color_task import preflight  # noqa: E402
from backend.table_reach import build_map, grid  # noqa: E402

require_mujoco = pytest.mark.skipif(physics.mj is None, reason="MuJoCo not installed")
LIMITS = [(1, 4094), (1, 3120), (1, 4094), (1, 4094), (1, 4094), (1195, 2833)]
START = [1024, 1730, 2089, 2803, 2048, 1550]


@pytest.fixture
def cfg():
    return {
        "pick_z": 20,
        "place_z": 40,
        "hover_mm": 40,
        "transit_z": 80,
        "roll_tick": 2048,
        "open_tick": 1550,
        "close_tick": 2500,
        "table": {
            "board_bounds": [-250, -300, 450, 300],
            "pick_bounds": [75, 60, 215, 170],
            "place_bounds": [65, -160, 205, -60],
            "stone_radius_mm": 9,
            "tray_radius_mm": 45,
            "inner_radius_mm": 35,
            "stone_height_mm": 18,
            "rim_height_mm": 12,
            "uncertainty_mm": 2,
            "reserve_mm": 0,
            "start_ticks": START.copy(),
            "obstacles": [],
        },
    }


@pytest.fixture
def scene():
    stone = {"kind": "stone", "color": "green", "xy": [145, 115], "uv": [310, 100], "radius_mm": 9}
    tray = {"kind": "tray", "color": "green", "xy": [135, -110], "radius_mm": 35, "outer_radius_mm": 45}
    return {"stone": stone, "tray": tray, "items": [stone, tray]}


def _planner(cfg):
    return ColorPlanner(default_urdf_calibration(), LIMITS, None, cfg)


@pytest.mark.parametrize(
    "setting,value",
    [
        ("board_bounds", [0, 0, 0, 0]),
        ("board_bounds", [-45, -300, 350, 300]),
        ("pick_bounds", [100, -90, 200, 145]),
        ("place_bounds", [300, -150, 550, -80]),
        ("stone_height_mm", math.nan),
        ("inner_radius_mm", 46),
        ("rim_height_mm", 14),
        ("uncertainty_mm", 0),
        ("start_ticks", [100] * 5),
        ("obstacles", [[100, 0, 0, 101, 99, -1]]),
        ("obstacles", [[1] * 5]),
    ],
)
def test_bad_geometry_rejected(cfg, setting, value):
    cfg["table"][setting] = value
    with pytest.raises(ValueError):
        validate_table_geometry(cfg["table"], cfg)


def test_grid_uses_both_regions_including_remainder_and_caps_size(cfg):
    picks, places = grid(cfg, 0)
    assert len(picks) == len(places) == 9
    assert picks[0] == [75, 60] and picks[-1] == [215, 170]
    assert places[0] == [65, -160] and places[-1] == [205, -60]
    assert [145, 115] in picks and [135, -110] in places
    assert len(grid(cfg, 10)[0]) == 15 * 12
    assert grid(cfg, 25)[1][-1] == places[-1]
    for size in [-1, 1, 5, 0.02, math.nan, math.inf]:
        with pytest.raises(ValueError):
            grid(cfg, size)


def test_missing_geometry_is_not_an_implicit_open_table(cfg):
    with pytest.raises(ValueError):
        _planner({**cfg, "table": None})
    with pytest.raises(ValueError):
        _planner({**cfg, "table": {}})


@require_mujoco
def test_mapped_full_cycle_and_cancellation(cfg):
    cancel = Event()
    stream = build_map(cfg, default_urdf_calibration(), LIMITS, 0, cancel)
    first = next(stream)
    assert first["pick"] == [75, 60] and first["place"] == [65, -160]
    assert first["ok"] and first["min_mm"] >= 5
    cancel.set()
    assert list(stream) == []
    # Reserve a two-sided correction at the edge; nominal feasibility alone cannot pass.
    cfg["table"]["reserve_mm"] = 2
    first = next(build_map(cfg, default_urdf_calibration(), LIMITS, 0, Event()))
    assert not first["ok"] and first["reason"]


@require_mujoco
def test_board_margins_and_confirmed_coordinates(cfg, scene):
    planner = _planner(cfg)
    with pytest.raises(ValueError, match="场景"):
        planner.segment(START.copy(), None, 1550)
    planner.set_scene(scene)
    with pytest.raises(ValueError, match="标定中心"):
        planner.validate_scene([71, 115], [135, -110], 45)
    with pytest.raises(ValueError, match="底座"):
        planner.validate_scene([145, 115], [65, -60], 65)
    with pytest.raises(ValueError, match="边界"):
        planner.validate_scene([145, 115], [420, -110], 45)
    before = scene["tray"]["xy"].copy()
    planner.check_release_target([142, -110], scene)
    assert scene["tray"]["xy"] == before
    with pytest.raises(ValueError, match="余量"):
        planner.check_release_target([154, -110], scene)
    with pytest.raises(ValueError):
        planner.check_release_target([math.inf, -110], scene)


@require_mujoco
def test_stationary_neighbors_and_moving_tray_are_not_confused(cfg, scene):
    planner = _planner(cfg)
    scene["items"].append({"kind": "tray", "color": "red", "xy": [141, -120], "outer_radius_mm": 42})
    with pytest.raises(ValueError, match="间距"):
        planner.set_scene(scene)
    scene["items"][-1]["xy"] = [25, -170]
    planner.set_scene(scene)
    assert "邻近物体 1" in planner.world.names
    scene["tray"] = dict(scene["tray"], xy=[141, -115])
    planner.set_scene(scene)
    assert planner.world.data.mocap_pos[0, 1] == pytest.approx(-0.115)
    assert not any("灯箱" in name or "threshold" in name for name in planner.world.names)
    scene["items"].append(dict(scene["stone"], xy=[180, 90]))
    with pytest.raises(ValueError, match="多个同色"):
        planner.set_scene(scene)


@require_mujoco
def test_midpath_obstacle_detected_and_map_is_not_used_for_real_motion(cfg, scene):
    cfg["table"]["obstacles"] = [[137, -3, 75, 142, 3, 86]]
    planner = _planner(cfg)
    planner.set_scene(scene)
    # Both high endpoints are clear, only the transfer crosses a stand.
    for center in (scene["stone"]["xy"], scene["tray"]["xy"]):
        planner.check(planner._ik(np.array([*center, 80]), math.pi / 2, 2048, 2500, 0))
    preflight(planner, cfg, START.copy(), scene, lambda: None)
    assert planner.risk["resolved"] and "固定障碍物 1" in (planner.risk["first"], planner.risk["second"])
    assert planner.risk["step"] in {"搬运至同色盘", "移出盘面"}
    assert planner._routes["搬运至同色盘"]


@require_mujoco
def test_payload_clearance_checked_even_when_fingers_clear(cfg, scene):
    # Finger tips pass above the low stand but the held object extends below the TCP.
    cfg["table"]["obstacles"] = [[125, -8, 5, 156, 8, 63]]
    planner = _planner(cfg)
    planner.set_scene(scene)
    source, goal = [145, 115, 80], [135, -110, 80]
    empty = planner._ik(np.array(source), math.pi / 2, 2048, 1550, 0)
    planner.segment(empty, goal, 1550)
    loaded = planner._ik(np.array(source), math.pi / 2, 2048, 2500, 0)
    with pytest.raises(ValueError, match="夹持物"):
        planner.segment(loaded, goal, 2500)


@require_mujoco
def test_contact_allowed_only_for_vertical_pick_liftoff(cfg, scene):
    planner = _planner(cfg)
    planner.set_scene(scene)
    start = planner._ik(np.array([145, 115, 20]), math.pi / 2, 2048, 2250, 0)
    with pytest.raises(ValueError, match="净距不足"):
        planner.segment(start, [155, 115, 80], 2500)
    lift = planner.segment(start, [145, 115, 80], 2500, vertical=True)
    assert lift[0] == start and all(q[5] == 2500 for q in lift[1:])
