"""R2 print registration, camera geometry and solid clearances, with no device I/O."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from studio.backend import r1_tray, table_vision
from studio.backend.bus_manager import default_urdf_calibration, v1_joint_limits
from studio.backend.color_planner import ColorPlanner
from studio.backend.color_task import check_scene, preflight
from studio.backend.color_vision import DROP_RADIUS_MM
from studio.backend.photo_planner import mj
from studio.backend.table_config import OpenTable, fixed_template, template, validate_open
from studio.backend.table_geometry import TableWorld, on_board, validate_table_geometry
from studio.backend.table_sim import TableSimulation

pytestmark = pytest.mark.base

_DROPS = [(235, 290), (135, 220), (135, 345)]


def _xy(u: float, v: float) -> list[float]:
    """Apply the two mounting datums, independent of the configuration generator."""
    return [round(u - 219.7, 3), 60 - v]


def test_r2_draft_preserves_standoff_and_is_separate_from_r1():
    cfg = fixed_template("r2")
    assert cfg == template("r2")
    table = cfg["table"]
    OpenTable.model_validate(table)
    validate_open(cfg)
    assert table["board_model"] == "u_r2" and not table["surveyed"]
    assert table["board_bounds"] == _xy(0, 550) + _xy(630, 0)
    assert table["corner"] == {"width_mm": 248, "depth_mm": 120, "surface_z_mm": 1}
    assert table["pick_bounds"] == _xy(320, 245) + _xy(460, 110)
    assert table["place_bounds"] == _xy(132, 348) + _xy(238, 217)
    assert table["destinations"] == [
        {"id": index, "xy": _xy(*point), "color": color}
        for index, (point, color) in enumerate(zip(_DROPS, ("green", "red", "brown"), strict=True), 1)
    ]
    assert table["fixed_drop"]["xy"] == _xy(235, 290)
    assert (cfg["pick_z"], cfg["place_z"], cfg["transit_z"], cfg["hover_mm"]) == (6, 16, 81, 40)
    old = template("r1")
    assert old["table"]["board_bounds"] == _xy(0, 600) + _xy(800, 0)
    assert old["table"]["fixed_drop"]["xy"] == _xy(266, 294)
    assert (old["pick_z"], old["place_z"], old["transit_z"], old["hover_mm"]) == (5, 15, 80, 40)
    table["destinations"][0]["color"], table["destinations"][2]["color"] = "brown", "green"
    validate_open(cfg)


@pytest.mark.parametrize(
    "field",
    [
        "missing",
        "board_model",
        "board_bounds",
        "pick_bounds",
        "place_bounds",
        "destinations",
        "corner",
        "marker_xy",
        "marker_size_mm",
        "marker_corners",
        "trial_markers",
    ],
)
def test_r2_rejects_cross_revision_and_edited_artwork(field):
    cfg = template("r2")
    table = cfg["table"]
    if field == "missing":
        del table["board_model"]
    elif field == "marker_corners":
        table[field] = table_vision._marks(table).tolist()
    elif field == "marker_xy":
        table[field][8][0] -= 1
    elif field == "marker_size_mm":
        table[field] = 48
    elif field == "trial_markers":
        table[field] = True
    else:
        table[field] = template("r1")["table"][field]
    with pytest.raises(ValueError, match="R[12]"):
        validate_open(cfg)


def test_r2_cut_edges_and_both_reliefs_are_excluded():
    cfg = template("r2")
    table = cfg["table"]
    assert on_board(table, np.array([_xy(0, 0), _xy(79, 120)]))
    assert on_board(table, np.array([_xy(248, 0), _xy(630, 550)]))
    for u, v in [(79.5, 30), (164, 60), (81.5, 122.4), (245.5, 122.4), (630.1, 10), (100, 550.1)]:
        assert not on_board(table, np.array([_xy(u, v)]))
    assert on_board(table, np.array([_xy(0, 122.5), _xy(630, 550)]))
    table["corner"]["surface_z_mm"] = 0
    with pytest.raises(ValueError, match="R2"):
        validate_table_geometry(table, cfg)


def test_r2_artwork_matches_tag_ids_orientations_quiet_zones_and_circle_centres():
    path = Path(__file__).parents[2] / "studio/frontend/src/assets/board-r2.png"
    gray = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert gray.shape == (550 * 3, 630 * 3)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    quads, ids, _ = detector.detectMarkers(gray)
    assert sorted(ids.ravel()) == list(range(1, 10))
    table = template("r2")["table"]
    marks = table_vision._marks(table)
    assert np.all(marks[:, :, 2] == 0)
    paper = table_vision._paper(marks, table)
    for idx, quad in zip(ids.ravel(), quads, strict=True):
        pixels = quad[0] + [[0, 0], [1, 0], [1, 1], [0, 1]]
        drawing = (marks[idx - 1, :, :2] - [-219.7, 60]) * [1, -1]
        np.testing.assert_allclose(pixels / 3, drawing, atol=1 / 3)
        np.testing.assert_allclose(np.ptp(drawing, axis=0), [46, 46], atol=0.001)
        np.testing.assert_allclose(np.ptp(paper[idx - 1], axis=0), [62, 62], atol=0.001)
    # Sample the ring between the four printed alignment ticks.
    radius = np.arange(40, 50, 0.2)
    for x, y in _DROPS:
        for angle in np.deg2rad([30, 120, 210, 300]):
            u = np.int32(3 * (x + radius * np.cos(angle)))
            v = np.int32(3 * (y + radius * np.sin(angle)))
            ink = radius[gray[v, u] < 200]
            assert ink.size and np.mean(ink) == pytest.approx(45.5, abs=1 / 3)


@pytest.mark.parametrize("wide", [False, True])
def test_r2_three_frame_pose_and_witnesses_use_print_plane(wide):
    cfg = template("r2")
    table = cfg["table"]
    if wide:
        table["camera"].update(cx=416, wide_left=True)
    sim = TableSimulation(cfg)
    frame = sim.render_front()
    sample = table_vision.sample_front(lambda: frame, table)
    board = table_vision.locate(sample, table)
    assert board["samples"]["used"] >= 3
    assert board["fit_ids"] == [1, 2, 3, 4, 5, 6]
    assert set(board["errors_mm"]) == {"7", "8", "9"}
    assert board["max_error_mm"] <= table["board_tol_mm"]
    assert board["camera_mm"][2] == pytest.approx(391, abs=0.6)
    # The raw camera sample must still fall on the new, shorter sheet.
    u, v, w, h = table["profiles"]["front_pick"]["gray_roi"]
    assert frame[v : v + h, u : u + w].mean() > 140


@pytest.mark.skipif(mj is None, reason="MuJoCo not installed")
def test_r2_mujoco_panels_supports_and_occupied_return_volumes():
    cfg = template("r2")
    cfg["table"].update(colored_trays=True, **r1_tray.CURVED_BOWL_PRESET)
    cfg["place_z"] = 35
    validate_open(cfg)
    world = TableWorld(default_urdf_calibration(), cfg, (23, 45, ()), 0, returning=True)

    def box(name):
        geom = world.model.geom(name)
        center = np.array([164, 60, 0]) + geom.pos * [1000, -1000, 1000]
        return np.concatenate((center - geom.size * 1000, center + geom.size * 1000))

    np.testing.assert_allclose(box("底板左定位翼"), [0, 0, -4, 79, 120, 1], atol=1e-6)
    np.testing.assert_allclose(box("固定座"), [80, 0, -4, 248, 120, 0], atol=1e-6)
    np.testing.assert_allclose(box("底板右侧"), [248, 0, -4, 630, 550, 1], atol=1e-6)
    np.testing.assert_allclose(box("底板左下侧"), [0, 120, -4, 248, 550, 1], atol=1e-6)
    assert box("table")[5] == pytest.approx(-4)
    np.testing.assert_allclose(box("取料区"), [295, 85, 1, 485, 270, 23], atol=1e-6)
    for i, (x, y) in enumerate(_DROPS, 1):
        floor = world.model.geom(f"实体盘 {i} 盘底")
        occupied = world.model.geom(f"落点 {i}")
        np.testing.assert_allclose(floor.pos * 1000, [x - 164, 60 - y, 2.5], atol=1e-6)
        assert (floor.pos[2] - floor.size[1]) * 1000 == pytest.approx(1)
        assert (occupied.pos[2] - occupied.size[1]) * 1000 == pytest.approx(4)


@pytest.mark.skipif(mj is None, reason="MuJoCo not installed")
@pytest.mark.parametrize("slot_index", [0, 1, 2])
def test_r2_three_example_stones_reach_each_printed_centre(slot_index):
    cfg = template("r2")
    table = cfg["table"]
    slot = table["destinations"][slot_index]
    table["fixed_drop"]["xy"] = slot["xy"]
    stones = [
        {"kind": "stone", "xy": _xy(u, v), "uv": [u, v], "radius_mm": table["stone_radius_mm"]}
        for u, v in [(350, 140), (430, 140), (390, 215)]
    ]
    for stone in stones:
        planner = ColorPlanner(default_urdf_calibration(), v1_joint_limits({}), None, cfg)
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
        preflight(planner, cfg, table["start_ticks"], scene, lambda: None)
        assert len(planner.world.shape[2]) == 2
        assert planner.min_mm >= 5
