"""L-shaped plate metrology using synthetic images only."""

from copy import deepcopy

import cv2
import numpy as np
import pytest

from studio.backend import color_vision, table_release, table_vision
from studio.backend.color_task import check_scene
from studio.backend.table_config import template, validate_open
from studio.backend.table_sim import PAINT, TableSimulation

pytestmark = pytest.mark.base


@pytest.mark.parametrize("scenario", ["normal", "shift"])
@pytest.mark.parametrize("color", PAINT)
def test_corner_rectified_view_preserves_measurements(scenario, color):
    cfg = template("corner")
    previous = deepcopy(cfg)
    sim = TableSimulation(cfg, color, scenario)
    raw = sim.render_front()
    view, rt, pose, lighting = table_vision.prepare_front(raw, cfg)
    assert cfg == previous
    assert pose["ids"] == list(range(1, 10))
    assert pose["preview"]["origin"] == pytest.approx([111.76, 48])
    assert pose["preview"]["scale"] == pytest.approx(0.8)
    assert set(pose["errors_mm"]) == {"7", "8", "9"}
    assert pose["max_error_mm"] <= 3
    assert all(check["ok"] for check in lighting.values())
    assert table_vision.lighting_check(raw, cfg["table"], "front_pick")["ok"]
    scene = color_vision.scan(view, rt, color)
    check_scene(scene)
    assert scene["stone"]["xy"] == pytest.approx([183.6, -129.3], abs=1.8)
    assert scene["tray"]["xy"] == pytest.approx([13.6, -179.3], abs=1.8)
    assert scene["stone"]["uv"] == pytest.approx([323.3 * 0.8, 189.3 * 0.8], abs=1.5)
    assert scene["tray"]["uv"] == pytest.approx([153.3 * 0.8, 239.3 * 0.8], abs=1.5)
    assert not sim.writes


def test_resize_with_remote_tag_keeps_preview_registered(monkeypatch):
    cfg = template("corner")
    table = cfg["table"]
    table["board_bounds"] = [-139.7, -660, 820.3, 60]  # 960 x 720
    table["corner"].update(width_mm=180, depth_mm=125, surface_z_mm=3)
    table["marker_xy"][3] = [840 - 139.7, 60 - 445]
    # Surveyed tag corners, not the rough marker centres, define the map.
    table["marker_corners"] = table_vision._marks(table).tolist()
    table["marker_xy"][3][0] -= 120
    validate_open(cfg)
    sim = TableSimulation(cfg, scenario="shift")
    view, rt, pose, _ = table_vision.prepare_front(sim.render_front(), cfg)
    assert pose["ids"] == list(range(1, 10))
    assert pose["preview"]["scale"] < 0.8
    papers = table_vision._paper(table_vision._marks(table))
    assert color_vision._in_frame(table_vision.preview_xy(table, papers))
    scene = color_vision.scan(view, rt, "green")
    check_scene(scene)
    assert scene["stone"]["xy"] == pytest.approx(sim.pick, abs=2)
    assert scene["tray"]["xy"] == pytest.approx(sim.tray, abs=2)
    assert scene["tray"]["uv"] == pytest.approx(table_vision.preview_xy(table, sim.tray), abs=1.5)
    # Independent tool and tray witnesses report in TCP millimetres. Their
    # external reticles must use the same projection as the detected tray.
    table["release"]["external"] = {"tool_id": 10, "tray_id": 11}
    monkeypatch.setattr(table_release, "_witness", lambda *args: (sim.tray + [1, 0], sim.tray))
    alignment = table_release.measure_release(sim.render_wrist(), cfg, scene, 0, "hover")
    assert alignment["tray_uv"] == pytest.approx(scene["tray"]["uv"], abs=1.5)
    assert alignment["delta"] == pytest.approx([-1, 0])
    assert alignment["stone_uv"][0] - alignment["tray_uv"][0] == pytest.approx(pose["preview"]["scale"])


@pytest.mark.parametrize("x,y", [(195, 46), (215, 29), (380, 99)])
def test_corner_rejects_white_border_crossing_notch_edge_or_search_area(x, y):
    table = template("corner")["table"]
    # Black border fits, but the extra 8 mm per side do not.
    table["marker_xy"][0] = [x - 139.7, 60 - y]
    with pytest.raises(ValueError, match="缺口|底板|遮挡"):
        table_vision.validate_vision(table)


def test_search_pad_cannot_enter_cutout_even_when_plate_centres_fit():
    table = template("corner")["table"]
    table["corner"]["depth_mm"] = 140  # plate centres start at 189.3; full search starts at 136.3
    with pytest.raises(ValueError, match="完整搜索区域.*缺口"):
        table_vision.validate_vision(table)


def test_corner_obscured_localisers_and_three_pairs():
    cfg = template("corner")
    sim = TableSimulation(cfg)
    # Blank the arm-side 01 and 02 and the default objects; paint three surveyed pairs.
    sim.grasped = True
    frame = sim.render_front()
    frame[54:115, 235:372] = 115
    frame[187:276, 174:265] = 115

    def disk(xy, z, radius, color):
        scale = 465 / (600 - z)
        uv = [320, 240] + (np.asarray(xy) - [280, 250]) * scale
        cv2.circle(frame, tuple(np.rint(uv).astype(int)), round(radius * scale), color, -1)

    pairs = [
        ("green", (294.3, 154.3), (103.3, 194.3)),
        ("red", (353.3, 154.3), (203.3, 194.3)),
        ("blue", (323.3, 219.3), (153.3, 284.3)),
    ]
    for name, stone, plate in pairs:
        disk(stone, 18, 9, PAINT[name])
        disk(plate, 12, 45, PAINT[name])
        disk(plate, 12, 35, (100, 100, 100))
    view, rt, pose, _ = table_vision.prepare_front(frame, cfg)
    assert pose["fit_ids"] == [3, 4, 5, 6]
    for name, stone, plate in pairs:
        scene = color_vision.scan(view, rt, name)
        check_scene(scene)
        assert len(scene["items"]) == 6
        for kind, (x, y) in [("stone", stone), ("tray", plate)]:
            assert scene[kind]["xy"] == pytest.approx([x - 139.7, 60 - y], abs=1.8)


@pytest.mark.parametrize("scenario", ["normal", "shift", "occluded", "dark"])
def test_corner_dual_camera_trial(scenario):
    trial = TableSimulation(template("corner"), scenario=scenario)
    result = trial.run()
    if scenario in ("occluded", "dark"):
        assert result["phase"] == "error"
        assert trial.writes == trial.release_count == 0
    else:
        assert result["phase"] == "completed", result["message"]
        assert result["corrections"] and result["drop_corrections"]
        assert trial.release_count == 1
        assert result["simulation"]["release_error_mm"] < 2
