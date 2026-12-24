"""Offline checks for a neutral card fixed to the surveyed work surface."""

from __future__ import annotations

from copy import deepcopy

import cv2
import numpy as np
import pytest

from studio.backend import color_vision, table_vision
from studio.backend.table_config import template
from studio.backend.table_sim import PAINT, TableSimulation
from tests.robots.test_nexarm_open_table import offline  # noqa: F401
from tests.robots.test_nexarm_table_vision import settings, view

pytestmark = pytest.mark.base


def _set_card(cfg: dict, rect: list) -> None:
    for name in ("front_pick", "front_place"):
        cfg["table"]["profiles"][name]["gray_board_mm"] = rect.copy()


@pytest.mark.parametrize("color", PAINT)
@pytest.mark.parametrize(("shift", "light"), [(0, 1.0), (16, 1.0), (16, 0.7)])
def test_board_sample_moves_with_the_camera_on_a_lighter_background(color, shift, light):
    cfg = settings()
    photo = view(cfg, shift, paint=PAINT[color])
    photo[np.all(photo == 100, axis=2)] = 145
    photo[128:142, 164 + shift : 178 + shift] = 100
    photo = np.uint8(photo * light)
    # Reproduce the failure of the previous pixel-only profile after a 16 pixel shift.
    if color == "white" and shift and light == 1:
        image, rt, _, report = table_vision.prepare_front(photo, cfg)
        assert report["front_pick"]["gray_bgr"] == [145] * 3
        assert color_vision.scan(image, rt, color)["reason"]
    _set_card(cfg, [132, 144, 20, 20])
    old = deepcopy(cfg)
    image, rt, _, reports = table_vision.prepare_front(photo, cfg)
    assert cfg == old
    scene = color_vision.scan(image, rt, color)
    assert not scene["reason"]
    for ctx, report in reports.items():
        assert report["ok"] and report["gray_bgr"] == [round(100 * light)] * 3
        actual = np.asarray(report["gray_quad_uv"]).mean(axis=0)
        assert actual == pytest.approx([171 + shift, 135], abs=1)
        check = table_vision.lighting_check(photo, cfg["table"], ctx)
        assert check["gray_quad_uv"] == report["gray_quad_uv"]


def test_measurement_uses_raw_distorted_pixels_and_preserves_the_reviewed_pose():
    cfg = settings()
    _set_card(cfg, [132, 144, 20, 20])
    cfg["table"]["camera"]["dist"] = [0.04, 0.01, 0.0, 0.001, 0.0]
    angle, shift = -1, 10
    frame = view(cfg, shift, angle, paint=PAINT["white"])
    frame[np.all(frame == 100, axis=2)] = 145
    # Independently project the actual grey patch using the fixture camera, not
    # the estimated pose returned by the vision system.
    c = np.array([100 - shift * 650 / 465, 0, 650])
    tilt = cv2.Rodrigues(np.array([0.02 * angle, -0.01 * angle, 0.05 * angle]))[0]
    rot = tilt @ np.diag([1.0, -1.0, -1.0])
    k = np.array([[465.0, 0, 320], [0, 465.0, 240], [0, 0, 1.0]])
    card = np.float64([[-118, 156, 0], [-98, 156, 0], [-98, 136, 0], [-118, 136, 0]])
    distortion = np.array(cfg["table"]["camera"]["dist"])
    uv = cv2.projectPoints(card, cv2.Rodrigues(rot)[0], -rot @ c, k, distortion)[0][:, 0]
    cv2.fillConvexPoly(frame, np.rint(uv).astype(np.int32), (100, 100, 100))
    image, rt, pose, report = table_vision.prepare_front(frame, cfg)
    assert report["front_pick"]["gray_bgr"] == [100] * 3
    assert not color_vision.scan(image, rt, "white")["reason"]
    with pytest.raises(ValueError, match="移动"):
        table_vision.prepare_front(view(cfg), cfg, pose)


@pytest.mark.parametrize("defect", ["missing", "shifted", "covered", "neutral", "glare"])
def test_absent_or_occluded_card_cannot_be_replaced_with_background_pixels(defect):
    cfg = template("corner")
    frame = TableSimulation(cfg).render_front()
    if defect == "missing":
        frame[260:325, 476:545] = 115
    elif defect == "shifted":
        frame[260:325, 476:545] = 115
        frame[265:321, 490:546] = 100
    elif defect == "neutral":
        frame[274:315, 489:528] = 145
    elif defect == "glare":
        frame[279:307, 498:523] = 255
    else:
        frame[272:318, 494:527] = PAINT["green"]
    report = table_vision.lighting_check(frame, cfg["table"], "front_pick")
    assert not report["ok"] and "灰块" in report["reason"]
    with pytest.raises(ValueError, match="灰块"):
        table_vision.prepare_front(frame, cfg)


@pytest.mark.parametrize(
    "rect",
    [
        [790, 170, 42, 42], [0, 0, 24, 24], [205, 40, 36, 48],
        [285, 153, 20, 20], [530, 240, -1, 12], [520, 315, True, 24],
    ],
)
def test_patch_shape_must_fit_material_and_avoid_markers_and_search_regions(rect):
    cfg = template("corner")
    _set_card(cfg, rect)
    with pytest.raises(ValueError, match="灰块"):
        table_vision.validate_vision(cfg["table"])


def test_no_pixel_fallback_on_missing_pose_out_of_frame_or_tiny_projection():
    cfg = template("corner")
    raw = TableSimulation(cfg).render_front()
    missing = TableSimulation(cfg, scenario="occluded").render_front()
    with pytest.raises(ValueError, match="独立复核码"):
        table_vision.lighting_check(missing, cfg["table"], "front_pick")
    for rect, reason in (([720, 260, 42, 42], "画面"), ([520, 260, 8, 64], "太小")):
        _set_card(cfg, rect)
        with pytest.raises(ValueError, match=reason):
            table_vision.prepare_front(raw, cfg)


def test_two_front_profiles_can_select_independent_modes_but_wrist_cannot_use_board_coordinates():
    cfg = template("corner")
    profiles = cfg["table"]["profiles"]
    del profiles["front_place"]["gray_board_mm"]
    raw = TableSimulation(cfg).render_front()
    quality = table_vision.prepare_front(raw, cfg)[3]
    assert "gray_quad_uv" in quality["front_pick"]
    assert "gray_quad_uv" not in quality["front_place"]
    profiles["wrist_place"]["gray_board_mm"] = [489, 282, 72, 72]
    with pytest.raises(ValueError, match="全景摄像头"):
        table_vision.validate_vision(cfg["table"])


@pytest.mark.parametrize("layout", ["corner", "rect"])
def test_gateway_reports_the_current_card_per_view_without_saving(offline, layout):  # noqa: F811
    api, sort = offline
    cfg = api.get(f"template?layout={layout}").json()
    if layout == "corner":
        cfg["table"]["board_bounds"][2] += 20
        cfg["table"]["corner"]["surface_z_mm"] = 4
        pick, place = [489, 282, 72, 72], [500, 158, 45, 45]
    else:
        pick, place = [132, 144, 20, 20], [130, 240, 30, 30]
    cfg["table"]["profiles"]["front_pick"]["gray_board_mm"] = pick
    cfg["table"]["profiles"]["front_place"]["gray_board_mm"] = place
    req = {"simulate": True, "config": cfg}
    response = api.post("board/check", json=req)
    assert response.status_code == 200, response.text[:180]
    reports = response.json()["quality"]
    assert reports["front_pick"]["gray_quad_uv"] != reports["front_place"]["gray_quad_uv"]
    for name in ("front_pick", "front_place"):
        report = api.post("lighting/check", json={**req, "context": name}).json()["quality"]
        assert report["ok"] and report["gray_quad_uv"] == reports[name]["gray_quad_uv"]
    assert not sort.path.exists()
