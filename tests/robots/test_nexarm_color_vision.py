"""Synthetic two-camera fixtures. No serial devices, image files, or camera opens."""

from __future__ import annotations

from copy import deepcopy

import cv2
import numpy as np
import pytest

from studio.backend import color_vision as vision

BGR = {
    "green": (62, 167, 38),
    "red": (34, 32, 194),
    "blue": (205, 58, 19),
    "yellow": (13, 194, 235),
    "white": (238, 238, 238),
}


def fixture_config() -> dict:
    def area(top, bottom):
        pts = ((20, top), (620, top), (620, bottom), (20, bottom), (320, (top + bottom) // 2))
        return [[u, v, 450 - 0.75 * v, (u - 320) * 0.75] for u, v in pts]

    return {
        "pick": area(20, 280),
        "place": area(290, 460),
        "wrist": {
            "center": [320, 240],
            "matrix": [[0.2, 0], [0, -0.2]],
            "yaw_deg": 0,
            "hold_box": [254, 174, 132, 132],
        },
    }


def scene(stone=(380, 150), tray=(340, 375), color="green") -> np.ndarray:
    frame = np.full((480, 640, 3), 76, dtype=np.uint8)
    others = [name for name in ("blue", "yellow", "red") if name != color]
    for x, other in zip((118, 510), others, strict=False):
        cv2.circle(frame, (x, 92), 12, BGR[other], -1)
        cv2.circle(frame, (x, 375), 60, BGR[other], -1)
    if stone is not None:
        cv2.circle(frame, stone, 12, BGR[color], -1)
    if tray is not None:
        cv2.circle(frame, tray, 60, BGR[color], -1)
    return frame


def wrist_frame(uv=(320, 240), color="green") -> np.ndarray:
    frame = np.full((480, 640, 3), 76, dtype=np.uint8)
    if uv is not None:
        cv2.circle(frame, uv, 32, BGR[color], -1)
    return frame


@pytest.mark.parametrize("color", BGR)
def test_three_random_positions_and_two_planes(color):
    cfg = fixture_config()
    for row in cfg["place"]:
        row[2] += 23.5
        row[3] -= 11
    vision.validate(cfg)
    rng = np.random.default_rng(19)
    for _ in range(4):
        u, v = rng.integers([210, 58], [426, 244]).tolist()
        a, b = rng.integers([260, 357], [378, 395]).tolist()
        frame = scene(stone=(u, v), tray=(a, b), color=color)
        before = frame.copy()
        found = vision.scan(frame, cfg, color)
        assert not found["reason"] and len(found["items"]) == 6
        assert found["stone"]["color"] == found["tray"]["color"] == color
        assert found["stone"]["xy"] == pytest.approx([450 - v * 0.75, (u - 320) * 0.75], abs=0.1)
        assert found["tray"]["xy"] == pytest.approx([450 - b * 0.75 + 23.5, (a - 320) * 0.75 - 11], abs=0.1)
        assert found["stone"]["uv"] == pytest.approx([u, v], abs=0.1)
        assert found["tray"]["uv"] == pytest.approx([a, b], abs=0.1)
        assert found["stone"]["radius_mm"] == pytest.approx(9, abs=0.1)
        assert 30 < found["tray"]["radius_mm"] < 36
        assert np.array_equal(before, frame)


def test_projective_mapping_uses_metric_center_and_independent_checkpoint():
    cfg = fixture_config()
    # Manufacture a strongly oblique image and compute the known physical center independently.
    transform = np.array([[0.2, -0.8, 433], [0.65, 0, -142], [0.00045, 0.001, 1]])
    rect = np.float32([[40, 20], [575, 40], [620, 240], [20, 280], [312, 120]])
    world = cv2.perspectiveTransform(rect[None], transform)[0]
    cfg["pick"] = np.hstack((rect, world)).tolist()
    vision.validate(cfg)
    frame = scene(stone=None)
    theta = np.linspace(0, 2 * np.pi, 60)
    vertices = world[4] + 8 * np.column_stack((np.sin(theta), np.cos(theta)))
    contour = cv2.perspectiveTransform(vertices[None], np.linalg.inv(transform))[0]
    cv2.fillConvexPoly(frame, np.rint(contour).astype(np.int32), BGR["green"])
    result = vision.scan(frame, cfg, "green")
    assert result["stone"]["xy"] == pytest.approx(world[4], abs=0.25)
    cfg["pick"][4][3] += 3.5
    vision.validate(cfg)
    assert vision.scan(frame, cfg, "green")["stone"]["xy"] == result["stone"]["xy"]
    cfg["pick"][4][3] += 3
    with pytest.raises(ValueError, match="第五点复核"):
        vision.validate(cfg)


@pytest.mark.parametrize(("plane", "limit"), [("pick", 6), ("place", 3)])
def test_independent_check_limits_apply_to_validation_and_scan(plane, limit):
    cfg = fixture_config()
    cfg[plane][4][2] += limit
    vision.validate(cfg)
    assert not vision.scan(scene(), cfg, "green")["reason"]
    cfg[plane][4][2] += 0.01
    for check in (vision.validate, lambda data: vision.scan(scene(), data, "green")):
        with pytest.raises(ValueError, match=f"超过 {limit} mm"):
            check(cfg)


def test_measured_pick_checkpoint_is_not_used_to_fit_the_plane():
    # 640 x 480 camera, upper edge at X=137 mm. The last row is a held-out measurement.
    pick = [
        [348.16, 99.27, 347, 48],
        [445.90, 134.91, 349, -170],
        [404.94, 181.45, 190, -165],
        [305.50, 133.81, 192, 40],
        [379.09, 133.58, 280, -65],
    ]
    cfg = dict(fixture_config(), pick=pick)
    vision.validate(cfg)
    _, transform, error = vision.check_plane(pick, "pick")
    assert error == pytest.approx(5.248, abs=0.001)
    check = cv2.perspectiveTransform(np.float32([[pick[-1][:2]]]), transform)
    assert check[0, 0] == pytest.approx([276.82, -69.17], abs=0.01)
    with pytest.raises(ValueError, match="盘子区.*超过 3 mm"):
        vision.check_plane(pick, "place")


@pytest.mark.parametrize("kind", ["stone", "tray"])
def test_duplicate_color_never_chooses_nearest_or_largest(kind):
    frame = scene(tray=(280, 375))
    if kind == "stone":
        cv2.circle(frame, (241, 83), 15, BGR["green"], -1)
    else:
        cv2.circle(frame, (402, 375), 40, BGR["green"], -1)
    result = vision.scan(frame, fixture_config(), "green")
    assert result[kind] is None and "多个同色" in result["reason"]
    assert len([i for i in result["items"] if i["kind"] == kind and i["color"] == "green"]) == 2


def test_missing_stone_does_not_hide_new_tray_location():
    found = vision.scan(scene(stone=None, tray=(264, 360)), fixture_config(), "green")
    assert found["reason"] and found["stone"] is None
    assert found["tray"]["uv"] == pytest.approx([264, 360])
    no_tray = vision.scan(scene(tray=None), fixture_config(), "green")
    assert no_tray["tray"] is None and no_tray["stone"] and no_tray["reason"]


def test_second_clipped_stone_rejects_the_other_candidate():
    frame = scene()
    cv2.circle(frame, (23, 42), 15, BGR["green"], -1)
    result = vision.scan(frame, fixture_config(), "green")
    assert result["stone"] is None and "贴边" in result["reason"]


def test_outlined_tray_uses_inner_space_and_stone_cannot_be_a_ring():
    frame = scene(stone=None, tray=None)
    cv2.circle(frame, (360, 120), 18, BGR["green"], 6)
    cv2.circle(frame, (280, 367), 51, BGR["green"], 16)
    result = vision.scan(frame, fixture_config(), "green")
    assert result["stone"] is None and result["reason"]
    assert 23 < result["tray"]["radius_mm"] < 33
    assert result["tray"]["uv"] == pytest.approx([280, 367], abs=0.25)


def test_spatial_noise_elongated_and_blurred_targets_are_not_confirmed():
    cfg = fixture_config()
    noisy = scene()
    noisy[::8, ::8] = BGR["green"]
    assert not vision.scan(noisy, cfg, "green")["reason"]
    narrow = scene(stone=None)
    cv2.rectangle(narrow, (132, 187), (207, 194), BGR["green"], -1)
    assert vision.scan(narrow, cfg, "green")["stone"] is None
    blurred = cv2.GaussianBlur(scene(), (0, 0), 7.0)
    result = vision.scan(blurred, cfg, "green")
    assert not result["stone"] and not result["tray"]
    with pytest.raises(ValueError):
        vision.correction(cv2.GaussianBlur(wrist_frame(), (0, 0), 7.0), cfg, "green", 0)


def test_lightbox_floor_is_not_a_white_target():
    frame = scene()
    frame[np.all(frame == 76, axis=2)] = [222, 228, 223]
    valid = vision.scan(frame, fixture_config(), "green")
    assert not valid["reason"] and len(valid["items"]) == 6
    white = vision.scan(frame, fixture_config(), "white")
    assert white["stone"] is None and white["tray"] is None
    assert not vision.holding(frame, fixture_config(), "white")


@pytest.mark.parametrize("color", BGR)
def test_mjpeg_subsampling_preserves_identifiable_targets(color):
    raw = scene(color=color)
    ok, compressed = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 60])
    assert ok
    decoded = cv2.imdecode(compressed, cv2.IMREAD_COLOR)
    found = vision.scan(decoded, fixture_config(), color)
    assert not found["reason"]
    assert found["stone"]["uv"] == pytest.approx([380, 150], abs=1.4)
    assert found["tray"]["uv"] == pytest.approx([340, 375], abs=1.4)


def test_red_bands_span_hue_wraparound():
    frame = scene(color="red")
    red = cv2.cvtColor(np.uint8([[[178, 243, 225]]]), cv2.COLOR_HSV2BGR)[0, 0]
    frame[np.all(frame == BGR["red"], axis=2)] = red
    assert not vision.scan(frame, fixture_config(), "red")["reason"]


def test_wrist_coordinates_rotate_with_base_relative_to_calibrated_angle():
    cfg = fixture_config()
    cfg["wrist"]["yaw_deg"] = -42.0
    cfg["wrist"]["matrix"] = [[0.1, -0.2], [-0.2, 0.0]]
    frame = wrist_frame((340, 230))
    result = vision.correction(frame, cfg, "green", -42.0)
    assert result["uv"] == [340, 230]
    assert result["delta"] == pytest.approx([4, -4])
    assert vision.correction(frame, cfg, "green", 48)["delta"] == pytest.approx([-4, -4])
    assert vision.correction(frame, cfg, "green", -132)["delta"] == pytest.approx([4, 4])
    assert vision.correction(wrist_frame(), cfg, "green", 0)["delta"] == [0, 0]


@pytest.mark.parametrize("color", BGR)
def test_hold_is_local_and_ignores_wrong_colors_and_background(color):
    cfg = fixture_config()
    assert vision.holding(wrist_frame((320, 240), color), cfg, color)
    assert not vision.holding(wrist_frame((320, 185), color), cfg, color)
    assert not vision.holding(wrist_frame((470, 185), color), cfg, color)
    assert not vision.holding(wrist_frame(None), cfg, color)
    assert not vision.holding(np.full((480, 640, 3), BGR[color], dtype=np.uint8), cfg, color)
    assert not vision.holding(wrist_frame(color="blue" if color != "blue" else "red"), cfg, color)


def test_wrist_ambiguity_and_loss():
    cfg = fixture_config()
    frame = wrist_frame((291, 240))
    cv2.circle(frame, (351, 240), 21, BGR["green"], -1)
    with pytest.raises(ValueError, match="唯一"):
        vision.correction(frame, cfg, "green", 0)
    assert not vision.holding(frame, cfg, "green")
    for missing in (wrist_frame(None), wrist_frame((2, 60)), wrist_frame(color="red")):
        with pytest.raises(ValueError):
            vision.correction(missing, cfg, "green", 0)


def test_input_guards():
    cfg = fixture_config()
    with pytest.raises(ValueError):
        vision.scan(scene(), cfg, "other")
    for frame in (None, scene().astype(np.float32), scene()[:, :320], scene()[:, :, 0]):
        with pytest.raises(ValueError, match="640"):
            vision.scan(frame, cfg, "green")
        with pytest.raises(ValueError, match="640"):
            vision.correction(frame, cfg, "green", 0)
        assert not vision.holding(frame, cfg, "green")


@pytest.mark.parametrize(
    "case",
    [
        "incomplete",
        "collinear",
        "crossed",
        "extrapolated",
        "overlap",
        "high_scale",
        "nan",
        "duplicate",
        "negative_uv",
        "bool",
        "degenerate",
        "hold_outside",
        "full_hold",
        "center_outside",
        "bad_reference",
    ],
)
def test_invalid_surveys_are_rejected(case):
    cfg = fixture_config()
    if case == "incomplete":
        cfg["pick"].pop()
    if case == "collinear":
        for point in cfg["pick"]:
            point[3] = 0
    if case == "crossed":
        cfg["pick"][1], cfg["pick"][2] = cfg["pick"][2], cfg["pick"][1]
    if case == "extrapolated":
        cfg["pick"][4][0] = 633
    if case == "overlap":
        cfg["pick"] = deepcopy(cfg["place"])
    if case == "high_scale":
        for point in cfg["place"]:
            point[2] *= 13
    if case == "nan":
        cfg["place"][1][0] = float("nan")
    if case == "duplicate":
        cfg["place"][4] = cfg["place"][0]
    if case == "negative_uv":
        cfg["pick"][0][1] = -4
    if case == "bool":
        cfg["place"][0][0] = True
    if case == "degenerate":
        cfg["wrist"]["matrix"] = [[-0.3, 0], [0.5, 0]]
    if case == "hold_outside":
        cfg["wrist"]["hold_box"] = [500, 310, 220, 100]
    if case == "full_hold":
        cfg["wrist"]["hold_box"] = [0, 0, 640, 480]
    if case == "center_outside":
        cfg["wrist"]["center"] = [640, 430]
    if case == "bad_reference":
        cfg["wrist"]["yaw_deg"] = float("inf")
    with pytest.raises(ValueError):
        vision.validate(cfg)


def test_same_color_stone_on_white_tray_with_green_rim_is_not_a_second_plate():
    cfg = fixture_config()
    frame = scene(stone=None, tray=None)
    cv2.circle(frame, (340, 375), 55, BGR["green"], -1)
    cv2.circle(frame, (340, 375), 48, BGR["white"], -1)
    before = vision.scan(frame, cfg, "green")
    assert before["tray"] is not None
    assert vision.scan(frame, cfg, "white")["tray"] is None
    cv2.circle(frame, (353, 365), 13, BGR["green"], -1)
    after = vision.scan(frame, cfg, "green")
    assert after["tray"] == before["tray"]
    assert not after["stone"] and "盘子区" not in after["reason"]
    assert vision.scan(frame, cfg, "white")["tray"] is None


@pytest.mark.parametrize("color", BGR)
def test_lift_verification_checks_the_original_footprint_with_independent_color_and_contrast(color):
    cfg = fixture_config()
    original = scene(color=color)
    target = vision.scan(original, cfg, color)["stone"]
    assert not vision.source_empty(original, cfg, color, target)
    lifted = scene(stone=None, color=color)
    assert vision.source_empty(lifted, cfg, color, target)
    assert not vision.source_empty(np.zeros_like(original), cfg, color, target)
    assert not vision.source_empty(lifted, cfg, color, dict(target, color="other"))
    assert not vision.source_empty(lifted, cfg, color, dict(target, xy=[0, 0]))
    other = "blue" if color != "blue" else "yellow"
    cv2.circle(lifted, (380, 150), 10, BGR[other], -1)
    assert not vision.source_empty(lifted, cfg, color, target)
