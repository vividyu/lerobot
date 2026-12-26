"""Synthetic fixed board and wrist exposures. No camera, gateway, or motor connections."""

from __future__ import annotations

import json
import math
import threading
import time
from copy import deepcopy

import cv2
import numpy as np
import pytest

from studio.backend import color_vision, table_vision as vision
from studio.backend.table_config import fixed_template
from studio.backend.table_sim import TableSimulation

pytestmark = pytest.mark.base


@pytest.mark.parametrize("x", [182, 187, 192, 197, 202, 207])
def test_fixed_pick_preserves_small_jade_edges_and_rejects_defocus(x: int) -> None:
    cfg = fixed_template()
    sim = TableSimulation(cfg)
    sim.pick[:] = [x, -138]
    raw = sim.render_front()
    # The pale jade has limited contrast even with all nine tags in focus.
    for sigma in (1.2, 2.0):
        photo = cv2.GaussianBlur(raw, (0, 0), sigma)
        before = photo.copy()
        image, runtime, _, _ = vision.prepare_front(photo, cfg)
        np.testing.assert_array_equal(photo, before)
        scene = color_vision.scan(image, runtime, "green")
        if sigma == 1.2:
            assert not scene["reason"]
            assert scene["stone"]["xy"] == pytest.approx(sim.pick, abs=1)
        else:
            assert not scene["stone"] and "轮廓不清晰" in scene["reason"]


def test_direct_tile_samples_distorted_sensor_pixels_and_excludes_tag_paper() -> None:
    table = fixed_template()["table"]
    camera, _ = vision._camera(table)
    distortion = np.array([0.12, -0.03, 0.003, -0.002, 0.01])
    pose = {"rvec": [3.08, 0.09, -0.02], "tvec": [-115, -30, 330]}
    _, points, z = vision._zones(table)[0]
    mapping = vision._view(table)
    # Each source pixel encodes its own location. Compare against an independent
    # 3-D projection including camera tilt, distortion and the stone's height.
    raw = np.indices((480, 640), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    area, tile = vision._zone_view(raw, pose, camera, points, z, mapping, distortion=distortion)
    rows, cols = area
    uv = np.array([[8, 10], [60, 75], [94, 96]])
    xy = vision._project(uv + [cols.start, rows.start], np.linalg.inv(mapping))
    xyz = np.column_stack((xy, np.full(len(xy), z)))
    expected = cv2.projectPoints(
        xyz, np.array(pose["rvec"]), np.array(pose["tvec"], float), camera, distortion
    )[0][:, 0]
    np.testing.assert_allclose(tile[uv[:, 1], uv[:, 0]], expected, atol=0.1)

    # A white tag border must not turn into a stone on the raised pick plane.
    paper = np.array([[[169, -118], [191, -118], [191, -140], [169, -140]]], dtype=float)
    _, masked = vision._zone_view(
        np.full((480, 640, 3), 220, np.uint8), pose, camera, points, z, mapping,
        distortion=distortion, paper=paper,
    )
    assert np.all(masked[masked.shape[0] // 2, masked.shape[1] // 2] == 100)
    assert np.all(masked[3, 3] == 220)


def settings() -> dict:
    return {
        "table": {
            **vision.default_vision(),
            "board_bounds": [-250, -300, 450, 300],
            "pick_bounds": [75, 60, 215, 170],
            "place_bounds": [65, -160, 205, -60],
            "stone_radius_mm": 9,
            "tray_radius_mm": 45,
            "stone_height_mm": 18,
            "rim_height_mm": 12,
        }
    }


def view(
    config: dict,
    shift: float = 0,
    angle: float = 0,
    missing: tuple = (),
    wrong: int = 0,
    lifted: bool = False,
    paint: tuple = (62, 167, 38),
) -> np.ndarray:
    # Manufacture the photograph independently with the true camera intrinsics,
    # including a height-dependent shift and radial lens distortion.
    c = np.array([100 - shift * 650 / 465, 0, 650])
    tilt = cv2.Rodrigues(np.array([0.02 * angle, -0.01 * angle, 0.05 * angle]))[0]
    rot = tilt @ np.diag([1.0, -1.0, -1.0])
    rv = cv2.Rodrigues(rot)[0]
    k = np.array([[465.0, 0, 320], [0, 465.0, 240], [0, 0, 1.0]])
    dist = np.array(config["table"]["camera"]["dist"], dtype=float)

    def project(points):
        return cv2.projectPoints(np.array(points, float), rv, -rot @ c, k, dist)[0].reshape(-1, 2)

    photo = np.full((480, 640, 3), 100, np.uint8)
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

    def stamp(i: int, x: float, y: float):
        corners = project([(x + dx, y + dy, 0.0) for dx, dy in [(-32, 32), (32, 32), (32, -32), (-32, -32)]])
        tag = np.pad(aruco.generateImageMarker(dictionary, i, 240), 40, constant_values=255)
        h = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [319, 0], [319, 319], [0, 319]]), corners.astype("f")
        )
        cv2.warpPerspective(
            cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR), h, (640, 480), dst=photo, borderMode=cv2.BORDER_TRANSPARENT
        )

    for i, (x, y) in enumerate(vision.default_vision()["marker_xy"], 1):
        if i not in missing:
            stamp(i, x + (8 if i == wrong else 0), y)
    if wrong == -1:
        stamp(1, -45, 75)

    def disk(x, y, z, radius, color):
        theta = np.linspace(0, math.tau, 120, endpoint=False)
        points = project([(x + radius * math.cos(a), y + radius * math.sin(a), z) for a in theta])
        cv2.fillConvexPoly(photo, np.rint(points).astype(np.int32), color)

    if not lifted:
        disk(198, 146, 18, 9, paint)
    disk(135, -130, 12, 45, paint)
    disk(135, -130, 12, 36, (110, 110, 110))
    return photo


@pytest.mark.parametrize(("shift", "angle"), [(0, 0), (8, 0), (16, 0), (28, 0), (0, 1), (10, -1)])
def test_each_detection_uses_measured_stone_and_tray_z(shift, angle):
    cfg = settings()
    if angle:
        cfg["table"]["camera"]["dist"] = [0.04, 0.01, 0.0, 0.001, 0.0]
    frame = view(cfg, shift, angle)
    before = deepcopy(cfg)
    rendered, runtime, board, quality = vision.prepare_front(frame, cfg)
    assert board["fit_ids"] == [1, 2, 3, 4, 5, 6]
    assert set(board["errors_mm"]) == {"7", "8", "9"}
    assert board["max_error_mm"] <= 3
    assert all(q["ok"] for q in quality.values())
    assert cfg == before
    json.dumps((runtime, board, quality), allow_nan=False)
    scene = color_vision.scan(rendered, runtime, "green")
    assert not scene["reason"]
    assert scene["stone"]["xy"] == pytest.approx([198, 146], abs=1.8)
    assert scene["tray"]["xy"] == pytest.approx([135, -130], abs=1.8)
    lifted, new_cfg, _, _ = vision.prepare_front(view(cfg, shift, angle, lifted=True), cfg, board)
    assert color_vision.source_empty(lifted, new_cfg, "green", scene["stone"])


def test_partial_board_wrong_id_duplicate_and_unreviewed_drift():
    cfg = settings()
    tbl = cfg["table"]
    anchor = vision.locate(view(cfg), tbl)
    assert vision.locate(view(cfg, missing=(2, 5)), tbl, anchor)["fit_ids"] == [1, 3, 4, 6]
    with pytest.raises(ValueError, match="上下左右"):
        vision.locate(view(cfg, missing=(1, 6)), tbl)
    with pytest.raises(ValueError, match="缺少独立"):
        vision.locate(view(cfg, missing=(9,)), tbl)
    with pytest.raises(ValueError, match="重复"):
        vision.locate(view(cfg, wrong=-1), tbl)
    for mark in [1, 7, 8, 9]:
        with pytest.raises(ValueError):
            vision.locate(view(cfg, wrong=mark), tbl)
    with pytest.raises(ValueError, match="移动"):
        vision.prepare_front(view(cfg, 8), cfg, anchor)
    zoom = cv2.warpAffine(view(cfg), cv2.getRotationMatrix2D((320, 240), 0, 1.05), (640, 480))
    with pytest.raises(ValueError, match="移动"):
        vision.locate(zoom, tbl, anchor)
    with pytest.raises(ValueError, match="独立"):
        vision.locate(cv2.flip(view(cfg), 1), tbl)


def test_surveyed_corners_override_nominal_centres_but_must_be_on_board_in_order():
    cfg = settings()
    tbl = cfg["table"]
    marks = [
        [[x + dx, y + dy, 0] for dx, dy in [(-24, 24), (24, 24), (24, -24), (-24, -24)]]
        for x, y in tbl["marker_xy"]
    ]
    tbl["marker_xy"][0][0] += 12
    frame = view(cfg)
    with pytest.raises(ValueError):
        vision.locate(frame, tbl)
    tbl["marker_corners"] = marks
    assert vision.prepare_front(frame, cfg)[2]["max_error_mm"] < 3
    marks[1][1][2] = 1
    with pytest.raises(ValueError, match="共面"):
        vision.locate(frame, tbl)
    marks[1][1][2] = 0
    marks[1].reverse()
    with pytest.raises(ValueError, match="四角"):
        vision.locate(frame, tbl)


def test_chromatic_edges_do_not_look_blurred_when_luminance_matches_gray_board():
    cfg = settings()
    image = np.full((480, 640, 3), 100, np.uint8)
    cv2.circle(image, (320, 240), 45, (20, 51, 227), -1)
    luminance = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    assert np.ptp(luminance) < 2
    assert vision.prepare_wrist(image, cfg, "wrist_pick")[1]["ok"]


def test_glare_too_small_for_full_frame_meter_and_gray_block_on_pick_zone():
    cfg = settings()
    img = view(cfg)
    img[144:185, 306:345] = 255
    pick = vision.lighting_check(img, cfg["table"], "front_pick")
    assert not pick["ok"] and pick["frame_clip_pct"] < 7 < pick["zone_clip_pct"]
    assert vision.lighting_check(img, cfg["table"], "front_place")["ok"]
    with pytest.raises(ValueError, match="全景取料 · 过曝"):
        vision.prepare_front(img, cfg)
    cfg["table"]["profiles"]["front_place"]["gray_roi"] = [313, 162, 20, 20]
    with pytest.raises(ValueError, match="灰块与搜索区域重叠"):
        vision.prepare_front(view(cfg), cfg)


@pytest.mark.parametrize(
    ("key", "invalid"),
    [
        ("marker_size_mm", 0),
        ("board_tol_mm", float("nan")),
        ("drift_tol_mm", 4),
        ("marker_xy", [[0, 0]] * 9),
        ("camera", {}),
        ("profiles", {}),
        ("pick_bounds", [75, -60, 215, 100]),
        ("place_bounds", [65, -270, 205, -60]),
        ("camera_controls", {"wrist": {"exposure": float("inf")}}),
    ],
)
def test_invalid_vision_data_rejected(key, invalid):
    table = settings()["table"]
    table[key] = invalid
    with pytest.raises(ValueError):
        vision.validate_vision(table)


@pytest.mark.parametrize(
    ("name", "paint"),
    [
        ("red", (34, 32, 194)),
        ("green", (62, 167, 38)),
        ("blue", (205, 58, 19)),
        ("yellow", (13, 194, 235)),
        ("white", (233, 233, 233)),
    ],
)
def test_each_colour_under_dim_light_and_channel_cast(name, paint):
    cfg = settings()
    image = view(cfg, paint=paint)
    wrist = np.full_like(image, 100)
    cv2.circle(wrist, (320, 240), 45, paint, -1)
    for gain in (0.7, np.array([0.81, 0.88, 0.92])):
        photo = np.uint8(image * gain)
        overhead, runtime, _, _ = vision.prepare_front(photo, cfg)
        scene = color_vision.scan(overhead, runtime, name)
        assert not scene["reason"]
        for context in ("wrist_pick", "wrist_place"):
            corrected, _ = vision.prepare_wrist(np.uint8(wrist * gain), cfg, context)
            assert color_vision.target_pixels(corrected, name)[240, 320]


@pytest.mark.parametrize("context", ["wrist_pick", "wrist_place"])
@pytest.mark.parametrize("reflection", [None, 230, 255])
def test_fixed_wrist_bright_board_uses_consistent_neighbours(context: str, reflection: int | None) -> None:
    cfg = fixed_template()
    # Measured channel medians of the white board at the initial pose.
    image = np.full((480, 640, 3), (218, 216, 215), np.uint8)
    cv2.circle(image, (320, 240), 46, (62, 167, 38), -1)
    if reflection is not None:
        image[140:156, 516:532] = reflection
    raw = image.copy()
    check = vision.lighting_check(image, cfg["table"], context)
    calibrated, quality = vision.prepare_wrist(image, cfg, context)
    assert check == quality and check["ok"] and check["reference_source"] == "wrist_board"
    assert check["gray_bgr"] == [218, 216, 215]
    assert check["corrected_gray_bgr"] == [128, 128, 128]
    assert color_vision.target_pixels(calibrated, "green", cfg)[240, 320]
    assert np.array_equal(image, raw)


@pytest.mark.parametrize(
    ("defect", "reason"),
    [("clip", "过曝"), ("dark", "光照不足"), ("cast", "偏色"), ("blur", "模糊"),
     ("no_neighbours", "取样区过亮"), ("tray", "灰块过亮"), ("overhead", "灰块过亮")],
)
def test_bright_wrist_fallback_has_limited_scope(defect: str, reason: str) -> None:
    cfg = fixed_template()
    context = "front_pick" if defect == "overhead" else "wrist_pick"
    frame = np.full((480, 640, 3), 230, np.uint8)
    if defect != "blur":
        cv2.circle(frame, (320, 240), 46, (62, 167, 38), -1)
    if defect == "tray":
        cfg["table"].pop("fixed_drop")
    elif defect == "clip":
        frame[:48] = 255
    elif defect == "no_neighbours":
        frame[100:196, 475:570] = 255
    elif defect == "dark":
        frame //= 5
    elif defect == "cast":
        frame[140:156, 516:532] = (220, 135, 90)
    report = vision.lighting_check(frame, cfg["table"], context)
    assert not report["ok"] and reason in report["reason"]
    if context == "wrist_pick":
        with pytest.raises(ValueError, match=reason):
            vision.prepare_wrist(frame, cfg, context)


def test_white_underexposure_and_channel_cast_corrected_in_only_one_context():
    cfg = settings()
    image = np.full((480, 640, 3), 70, np.uint8)
    cv2.circle(image, (310, 250), 32, (154, 165, 160), -1)
    assert not color_vision.target_pixels(image, "white").any()
    raw = image.copy()
    calibrated, quality = vision.prepare_wrist(image, cfg, "wrist_pick")
    assert color_vision.target_pixels(calibrated, "white")[250, 310]
    assert quality["gray_bgr"] == [70, 70, 70]
    assert quality["corrected_gray_bgr"] == [100, 100, 100]
    assert np.array_equal(raw, image)
    cfg["table"]["profiles"]["wrist_place"]["gain_bgr"] = [1.0, 0.75, 1.0]
    placed, _ = vision.prepare_wrist(image, cfg, "wrist_place")
    assert not color_vision.target_pixels(placed, "white")[250, 310]
    assert not np.array_equal(calibrated, placed)
    img = view(cfg)
    baseline = vision.prepare_front(img, cfg)[0]
    cfg["table"]["profiles"]["front_pick"]["gain_bgr"] = [1.0, 0.75, 1.0]
    altered = vision.prepare_front(img, cfg)[0]
    assert not np.array_equal(altered[:210], baseline[:210])
    assert np.array_equal(altered[245:], baseline[245:])


def test_card_sampling_on_demand_only():
    cfg = settings()
    img = view(cfg)
    cfg["table"]["profiles"]["front_place"]["color_samples"] = {"red": [305, 225, 16, 16]}
    check = vision.lighting_check(img, cfg["table"], "front_place")
    assert not check["ok"] and not check["sample_colors"]["red"]["ok"]
    assert vision.prepare_front(img, cfg)[3]["front_place"]["ok"]
    img[225:241, 305:321] = (34, 32, 194)
    checked = vision.lighting_check(img, cfg["table"], "front_place")
    assert checked["ok"] and checked["sample_colors"]["red"]["coverage_pct"] == 100


@pytest.mark.parametrize(
    ("defect", "label"),
    [("dark", "光照不足"), ("blur", "模糊"), ("clip", "过曝"), ("cast", "偏色"), ("pattern", "不均匀")],
)
def test_unusable_exposures_never_reach_motion_vision(defect, label):
    cfg = settings()
    img = np.full((480, 640, 3), 100, np.uint8)
    cv2.circle(img, (325, 225), 32, (62, 167, 38), -1)
    if defect == "dark":
        img //= 3
    elif defect == "blur":
        img = cv2.GaussianBlur(img, (0, 0), 8.0)
    elif defect == "clip":
        img[:, 200:350] = 255
    elif defect == "cast":
        img[:, :, 2] = 170
    elif defect == "pattern":
        img[12:24, 12:36] = 160
    check = vision.lighting_check(img, cfg["table"], "wrist_pick")
    assert not check["ok"] and label in check["reason"]
    with pytest.raises(ValueError, match=label):
        vision.prepare_wrist(img, cfg, "wrist_pick")


def test_settings_applied_and_read_back_on_device_thread_only(monkeypatch):
    from studio.backend import vision as capture

    changes = []
    table = settings()["table"]

    class Device:
        def __init__(self, *args):
            self.values = {}

        def getBackendName(self):  # noqa: N802 - OpenCV interface
            return "DSHOW"

        def isOpened(self):  # noqa: N802 - OpenCV interface
            return True

        def set(self, key, value):
            changes.append((threading.get_ident(), key, value))
            self.values[key] = value
            return True

        def get(self, key):
            return self.values.get(key, 0) if key != cv2.CAP_PROP_GAIN else 4

        def grab(self):
            return True

        def retrieve(self):
            return True, np.full((480, 640, 3), 90, np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(capture.cv2, "VideoCapture", Device)
    pool = capture.CameraPool(lambda: False)
    with pool.acquire(80) as cap:
        cap.next_frame(time.perf_counter())
        assert vision.configure_camera(cap, table, "wrist")["mode"] == "software"
        initial_controls = [key for _, key, _ in changes]
        assert initial_controls[:2] == [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT]
        assert initial_controls[2:] in ([], [cv2.CAP_PROP_FPS, cv2.CAP_PROP_FOURCC])
        explicit = {"exposure": -5, "white_balance": 4500, "focus": 80, "gain": 4}
        table["camera_controls"]["front"] = explicit
        assert vision.configure_camera(cap, table, "front")["values"] == explicit
        assert all(thread == cap.thread.ident for thread, _, _ in changes)
        assert changes[len(initial_controls)][1:] == (cv2.CAP_PROP_AUTO_EXPOSURE, 0)
        table["camera_controls"]["front"] = {"exposure": -9, "gain": 12}
        with pytest.raises(RuntimeError, match="未生效"):
            vision.configure_camera(cap, table, "front")
        assert changes[-2][1:] == (cv2.CAP_PROP_EXPOSURE, -5)
