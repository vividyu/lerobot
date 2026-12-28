"""Numbered area evidence, colour separation and target identity without camera access."""

from copy import deepcopy

import cv2
import numpy as np
import pytest

from studio.backend import color_vision as vision, fixed_vision, table_evidence, table_vision
from studio.backend.color_planner import ColorPlanner
from studio.backend.color_task import ColorCycle, check_scene
from studio.backend.table_config import fixed_template, r1_template, validate_open
from studio.backend.table_sim import PAINT, TableSimulation

pytestmark = pytest.mark.base

STONES = [("green", [144, -90]), ("red", [162, -175]), ("brown", [232, -129])]


def numbered_layout(cfg):
    """Synthetic layout in Studio XY, not a default calibration for a real board."""
    cfg["table"].update(
        surveyed=True,
        pick_bounds=[125, -190, 246, -62],
        place_bounds=[-80, -295, 40, -155],
        fixed_drop={"xy": [24, -188]},
        destinations=[
            {"id": 1, "color": "green", "xy": [24, -188]},
            {"id": 2, "color": "red", "xy": [-72, -184]},
            {"id": 3, "color": "brown", "xy": [18, -283]},
        ],
    )
    validate_open(cfg)
    return cfg


def observe(cfg, stones):
    sim = TableSimulation(cfg)
    sim.set_stones(stones)
    return table_vision.prepare_front(sim.render_front(), cfg)[:2]


@pytest.mark.parametrize("segmented", [False, True])
def test_r1_outline_projects_the_current_accepted_mask_only(segmented):
    image, runtime = observe(r1_template(), [STONES[1]])
    mask = vision.pick_pixels(image, "red", runtime).astype(np.uint8) * 255
    if segmented:
        # Distinguish the accepted segmentation from the colour mask by one pixel.
        mask = cv2.erode(mask, vision._KERNEL)
        unknown = np.int32([[[278, 110]], [[290, 110]], [[290, 120]], [[278, 120]]])
        runtime.update(_seg_masks={"red": mask}, _seg_unknown=[unknown])
    contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    transform = vision.check_plane(runtime["pick"], "pick")[1]
    expected = cv2.perspectiveTransform(contour.astype(np.float32), transform)[:, 0, :]
    reference = {"xy": STONES[1][1], "color": "red", "outline_mm": [[float("nan"), 1.0]]}
    scene = vision.scan(image, runtime, "red", reference=reference)
    check_scene(scene)
    if segmented:
        obstacle = next(item for item in scene["items"] if item.get("unverified"))
        assert len(obstacle["outline_mm"]) == 4 and not obstacle["clipped"]
    # A candidate passed by a caller can identify a fresh item but never supply its geometry.
    vision.select_candidate(scene, {**scene["stone"], "outline_mm": [[123, 456]]})
    outline = scene["stone"]["outline_mm"]
    assert isinstance(outline, list) and 3 <= len(outline) <= 128 and np.isfinite(outline).all()
    np.testing.assert_array_equal(outline, expected)
    held = vision.scan(image, runtime, "red", held_projection=(scene["stone"]["xy"], 1.2))
    assert held["stone"] and "outline_mm" not in held["stone"]


def test_r1_dense_outline_preserves_every_directional_extreme_or_abstains(monkeypatch):
    frame = np.full((480, 640, 3), 128, np.uint8)
    cv2.ellipse(frame, (320, 240), (96, 61), 31, 0, 360, PAINT["red"], -1)
    mask = vision.target_pixels(frame, "red").astype(np.uint8)
    contour = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
    transform = np.diag([0.2, 0.2, 1.0])

    def measure():
        return vision._item(frame, contour, None, transform, "stone", "red", fixed_pick=True, include_outline=True)

    points = np.asarray(measure()["outline_mm"])
    assert 3 <= len(points) <= vision.MAX_OUTLINE_POINTS < len(contour)
    raw = cv2.perspectiveTransform(contour.astype(np.float32), transform)[:, 0, :]
    angles = np.deg2rad(np.arange(360))
    axes = np.stack([np.cos(angles), np.sin(angles)])
    np.testing.assert_allclose((points @ axes).max(axis=0), (raw @ axes).max(axis=0), atol=1e-5)
    monkeypatch.setattr(vision, "MAX_OUTLINE_POINTS", 3)
    assert "outline_mm" not in measure()
    transform[0, 0] = np.nan
    with pytest.raises(ValueError, match="轮廓投影异常"):
        measure()


def test_r1_opencv_rejected_green_outline_blocks_touching_red_but_not_free_brown():
    """Reproduce a red core that survives inside a malformed merged green silhouette."""
    coords = [
        ("green", [231.0455084662548, -82.94890958125059]),
        ("red", [185.12644772370476, -80.22129880953126]),
        ("brown", [231.59346944725115, -177.83372068662797]),
    ]
    view, runtime = observe(r1_template(), coords)
    for color in ("green", "red", "brown"):
        scene = vision.scan(view, runtime, color)
        obstacle = next(item for item in scene["items"] if item.get("unverified"))
        assert obstacle["color"] == "green" and not obstacle.get("selected")
        assert len(obstacle["outline_mm"]) >= 3
        assert obstacle not in scene["candidates"]
        with pytest.raises(ValueError, match="未核实轮廓"):
            vision.select_candidate(scene, obstacle)
        if color == "brown":
            check_scene(scene)
            assert scene["stone"]["xy"] == pytest.approx(coords[2][1], abs=1.5)
        else:
            assert not scene["candidates"] and not scene.get("stone_missing")
            with pytest.raises(ValueError, match="轮廓"):
                check_scene(scene)


@pytest.mark.parametrize("neighbor", ["green", "white"])
def test_r1_opencv_clipped_neighbor_cannot_disappear_with_a_different_requested_color(neighbor):
    cfg = r1_template()
    target = [231, -82]
    image, runtime = observe(cfg, [("red", target)])
    reference = vision.scan(image, runtime, "red")["stone"]
    assert reference
    edge = tuple(np.rint(table_vision.preview_xy(cfg["table"], np.array([[271, -82]]))[0]).astype(int))
    cv2.circle(image, edge, 9, PAINT[neighbor], -1)
    scene = vision.scan(image, runtime, "red")
    assert any(obj.get("unverified") and obj["color"] == neighbor for obj in scene["items"])
    assert scene["stone"] is None and not scene["candidates"]
    with pytest.raises(ValueError, match="未核实轮廓"):
        check_scene(scene)
    # A partially seen neighbour could obscure the source, even when the red core is gone.
    cv2.circle(image, tuple(np.rint(reference["uv"]).astype(int)), 24, (128, 128, 128), -1)
    after = vision.scan(image, runtime, "red", reference=reference)
    assert not after.get("stone_missing") and "未核实轮廓" in after["reason"]


def test_r1_opencv_full_white_background_is_not_a_clipped_neighbor():
    image, runtime = observe(r1_template(), STONES)
    image[cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1] < 12] = 201
    for color, _ in STONES:
        scene = vision.scan(image, runtime, color)
        check_scene(scene)
        assert len(scene["items"]) == 3 and not any(obj.get("unverified") for obj in scene["items"])
    runtime["table"]["destinations"][0]["color"] = "white"
    assert vision.scan(image, runtime, "red")["stone"] is None


def test_numbered_selection_and_landed_evidence_do_not_retarget_same_colour():
    cfg = numbered_layout(fixed_template())
    top = [144, -90]
    bottom = [162, -175]
    peer = ("green", bottom)
    nearby = ("red", [223, -175])
    before, rt = observe(cfg, [("green", top), peer, nearby])
    scene = vision.scan(before, rt, "green")
    assert not scene["reason"] and len(scene["candidates"]) == 2
    assert all("outline_mm" not in item for item in scene["items"])
    original = deepcopy(scene["stone"])
    assert original["xy"] == pytest.approx(top, abs=1)
    assert len(scene["items"]) == 3
    vision.select_candidate(scene, scene["candidates"][1])
    assert scene["stone"]["xy"] == pytest.approx(bottom, abs=1)
    assert sum(bool(item.get("selected")) for item in scene["items"]) == 1
    # A second same-colour stone in the pick zone is not evidence of a failed pickup.
    after, rt = observe(cfg, [("green", [29, -190]), peer, nearby])
    moved = vision.scan(after, rt, "green", reference=original)
    assert moved["stone_missing"] and moved["stone"] is None
    assert len(moved["items"]) == 2 and vision.source_empty(after, rt, "green", original)
    table_evidence.check_pick_view(
        moved, original, [*top, 80], {"camera_mm": [140, -110, 400]}, cfg["table"], lifted=True
    )
    assert fixed_vision.landed_center(before, after, rt, original) == pytest.approx([29, -190], abs=1.5)
    with pytest.raises(ValueError):
        fixed_vision.landed_center(after, after, rt, original)


def test_only_clear_slots_empty_and_visible_stones_occupied():
    cfg = numbered_layout(fixed_template())
    img, rt = observe(cfg, [("red", [-72, -184]), ("brown", [18, -283]), STONES[0]])
    rows = fixed_vision.inspect_slots(img, rt)
    assert [r["state"] for r in rows] == ["empty", "occupied", "occupied"]
    assert [r["color"] for r in rows[1:]] == ["red", "brown"]
    x, y = np.rint(rt["place"][4][:2]).astype(int)
    cv2.circle(img, (x, y), 8, (36, 36, 36), -1)
    assert fixed_vision.inspect_slots(img, rt)[0]["state"] == "unknown"
    with pytest.raises(ValueError, match="遮挡"):
        fixed_vision.require_empty(img, rt)


def test_brown_is_separate_from_red_yellow_bright_orange_and_shadows():
    cfg = numbered_layout(fixed_template())
    image, rt = observe(cfg, STONES)
    for color, xy in STONES:
        scene = vision.scan(image, rt, color)
        assert not scene["reason"] and len(scene["candidates"]) == 1
        assert scene["stone"]["xy"] == pytest.approx(xy, abs=1.5)
    for paint in [PAINT["red"], PAINT["yellow"], (20, 128, 252), (72, 74, 75)]:
        assert not vision.target_pixels(np.full_like(image, paint), "brown", rt).any()
    wrist = np.full_like(image, 128)
    cv2.circle(wrist, (320, 240), 38, PAINT["brown"], -1)
    cv2.circle(wrist, (25, 110), 38, PAINT["brown"], -1)
    assert vision.wrist_center(wrist, cfg, "brown") == pytest.approx([320, 240], abs=1)
    assert vision.holding(wrist, cfg, "brown")
    cv2.circle(wrist, (392, 240), 20, PAINT["brown"], -1)
    with pytest.raises(ValueError, match="唯一"):
        vision.wrist_center(wrist, cfg, "brown")


def test_multiple_same_colour_still_requires_unique_target_in_legacy_mode():
    cfg = numbered_layout(fixed_template())
    del cfg["table"]["destinations"]
    image, rt = observe(cfg, [STONES[0], ("green", STONES[1][1])])
    assert "多个同色" in vision.scan(image, rt, "green")["reason"]


def test_two_plausible_matches_cannot_take_over_the_selected_stone():
    cfg = numbered_layout(fixed_template())
    image, rt = observe(cfg, [STONES[2]])
    xy = np.array([[162, -100], [186, -100]])
    for uv in table_vision.preview_xy(cfg["table"], xy):
        cv2.circle(image, tuple(np.rint(uv).astype(int)), 7, PAINT["green"], -1)
    scene = vision.scan(image, rt, "green")
    assert scene["stone"] and len(scene["candidates"]) == 2
    conflict = vision.scan(image, rt, "green", reference={"xy": [174, -100], "color": "green"})
    assert not conflict.get("stone_missing") and conflict["stone"] is None
    assert "多个同色" in conflict["reason"]
    assert not any(item.get("selected") for item in conflict["items"])


def test_local_glare_is_isolated_but_not_usable_as_vacancy_or_delivery_evidence():
    cfg = numbered_layout(fixed_template())
    table = cfg["table"]
    sim = TableSimulation(cfg, color="brown")
    raw = sim.render_front()
    board = table_vision.locate(raw, table)
    slot = table["destinations"][2]
    xyz = np.array([[*slot["xy"], table["stone_height_mm"]]], dtype=float)
    point, _ = cv2.projectPoints(
        xyz, np.asarray(board["rvec"]), np.asarray(board["tvec"]), *table_vision._camera(table)
    )
    cv2.circle(raw, tuple(np.rint(point[0, 0]).astype(int)), 22, (255, 255, 255), -1)
    image, rt, _, reports = table_vision.prepare_front(raw, cfg)
    assert reports["front_place"]["ok"]
    assert [r["state"] for r in fixed_vision.inspect_slots(image, rt)] == ["empty", "empty", "unknown"]
    fixed_vision.require_empty(image, rt)

    table["fixed_drop"]["xy"] = slot["xy"]
    image, rt, _, reports = table_vision.prepare_front(raw, cfg)
    assert reports["front_place"]["local_clip_only"] and not reports["front_place"]["ok"]
    with pytest.raises(ValueError, match="过曝"):
        fixed_vision.require_empty(image, rt)
    with pytest.raises(ValueError, match="过曝"):
        fixed_vision.landed_center(image, image, rt, {"color": "brown"})
    # A local reflection does not establish occupancy or block pickup.
    clean, clean_rt, *_ = table_vision.prepare_front(sim.render_front(), cfg)
    scene = vision.scan(clean, clean_rt, "brown")
    assert scene["stone"] and not scene["reason"]
    sim.front.render = lambda: raw
    cycle = ColorCycle(
        sim, ColorPlanner(sim.cal, sim.limits, None, cfg), cfg, scene, "brown", sim.cancel,
        sim.result.update, lambda: None, sim.front, sim.wrist, board,
    )
    cycle._review_target()
    assert sim.writes == 0
    # The same frame fails globally if the full-frame exposure limit is exceeded.
    table["profiles"]["front_place"]["max_clip_pct"] = 0.01
    with pytest.raises(table_vision.ExposureError, match="过曝"):
        cycle._review_target()


@pytest.mark.parametrize("clipped", [True, False])
def test_far_invalid_same_colour_contour_remains_an_obstacle_not_a_candidate(clipped):
    cfg = numbered_layout(fixed_template())
    target = [144, -90]
    image, rt = observe(cfg, [("red", target)])
    bad = [275 if clipped else 236, -178]
    uv = tuple(np.rint(table_vision.preview_xy(cfg["table"], np.array([bad]))[0]).astype(int))
    cv2.circle(image, uv, 10, PAINT["red"], -1)
    if not clipped:
        cv2.circle(image, uv, 6, (128, 128, 128), -1)
    scene = vision.scan(image, rt, "red")
    assert not scene["reason"] and len(scene["candidates"]) == 1
    assert scene["stone"]["xy"] == pytest.approx(target, abs=1.5)
    assert len(scene["items"]) == 2
    other = next(item for item in scene["items"] if item.get("unverified"))
    assert other["radius_mm"] >= cfg["table"]["stone_radius_mm"] and not other.get("selected")
    # Moving the selected stone leaves the clipped or hollow silhouette in view.
    center = tuple(np.rint(scene["stone"]["uv"]).astype(int))
    cv2.circle(image, center, 24, (128, 128, 128), -1)
    after = vision.scan(image, rt, "red", reference=scene["stone"])
    assert after.get("stone_missing") and len(after["items"]) == 1
    assert vision.source_empty(image, rt, "red", scene["stone"])
    # A malformed silhouette at the selected stone's own position remains ambiguous.
    cv2.circle(image, center, 10, PAINT["red"], -1)
    cv2.circle(image, center, 6, (128, 128, 128), -1)
    uncertain = vision.scan(image, rt, "red", reference=scene["stone"])
    assert uncertain["stone"] is None and not uncertain.get("stone_missing")
    assert not vision.source_empty(image, rt, "red", scene["stone"])
