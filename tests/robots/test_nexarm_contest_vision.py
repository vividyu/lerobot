"""Numbered area evidence, colour separation and target identity without camera access."""

from copy import deepcopy

import cv2
import numpy as np
import pytest

from studio.backend import color_vision as vision, fixed_vision, table_evidence, table_vision
from studio.backend.color_planner import ColorPlanner
from studio.backend.color_task import ColorCycle
from studio.backend.sort_round import Unavailable
from studio.backend.table_config import fixed_template, validate_open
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


def test_numbered_selection_and_landed_evidence_do_not_retarget_same_colour():
    cfg = numbered_layout(fixed_template())
    top = [144, -90]
    bottom = [162, -175]
    peer = ("green", bottom)
    nearby = ("red", [223, -175])
    before, rt = observe(cfg, [("green", top), peer, nearby])
    scene = vision.scan(before, rt, "green")
    assert not scene["reason"] and len(scene["candidates"]) == 2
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
    # A patch appearing after the scan but before the first write goes to
    # the round's one-time recheck queue, not the global camera-failure path.
    clean, clean_rt, *_ = table_vision.prepare_front(sim.render_front(), cfg)
    scene = vision.scan(clean, clean_rt, "brown")
    assert scene["stone"] and not scene["reason"]
    sim.front.render = lambda: raw
    cycle = ColorCycle(
        sim, ColorPlanner(sim.cal, sim.limits, None, cfg), cfg, scene, "brown", sim.cancel,
        sim.result.update, lambda: None, sim.front, sim.wrist, board,
    )
    with pytest.raises(Unavailable, match="过曝"):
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
