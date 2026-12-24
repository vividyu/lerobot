"""Static images only. Exercise the same registered A and B planes as the gateway."""

from __future__ import annotations

from copy import deepcopy

import cv2
import numpy as np
import pytest

from studio.backend import color_vision as vision, fixed_vision, table_vision
from studio.backend.table_config import fixed_template

pytestmark = pytest.mark.base

# The pale stone has HSV saturation ~38, below the legacy cutoff of 62.
JADE = (68, 75, 64)
A = (260, 150)
B = (124, 192)


def _cfg() -> dict:
    cfg = fixed_template()
    table = cfg["table"]
    table["fixed_drop"]["xy"] = [15.3, -180.0]
    view = table_vision._view(table)
    for name, points, _ in table_vision._zones(table):
        cfg[name] = table_vision._survey(points, view)
    return cfg


def _frame(point: tuple[int, int] | None = None, color: tuple[int, int, int] = JADE) -> np.ndarray:
    image = np.full((480, 640, 3), 128, dtype=np.uint8)
    if point is not None:
        cv2.ellipse(image, point, (18, 14), 0, 0, 360, color, -1)
    return image


def _soft_stone(
    point: tuple[int, int], *, bright_from: int = 8, color: tuple[int, int, int] = (100, 110, 98)
) -> np.ndarray:
    # Partial shading of the white board gives a median gradient of 16.8 and a
    # clear edge along the right side, like the rectified green stone replay.
    image = _frame(point, color)
    background = np.all(image == 128, axis=2)
    background[:, : point[0] + bright_from] = False
    image[background] = 152
    return image


def test_lifted_stone_magnification_is_local_to_the_confirmed_payload() -> None:
    cfg = _cfg()
    image = _frame()
    cv2.ellipse(image, A, (23, 17), 0, 0, 360, JADE, -1)
    center = np.asarray(vision.scan(_frame(A), cfg, "green")["stone"]["xy"])
    for projection in (None, (center, 1.0), (center + 60, 1.25)):
        result = vision.scan(image, cfg, "green", held_projection=projection)
        assert result["stone"] is None and "尺寸" in result["reason"]
    result = vision.scan(image, cfg, "green", held_projection=(center, 1.25))
    assert result["stone"]["outer_radius_mm"] > 27.5  # Keep the footprint for the independent check.


def test_only_fixed_pick_tolerates_a_partly_soft_edge() -> None:
    cfg = _cfg()
    image = _soft_stone(A)
    scene = vision.scan(image, cfg, "green")
    assert scene["reason"] == "" and scene["stone"]["uv"] == pytest.approx(A, abs=0.3)
    with pytest.raises(ValueError, match="模糊"):
        vision.wrist_center(image, cfg, "green")
    with pytest.raises(ValueError, match="轮廓不清晰"):
        fixed_vision.landed_center(image, _soft_stone(B), cfg, scene["stone"])
    contour = cv2.findContours(
        vision.target_pixels(image, "green", cfg).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[0][0]
    with pytest.raises(ValueError, match="轮廓不清晰"):
        vision._item(image, contour, None, vision._planes(cfg)[0][1], "stone", "green")


@pytest.mark.parametrize("fault", ["uniform", "highlight", "too_soft", "blur", "hole", "duplicate"])
def test_insufficient_fixed_pick_evidence_still_rejected(fault: str) -> None:
    image = _soft_stone(A)
    if fault == "uniform":
        image = _soft_stone(A, bright_from=40)
    elif fault == "highlight":
        image = _soft_stone(A, bright_from=19)
    elif fault == "too_soft":
        image = _soft_stone(A, color=(101, 112, 100))
    elif fault == "blur":
        image = cv2.GaussianBlur(image, (17, 17), 3)
    elif fault == "hole":
        cv2.circle(image, A, 9, (128, 128, 128), -1)
    else:
        cv2.circle(image, (230, 130), 9, JADE, -1)
    scene = vision.scan(image, _cfg(), "green")
    assert scene["stone"] is None and scene["reason"] and not scene.get("stone_missing")


def test_registered_green_stone_and_explicit_b_without_tray():
    cfg = _cfg()
    previous = deepcopy(cfg)
    image = _frame(A)
    cv2.circle(image, (224, 140), 9, (30, 30, 190), -1)
    cv2.line(image, (252, 146), (268, 154), (105, 105, 105), 1)
    assert not vision.target_pixels(image, "green").any()
    scene = vision.scan(image, cfg, "green")
    assert scene["reason"] == "" and scene["tray"] is None
    assert sorted(obj["color"] for obj in scene["items"]) == ["green", "red"]
    assert scene["stone"]["uv"] == pytest.approx(A, abs=0.3)
    assert scene["destination"]["kind"] == "fixed"
    assert scene["destination"]["uv"] == pytest.approx(B)
    assert scene["destination"]["xy"] == cfg["table"]["fixed_drop"]["xy"]
    assert not vision.source_empty(image, cfg, "green", scene["stone"])
    assert vision.source_empty(_frame(), cfg, "green", scene["stone"])
    assert not vision.source_empty(np.full_like(image, 50), cfg, "green", scene["stone"])
    assert cfg == previous
    del cfg["table"]["fixed_drop"]
    assert vision.scan(image, cfg, "green")["stone"] is None


@pytest.mark.parametrize("color", [(75, 75, 75), (68, 73, 68), (100, 46, 90), (88, 83, 59)])
def test_gray_shadow_weak_cast_violet_and_cyan_are_not_green(color):
    cfg = _cfg()
    scene = vision.scan(_frame(A, color), cfg, "green")
    assert scene["stone"] is None and scene["reason"]
    assert not vision.holding(_frame((320, 240), color), cfg, "green")


@pytest.mark.parametrize("fault", ["duplicate", "hole", "blur", "edge", "large"])
def test_no_guess_when_the_green_target_is_unreliable(fault):
    cfg = _cfg()
    image = _frame(A)
    if fault == "duplicate":
        cv2.circle(image, (230, 130), 9, JADE, -1)
    if fault == "hole":
        cv2.circle(image, A, 8, (128, 128, 128), -1)
    if fault == "blur":
        image = cv2.GaussianBlur(image, (17, 17), 3)
    if fault == "edge":
        image = _frame((220, 150))
    if fault == "large":
        cv2.circle(image, A, 26, JADE, -1)
    scene = vision.scan(image, cfg, "green")
    assert scene["stone"] is None and scene["reason"] and not scene.get("stone_missing")


def test_wrist_uses_the_same_mask_for_alignment_and_holding():
    cfg = _cfg()
    wrist = _frame((330, 235))
    assert vision.correction(wrist, cfg, "green", 0)["delta"] == pytest.approx([2, 1], abs=0.05)
    assert vision.holding(wrist, cfg, "green")
    cv2.circle(wrist, (285, 235), 14, JADE, -1)
    assert not vision.holding(wrist, cfg, "green")
    with pytest.raises(ValueError, match="唯一"):
        vision.correction(wrist, cfg, "green", 0)


@pytest.mark.parametrize("cover", [JADE, (22, 22, 22), (210, 20, 20), (240, 240, 240), (119, 132, 116)])
def test_empty_footprint_excludes_objects_and_occlusion(cover):
    cfg = _cfg()
    fixed_vision.require_empty(_frame(A), cfg)
    with pytest.raises(ValueError, match="B 点"):
        fixed_vision.require_empty(_frame(B, cover), cfg)
    with pytest.raises(ValueError, match="B 点"):
        fixed_vision.require_empty(np.full_like(_frame(), cover), cfg)


def test_b_must_be_within_the_reviewed_search_plane():
    cfg = _cfg()
    cfg["table"]["fixed_drop"]["xy"][0] += 25
    with pytest.raises(ValueError, match="B 点"):
        fixed_vision.require_empty(_frame(), cfg)
    with pytest.raises(ValueError, match="B 点"):
        vision.scan(_frame(A), cfg, "green")


def test_landed_center_uses_millimetres_and_the_same_footprint():
    cfg = _cfg()
    before = _frame(A)
    stone = vision.scan(before, cfg, "green")["stone"]
    after = _frame((B[0] + 4, B[1] - 4))
    center = fixed_vision.landed_center(before, after, cfg, stone)
    assert center == pytest.approx([20.3, -175.0], abs=0.25)


@pytest.mark.parametrize("fault", ["empty", "occupied", "wrong", "small", "offset", "edge", "covered", "two"])
def test_unconfirmed_delivery_is_not_success(fault):
    cfg = _cfg()
    before = _frame(A)
    stone = vision.scan(before, cfg, "green")["stone"]
    after = _frame(B)
    if fault == "empty":
        after = _frame()
    if fault == "occupied":
        before = after.copy()
    if fault == "wrong":
        after = _frame(B, (20, 20, 170))
    if fault == "small":
        after = _frame()
        cv2.circle(after, B, 7, JADE, -1)
    if fault == "offset":
        after = _frame((B[0], B[1] + 17))
    if fault == "edge":
        after = _frame((B[0] + 24, B[1]))
    if fault == "covered":
        cv2.circle(after, (B[0], B[1] + 24), 6, (50, 50, 50), -1)
    if fault == "two":
        cv2.circle(after, (B[0], B[1] + 24), 7, JADE, -1)
    with pytest.raises(ValueError):
        fixed_vision.landed_center(before, after, cfg, stone)
