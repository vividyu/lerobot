"""Offline R1 wrist regressions, including dark rose highlights and tinted board noise."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from studio.backend import color_vision, table_config

pytestmark = pytest.mark.base


@pytest.fixture
def cfg() -> dict:
    config = table_config.r1_template()
    config["table"]["contest_stones"] = True
    config["table"]["profiles"]["wrist_pick"]["board_neutral"] = True
    return config


def _board() -> np.ndarray:
    # Normalized grey with a weak green cast, sensor noise and jaw silhouettes.
    noise = np.random.default_rng(39).integers(-5, 6, size=(480, 640, 3))
    frame = (noise + [99, 108, 102]).astype(np.uint8)
    frame[335:, :170] = (1, 2, 0)
    frame[335:, 470:] = (0, 0, 2)
    return frame


@pytest.mark.parametrize("lit", [(93, 107, 90), (25, 52, 9)])
def test_pale_and_shaded_green_do_not_merge_with_neutral_gain_noise(cfg: dict, lit: tuple) -> None:
    frame = _board()
    cv2.circle(frame, (306, 201), 62, lit, -1)
    cv2.circle(frame, (306, 201), 40, (0, 9, 0), -1)
    report = color_vision.inspect_wrist(frame, "green", cfg=cfg, pick_align=True)
    assert report["ok"], report["error"]
    center, _, entry = report["selected"]
    assert center == pytest.approx([306, 201], abs=1.5)
    assert entry["center_filled"] and entry["sharp_ok"] and entry["solidity"] > 0.9
    assert not np.any(report["masks"]["merged"][290:380, 180:450])


@pytest.mark.parametrize("lit", [(5, 0, 48), (0, 2, 54), (72, 47, 86)])
def test_rose_preserves_the_clipped_dark_body_across_the_red_hue_seam(cfg: dict, lit: tuple) -> None:
    frame = _board()
    cv2.ellipse(frame, (294, 172), (96, 48), 9, 0, 360, lit, -1)
    cv2.ellipse(frame, (294, 172), (79, 37), 9, 0, 360, (0, 0, 15), -1)
    report = color_vision.inspect_wrist(frame, "red", cfg=cfg, pick_align=True)
    assert report["ok"], report["error"]
    assert report["selected"][0] == pytest.approx([294, 172], abs=1.5)
    assert report["masks"]["dark"][172, 294]
    assert not np.any(report["masks"]["merged"][335:])


@pytest.mark.parametrize(("color", "lit", "dark"), [
    ("green", (50, 104, 42), (0, 8, 0)),
    ("red", (72, 47, 86), (0, 0, 16)),
])
def test_dark_pixels_cannot_borrow_support_from_a_different_component(
    cfg: dict, color: str, lit: tuple, dark: tuple,
) -> None:
    frame = _board()
    cv2.circle(frame, (370, 240), 32, dark, -1)
    cv2.circle(frame, (320, 178), 24, (26, 26, 26), -1)
    assert not color_vision.inspect_wrist(frame, color, cfg=cfg, pick_align=True)["ok"]
    cv2.circle(frame, (270, 240), 32, lit, -1)
    report = color_vision.inspect_wrist(frame, color, cfg=cfg, pick_align=True)
    assert report["ok"] and report["selected"][0] == pytest.approx([270, 240], abs=1)
    cv2.circle(frame, (370, 240), 32, lit, -1)
    report = color_vision.inspect_wrist(frame, color, cfg=cfg, pick_align=True)
    assert report["ok"] and report["selected"][0] == pytest.approx([320, 240], abs=1)


@pytest.mark.parametrize(("color", "lit"), [("green", (50, 104, 42)), ("red", (5, 0, 48))])
@pytest.mark.parametrize("fault", ["gap", "hole", "blur"])
def test_opencv_pick_tolerates_gaps_and_holes_but_rejects_blur(
    cfg: dict, color: str, lit: tuple, fault: str,
) -> None:
    frame = _board()
    cv2.circle(frame, (320, 240), 60, lit, -1)
    if fault == "gap":
        frame[160:320, 323] = 128
    elif fault == "hole":
        cv2.circle(frame, (320, 240), 2, (0, 0, 0), -1)
    else:
        frame = cv2.GaussianBlur(frame, (41, 41), 10.0)
    report = color_vision.inspect_wrist(frame, color, cfg=cfg, pick_align=True)
    if fault == "blur":
        assert not report["ok"] and report["reject_code"] == "blur"
    else:
        assert report["ok"] and report["selected"][0] == pytest.approx([320, 240], abs=1)


def test_dark_red_extension_is_limited_to_board_neutral_wrist_pick(cfg: dict) -> None:
    frame = _board()
    cv2.circle(frame, (320, 240), 45, (0, 0, 42), -1)
    assert color_vision.inspect_wrist(frame, "red", cfg=cfg, pick_align=True)["ok"]
    assert not color_vision.target_pixels(frame, "red", cfg).any()
    assert not color_vision.inspect_wrist(frame, "red", cfg=cfg, delivery=True)["ok"]
    assert not color_vision.inspect_wrist(frame, "red", cfg=cfg, box=np.asarray([230, 140, 180, 200]))["ok"]
    cfg["table"]["profiles"]["wrist_pick"]["board_neutral"] = False
    assert not color_vision.inspect_wrist(frame, "red", cfg=cfg, pick_align=True)["ok"]
