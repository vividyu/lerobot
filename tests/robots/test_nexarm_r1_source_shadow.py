"""R1 distinguishes persistent board shade from lost visibility after a lift."""

import threading

import cv2
import numpy as np
import pytest

from studio.backend import color_vision, photo_planner, table_vision
from studio.backend.stress_scene import StressScene, run_round
from studio.backend.table_config import template
from studio.backend.table_sim import PAINT

pytestmark = pytest.mark.base


@pytest.fixture
def shaded():
    sim = StressScene(template("r1"), "combined", 46, threading.Event())
    before, runtime, *_ = table_vision.prepare_front(sim.render_front(), sim.cfg)
    stone = color_vision.scan(before, runtime, "green")["stone"]
    sim.stones = [item for item in sim.stones if item["color"] != "green"]
    after = table_vision.prepare_front(sim.render_front(), sim.cfg)[0]
    return before, after, runtime, stone


def test_empty_source_requires_a_verified_preexisting_shadow(shaded):
    before, after, cfg, stone = shaded
    assert not color_vision.source_empty(after, cfg, "green", stone)
    assert color_vision.source_empty(after, cfg, "green", stone, before=before)
    assert not color_vision.source_empty(after, cfg, "green", stone, before=after)
    assert not color_vision.source_empty(before, cfg, "green", stone, before=before)
    cfg["table"]["board_model"] = "legacy"
    assert not color_vision.source_empty(after, cfg, "green", stone, before=before)


@pytest.mark.parametrize(
    "fault",
    ["new_cover", "sharp_edge", "uniform", "dark_lens", "residual", "red", "green", "gray", "moved"],
)
def test_gray_cover_colored_replacement_and_stale_reference_are_not_empty(shaded, fault):
    before, after, cfg, stone = shaded
    x, y, w, h = stone["box"]
    u, v = np.rint(stone["uv"]).astype(int)
    if fault == "new_cover":
        # The dark source appears after pickup on an initially bright floor.
        before[y - 8 : y - 2, x - 8 : x + w + 8] = 128
    elif fault == "sharp_edge":
        # A flat, dark object against the white board can be perfectly stable.
        for image in (before, after):
            image[:, : x - 10] = 128
    elif fault == "uniform":
        # Retain the original stone, but no illuminated board reference.
        old = before[y : y + h, x : x + w].copy()
        before[:] = after[:] = 77
        before[y : y + h, x : x + w] = old
    elif fault == "dark_lens":
        after[:] = 50
    elif fault == "residual":
        after[v : v + 2, u : u + 2] = 39
    elif fault == "moved":
        before = np.roll(before, 45, axis=1)
    else:
        paint = (62, 62, 62) if fault == "gray" else PAINT[fault]
        cv2.ellipse(after, (u, v), (w // 2, h // 2), 0, 0, 360, paint, -1)
    assert not color_vision.source_empty(after, cfg, "green", stone, before=before)


@pytest.mark.skipif(photo_planner.mj is None, reason="MuJoCo unavailable")
def test_combined_46_delivers_green_without_attempting_touching_pair():
    report = run_round(template("r1"), "full", "combined", 46)
    assert report["order"][0] == 1 and report["completed"] == report["attempts"] == 1, report
    assert report["unavailable"] and "间距不足" in report["reason"]
    assert "视线受阻" not in report["reason"]
