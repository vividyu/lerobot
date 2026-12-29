"""R1 left-cropped global camera, with the printed board and synthetic stones."""

import math

import numpy as np
import pytest

from studio.backend import color_sort, table_config, table_vision
from studio.backend.table_sim import TableSimulation

pytestmark = pytest.mark.base
STONES = [("green", [151.5, -152.9]), ("brown", [222.6, -99.8])]


@pytest.mark.parametrize("scenario", ["normal", "shift"])
def test_left_crop_registers_the_print_and_both_contest_stones(scenario):
    cfg = table_config.r1_template()
    table = cfg["table"]
    table.update(contest_stones=True, contest_third="taupe")
    table["camera"].update(wide_left=True, cx=416)
    for name in ("front_pick", "front_place"):
        table["profiles"][name]["gray_roi"] = [471, 85, 16, 16]
    cfg = color_sort.open_config(color_sort.SortConfig.model_validate(cfg))
    sim = TableSimulation(cfg, scenario=scenario)
    sim.set_stones(STONES)
    burst = table_vision.sample_front(sim.render_front, sim.table)
    assert burst.frame.shape == (480, 640, 3)
    for color, xy in STONES:
        scene, report = color_sort.preview(burst, cfg, color)
        board = report["board"]
        assert board["ids"] == list(range(1, 10))
        assert set(board["errors_mm"]) == {"7", "8", "9"}
        assert board["max_error_mm"] <= sim.table["board_tol_mm"]
        if scenario == "normal":
            assert board["camera_mm"] == pytest.approx([230.3, -240, 392], abs=1)
        assert all(report["quality"][name]["ok"] for name in ("front_pick", "front_place"))
        assert [(slot["id"], slot["state"]) for slot in scene["slots"]] == [
            (1, "empty"),
            (2, "empty"),
            (3, "empty"),
        ]
        assert not scene["reason"] and len(scene["items"]) == 2
        assert scene["stone"]["color"] == color and math.dist(scene["stone"]["xy"], xy) < 3


def test_left_crop_is_a_physical_mode_independent_of_estimated_intrinsics():
    sim = TableSimulation(table_config.r1_template())
    sim.set_stones(STONES)
    centred = sim.render_front()
    camera = sim.table["camera"]
    camera.update(wide_left=True, cx=416)
    cropped = sim.render_front()
    assert not np.array_equal(cropped, centred)
    camera.update(cx=399, cy=250, fx=299, fy=300, dist=[0.0] * 5)
    np.testing.assert_array_equal(sim.render_front(), cropped)
    camera["wide_left"] = False
    np.testing.assert_array_equal(sim.render_front(), centred)
