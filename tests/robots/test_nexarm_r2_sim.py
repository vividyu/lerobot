"""R2 print projection and replay in Studio's virtual workstation only."""

from copy import deepcopy

import numpy as np
import pytest

from studio.backend import color_sort, photo_planner, r1_tray, table_vision
from studio.backend.sort_stress import SCENARIOS
from studio.backend.stress_scene import StressScene
from studio.backend.table_config import template
from studio.backend.table_sim import TableSimulation, _Clock
from tests.robots.test_nexarm_open_table import offline  # noqa: F401
from tests.robots.test_nexarm_sort_stress import _finish

pytestmark = pytest.mark.base


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("scenario", ["normal", "shift"])
def test_r2_print_projection_recovers_nine_tags_on_the_raised_surface(wide, scenario):
    config = template("r2")
    table = config["table"]
    if wide:
        table["camera"].update(wide_left=True, cx=416)
    table.update(contest_stones=True, contest_third="taupe")
    simulation = TableSimulation(config, scenario=scenario)
    # The first two positions are outside R1's narrower printed pickup zone.
    stones = [("green", [117, -75]), ("red", [217, -69]), ("brown", [175, -162])]
    simulation.set_stones(stones)
    image = simulation.render_front()
    sample = table_vision.sample_front(lambda: image, table)
    scene, view = color_sort.preview(sample, config, "green")
    pose, lighting = view["board"], view["quality"]
    items = {item["color"]: item["xy"] for item in scene["items"]}
    assert not scene["reason"]
    assert len(items) == 3
    for color, xy in stones:
        assert items[color] == pytest.approx(xy, abs=2.5)
    assert sorted(pose["ids"]) == list(range(1, 10))
    assert pose["camera_mm"][2] == pytest.approx(391, abs=0.75)
    assert pose["max_error_mm"] < table["board_tol_mm"]
    for name in ("front_pick", "front_place"):
        assert lighting[name]["ok"]
        x, y, w, h = table["profiles"][name]["gray_roi"]
        patch = image[y : y + h, x : x + w]
        assert np.min(patch) > 145 and np.ptp(patch) < 5


def test_r2_projection_does_not_reuse_r1_image_or_the_configured_marker_positions():
    r1 = TableSimulation(template("r1"))
    r2 = TableSimulation(template("r2"))
    # This pixel is beyond the right edge of R2 but on the large R1 print.
    assert np.min(r1.render_front()[300, 515]) > 145
    image = r2.render_front()
    assert np.max(image[300, 515]) < 100
    r2.table["marker_xy"][8][0] -= 10
    np.testing.assert_array_equal(image, r2.render_front())
    with pytest.raises(ValueError, match="09"):
        table_vision.locate(image, r2.table)


@pytest.mark.skipif(photo_planner.mj is None, reason="requires MuJoCo")
@pytest.mark.parametrize(
    "color,scenario,drop",
    [
        ("green", "shift", [15.3, -230]),
        ("red", "normal", [-84.7, -160]),
        ("brown", "normal", [-84.7, -285]),
    ],
)
def test_r2_simulated_pick_with_real_print(offline, color, scenario, drop):  # noqa: F811
    api, workspace = offline
    body = {"config": template("r2"), "color": color, "scenario": scenario}
    reply = api.post("simulate", json=body)
    assert reply.status_code == 200, reply.text[:300]
    state = reply.json()
    assert state["phase"] == "completed" and state["verification"]["cleared"], state["message"]
    result = state["simulation"]
    assert result["pick_xy"] == pytest.approx([170.3, -117.5])
    assert result["destination_xy"] == pytest.approx(drop)
    assert result["grasp_attempts"] == result["release_count"] == 1
    assert not workspace.path.exists() and not workspace.status()["calibration_id"]


@pytest.mark.skipif(photo_planner.mj is None, reason="requires MuJoCo")
def test_r2_virtual_bowl_stands_on_a_5mm_board():
    cfg = template("r2")
    cfg["table"].update(colored_trays=True, **r1_tray.CURVED_BOWL_PRESET)
    cfg["place_z"] = 35
    sim = TableSimulation(cfg)
    report = sim.run()
    assert report["phase"] == "completed", report["message"]
    assert sim.release_count == 1
    release = sim.release_events[0]
    assert release["slot_id"] == 1 and release["independent_contained"]
    assert release["independent_rim_clearance_mm"] > 0
    assert release["grasp_z_actual"] == pytest.approx(6, abs=1)


@pytest.mark.parametrize("scenario,reason", [("occluded", "复核码"), ("occupied", "占用")])
def test_r2_obstruction_blocks_virtual_motion(scenario, reason):
    state = TableSimulation(template("r2"), scenario=scenario).run()
    assert state["phase"] == "error" and reason in state["message"]
    assert state["simulation"]["writes"] == 0


def test_r2_stress_shadow_crosses_the_new_pick_zone_in_both_camera_modes():
    for wide in (False, True):
        cfg = template("r2")
        if wide:
            cfg["table"]["camera"].update(cx=416, wide_left=True)
        sim = StressScene(cfg, "combined", 46, _Clock())
        project, _, _ = sim._front_projection()
        corners = np.asarray(sim.table["pick_bounds"]).reshape(2, 2)
        (u, bottom), (right, v) = np.rint(project(corners, sim.table["stone_height_mm"])).astype(int)
        assert np.min(sim.shadow[v:bottom, u:right]) < 0.95


def test_mixed_r2_screen_uses_new_bounds_without_altering_live_survey(offline):  # noqa: F811
    api, workspace = offline
    before = deepcopy(workspace.state)
    request = {"config": template("r2"), "mode": "screen", "scenario": "mixed", "rounds": 5, "seed": 42}
    summary = _finish(api, workspace, request)
    rows = summary["results"]
    assert [row["scenario"] for row in rows] == list(SCENARIOS)
    assert all(not row["attempts"] for row in rows)
    assert rows[0]["passed"] and rows[2]["passed"]
    assert rows[3]["unavailable"] and rows[3]["completed"] < 3
    points = [stone["xy"] for row in rows for stone in row["stones"]]
    assert any(x < 130.3 or y > -70 for x, y in points)  # exercised new space beyond R1
    assert all(100.3 <= x <= 240.3 and -185 <= y <= -50 for x, y in points)
    assert workspace.state == before and not workspace.path.exists()


@pytest.mark.skipif(photo_planner.mj is None, reason="requires MuJoCo")
@pytest.mark.parametrize("bowls", [False, True])
def test_r2_stress_confirms_three_virtual_drops(offline, bowls):  # noqa: F811
    api, workspace = offline
    request = {"config": template("r2"), "mode": "full", "scenario": "normal", "rounds": 1, "seed": 42}
    if bowls:
        request["config"]["table"].update(colored_trays=True, **r1_tray.CURVED_BOWL_PRESET)
        request["config"]["place_z"] = 35
    row = _finish(api, workspace, request)["results"][0]
    assert row["passed"] and row["recognized"] == row["first_ok"] == row["completed"] == 3, row
    assert sorted(row["order"]) == [1, 2, 3]
    assert not workspace.path.exists()
