"""Fixed destination rehearsal on private, synthetic RGB frames and servo feedback."""

from __future__ import annotations

import math
from copy import deepcopy

import pytest

from studio.backend import color_vision, table_vision
from studio.backend.table_config import fixed_template
from studio.backend.table_sim import PAINT, TableSimulation
from tests.robots.test_nexarm_open_table import offline  # noqa: F401

pytestmark = pytest.mark.base


@pytest.mark.parametrize("color", PAINT)
def test_shifted_board_has_a_distinct_empty_destination(color: str) -> None:
    cfg = fixed_template()
    cfg["table"]["fixed_drop"]["xy"] = [24.0, -188.0]
    sim = TableSimulation(cfg, color=color, scenario="shift")
    assert sim.tray is None
    view, rt, board, quality = table_vision.prepare_front(sim.render_front(), cfg)
    assert board["ids"] == list(range(1, 10))
    assert all(p["ok"] for p in quality.values())
    found = color_vision.scan(view, rt, color)
    assert not found["reason"]
    assert found["tray"] is None and found["destination"]["xy"] == [24, -188]
    assert found["stone"]["xy"] == pytest.approx(sim.pick, abs=1.5)
    assert len(found["items"]) == 1
    u, v = map(round, found["destination"]["uv"])
    assert tuple(view[v, u]) == (128, 128, 128)


@pytest.mark.parametrize("scenario", ["normal", "shift", "random"])
def test_simulation_keeps_b_fixed_and_requires_no_saved_calibration(offline, scenario: str) -> None:  # noqa: F811
    api, service = offline
    cfg = fixed_template()
    cfg["table"]["fixed_drop"]["xy"] = [24.0, -188.0]
    original = deepcopy(service.status())
    response = api.post(
        "simulate", json={"config": cfg, "color": "green", "scenario": scenario, "seed": 578}
    )
    assert response.status_code == 200, response.text[:300]
    state = response.json()
    assert state["phase"] == "completed", state["message"]
    assert state["simulated"] and not state["plan_id"] and not state["scan_id"]
    assert "搬运至 B 点" in state["steps"] and "搬运至同色盘" not in state["steps"]
    assert state["corrections"] and not state["drop_corrections"]
    sim = state["simulation"]
    assert sim["tray_xy"] is None and sim["destination_xy"] == [24, -188]
    assert sim["release_count"] == 1 and sim["pick_error_mm"] <= 2.5
    assert 4 < sim["release_error_mm"] < 7  # Known lateral sag, not a perfect commanded landing.
    assert math.dist(state["verification"]["landed_xy"], sim["destination_xy"]) < 8
    if scenario == "random":
        assert sim["pick_xy"] != pytest.approx([183.6, -129.3])
    assert service.status() == original and not service.path.exists()


def test_contact_blocks_feedback_but_preserves_full_closure_command() -> None:
    sim = TableSimulation(fixed_template())
    actuate = sim.sort_segment
    goals = {}

    def record(frames, guard, feedback) -> None:
        actuate(frames, guard, feedback)
        goals[sim.result["step"]] = frames[-1][5], sim.sort_read()[5]

    sim.sort_segment = record
    result = sim.run()
    assert result["phase"] == "completed", result["message"]
    assert goals["张开夹爪"] == goals["松爪"] == (1195, 1195)
    assert 1195 < sim.contact_tick < 2833
    for step in ("合爪", "提起核验", "搬运至 B 点", "下降至释放高度"):
        assert goals[step] == (2833, sim.contact_tick)


def test_stone_lost_during_transfer_stops_before_descent() -> None:
    sim = TableSimulation(fixed_template())
    actuate = sim.sort_segment

    def lose_stone(frames, guard, feedback) -> None:
        actuate(frames, guard, feedback)
        if sim.result["step"] == "搬运至 B 点":
            sim.grasped = False
            sim.drop = (sim.pick + sim.destination) / 2

    sim.sort_segment = lose_stone
    result = sim.run()
    assert result["phase"] == "error" and result["step"] == "搬运至 B 点"
    assert not sim.release_count
    assert sim.planner.tcp(sim.q)[2] == pytest.approx(sim.cfg["transit_z"], abs=1)


@pytest.mark.parametrize(
    ("scenario", "reason", "releases"),
    [
        ("occupied", "B 点", 0),
        ("dark", "光照", 0),
        ("occluded", "复核码", 0),
        ("slip", "持物", 0),
        ("sticky", "粘爪", 1),
        ("outside", "B 点", 1),
        ("covered", "B 点", 1),
    ],
)
def test_failed_trial_never_claims_a_delivery(offline, scenario: str, reason: str, releases: int) -> None:  # noqa: F811
    api, _ = offline
    response = api.post("simulate", json={"config": fixed_template(), "color": "green", "scenario": scenario})
    assert response.status_code == 200, response.text[:300]
    result = response.json()
    assert result["phase"] == "error" and reason in result["message"]
    stats = result["simulation"]
    assert stats["release_count"] == releases
    assert (stats["writes"] == 0) == (scenario in {"occupied", "dark", "occluded"})
    assert not result["plan_id"] and not result["scan_id"]
