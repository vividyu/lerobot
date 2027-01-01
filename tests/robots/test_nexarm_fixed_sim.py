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


@pytest.mark.parametrize("scenario", ["normal", "shift", "random", "covered"])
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
    assert state["verification"]["source"] == "wrist"
    assert state["verification"]["tray_frames"] == 2 and state["verification"]["empty_frames"] == 0
    assert state["verification"]["jaw_open"] and not state["possible_load"]
    if scenario == "random":
        assert sim["pick_xy"] != pytest.approx([183.6, -129.3])
    assert service.status() == original and not service.path.exists()


def test_contact_stops_closure_and_preserves_last_setpoint_through_lift_and_drop() -> None:
    sim = TableSimulation(fixed_template())
    actuate = sim.sort_segment
    goals = {}
    batches = []

    def record(frames, guard, feedback) -> None:
        actuate(frames, guard, feedback)
        step = sim.result["step"]
        goals[step] = frames[-1][5], sim.sort_read()[5]
        if step == "合爪":
            batches.append(len(frames) - 1)

    sim.sort_segment = record
    result = sim.run()
    assert result["phase"] == "completed", result["message"]
    assert goals["张开夹爪"] == goals["松爪"] == (1195, 1195)
    assert len(batches) > 1 and max(batches) <= 6
    contact = result["contact"]
    assert contact["actual"] == sim.contact_tick
    assert 1195 < sim.contact_tick < contact["hold"] == contact["target"] == 2833
    for step in ("合爪", "试提核验", "提起核验", "搬运至 B 点", "释放前缓降", "下降至释放高度"):
        assert goals[step] == (contact["hold"], sim.contact_tick)


@pytest.mark.parametrize("scenario", ["miss_once", "empty", "blocked"])
def test_recovery_only_for_a_verified_empty_grasp(scenario: str) -> None:
    sim = TableSimulation(fixed_template(), scenario=scenario)
    original = sim.pick.copy()
    actuate = sim.sort_segment
    stages = []

    def record(frames, guard, feedback) -> None:
        step = sim.result["step"]
        actuate(frames, guard, feedback)
        if not stages or step != stages[-1]:
            stages.append(step)
        if step == "空夹撤离":
            assert all(q[5] == sim.cfg["open_tick"] for q in frames)

    sim.sort_segment = record
    result = sim.run()
    if scenario == "blocked":
        assert result["phase"] == "error" and result["recovery_count"] == 0
        assert sim.grasp_attempts == 1 and stages[-1] == "合爪"
        assert not result["contact"] and not sim.release_count
        return
    assert result["recovery_count"] == 1 and result["recovery_message"], result["message"]
    assert sim.grasp_attempts == 2
    first = stages.index("合爪")
    assert stages[first + 1 : first + 3] == ["空夹张开", "空夹撤离"]
    assert stages.count("夹爪视觉纠偏") >= 2
    if scenario == "miss_once":
        assert result["phase"] == "completed", result["message"]
        assert math.dist(original, sim.pick) == 8
        assert sim.pick_error <= 2.5 and sim.release_count == 1
        assert math.dist(sim.drop, sim.destination) < 7
    else:
        assert result["phase"] == "error" and not sim.release_count
        assert "试提核验" not in stages and "搬运至 B 点" not in stages
        assert not result["contact"]


@pytest.mark.parametrize("stage", ["近距复核", "试提核验"])
def test_second_wrist_frame_loses_target_without_triggering_a_retry(stage: str) -> None:
    sim = TableSimulation(fixed_template())
    captures = 0

    def lose_on_second_frame():
        nonlocal captures
        frame = sim.render_wrist()
        if sim.result["step"] == stage:
            captures += 1
            if captures == 2:
                # Keep the jaw texture and lighting. Only the green object disappears.
                frame[(frame == sim.paint).all(axis=2)] = 175
        return frame

    sim.wrist.render = lose_on_second_frame
    result = sim.run()
    assert captures == 2 and result["phase"] == "error" and result["step"] == stage
    assert sim.grasp_attempts == int(stage == "试提核验")
    assert result["recovery_count"] == 0 and not sim.release_count


@pytest.mark.parametrize("fault", ["occupied", "displaced"])
def test_empty_grasp_requires_a_clear_destination_and_the_same_nearby_stone(fault: str) -> None:
    sim = TableSimulation(fixed_template(), scenario="miss_once")
    initial = sim.pick.copy()

    def change_scene():
        if sim.result["step"] == "重新观察 A 点":
            if fault == "occupied":
                sim.scenario = "occupied"
            else:
                sim.pick = initial + [24, 0]
        return sim.render_front()

    sim.front.render = change_scene
    result = sim.run()
    assert result["phase"] == "error" and result["step"] == "重新观察 A 点", result["message"]
    assert sim.grasp_attempts == 1 and sim.q[5] == sim.cfg["open_tick"]
    assert not result["contact"] and not sim.release_count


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
        ("sticky", "B 点", 1),
        ("outside", "B 点", 1),
        ("rim", "B 点", 1),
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
    if releases:
        assert not result["possible_load"] and result["verification"]["jaw_open"]
        assert result["step"] == "夹爪复核落点"
    assert (stats["writes"] == 0) == (scenario in {"occupied", "dark", "occluded"})
    assert not result["plan_id"] and not result["scan_id"]
