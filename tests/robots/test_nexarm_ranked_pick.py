"""Offline R1 checks for the hand-off from ordering to a single colour and slot."""

import math
import time
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend import color_sort, grasp_angles, photo_planner
from studio.backend.auto_capture import CaptureRun, CaptureSettings
from studio.backend.color_planner import ColorPlanner
from studio.backend.sort_round import SortRound, Unavailable, for_color
from studio.backend.table_config import template
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_grasp_angles import profiles
from tests.robots.test_nexarm_r1 import _gateway

pytestmark = pytest.mark.base
physics = pytest.mark.skipif(photo_planner.mj is None, reason="MuJoCo unavailable")


@pytest.fixture
def station(tmp_path):
    cfg = {**template("r1"), "adaptive_pick": True}
    sim = TableSimulation(cfg)
    sim.set_stones([("green", [140.3, -80]), ("red", [230.3, -80]), ("brown", [185.3, -175])])
    station = _gateway(tmp_path)
    station.bus = sim
    station.state.update(config=cfg, color="green", auto_run=True)
    station.round = SortRound(cfg, ["green", "red", "brown"])
    station.cancel = sim.cancel
    station.validate = lambda: None
    station._planner = lambda local: ColorPlanner(sim.cal, sim.limits, None, local)
    return station, sim


def _recorder(sim, events):
    sink = SimpleNamespace(full=lambda: False, submit=lambda frame: events.append(frame.meta))
    capture = CaptureRun(sink, CaptureSettings(enabled=True), sim.table, "test")
    capture.context.update(color="green", number=1, rechecks=1)
    return capture


def test_hidden_and_confirmed_placements_survive_the_ranking_snapshot(station):
    gateway, sim = station
    batch = gateway.round
    first, second, third = sim.table["destinations"]
    batch.remember(first, {"cleared": True, "landed_xy": first["xy"]}, 23)
    before = deepcopy(batch.delivered)
    observations = [{**first, "state": "empty"}, {**second, "state": "unknown"}, {**third, "state": "empty"}]
    scene = batch.include_delivered({"slots": observations})
    assert [s["id"] for s in scene["occupied_slots"]] == [1, 2]
    assert scene["occupied_slots"][0]["observed_xy"] == first["xy"]
    observations[0]["state"] = "unknown"
    assert batch.include_delivered(scene)["occupied_slots"][0]["state"] == "unknown"
    assert batch.delivered == before
    assert not sim.writes


@physics
@pytest.mark.parametrize("stale", [False, True])
def test_ranked_burst_bound_to_selected_colour_and_never_reused_after_expiry(station, monkeypatch, stale):
    station, sim = station
    events, sampled, plans = [], [], []
    capture = _recorder(sim, events)
    batch = station.round
    first, _, third = sim.table["destinations"]
    batch.remember(first, {"cleared": True, "landed_xy": first["xy"]}, 23)
    batch.items[0]["state"] = "completed"
    sample = color_sort.fresh_front

    def measure(*args, **kwargs):
        sampled.append(1)
        return sample(*args, **kwargs)

    def rank(pending, scene, cfg, **kwargs):
        assert [i["number"] for i in pending] == [2, 3]
        assert kwargs["start_roll"] == sim.q[4]
        assert [s["id"] for s in scene["occupied_slots"]] == [1]
        stone = next(s for s in scene["items"] if s["color"] == "brown")
        return {"order": [3, 2], "steps": [{"number": 3, "stone_xy": stone["xy"]}]}

    monkeypatch.setattr(color_sort, "fresh_front", measure)
    monkeypatch.setattr(color_sort, "plan_order", rank)
    ranked = station._round_view(sim.front, capture, pending=batch.items[1:])
    assert ranked.color == "brown" and ranked.scene["destination"]["xy"] == third["xy"]
    assert ranked.scene["stone"]["color"] == "brown"
    assert len(events) == 1 and events[0]["event"] == "round_start"
    assert events[0]["scope"] == "round" and events[0]["color"] is None and events[0]["number"] is None
    batch.current = 3
    station.state["color"] = "brown"

    def select(cfg, scene, board, preferred):
        assert cfg["table"]["fixed_drop"]["xy"] == third["xy"]
        assert [s["id"] for s in scene["occupied_slots"]] == [1]
        plans.append(preferred)
        station.planner = station._planner(cfg)

    station._select_feasible = select
    ranked = replace(ranked, sampled_at=time.perf_counter() - (1 if stale else 0))
    station._prepare_auto(sim.front, for_color(sim.cfg, "brown"), capture, ranked)
    assert len(sampled) == (2 if stale else 1)
    assert plans == [None if stale else ranked.stone_xy]
    station.state["color"] = "red"
    with pytest.raises(RuntimeError, match="排序结果"):
        station._prepare_auto(sim.front, for_color(sim.cfg, "red"), capture, ranked)
    assert not sim.writes


@physics
def test_failed_reranking_sample_has_no_previous_target_metadata(station, monkeypatch):
    station, sim = station
    events = []
    capture = _recorder(sim, events)

    def fail(*args, **kwargs):
        raise RuntimeError("模拟复核失败")

    monkeypatch.setattr(color_sort, "plan_order", fail)
    with pytest.raises(RuntimeError, match="模拟复核失败"):
        station._round_view(sim.front, capture, pending=station.round.items[1:])
    assert [event["event"] for event in events] == ["round_start", "failure"]
    assert all(event["number"] is None and event["color"] is None and event["scope"] == "round" for event in events)
    assert not sim.writes


@physics
def test_same_colour_preflight_uses_the_exact_suggested_stone(station):
    station, sim = station
    sim.set_stones([("green", [150, -90]), ("green", [225, -165])])
    cfg = for_color(sim.cfg, "green")
    scene, view = color_sort.preview(sim.render_front(), cfg, "green")
    assert len(scene["candidates"]) == 2
    preferred = list(scene["candidates"][1]["xy"])
    station.start_ticks = sim.sort_read()
    with pytest.raises(Unavailable, match="唯一玉石"):
        station._select_feasible(cfg, scene, view["board"], np.add(preferred, [1, 0]).tolist())
    station._select_feasible(cfg, scene, view["board"], preferred)
    assert station.state["scene"]["stone"]["xy"] == preferred
    assert len(station.state["scene"]["stone"]["neighbors"]) == 1
    assert not sim.writes


@physics
@pytest.mark.parametrize("offset", [[-2.8, 0], [2.8, 0]])
def test_virtual_contact_uses_intended_offset_without_ignoring_real_misses(monkeypatch, offset):
    sim = TableSimulation({**template("r1"), "adaptive_pick": True, "roll_tick": 1707})
    sim.set_stones([("green", [185, -130])])
    monkeypatch.setattr(grasp_angles, "point_candidates", lambda *args: [offset])
    report = sim.run()
    assert report["phase"] == "completed", report["message"]
    assert sim.grasp_attempts == sim.release_count == 1
    assert sim.pick_error <= 5.0
    if offset[0] < 0:
        assert sim.pick_eccentricity > 2.5
    # World X is nearly parallel to the pad here. An 8 mm offset in X
    # still fits, but crossing the actual closing-axis gap must miss.
    assert sim._within_jaws(np.add(sim.pick, [8, 0]))
    axis, width = sim._jaw_span()
    slack = sim.cal["jaw_max_travel_m"] * 1000 - width / 2
    assert sim._within_jaws(sim.pick + axis * (slack - 0.1))
    assert not sim._within_jaws(sim.pick + axis * (slack + 0.1))
    along_pad = np.array([-axis[1], axis[0]])
    assert not sim._within_jaws(sim.pick + along_pad * 14)


def test_resume_compares_the_same_view_without_accepting_a_different_stone(station):
    gateway, sim = station
    batch = gateway.round
    slot = sim.table["destinations"][0]
    batch.remember(slot, {"cleared": True, "landed_xy": slot["xy"]}, 23)
    observed = {**slot, "state": "occupied", "observed_xy": np.add(slot["xy"], [2.5, 0]).tolist()}
    # A small, stable camera-to-camera difference is not evidence of movement.
    batch.verify_delivered([observed], 2)
    batch.include_delivered({"slots": [observed]})
    batch.items[0]["state"] = "completed"
    for item in batch.items[1:]:
        item["state"] = "skipped"
    resumed = batch.resume(["green", "red", "brown"])
    resumed.verify_delivered([observed], 2)
    for patch in (
        {"state": "unknown"}, {"color": None}, {"color": "red"},
        {"observed_xy": slot["xy"]}, {"observed_xy": np.add(slot["xy"], [5, 0]).tolist()},
    ):
        with pytest.raises(ValueError):
            resumed.verify_delivered([{**observed, **patch}], 2)
    with pytest.raises(ValueError):
        resumed.verify_delivered([observed, observed], 2)
    assert not sim.writes


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_numbered_round_replans_after_one_of_two_greens_is_delivered(rig, fixed, monkeypatch):  # noqa: F811
    fixed.cfg.update(adaptive_pick=True, grasp_profiles=profiles(1707, 1365, 1536))
    stones = [("green", [140.3, -80]), ("red", [230.3, -80]), ("green", [185.3, -175])]
    render = rig.render
    initial = []

    def counted(front):
        if front and CMD_WRITE_POS not in rig.sim.history:
            initial.append(rig.task.state["step"])
        return render(front)

    monkeypatch.setattr(rig, "render", counted)
    slots = _approve(rig, fixed, stones, colors=["green", "red"])
    result = _wait(rig)
    assert result["phase"] == "completed", result["message"]
    assert [item["state"] for item in result["batch"]["items"]] == ["completed", "completed"]
    assert fixed.release_count == fixed.grasp_attempts == 2
    # One ranking burst + one camera health frame + three independent
    # stationary bursts. None of the motion checks may be coalesced.
    assert len(initial) == 21, initial
    delivered = {color: src for color, src, _ in fixed.releases}
    assert set(delivered) == {"green", "red"}
    remaining = next(xy for color, xy in stones if color == "green" and xy != delivered["green"])
    assert any(stone["xy"].tolist() == remaining for stone in fixed.stones)
    for color, _, landing in fixed.releases:
        slot = next(s for s in slots if s["color"] == color)
        assert math.dist(landing, slot["xy"]) + fixed.table["stone_radius_mm"] < 45
