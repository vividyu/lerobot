"""The R1 batch simulator cannot inherit motor control, camera handles, or an approval."""

from __future__ import annotations

import json
import math
import threading
from copy import deepcopy

import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend import color_task, grasp_angles, photo_planner, stress_scene
from studio.backend.color_planner import ColorPlanner
from studio.backend.color_sort import PREFIX, SortConfig, validate_config
from studio.backend.sort_stress import SCENARIOS
from studio.backend.table_config import fixed_template, template
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_grasp_angles import profiles
from tests.robots.test_nexarm_open_table import offline  # noqa: F401
from tests.robots.test_nexarm_round_order import _axis, _shape

pytestmark = pytest.mark.base


def _body(**overrides):
    return {
        "config": template("r1"),
        "mode": "screen",
        "rounds": 5,
        "scenario": "mixed",
        "seed": 42,
        **overrides,
    }


def _finish(api, sort, request):
    response = api.post("stress", json=request)
    assert response.status_code == 200, response.text
    handle = response.json()["id"]
    sort.stress.worker.join(100)
    report = api.get(f"stress/{handle}").json()
    assert report["phase"] == "completed", report["message"]
    assert api.get("stress").json() == {"job": None}
    json.dumps(report, allow_nan=False)
    return report


@pytest.mark.parametrize(
    "overrides",
    [
        {"seed": -1},
        {"rounds": 1001},
        {"rounds": 0},
        {"mode": "real"},
        {"scenario": "bogus"},
        {"confirmed": True},
        {"config": fixed_template("corner")},
    ],
)
def test_no_live_or_malformed_stress_request(offline, overrides):  # noqa: F811
    api, sort = offline
    assert api.post("stress", json=_body(**overrides)).status_code in (409, 422)
    assert not sort.stress.running() and not sort.path.exists()


def test_mixed_screen_and_replay_do_not_touch_the_live_workspace(offline, monkeypatch):  # noqa: F811
    api, sort = offline
    baseline = deepcopy(sort.state)
    monkeypatch.setattr(
        TableSimulation, "sort_segment", lambda *_: pytest.fail("quick screening cannot move")
    )
    result = _finish(api, sort, _body())
    rows = result["results"]
    assert [r["scenario"] for r in rows] == list(SCENARIOS)
    assert result["simulated"] and result["done"] == result["total"] == len(rows) == 5
    stats = result["stats"]
    assert stats["rounds"] == 5 and stats["stones"] == 15 and stats["attempts"] == 0
    assert 0 < stats["passed"] < stats["rounds"]
    assert stats["recognized"] == sum(r["recognized"] for r in rows)
    assert stats["assistance"] + stats["passed"] == 5
    assert all(group["rounds"] == 1 for group in result["groups"].values())
    assert rows[1]["shadow_strength"] > 0 and any(rows[2]["shift_px"])
    assert any(rows[4]["shift_px"]) and rows[4]["shadow_strength"] > 0
    reject = next(row for row in rows if not row["passed"])
    repeat = _finish(api, sort, _body(scenario=reject["scenario"], seed=reject["seed"], rounds=1))
    assert {**repeat["results"][0], "ms": 0} == {**reject, "ms": 0}
    assert api.post("stress/" + result["id"] + "/stop").status_code == 404
    assert baseline == sort.state and not sort.path.exists()


def test_stop_restores_only_private_snapshot_and_excludes_unfinished_round(offline, monkeypatch):  # noqa: F811
    api, sort = offline
    original = stress_scene.run_round
    waiting, release = threading.Event(), threading.Event()

    def gated(cfg, mode, kind, seed, cancel):
        if seed == 43:
            waiting.set()
            release.wait(20)
        return original(cfg, mode, kind, seed, cancel)

    monkeypatch.setattr(stress_scene, "run_round", gated)
    request = _body(rounds=1000)
    try:
        handle = api.post("stress", json=request).json()["id"]
        assert waiting.wait(20)
        state = api.get("stress").json()
        assert state["job"]["id"] == handle and state["job"]["done"] == 1
        assert state["config"] == request["config"]
        assert api.post("stress", json=request).status_code == 409
        assert api.post(f"stress/{handle}/stop").status_code == 200
    finally:
        release.set()
        sort.stress.stop()
        if sort.stress.worker:
            sort.stress.worker.join(10)
    report = api.get(f"stress/{handle}").json()
    assert report["phase"] == "stopped" and report["done"] == 1 and report["stats"]["stones"] == 3


def test_full_requires_physics_but_screen_does_not(offline, monkeypatch):  # noqa: F811
    api, sort = offline
    monkeypatch.setattr(photo_planner, "mj", None)
    assert api.post("stress", json=_body(mode="full")).status_code == 409
    report = _finish(api, sort, _body(rounds=1))
    assert report["stats"]["recognized"] == 3


@pytest.mark.skipif(photo_planner.mj is None, reason="requires MuJoCo")
def test_complete_virtual_round_checks_three_placements_without_hardware(offline):  # noqa: F811
    api, sort = offline
    report = _finish(api, sort, _body(rounds=1, mode="full"))
    row = report["results"][0]
    assert row["passed"] and row["completed"] == row["first_ok"] == row["attempts"] == 3, row
    assert sorted(row["order"]) == [1, 2, 3]
    assert not sort.path.exists() and sort.state["config"] is None


def test_rotated_obstacle_blocks_the_reviewed_approach_without_centroid_change():
    cfg = {**template("r1"), "adaptive_pick": True}
    before = {"items": [{**_shape([200, -105], [1, 0], 21, 21, 10), "color": "green"}]}
    after = {"items": [{**_shape([200, -105], [0, 1], 21, 21, 10), "color": "green"}]}
    color_task.check_neighbors(before, before, cfg)
    with pytest.raises(color_task.NeighborChanged):
        color_task.check_neighbors(before, after, cfg)


def test_advanced_pick_requires_r1_and_keeps_the_original_observation():
    with pytest.raises(ValueError):
        validate_config(SortConfig.model_validate({**fixed_template("corner"), "adaptive_pick": True}))
    cfg = validate_config(SortConfig.model_validate({**template("r1"), "adaptive_pick": True}))
    sim = TableSimulation(cfg)
    arm = ColorPlanner(sim.cal, sim.limits, None, cfg)
    xy = [185.0, -120.0]
    stone = {**_shape(xy, _axis(arm, xy), 14, 22, 8), "color": "green"}
    original = deepcopy(stone)
    offsets = grasp_angles.point_candidates(arm, stone)
    assert len(offsets) >= 5 and offsets[0] == [0, 0]
    assert all(math.hypot(*v) <= 3 for v in offsets)
    assert grasp_angles.measure(arm, stone)[1] < 0
    plan = max(offsets, key=lambda v: grasp_angles.measure(arm, stone, offset=v)[1])
    assert grasp_angles.measure(arm, stone, offset=plan)[1] > 0
    private = grasp_angles.planned_scene({"stone": stone}, {"offset_mm": plan})
    assert stone == original and private["stone"]["observed_xy"] == xy
    assert private["stone"]["xy"] != xy
    assert not sim.writes


@pytest.mark.skipif(photo_planner.mj is None, reason="requires MuJoCo")
def test_wrist_correction_keeps_the_approved_offset_and_rechecks_every_step(monkeypatch):
    cfg = {**template("r1"), "adaptive_pick": True, "roll_tick": 1707}
    sim = TableSimulation(cfg)
    sim.set_stones([("green", [185, -130])])
    offset = [1.5, 0.0]
    monkeypatch.setattr(grasp_angles, "point_candidates", lambda *args: [offset])
    report = sim.run()
    assert report["phase"] == "completed", report["message"]
    assert report["grasp_plan"]["offset_mm"] == offset and report["corrections"]
    assert sim.release_count == 1 and sim.grasp_attempts == 1
    assert report["initial"]["scene"]["stone"].get("pick_offset_mm") is None
    assert sim.pick_error < 2.5


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_adaptive_round_keeps_slot_bindings_and_replans_with_oem_simulator(rig, fixed):  # noqa: F811
    fixed.cfg.update(adaptive_pick=True, grasp_profiles=profiles(1707, 1365, 1536))
    original = deepcopy(fixed.cfg)
    stones = [("green", [140.3, -80]), ("red", [230.3, -80]), ("brown", [185.3, -175])]
    slots = _approve(rig, fixed, stones)
    result = _wait(rig)
    assert result["phase"] == "completed" and fixed.release_count == 3, result["message"]
    assert result["config"] == original and result["grasp_plan"]["point_count"] >= 5
    assert len(result["order_plan"]["alternatives"]) == 2  # two remaining, re-ranked after first drop
    assert result["order_plan"]["reason"]
    destinations = {s["color"]: s["xy"] for s in slots}
    assert {s[0] for s in fixed.releases} == set(destinations)
    for color, _, landed in fixed.releases:
        assert math.dist(destinations[color], landed) <= 15


def test_gateway_blocks_real_actions_until_stress_job_is_stopped(rig):  # noqa: F811
    """Use the real middleware over an isolated virtual OEM device."""
    response = rig.post("stress", **_body(rounds=1000))
    assert response.status_code == 200, response.text
    job = response.json()["id"]
    try:
        assert rig.api.get(PREFIX + "/stress").json()["job"]["id"] == job
        for path in (PREFIX + "/auto", PREFIX + "/start", "/api/motion/jog", "/api/jobs/start"):
            blocked = rig.api.post(path, json={})
            assert blocked.status_code == 409 and "压力测试" in blocked.json()["detail"]
        assert rig.post("stress/" + job + "/stop").status_code == 200
    finally:
        rig.task.stress.stop()
        rig.task.stress.worker.join(10)
    assert rig.api.get(PREFIX + "/stress/" + job).json()["phase"] == "stopped"
    assert CMD_WRITE_POS not in rig.sim.history
