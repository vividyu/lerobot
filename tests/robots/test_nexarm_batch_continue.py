"""Single-stone misses under the OEM simulator, with in-memory USB and synthetic cameras."""

from __future__ import annotations

import math
import sys
from types import ModuleType

import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend.sort_round import PickMiss, SortRound
from studio.backend.table_config import template
from studio.backend.table_sim import TableSimulation
from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_collision_only_mode import _configure_relaxed_sim
from tests.robots.test_nexarm_color_joint import Scene
from tests.robots.test_nexarm_contest_joint import _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _standby

pytestmark = pytest.mark.base


def test_unhandled_alignment_fault_never_advances_a_round() -> None:
    batch = SortRound(template("r1"), ["green", "red"])
    tried = []

    def fail(item: dict) -> None:
        tried.append(item["number"])
        raise PickMiss("仍在低位")

    with pytest.raises(PickMiss):
        batch.run(fail, lambda: None, lambda **kwargs: None)
    assert tried == [1]
    assert not batch.delivered


def _start(rig: Scene, fixed: TableSimulation, colors: list[str]) -> dict:  # noqa: F811
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.set_stones([("green", [164.0, -180.0]), ("red", [219.0, -95.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]
    accepted = rig.post(
        "auto", colors=colors, calibration_id=saved.json()["calibration_id"],
        confirmed=True, allow_folded_open=True,
    )
    assert accepted.status_code == 200, accepted.text[:300]
    return _wait(rig)


def _module(rig: Scene) -> ModuleType:  # noqa: F811
    # TestClient may have imported backend under a different package prefix.
    return sys.modules[type(rig.task).__module__]


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("colors", [["green", "red"], ["green"]])
def test_missed_low_pick_withdraws_then_preflights_remaining_colour(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, colors: list[str],  # noqa: F811
) -> None:
    mod = _module(rig)
    move = mod.ColorCycle.move
    prepare = rig.task._prepare_auto
    attempts, starts, retreat = [], [], []

    def observe(*args, **kwargs):
        starts.append((rig.task.state["color"], list(fixed.q)))
        return prepare(*args, **kwargs)

    def miss(cycle, step, *args, **kwargs):
        if step == "合爪":
            attempts.append(cycle.color)
            if cycle.color == "green":
                retreat.append(cycle.planner.tcp(cycle.bus.sort_read()))
                # A third requested correction must go through the real budget
                # and cycle error classification rather than a fabricated return.
                mod.wrist_servo.check_budget([0, 0], [[4, 0], [4, 0]], [14, 0], [6, 0])
        actual = move(cycle, step, *args, **kwargs)
        if step == "空夹撤离":
            retreat.append(cycle.planner.tcp(actual))
        return actual

    monkeypatch.setattr(rig.task, "_prepare_auto", observe)
    monkeypatch.setattr(mod.ColorCycle, "move", miss)
    result = _start(rig, fixed, colors)
    assert result["phase"] == "completed", (result["message"], result["batch"])
    assert len(retreat) == 2 and retreat[0][2] < 10 and retreat[1][2] > 45, retreat
    assert math.dist(retreat[0][:2], retreat[1][:2]) < 2
    assert attempts == colors and [s[0] for s in starts] == colors
    assert not result["possible_load"] and not rig.task.load_marker.exists()
    batch = result["batch"]
    missed = batch["items"][0]
    assert missed["state"] == "skipped" and missed["rechecks"] == 0
    assert "纠偏 2 次" in missed["reason"] and 1 not in rig.task.round.delivered
    assert batch["can_resume"]
    if len(colors) == 2:
        assert rig.task.planner.tcp(starts[1][1]) == retreat[1]
        assert batch["items"][1]["state"] == "completed"
        assert fixed.grasp_attempts == 1 and [e["slot_id"] for e in fixed.release_events] == [2]
    else:
        assert fixed.grasp_attempts == 0 and not fixed.release_events
        assert rig.task.planner.tcp(fixed.q) == retreat[1]


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("fault", ["estop", "serial", "load", "collision", "stall"])
def test_miss_cannot_mask_unsafe_handoff(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, fault: str,  # noqa: F811
) -> None:
    mod = _module(rig)
    writes = []

    def blocked(cycle, hover):
        writes.append(rig.sim.history.count(CMD_WRITE_POS))
        if fault == "estop":
            rig.api.post(v1.STOP)
        elif fault == "serial":
            rig.sim.drop = 96
        elif fault == "load":
            rig.task.publish(possible_load=True)
        elif fault == "collision":
            # Add real MuJoCo geometry at the actual jaw, not a mocked exception.
            x, y, _ = cycle.planner.tcp(hover)
            cycle.planner.cfg = {
                **cycle.cfg, "table": {
                    **cycle.cfg["table"], "obstacles": [[x - 60, y - 60, 0, x + 60, y + 60, 130]],
                },
            }
            cycle.planner.world = None
            cycle.planner.set_scene(cycle.scene)
        else:
            monkeypatch.setattr(fixed, "fixed_feedback", lambda step, goal: list(hover))
        raise mod.PickMiss("本块对准失败")

    monkeypatch.setattr(mod.ColorCycle, "align", blocked)
    result = _start(rig, fixed, ["green", "red"])
    assert len(writes) == 1 and writes[0] > 0
    assert result["phase"] in ("error", "stopped"), result["message"]
    assert all(item["state"] == "interrupted" for item in result["batch"]["items"])
    assert fixed.grasp_attempts == 0 and not fixed.release_events
    if fault != "stall":
        assert rig.sim.history.count(CMD_WRITE_POS) == writes[0]
    if fault == "estop":
        assert rig.mgr.get_snapshot()["estop"]
    if fault == "load":
        assert result["possible_load"] and rig.task.load_marker.exists()
    if fault == "collision":
        assert result["risk"] and result["risk"]["distance_mm"] <= 0, result["message"]


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_failed_reopening_after_empty_probe_keeps_load_marker(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    feedback = fixed.fixed_feedback
    steps: set[str] = set()

    def jam(step: str, goal: list[int]) -> list[int]:
        steps.add(step)
        fixed.scenario = "empty"
        if step == "空夹张开":
            return list(fixed.q)
        return feedback(step, goal)

    monkeypatch.setattr(fixed, "fixed_feedback", jam)
    result = _start(rig, fixed, ["green", "red"])
    assert result["phase"] == "error" and result["possible_load"], result["message"]
    assert rig.task.load_marker.exists() and fixed.grasp_attempts == 1
    assert "空夹张开" in steps and not steps.intersection({"搬运至 B 点", "松爪", "空夹撤离"})
    assert all(item["state"] == "interrupted" for item in result["batch"]["items"])
