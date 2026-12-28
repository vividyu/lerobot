"""Folded standby, motionless preflight and J6-only opening on the OEM simulator."""

import math
import struct
import threading

import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend import table_config, table_sim, table_unfold
from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_contest_joint import _wait
from tests.robots.test_nexarm_fixed_joint import _approval, fixed, rig  # noqa: F401

pytestmark = pytest.mark.base

HOME = [968, 3045, 1071, 2073, 2050, 2599]
OPEN = 1195
STEP = table_unfold.OPEN_STEP


def _sim():
    cfg = table_config.r1_template()
    cfg["table"].update(contest_stones=True, contest_third="taupe", start_ticks=HOME.copy())
    return table_sim.TableSimulation(cfg)


def test_midway_jaw_collision_blocks_the_first_write():
    sim = _sim()
    # Both endpoints clear this obstacle. Only the moving left finger hits it.
    sim.table["obstacles"] = [[-6, 22, 160, -5, 23, 161]]
    result = sim.run(allow_folded_open=True)
    assert result["phase"] == "error" and "固定障碍物" in result["message"], result["message"]
    assert STEP in result["message"]
    assert sim.writes == 0 and sim.q == HOME
    assert sim.planner.world.clearance(HOME)[0] > 0.005
    assert sim.planner.world.clearance([*HOME[:5], OPEN])[0] > 0.005
    assert sim.planner.world.clearance([*HOME[:5], 1900])[0] < 0


@pytest.mark.parametrize("scenario", ["unknown", "later_obstacle", "no_permission"])
def test_closed_jaw_does_not_authorise_an_unchecked_departure(scenario):
    sim = _sim()
    if scenario == "unknown":
        sim.q[4] += 220
    if scenario == "later_obstacle":
        sim.table["obstacles"] = [[100, -20, 270, 120, 15, 380]]
    result = sim.run(allow_folded_open=scenario != "no_permission")
    assert result["phase"] == "error" and not sim.writes, result["message"]
    expected = {"unknown": "折叠范围", "later_obstacle": "固定障碍物", "no_permission": "空爪"}
    assert expected[scenario] in result["message"]


@pytest.mark.parametrize("fault", ["blocked", "cancel", "camera", "settled"])
def test_only_measured_open_jaws_can_move_the_elbow(monkeypatch, fault):
    sim = _sim()
    feedback = sim.fixed_feedback
    jaw_goals, elbow_goals = [], []

    def observe(step, goal):
        actual = feedback(step, goal)
        if step == STEP:
            jaw_goals.append(goal)
            if fault == "blocked":
                actual[5] = HOME[5]
            elif fault == "cancel":
                sim.cancel.set()
            elif fault == "camera":
                sim.front.stopped.set()
            else:
                actual[5] = max(goal[5], OPEN + 33)
        elif step == table_unfold.STEPS[0]:
            elbow_goals.append(goal)
        # fixed_feedback returns a copy. Inject into the simulated encoder too.
        sim.q = actual.copy()
        return actual

    monkeypatch.setattr(sim, "fixed_feedback", observe)
    result = sim.run(allow_folded_open=True)
    assert jaw_goals and all(q[:5] == HOME[:5] for q in jaw_goals)
    if fault == "settled":
        assert result["phase"] == "completed", result["message"]
        assert elbow_goals and all(q[5] == OPEN + 33 for q in elbow_goals)
        assert sim.release_count == 1
    else:
        assert result["phase"] == "error" and not elbow_goals
        assert not sim.release_count and not sim.grasp_attempts
        assert {"blocked": "J6", "cancel": "停止", "camera": "双摄"}[fault] in result["message"]


def _standby(rig, scene):
    scene.q = HOME.copy()
    rig.sim.step("POSE " + " ".join(map(str, HOME)))
    rig.sim.step(v1.LEADER)


def _goals(rig):
    return [list(struct.unpack("<6h", data)) for cmd, data in rig.sim.payloads if cmd == CMD_WRITE_POS]


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("mode", ["batch", "manual"])
def test_closed_standby_oem_cycle_opens_before_elbow_and_releases(rig, fixed, mode):  # noqa: F811
    _standby(rig, fixed)
    fixed.table.update(contest_stones=True, contest_third="taupe")
    stones = [("green", [204, -102]), ("red", [149, -155]), ("brown", [223, -168])]
    fixed.set_stones(stones if mode == "batch" else stones[:1])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200
    if mode == "manual":
        scan = rig.post("scan", color="green").json()
        assert rig.post("plan", scan_id=scan["scan_id"]).status_code == 200
        plan = _wait(rig)
        assert plan["phase"] == "ready" and plan["steps"][0] == STEP
        assert not _goals(rig)
        response = rig.post("start", plan_id=plan["plan_id"], confirmed=True, allow_folded_open=True)
    else:
        response = rig.post(
            "auto", colors=[s[0] for s in stones], confirmed=True, allow_folded_open=True,
            calibration_id=saved.json()["calibration_id"],
        )
    assert response.status_code == 200
    result = _wait(rig)
    assert result["phase"] == "completed", (result["step"], result["message"])
    assert fixed.release_count == fixed.grasp_attempts == (3 if mode == "batch" else 1), result["batch"]
    # A target with little finger clearance may be deferred until its neighbour leaves.
    slots = {s["color"]: s for s in fixed.table["destinations"]}
    assert {c for c, _, _ in fixed.releases} == (set(slots) if mode == "batch" else {"green"})
    for color, source, xy in fixed.releases:
        assert source == dict(stones)[color]
        assert math.dist(xy, slots[color]["xy"]) < 10
    goals = _goals(rig)
    first_arm = next(i for i, q in enumerate(goals) if q[:5] != HOME[:5])
    assert first_arm > 1 and goals[first_arm - 1][5] == OPEN
    assert goals[first_arm][2] > HOME[2] and goals[first_arm][5] == OPEN
    assert all(a[5] >= b[5] for a, b in zip(goals[:first_arm], goals[1:first_arm + 1], strict=True))


def test_opening_consent_cannot_clear_possible_load_or_grant_future_tasks(rig, fixed):  # noqa: F811
    _standby(rig, fixed)
    rig.task.publish(possible_load=True)
    assert rig.post("auto", **_approval(rig), allow_folded_open=True).status_code == 409
    assert rig.task.status()["possible_load"] and not _goals(rig)
    assert rig.post("auto", **_approval(rig), confirmed_empty=True).status_code == 200
    result = _wait(rig)
    assert result["phase"] == "error" and "空爪" in result["message"]
    assert not _goals(rig)


def test_oem_estop_during_opening_prevents_elbow_and_all_subsequent_writes(rig, fixed, monkeypatch):  # noqa: F811
    _standby(rig, fixed)
    sim = rig.sim
    write = sim.write

    def pause_halfway(data):
        if data[4] == CMD_WRITE_POS and struct.unpack("<6h", data[5:-1])[5] <= (HOME[5] + OPEN) // 2:
            sim.pause = CMD_WRITE_POS
        return write(data)

    monkeypatch.setattr(sim, "write", pause_halfway)
    stop = threading.Thread(target=rig.api.post, args=(v1.STOP,))
    try:
        assert rig.post("auto", **_approval(rig), allow_folded_open=True).status_code == 200
        # Keep the normal control lease alive right up to the interruption.
        _wait(rig, until_pause=True)
        assert sim.paused.is_set(), rig.task.status()["message"]
        assert rig.task.status()["step"] == STEP
        sent = _goals(rig)
        assert len(sent) > 1 and OPEN < sent[-1][5] < HOME[5]
        assert all(q[:5] == HOME[:5] for q in sent)
        stop.start()
        assert rig.mgr._estop_requested.wait(2)
    finally:
        sim.resume.set()
    stop.join(5)
    rig.mgr._motion_thread.join(5)
    assert not rig.mgr._motion_thread.is_alive()
    assert rig.mgr.get_snapshot()["estop"]
    assert _goals(rig) == sent
    assert not fixed.release_count and not fixed.grasp_attempts
    assert rig.task.status()["phase"] in {"error", "stopped"}
