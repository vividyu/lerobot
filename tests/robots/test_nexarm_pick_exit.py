"""R1 low empty return after a pickup interruption. No hardware or running server."""

import math
import threading
import time

import pytest

from studio.backend import table_config
from studio.backend.table_return import TableReturn
from studio.backend.table_sim import TableSimulation
from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_collision_only_mode import _configure_relaxed_sim
from tests.robots.test_nexarm_color_joint import rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _goals, _standby
from tests.robots.test_nexarm_vision import arm, desktop, engine, plan_return, set_home, wait  # noqa: F401

pytestmark = [pytest.mark.base, engine]

LOW = [1313, 1629, 1769, 2410, 2054, 1553]
JOG = [1314, 1643, 1768, 2409, 2054, 1553]
HOME = [968, 3045, 1071, 2073, 2050, 1553]
HIGH = [968, 3045, 1231, 2073, 2050, 1553]


def config():
    cfg = table_config.r1_template()
    cfg["collision_only_mode"] = True
    cfg["table"].update(surveyed=True, obstacles=[])
    return cfg


def motion(cfg):
    sim = TableSimulation(cfg)
    return TableReturn({"cal": sim.cal, "limits": sim.limits, "home": HOME}, cfg)


@pytest.mark.parametrize("start", [LOW, JOG])
@pytest.mark.parametrize("goal", [HOME, HIGH])
def test_pick_exit_then_replan_from_encoder(start, goal):
    ret = motion(config())
    before = ret.world.clearance(start, ignore_arm_self=True)
    assert before[0] < 0 and "取料区" in before
    plan = ret.plan(start, goal, threading.Event(), high_home=goal == HIGH)
    assert plan["pick_exit"] and not plan["elbow_departure"] and plan["min_clearance_mm"] >= 5
    frames = plan["frames"]
    moved = [*start[:4], start[4] + 1, start[5] + 1]
    ret.confirm(moved, frames)
    assert frames[0] == moved and ret.lift_end
    origin = ret.planner.tcp(moved)
    for q in frames[1:ret.lift_end]:
        assert q[0] == moved[0] and q[4:] == moved[4:]
        assert math.dist(ret.planner.tcp(q)[:2], origin[:2]) < 1
        ret.feedback(q, q)
    top = frames[ret.lift_end]
    measured = [*top[:5], top[5] + 12]
    measured[1] -= 5
    suffix = ret.feedback(top, measured, checkpoint=True)
    assert suffix[0] == measured and suffix[-1] == [*goal[:5], measured[5]]
    assert all(q[5] == measured[5] for q in suffix)
    assert ret.world.clearance(start, ignore_arm_self=True) == before
    assert all(ret.world.clearance(q, ignore_arm_self=True)[0] > 0.005 for q in suffix)
    for q in suffix[1:]:
        ret.feedback(q, q)
    ret.feedback(suffix[-1], suffix[-1], final=True)


@pytest.mark.parametrize("problem", ["frozen", "not_clear", "sideways", "closing", "cancel", "missing_checkpoint"])
def test_no_transfer_on_failed_lift(problem):
    ret = motion(config())
    event = threading.Event()
    frames = ret.plan(LOW, HOME, event)["frames"]
    ret.confirm(LOW, frames)
    top = frames[ret.lift_end]
    actual = LOW.copy()
    if problem == "not_clear":
        actual = frames[10]
        assert ret.planner.tcp(actual)[2] > ret.planner.tcp(LOW)[2]
    if problem == "sideways":
        actual[0] += 45
    if problem == "closing":
        actual = [*top[:5], 1950]
    if problem == "cancel":
        actual = top
        event.set()
    with pytest.raises((InterruptedError, RuntimeError, ValueError)):
        ret.feedback(top, actual, checkpoint=True, final=problem == "missing_checkpoint")


def test_low_return_still_checks_real_obstacles_and_strict_mode():
    cfg = config()
    cfg["collision_only_mode"] = False
    with pytest.raises(ValueError, match="取料区"):
        motion(cfg).plan(LOW, HIGH, threading.Event(), high_home=True)
    cfg = config()
    # Camera shell passes this point during the lift. The initial pose alone is clear of it.
    cfg["table"]["obstacles"] = [[210, -110, 95, 220, -100, 105]]
    ret = motion(cfg)
    assert ret._inside_pick_volume(LOW)
    with pytest.raises(ValueError, match="camera_link 与 固定障碍物"):
        ret.plan(LOW, HIGH, threading.Event(), high_home=True)


@pytest.mark.parametrize("fault", ["none", "comm", "frozen", "j2_stuck", "estop"])
def test_api_requires_empty_jaws_before_low_return(desktop, fault):  # noqa: F811
    api, bus, dev, sorting = desktop
    cfg = config()
    setup = api.post("/api/color-sort/calibrate", json={"config": cfg, "confirmed": True})
    assert setup.status_code == 200, setup.text
    set_home(bus, HOME.copy())
    dev.actual = LOW.copy()
    sorting.publish(possible_load=True)
    plan = plan_return(api, bus)
    assert plan.get("pick_exit") and plan["executable"], plan.get("message")
    body = {"plan_id": plan["plan_id"]}
    url = "/api/photo-pose/execute"
    assert api.post(url, json=body).status_code == 409
    assert not dev.writes and sorting.state["possible_load"]
    if fault == "comm":
        dev.fault = "comm"
    elif fault == "frozen":
        dev.write_positions = lambda q: dev.writes.append(q.copy())
    elif fault == "j2_stuck":
        def jam_shoulder(q):
            dev.writes.append(q.copy())
            dev.actual = q.copy()
            dev.actual[1] = LOW[1]

        dev.write_positions = jam_shoulder
    bus._snapshot.ts = time.time()
    accepted = api.post(url, json={**body, "confirmed_pick_exit": True})
    assert accepted.status_code == 200, accepted.text
    if fault == "estop":
        deadline = time.monotonic() + 2
        while len(dev.writes) < 5 and time.monotonic() < deadline:
            time.sleep(0.01)
        bus.estop()
        stopped_at = len(dev.writes)
    result = wait(api, plan["plan_id"])
    if fault == "none":
        assert result["state"] == "completed", result["message"]
        assert dev.writes[-1] == HOME
    else:
        assert result["state"] != "completed"
        assert dev.writes and all(q[0] == LOW[0] for q in dev.writes)
        if fault == "comm":
            assert len(dev.writes) == 1 and bus.get_snapshot()["estop"]
        if fault == "estop":
            assert len(dev.writes) == stopped_at and bus.get_snapshot()["estop"]
        if fault == "j2_stuck":
            assert dev.actual[1] == LOW[1] and dev.actual[2:4] != LOW[2:4]
            assert any(q[1] != LOW[1] for q in dev.writes)


def test_low_exit_oem_with_radio_leader_and_trays(rig):  # noqa: F811
    """Use only the in-memory bus, simulated radio and OEM C++ AT32 feedback."""
    fixed = TableSimulation(config())
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    fixed.q = LOW.copy()
    rig.sim.step("POSE " + " ".join(map(str, LOW)))
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text
    api, bus = rig.api, rig.mgr
    url = "/api/photo-pose"
    headers = {"X-NexArm-Session": str(v1.session(bus)), "X-NexArm-Page": v1.PAGE}

    def pulse():
        assert api.post(v1.PULSE, json=rig.identity()).json()["ok"]
        bus._service_v1()

    pulse()
    bus._snapshot.ts = time.time()
    planned = api.post(url + "/plan-return", json={"destination": "high_home"}, headers=headers)
    assert planned.status_code == 200, planned.text
    token = planned.json()["plan_id"]
    route = url + "/plan/" + token

    def poll():
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            result = api.get(route).json()
            if result["state"] not in ("planning", "executing"):
                return result
            pulse()
            time.sleep(0.08)
        pytest.fail("OEM low return timed out")

    plan = poll()
    assert plan.get("pick_exit") and plan["executable"] and not _goals(rig), plan["message"]
    pulse()
    bus._snapshot.ts = time.time()
    accepted = api.post(url + "/execute", headers=headers, json={"plan_id": token, "confirmed_pick_exit": True})
    assert accepted.status_code == 200, accepted.text
    result = poll()
    assert result["state"] == "completed", result["message"]
    goals = _goals(rig)
    assert goals[-1] == HIGH and rig.sim.step("STEP 0")["pos"] == HIGH
    assert all(q[5] == LOW[5] for q in goals)
    first_turn = next(i for i, q in enumerate(goals) if q[0] != LOW[0])
    assert first_turn > 0
    assert motion(fixed.cfg).planner.tcp(goals[first_turn - 1])[2] >= fixed.cfg["transit_z"] - 2
