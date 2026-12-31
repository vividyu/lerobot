"""R1 low empty return after a pickup interruption. No hardware or running server."""

import math
import threading
import time

import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend import table_config
from studio.backend.bus_manager import ReplannedLift
from studio.backend.table_return import MAX_EXIT_REPLANS, TableReturn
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
# Last measured open gripper pose from the 21st report. Withdrawal faults below are injected.
R21_LOW = [1389, 1489, 2158, 2641, 2046, 1199]


def config():
    cfg = table_config.r1_template()
    cfg["collision_only_mode"] = True
    cfg["table"].update(surveyed=True, obstacles=[])
    return cfg


def test_manual_cancel_reaches_plan_even_when_sorting_reports_busy(rig, monkeypatch):  # noqa: F811
    # A concurrent transition may prevent starting a task, never stopping one.
    monkeypatch.setattr(rig.task, "busy", lambda: True)
    response = rig.api.post("/api/photo-pose/cancel", json={"plan_id": "already-consumed"})
    assert response.status_code == 404 and "规划已失效" in response.json()["detail"]
    assert not _goals(rig)


def motion(cfg):
    sim = TableSimulation(cfg)
    return TableReturn({"cal": sim.cal, "limits": sim.limits, "home": HOME}, cfg)


@pytest.mark.parametrize("high", [False, True])
@pytest.mark.parametrize("shoulder,grip", [(1477, 1199), (1489, 2833), (1460, 1199)])
def test_manual_low_return_preserves_physical_board_and_aperture(high, shoulder, grip):
    cfg = config()
    sim = TableSimulation(cfg)
    env = {"cal": sim.cal, "limits": sim.limits, "home": HOME}
    ret = TableReturn(env, cfg, manual=True)
    assert "取料区" not in ret.world.names and "底板右侧" in ret.world.names
    start = [R21_LOW[0], shoulder, *R21_LOW[2:5], grip]
    target = [*(HIGH if high else HOME)[:5], grip]
    if shoulder == 1460:
        with pytest.raises(ValueError, match="净距"):
            ret.plan_manual(start, target, threading.Event(), high_home=high)
        return
    result = ret.plan_manual(start, target, threading.Event(), high_home=high)
    assert result["pick_exit"] and result["frames"][-1] == target
    assert all(q[5] == grip for q in result["frames"])
    if shoulder == 1477:
        assert result["vertical_retry"] and 1 <= result["min_clearance_mm"] < 5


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
        # Partial progress can only authorize more lift, never side travel.
        extra = ret.feedback(top, actual, checkpoint=True)
        assert isinstance(extra, ReplannedLift)
        assert extra.frames[0] == actual and ret._inside_pick_volume(actual)
        assert all(q[0] == actual[0] and q[4:] == actual[4:] for q in extra.frames)
        assert not ret._inside_pick_volume(extra.frames[-1])
        top = extra.frames[-1]  # a second checkpoint with no further progress must stop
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


@pytest.mark.parametrize("destination", [HOME, HIGH])
@pytest.mark.parametrize("index,axis,offset", [(18, 2, -21), (15, 1, -21), (54, 0, -15)])
def test_r21_corrected_lift_preserves_vertical_axis_until_measured_handover(destination, index, axis, offset):
    ret = motion(config())
    start = R21_LOW.copy()
    goal = [*destination[:5], start[5]]
    frames = ret.plan(start, goal, threading.Event(), high_home=destination == HIGH)["frames"]
    ret.confirm(start, frames)
    cmd = frames[index]
    actual = cmd.copy()
    actual[axis] += offset
    measured = [*actual[:5], actual[5] + 1]
    tcp = ret.planner.tcp
    origin = tcp(measured)
    assert math.dist(origin[:2], tcp(start)[:2]) > 5 or origin[2] < tcp(start)[2] - 2
    replacement = ret.feedback(cmd, actual, settled_read=lambda: measured)
    assert isinstance(replacement, ReplannedLift)
    lift = replacement.frames
    assert lift[0] == measured
    assert (len(lift) > 1) == (index < 54)
    for pose in lift:
        assert pose[0] == measured[0] and pose[4:] == measured[4:]
        assert math.dist(tcp(pose)[:2], origin[:2]) <= 1
        ret.feedback(pose, pose)
    assert tcp(lift[-1])[2] >= 79
    suffix = ret.feedback(lift[-1], lift[-1], checkpoint=True)
    assert suffix[0] == lift[-1] and suffix[-1] == [*goal[:5], measured[5]]
    assert min(ret.world.clearance(q, ignore_arm_self=True)[0] for q in suffix) > 0.005


@pytest.mark.parametrize("fault", ["transient", "disconnect", "estop", "jaw", "stalled"])
def test_r21_reread_before_replacing_lift(fault):
    ret = motion(config())
    event = threading.Event()
    frames = ret.plan(R21_LOW, [*HOME[:5], R21_LOW[5]], event)["frames"]
    ret.confirm(R21_LOW, frames)
    cmd = frames[18]
    drift = cmd.copy()
    drift[2] -= 21
    rereads = []

    def settle():
        rereads.append(True)
        if fault == "disconnect":
            raise OSError("simulated missing reply")
        if fault == "estop":
            event.set()
        if fault == "jaw":
            return [*drift[:5], 1980]
        return cmd if fault == "transient" else drift

    if fault == "transient":
        assert ret.feedback(cmd, drift, settled_read=settle) is None
        assert ret.previous == cmd
    elif fault == "stalled":
        drift = R21_LOW.copy()
        drift[0] += 15
        continuation = ret.feedback(cmd, drift.copy(), settled_read=settle)
        drift = drift.copy()
        drift[0] += 15
        with pytest.raises(RuntimeError, match="未检测到上升"):
            ret.feedback(continuation.frames[12], drift.copy(), settled_read=settle)
    else:
        with pytest.raises((InterruptedError, OSError, RuntimeError), match="取消|missing reply|开度"):
            ret.feedback(cmd, drift, settled_read=settle)
    assert rereads


def test_r21_continuous_drift_cannot_replan_forever():
    ret = motion(config())
    frames = ret.plan(R21_LOW, [*HOME[:5], R21_LOW[5]], threading.Event())["frames"]
    ret.confirm(R21_LOW, frames)
    for i in range(MAX_EXIT_REPLANS + 1):
        cmd = frames[15]
        drift = cmd.copy()
        drift[0] += -15 if i % 2 else 15
        if i == MAX_EXIT_REPLANS:
            with pytest.raises(RuntimeError, match="多次从实测位置抬升"):
                ret.feedback(cmd, drift, settled_read=drift.copy)
        else:
            frames = ret.feedback(cmd, drift, settled_read=drift.copy).frames
            assert frames[0] == drift


@pytest.mark.parametrize("fault", ["write_loss", "estop", "cancel", "disconnect", "mode", "torque"])
def test_r21_protection_during_manual_withdrawal(desktop, monkeypatch, fault):  # noqa: F811
    api, bus, dev, _ = desktop
    assert api.post("/api/color-sort/calibrate", json={"config": config(), "confirmed": True}).status_code == 200
    set_home(bus, HOME.copy())
    dev.actual = R21_LOW.copy()
    plan = plan_return(api, bus, "high_home")
    assert plan["pick_exit"] and plan["executable"]
    write = dev.write_positions
    body = {"plan_id": plan["plan_id"]}

    def inject(q):
        # Simulate a loss of authority just as command 18 leaves the transport.
        write(q)
        if len(dev.writes) != 18:
            return
        if fault == "write_loss":
            raise OSError("simulated serial write failure")
        if fault == "estop":
            bus.estop()
        elif fault == "cancel":
            assert api.post("/api/photo-pose/cancel", json=body).status_code == 200
        elif fault == "disconnect":
            bus._snapshot.follower_connected = False
        elif fault == "mode":
            bus._snapshot.sync_mode = "espnow"
        elif fault == "torque":
            bus._snapshot.torque_enabled = False

    monkeypatch.setattr(dev, "write_positions", inject)
    bus._snapshot.ts = time.time()
    assert api.post("/api/photo-pose/execute", json=body).status_code == 200
    result = wait(api, plan["plan_id"])
    assert result["state"] in {"failed", "cancelled"}
    if fault in {"estop", "write_loss"}:
        assert bus.get_snapshot()["estop"]
    if fault == "cancel":
        assert result["state"] == "cancelled"
    assert len(dev.writes) == 18 and all(q[0] == R21_LOW[0] for q in dev.writes)


@pytest.mark.parametrize("fault", ["none", "comm", "frozen", "j2_stuck"])
def test_manual_return_keeps_load_marker_and_reports_final_measurement(desktop, fault):  # noqa: F811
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
    assert not dev.writes and sorting.state["possible_load"]
    load_id = sorting.status()["load_id"]
    reads = []
    read = dev.read_positions

    def record(**kwargs):
        reads.append(len(dev.writes))
        return read(**kwargs)

    dev.read_positions = record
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
    accepted = api.post(url, json=body)
    assert accepted.status_code == 200, accepted.text
    result = wait(api, plan["plan_id"])
    assert dev.writes[-1] == HOME and all(q[5] == LOW[5] for q in dev.writes)
    assert reads == [0, len(dev.writes)]
    assert sorting.state["possible_load"] and sorting.status()["load_id"] == load_id
    if fault == "comm":
        assert result["state"] in {"failed", "cancelled"} and bus.get_snapshot()["estop"]
        return
    assert result["state"] == "completed", result["message"]
    report = bus.get_snapshot()["last_motion_report"]
    expected = {"none": HOME, "frozen": LOW, "j2_stuck": [HOME[0], LOW[1], *HOME[2:]]}[fault]
    assert report["target"] == HOME and report["actual"] == expected
    assert report["diffs"] == [a - b for a, b in zip(expected, HOME, strict=True)]
    assert report["precision_ok"] == (fault == "none")


@pytest.mark.parametrize("destination,fault", [
    ("high_home", "none"), ("home", "drift"), ("high_home", "drift"), ("home", "short"),
])
def test_low_exit_oem_with_radio_leader_and_trays(rig, monkeypatch, destination, fault):  # noqa: F811
    """Use only the in-memory bus, simulated radio and OEM C++ AT32 feedback."""
    fixed = TableSimulation(config())
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    start = LOW if fault == "none" else R21_LOW
    fixed.q = start.copy()
    rig.sim.step("POSE " + " ".join(map(str, start)))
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
    planned = api.post(url + "/plan-return", json={"destination": destination}, headers=headers)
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
    actual_start = start.copy()
    injected = []
    if fault != "none":
        # An old preview must not be sent as-is after the base or aperture shifts.
        actual_start[0] += 15
        actual_start[5] += 21
        rig.sim.step("POSE " + " ".join(map(str, actual_start)))
        write = rig.sim.write

        def sag(data):
            result = write(data)
            if data[4] != CMD_WRITE_POS:
                return result
            goals = _goals(rig)
            if fault == "drift" and len(goals) == 18 and not injected:
                measured = goals[-1].copy()
                measured[2] -= 21
                measured[5] += 1
                rig.sim.step("POSE " + " ".join(map(str, measured)))
                injected.append(measured)
            elif fault == "short" and len(goals) <= 55:
                # Transient lag must not replace the path with a second ascent.
                measured = goals[(len(goals) - 1) // 4]
                rig.sim.step("POSE " + " ".join(map(str, measured)))
                injected.append(measured)
            return result

        monkeypatch.setattr(rig.sim, "write", sag)
    pulse()
    bus._snapshot.ts = time.time()
    accepted = api.post(url + "/execute", headers=headers, json={"plan_id": token})
    assert accepted.status_code == 200, accepted.text
    result = poll()
    assert result["state"] == "completed", result["message"]
    goals = _goals(rig)
    target = [*(HIGH if destination == "high_home" else HOME)[:5], actual_start[5]]
    assert goals[-1] == target and rig.sim.step("STEP 0")["pos"] == target
    report = bus.get_snapshot()["last_motion_report"]
    assert report["start"] == actual_start and report["actual"] == target
    if fault != "none":
        assert result["rebased"] and result["execution_start"] == actual_start
    assert all(q[5] == actual_start[5] for q in goals)
    first_turn = next(i for i, q in enumerate(goals) if q[0] != actual_start[0])
    assert first_turn > 0
    tcp = motion(fixed.cfg).planner.tcp
    assert tcp(goals[first_turn - 1])[2] >= fixed.cfg["transit_z"] - 2
    assert all(math.dist(tcp(q)[:2], tcp(actual_start)[:2]) <= 1 for q in goals[:first_turn])
    if fault == "drift":
        assert len(injected) == 1
        assert math.dist(tcp(injected[0])[:2], tcp(actual_start)[:2]) > 5
    elif fault == "short":
        assert len(injected) == 55 and tcp(injected[-1])[2] < 20
        assert tcp(goals[54])[2] >= fixed.cfg["transit_z"] - 2
