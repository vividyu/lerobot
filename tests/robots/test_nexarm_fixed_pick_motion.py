"""Stored R1/R2 trajectory tests with MuJoCo, virtual contact and no serial/camera I/O."""

import json
import math
import os
import threading
from copy import deepcopy

import numpy as np
import pytest

from studio.backend import fixed_pick_motion as motion, photo_planner, r1_tray
from studio.backend.color_planner import ColorPlanner
from studio.backend.photo_pose import MOTION_LIMITS, fingerprint
from studio.backend.table_config import template
from studio.backend.table_sim import TableSimulation

pytestmark = [
    pytest.mark.base,
    pytest.mark.skipif(photo_planner.mj is None, reason="MuJoCo required for collision sweeps"),
]


class Clock(threading.Event):
    """Sample every commanded waypoint; skip only waits for real servos to settle."""

    def wait(self, timeout=None):
        return self.is_set()


def _station(*, folded=True, physical=True, layout="r1"):
    cfg = template(layout)
    cfg["collision_only_mode"] = True
    table = cfg["table"]
    table["surveyed"] = True
    if physical:
        table.update(colored_trays=True, **r1_tray.CURVED_BOWL_PRESET)
        cfg["place_z"] = table["corner"]["surface_z_mm"] + 34.0
    bus = TableSimulation(cfg)
    home = [968, 3045, 1071, 2073, 2050, 1550] if folded else list(bus.q)
    env = {"home": home, "limits": bus.limits, "cal": bus.cal, "lamp": None}
    arm = ColorPlanner(**env, cfg=cfg)
    taught = arm._ik(np.array([185, -125, 45]), math.pi / 2, arm.roll, cfg["open_tick"], 0)
    return cfg, env, taught


@pytest.fixture(scope="module", params=["r1", "r2"])
def prepared(request):
    cfg, env, taught = _station(layout=request.param)
    plan = motion.build_plan(cfg, env, taught, Clock())
    return cfg, env, json.loads(json.dumps(plan, allow_nan=False))


@pytest.fixture(scope="module", params=["r1", "r2"])
def preset(request):
    cfg, env, _ = _station(layout=request.param)
    env["home"][5] = 2599
    plan = motion.build_plan(cfg, env, None, Clock())
    return cfg, env, json.loads(json.dumps(plan, allow_nan=False))


class Station:
    def __init__(self, prepared, scenario="normal"):
        self.cfg, self.env, self.plan = deepcopy(prepared)
        self.bus = sim = TableSimulation(self.cfg, scenario=scenario)
        sim.q = list(self.env["home"])
        sim.planner = ColorPlanner(**self.env, cfg=self.cfg)
        sim.pick = np.array(self.plan["pick_xy"]) + sim.tool_offset_mm
        self.clock = sim.cancel = Clock()
        self.events = []
        self.load = []

    def publish(self, **data):
        self.bus.result.update(data)
        if "step" in data:
            self.events.append(data["step"])

    def guard(self):
        if self.clock.is_set():
            raise InterruptedError("停止")

    def run(self):
        motion.execute_plan(
            self.plan,
            self.cfg,
            self.env,
            self.bus,
            self.guard,
            self.publish,
            self.load.append,
            cancel=self.clock,
            cameras=(self.bus.front, self.bus.wrist),
        )


@pytest.mark.parametrize("offset", [(0, 0), (4, -2), (-4, 2), (5, 0), (-5, 0), (0, 5), (0, -5)])
def test_model_preset_stays_on_printed_point_despite_tool_error(preset, offset):
    station = Station(preset)
    bus, plan = station.bus, station.plan
    assert plan["taught_ticks"] is None
    assert plan["pick_xy"] == [200.3, -145.0]
    assert plan["min_clearance_mm"] >= MOTION_LIMITS["margin_mm"]
    # Keep the stone fixed on the drawing, independently of FK and tool error.
    bus.pick = np.array([200.3, -145.0])
    bus.tool_offset_mm = list(offset)
    tray = [46.3, -234.0] if bus.table["board_model"] == "u_r1" else [15.3, -230.0]
    assert plan["place_xy"] == pytest.approx(tray)
    station.run()
    assert bus.grasp_attempts == bus.release_count == 1
    assert bus.release_events[0]["independent_contained"]
    assert bus.release_events[0]["independent_rim_clearance_mm"] > 0
    assert bus.q == [*station.env["home"][:5], station.cfg["open_tick"]]
    assert station.load == [True, False] and station.plan == preset[-1]


def test_model_preset_rejects_a_shifted_pick_before_first_write(preset):
    station = Station(preset)
    station.plan["pick_xy"][0] += 1
    with pytest.raises(ValueError, match="抓取位"):
        station.run()
    assert not station.bus.writes


def test_payload_bridge_retains_full_close_while_compensating_arm_drift() -> None:
    actual = [1300, 1587, 1875, 2451, 2052, 1781]
    path = [[1300, 1592, 1875, 2451, 2052, 2833], [1300, 1597, 1875, 2451, 2052, 2833]]
    before = deepcopy(path)
    frames = motion._join(actual, path, 2833)
    assert len(frames) > 2 and frames[0] == actual
    assert all(q[5] == 2833 for q in frames[1:])
    assert frames[-1] == path[-1] and path == before


def test_closed_loop_with_real_bowl_and_folded_standby(prepared, monkeypatch):
    cfg, env, plan = prepared
    assert cfg["collision_only_mode"]
    assert plan["duration_s"] > 0 and plan["fps"] == 20
    assert plan["min_clearance_mm"] >= MOTION_LIMITS["margin_mm"]
    assert plan["number"] == 1
    assert plan["pick_xy"] == pytest.approx([185, -125], abs=0.3)
    assert plan["place_xy"] == cfg["table"]["destinations"][0]["xy"]
    assert plan["segments"][0]["step"] == "展开 · 单轴抬肘脱离"
    assert plan["segments"][-1]["step"] == "回待命位"

    def no_search(*args, **kwargs):
        pytest.fail("execution must not search for a new trajectory")

    monkeypatch.setattr(photo_planner, "plan_motion", no_search)
    monkeypatch.setattr(ColorPlanner, "_ik", no_search)
    final = list(env["home"])
    for _ in range(int(os.environ.get("NEXARM_FIXED_PICK_ROUNDS", 2))):
        station = Station(prepared)
        station.bus.q = list(final)
        station.run()
        final = station.bus.q
        assert station.events == [s["step"] for s in plan["segments"]]
        assert station.load == [True, False]
        assert station.bus.release_count == station.bus.grasp_attempts == 1
        release = station.bus.release_events[0]
        assert release["slot_id"] == 1 and release["detached"] and release["independent_contained"]
        assert release["independent_rim_clearance_mm"] > 0
        assert final == [*env["home"][:5], cfg["open_tick"]]
        assert station.plan == plan


def test_elbow_lift_holds_other_axes_at_measured_start(prepared, monkeypatch):
    station = Station(prepared)
    station.bus.q[0] += 2
    initial = station.bus.q.copy()
    segment = station.bus.sort_segment
    lifts = []

    def inspect(frames, guard, feedback):
        if station.events[-1] == motion.table_unfold.ESCAPE_STEP:
            lifts.append(frames)
            assert all(q[:2] == initial[:2] and q[3:] == initial[3:] for q in frames)
        return segment(frames, guard, feedback)

    monkeypatch.setattr(station.bus, "sort_segment", inspect)
    station.run()
    assert len(lifts) == 1 and lifts[0][-1][2] > initial[2]
    assert station.bus.release_count == 1


@pytest.mark.parametrize(
    "step,axis,offset",
    [
        (motion.table_unfold.ESCAPE_STEP, 2, -13),
        (motion.table_unfold.ESCAPE_STEP, 2, -14),
        (motion.table_unfold.ESCAPE_STEP, 2, -28),
        (motion.table_unfold.HIGH_STEP, 2, -40),
        ("接近玉石", 2, -37),
        ("接近玉石", 1, 48),
        ("搬运至 B 点", 1, 40),
    ],
)
def test_replay_blends_from_feedback_without_altering_saved_route(prepared, monkeypatch, step, axis, offset):
    station = Station(prepared)
    bus = station.bus
    send = bus.fixed_feedback
    stream = bus.sort_segment
    path = next(s["frames"] for s in station.plan["segments"] if s["step"] == step)
    start, end = path[0][axis], path[-1][axis]
    limit = math.ceil(MOTION_LIMITS["speed"] / station.plan["fps"]) + 1
    measured = []

    def offset_readback(current, goal):
        send(current, goal)
        if current == step:
            # Reproduce a steady shoulder offset during loaded transport,
            # and proportional undertravel during empty-arm approach.
            fraction = 1 if step == "搬运至 B 点" else np.clip((goal[axis] - start) / (end - start), 0.0, 1.0)
            bus.q[axis] += round(float(fraction) * offset)
        return bus.q.copy()

    def inspect(frames, guard, feedback):
        # Check the first physical command too: a safe saved trajectory does
        # not guarantee continuity at the measured boundary between legs.
        assert frames[0][:5] == bus.q[:5]
        assert np.abs(np.diff(np.asarray(frames)[:, :5], axis=0)).max(initial=0) <= limit
        stream(frames, guard, feedback)
        if station.events[-1] == step:
            measured.append(bus.q[axis] - end)

    monkeypatch.setattr(bus, "fixed_feedback", offset_readback)
    monkeypatch.setattr(bus, "sort_segment", inspect)
    station.run()
    assert measured == [offset]
    assert station.load == [True, False] and bus.release_count == 1
    assert bus.release_events[0]["independent_contained"]
    assert bus.q == [*station.env["home"][:5], station.cfg["open_tick"]]
    assert station.plan == prepared[-1]


@pytest.mark.parametrize("layout", ["r1", "r2"])
def test_remapped_green_goes_to_the_confirmed_destination(layout):
    cfg, env, taught = _station(folded=False, physical=False, layout=layout)
    green, red, _ = cfg["table"]["destinations"]
    green["color"], red["color"] = red["color"], green["color"]
    plan = motion.build_plan(cfg, env, taught, Clock())
    assert plan["number"] == 2 and plan["place_xy"] == red["xy"]
    station = Station((cfg, env, plan))
    station.run()
    assert math.dist(station.bus.drop, red["xy"]) < 10
    assert station.bus.q[:5] == env["home"][:5]


@pytest.mark.parametrize("fault", ["home", "pitch", "roll", "bounds", "tray", "blocked", "cancel"])
def test_reject_before_compiling_an_unusable_pick(fault):
    cfg, env, taught = _station()
    token = Clock()
    if fault == "home":
        env["home"] = None
    elif fault == "pitch":
        taught[3] += 300
    elif fault == "roll":
        taught[4] += 100
    elif fault == "bounds":
        taught[0] += 500
    elif fault == "tray":
        del cfg["table"]["floor_height_mm"]
    elif fault == "blocked":
        cfg["table"]["obstacles"] = [[166, -150, 0, 195, -100, 35]]
    else:
        token.set()
    with pytest.raises((ValueError, InterruptedError)):
        motion.build_plan(cfg, env, taught, token)


@pytest.mark.parametrize(
    "fault", ["changed", "limit", "gap", "elbow", "no_return", "j6", "moved", "start_jaw", "cancel"]
)
def test_stale_or_corrupt_trajectory_cannot_send_even_one_write(prepared, fault):
    station = Station(prepared)
    plan = station.plan
    legs = plan["segments"]
    if fault == "limit":
        legs[-1]["frames"][-1][1] = 0
    elif fault == "changed":
        legs[-1]["frames"][-3][1] += 1
    elif fault == "gap":
        legs[-1]["frames"][3][0] += 60
    elif fault == "elbow":
        legs[0]["frames"][3][0] += 1
    elif fault == "no_return":
        legs.pop()
    elif fault == "j6":
        legs[-1]["frames"][3][5] += 4
    elif fault == "moved":
        station.bus.q[0] += 32
    elif fault == "start_jaw":
        station.bus.q[5] += 350
    else:
        station.clock.set()
    if fault != "changed":
        plan["trajectory_digest"] = fingerprint(legs)
    with pytest.raises((ValueError, RuntimeError, InterruptedError)):
        station.run()
    assert not station.bus.writes and not station.load


@pytest.mark.parametrize("scenario", ["empty", "blocked"])
def test_no_contact_or_jammed_gripper_never_transfers(prepared, scenario):
    station = Station(prepared, scenario)
    with pytest.raises(RuntimeError, match="空夹|卡住|卡滞"):
        station.run()
    assert station.load == [True]
    assert not station.bus.release_count and station.events[-1] == "合爪"


@pytest.mark.parametrize("fault", ["cancel", "lease", "feedback", "slip", "stuck", "tray", "frozen", "limit"])
def test_loaded_fault_preserves_interlock_and_never_auto_returns(prepared, fault):
    station = Station(prepared)
    bus = station.bus
    send = bus.fixed_feedback
    fails_at = {"stuck": "松爪", "tray": "下降至释放高度"}.get(fault, "搬运至 B 点")
    sent_after_stop = []

    def write(step, goal):
        if step != fails_at:
            return send(step, goal)
        if not bus.pick_valid(station.clock):
            sent_after_stop.append(goal)
        if fault == "cancel":
            station.clock.set()
        if fault == "lease":
            bus.cancel = Clock()  # A different owner took the lease, without cancelling our local token.
        if fault == "feedback":
            raise RuntimeError("反馈中断")
        if fault in ("stuck", "frozen"):
            return bus.q
        send(step, goal)
        if fault == "slip":
            bus.q[5] += 60
        if fault == "tray":
            bus.q[0] -= 55
            bus.q[1] -= 40
        if fault == "limit":
            bus.q[1] = bus.limits[1][1] + 1
        return bus.q

    bus.fixed_feedback = write
    reason = {"tray": "实体盘", "limit": "J2 限位", "lease": "电脑控制已失效", "frozen": "有效"}.get(fault)
    with pytest.raises((ValueError, RuntimeError, InterruptedError), match=reason):
        station.run()
    assert station.load == [True] and not sent_after_stop
    assert station.events[-1] == fails_at and not bus.release_count
