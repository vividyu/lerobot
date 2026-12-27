"""Default R1 wrist guards, including sampled turns, rechecks and uncommanded feedback."""

import threading

import numpy as np
import pytest

from studio.backend import photo_planner, wrist_clearance
from studio.backend.bus_manager import default_urdf_calibration
from studio.backend.color_task import ColorCycle
from studio.backend.table_config import template
from studio.backend.table_return import TableReturn
from studio.backend.table_sim import TableSimulation

pytestmark = [pytest.mark.base, pytest.mark.skipif(photo_planner.mj is None, reason="MuJoCo unavailable")]


def _rig(obstacle=False):
    cfg = template("r1")
    assert not cfg.get("grasp_profiles") and not cfg.get("adaptive_pick")
    if obstacle:
        cfg["table"]["obstacles"] = [[116, -189, 0, 135, -170, 115]]
    sim = TableSimulation(cfg)
    return sim, TableReturn({"cal": sim.cal, "limits": sim.limits}, cfg)


@pytest.mark.parametrize("direction", [-1, 1])
def test_connected_interval_respects_soft_limits_and_never_crosses_an_unsafe_island(direction):
    cal = default_urdf_calibration()
    cal["zero_ticks"][4] = 0
    cal["sign"][4] = direction
    cal["offset_deg"][4] = 2.5
    start = 100
    low, high = wrist_clearance.connected_roll_limits(cal, start, 50, 4094)
    assert low == 50 and start < high < 4094
    assert wrist_clearance.check_roll_sweep(cal, low, high) > 5
    with pytest.raises(ValueError, match="相机壳"):
        wrist_clearance.check_roll_sweep(cal, start, high + 1)
    # The far end is itself clear, but crossing the blocked interval to reach it is not.
    assert wrist_clearance.check_roll_sweep(cal, 4094, 4094) > 5
    assert wrist_clearance.connected_roll_limits(cal, start, 50, 200) == (50, 200)


def test_default_r1_rejects_unsafe_return_and_pick_before_writing():
    sim, motion = _rig()
    goal = list(sim.q)
    sim.q[4] = 341
    assert motion.world.clearance(sim.q)[0] > 0.005  # The coarse robot model alone misses this pair.
    for a, b in [(sim.q, goal), (goal, sim.q), (sim.q, sim.q)]:
        with pytest.raises(ValueError, match="相机壳"):
            motion.plan(a, b, threading.Event())
    report = sim.run()
    assert report["phase"] == "error" and "相机壳" in report["message"]
    assert sim.writes == 0


def test_real_rrt_detour_only_searches_the_connected_roll_interval(monkeypatch):
    sim, motion = _rig(obstacle=True)
    start = [*sim.q[:4], 3200, sim.q[5]]
    goal = [1814, 1769, 1905, 2658, 3200, sim.q[5]]
    original = motion.planner.limits.copy()
    lower, upper = wrist_clearance.connected_roll_limits(sim.cal, start[4], *original[4])
    search = photo_planner.rrt_connect
    attempts = []

    def trace(q0, q1, bounds, clear, check):
        assert tuple(bounds[4]) == (lower, upper)

        def checked(a, b):
            assert lower <= a[4] <= upper and lower <= b[4] <= upper
            attempts.append((a[4], b[4]))
            return clear(a, b)

        return search(q0, q1, bounds, checked, check)

    monkeypatch.setattr(photo_planner, "rrt_connect", trace)
    plan = motion.plan(start, goal, threading.Event())
    assert plan["kind"] == "rrt" and len(attempts) > 1
    assert np.array_equal(original, motion.planner.limits)
    frames = plan["frames"]
    assert frames[0] == start and frames[-1] == goal
    rolls = [q[4] for q in frames]
    assert lower <= min(rolls) <= max(rolls) <= upper
    assert 5 <= plan["min_clearance_mm"] <= wrist_clearance.check_roll_sweep(sim.cal, min(rolls), max(rolls))


def test_confirmation_and_feedback_reject_even_one_tick_outside_the_safe_interval():
    sim, motion = _rig()
    low, _ = wrist_clearance.connected_roll_limits(sim.cal, sim.q[4], *sim.limits[4])
    start = [*sim.q[:4], low, sim.q[5]]
    unsafe = [*start[:4], low - 1, start[5]]
    frames = [start, start]
    with pytest.raises(ValueError, match="相机壳"):
        motion.confirm(unsafe, frames)
    motion.confirm(start, frames)
    with pytest.raises(ValueError, match="相机壳"):
        motion.feedback(start, unsafe)


def test_default_sort_rechecks_whole_command_and_first_drift_before_continuing(monkeypatch):
    sim, motion = _rig()
    cycle = ColorCycle(
        sim, motion.planner, sim.cfg, {}, "green", sim.cancel, lambda **kw: None, lambda: None,
        sim.front, sim.wrist,
    )
    low, _ = wrist_clearance.connected_roll_limits(sim.cal, sim.q[4], *sim.limits[4])
    start = [*sim.q[:4], low, sim.q[5]]
    unsafe = [*start[:4], low - 1, start[5]]
    sent = []

    def drift(frames, guard, feedback):
        for target in frames[1:]:
            sent.append(target)
            feedback(target, unsafe)

    monkeypatch.setattr(sim, "sort_segment", drift)
    with pytest.raises(ValueError, match="相机壳"):
        cycle.execute_segment("接近玉石", [start, unsafe, start])
    assert not sent
    with pytest.raises(ValueError, match="相机壳"):
        cycle.execute_segment("接近玉石", [start, start, start])
    assert sent == [start]

    sent.clear()
    ticks = [*range(sim.cfg["open_tick"], sim.cfg["close_tick"], 10), sim.cfg["close_tick"]]
    with pytest.raises(ValueError, match="相机壳"):
        cycle.contact_close([unsafe[:5] + [tick] for tick in ticks])
    assert not sent
    with pytest.raises(ValueError, match="相机壳"):
        cycle.contact_close([start[:5] + [tick] for tick in ticks])
    assert len(sent) == 1 and motion.planner.contact is None
