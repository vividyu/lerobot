"""Full J6 close through the in-memory USB link and compiled OEM follower."""

import math
import sys
from contextlib import contextmanager
from itertools import pairwise

import numpy as np
import pytest

from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _goals, _standby
from tests.robots.test_nexarm_r1_tray_joint import _assert_independent_deliveries, _configure_curved_bowls

from lerobot.motors.nexarm.nexarm import CMD_READ_POS, CMD_WRITE_POS

pytestmark = pytest.mark.base

_STONES = [("green", [159, -100]), ("red", [218, -157])]
_LAG = {"green": 2177 - 2164, "red": 2177 - 2157}
# Physical stops beyond the last measured waypoint are simulated, not field readings.
_STOPS = {"green": 2342, "red": 2440}
_EARLY_STOP = 2014
_CLOSED = 2833


def _round(rig, scene, patch, *, empty_first=False, fault=None):
    _standby(rig, scene)
    _configure_curved_bowls(scene)
    scene.cfg["collision_only_mode"] = True
    scene.tool_offset_mm = [-16.0, 3.0]
    scene.width_mm = 25.0 if fault else 15.0
    cycle = sys.modules[type(rig.task).__module__].ColorCycle
    close, usb = cycle.contact_close, rig.sim.write
    actuate, stream = scene.fixed_feedback, rig.mgr.sort_segment
    planned, writes, stops, wrist = [], [], [], []
    acquire = rig.acquire

    def remember_close(self, frames):
        planned.extend(q.copy() for q in frames[1:])
        return close(self, frames)

    @contextmanager
    def capture(index):
        with acquire(index) as camera:
            if index == rig.hw.wrist_cam:
                wrist[:] = [camera]
            yield camera

    def feedback(step, goal):
        if step == "合爪":
            scene.contact_tick = _EARLY_STOP if fault else _STOPS[scene.color]
            scene.scenario = "empty" if empty_first and scene.color == "green" else "normal"
        actual = actuate(step, goal)
        if step == "合爪" and not scene.grasped:
            # Match the lag in R26 at the old cut-off, then catch up before obstruction.
            lag = max(0, min(_LAG[scene.color], goal[5] - 2100, 2250 - goal[5]))
            actual[5] = scene.q[5] = actual[5] - lag
        writes.append((scene.color, step, goal.copy(), actual.copy()))
        return actual

    def interrupt_read(packet):
        if packet[4] == CMD_READ_POS and not stops and scene.grasped and writes[-1][2][5] > 2180:
            stops.append(len(rig.sim.history))
            rig.sim.drop = CMD_READ_POS
        return usb(packet)

    def interrupt(frames, guard, feedback):
        def check(target, actual):
            if scene.grasped and rig.task.state["step"] == "合爪" and target[5] > 2180 and not stops:
                stops.append(len(rig.sim.history))
                if fault == "estop":
                    rig.mgr.estop()
                elif fault == "camera":
                    wrist[0].stopped.set()
                else:
                    patch.setattr(scene.planner.world, "clearance", lambda q: (-0.001, "link5", "固定障碍物"))
            feedback(target, actual)

        stream(frames, guard, check)

    patch.setattr(cycle, "contact_close", remember_close)
    patch.setattr(scene, "fixed_feedback", feedback)
    if fault == "serial":
        patch.setattr(rig.sim, "write", interrupt_read)
    elif fault:
        patch.setattr(rig.mgr, "sort_segment", interrupt)
    if fault == "camera":
        patch.setattr(rig, "acquire", capture)
    _approve(rig, scene, _STONES, ["green", "red"], allow_folded_open=True)
    state = _wait(rig)
    rig.mgr._motion_thread.join(4)
    assert not rig.mgr._motion_thread.is_alive()
    assert [goal for _, _, goal, _ in writes] == _goals(rig)
    sent = [goal for _, step, goal, _ in writes if step == "合爪"]
    assert sent == (planned[:len(sent)] if fault else planned)
    if fault:
        assert stops and state["phase"] in {"stopped", "error"}, state["message"]
        if fault in {"estop", "serial"}:
            assert rig.mgr.get_snapshot()["estop"]
        if fault == "collision":
            assert "固定障碍物" in state["message"], state["message"]
        if fault == "camera":
            assert wrist and wrist[0].stopped.is_set()
        assert CMD_WRITE_POS not in rig.sim.history[stops[0]:]
    else:
        assert state["phase"] == "completed", (state["message"], state["batch"])
        assert not state["possible_load"] and not scene.grasped
        first, second = state["batch"]["items"]
        assert first["state"] == ("skipped" if empty_first else "completed")
        assert second["state"] == "completed"
        if empty_first:
            assert first["delivery_status"] == "empty_grip"
    return writes


def _check_close(scene, writes, color, *, empty=False):
    rows = [(step, q, actual) for name, step, q, actual in writes if name == color]
    closing = [(q, actual) for step, q, actual in rows if step == "合爪"]
    goal, measured = closing[-1]
    assert goal[5] == scene.cal["gripper_closed_ticks"] == _CLOSED
    old, old_actual = next((q, a) for q, a in reversed(closing) if q[5] <= 2180)
    assert old[5] - old_actual[5] == _LAG[color]
    assert all(q[:5] == goal[:5] for q, _ in closing)
    assert all(0 <= b[5] - a[5] <= 13 for (a, _), (b, _) in pairwise(closing))
    x, y, z = scene.planner.tcp(measured)
    assert math.dist(np.add([x, y], scene.tool_offset_mm), dict(_STONES)[color]) < 5
    assert z - scene.table["corner"]["surface_z_mm"] == pytest.approx(5, abs=1)
    if empty:
        assert measured[5] == _CLOSED
        opening = [q for step, q, _ in rows if step == "空夹张开"]
        assert opening[-1][5] == scene.cfg["open_tick"]
        assert all(q[:5] == goal[:5] for q in opening)
        assert any(step == "空夹撤离" for step, _, _ in rows)
        assert not any(step in {"搬运至 B 点", "松爪"} for step, _, _ in rows)
        return
    assert 2180 < measured[5] == _STOPS[color] < _CLOSED
    assert any(q[5] - actual[5] > 65 and q[5] < _CLOSED for q, actual in closing)
    # Check every USB target from full close to release, including the lift.
    start = next(i for i, (step, q, _) in enumerate(rows) if step == "合爪" and q == goal)
    end = next(i for i, (step, _, _) in enumerate(rows) if step == "松爪")
    assert any(step == "搬运至 B 点" for step, _, _ in rows[start:end])
    assert all(q[5] == goal[5] and actual[5] == measured[5] for _, q, actual in rows[start:end])


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
@pytest.mark.parametrize("empty_first", [False, True])
def test_r26_full_close_or_empty_then_next_bowl(rig, fixed, monkeypatch, empty_first):  # noqa: F811
    writes = _round(rig, fixed, monkeypatch, empty_first=empty_first)
    _check_close(fixed, writes, "green", empty=empty_first)
    _check_close(fixed, writes, "red")
    assert fixed.grasp_attempts == 2
    _assert_independent_deliveries(fixed, [2] if empty_first else [1, 2])


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("fault", ["estop", "serial", "camera", "collision"])
def test_r26_interrupt_after_contact_stops_all_writes(rig, fixed, monkeypatch, fault):  # noqa: F811
    writes = _round(rig, fixed, monkeypatch, fault=fault)
    _, step, goal, actual = writes[-1]
    assert step == "合爪" and fixed.grasped
    assert actual[5] == _EARLY_STOP < 2180 < goal[5] < _CLOSED
    assert fixed.grasp_attempts == 1 and not fixed.release_count
