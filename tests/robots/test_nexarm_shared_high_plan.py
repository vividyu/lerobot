"""Shared R1 MuJoCo exit, using an in-memory controller, synthetic cameras and simulated servos."""

import threading

import pytest

from studio.backend import photo_planner, table_unfold
from studio.backend.bus_manager import default_urdf_calibration, v1_joint_limits
from studio.backend.table_return import TableReturn
from tests.robots import test_nexarm_high_rescan as rescan
from tests.robots.test_nexarm_collision_only_mode import _r1_relaxed_cfg
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import HOME

pytestmark = [pytest.mark.base, pytest.mark.skipif(photo_planner.mj is None, reason="MuJoCo unavailable")]

# A rigid fixture intersects link2 halfway through an interpolated approach.
# The J3-only departure, both endpoints and an alternate path are clear.
START = [1500, 3141, 1063, 2191, 2064, 2635]
OBSTACLE = [-259, 60, 122, -247, 70, 160]
LIFTED = [1500, 3093, 1107, 2191, 2064, 2656]


def _manual() -> tuple[TableReturn, threading.Event, dict]:
    cfg = _r1_relaxed_cfg()
    cfg["table"]["obstacles"] = [OBSTACLE.copy()]
    motion = TableReturn({"cal": default_urdf_calibration(), "limits": v1_joint_limits({}), "home": HOME}, cfg)
    cancel = threading.Event()
    goal = table_unfold.high_target(motion.planner, START[5])
    before = motion.plan(START, goal, cancel, high_home=True)
    assert before["kind"] == "rrt" and before["elbow_departure"]
    frames = before["frames"]
    mid = [(a + b) / 2 for a, b in zip(frames[motion.lift_end], goal, strict=True)]
    assert motion.world.clearance(mid, ignore_arm_self=True)[0] < 0
    motion.confirm(START, frames)
    return motion, cancel, before


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_manual_and_sorting_share_measured_rrt_after_elbow(rig, fixed, monkeypatch):  # noqa: F811
    monkeypatch.setattr(rescan, "START", START.copy())
    fixed.table["obstacles"] = [OBSTACLE.copy()]
    original = fixed.fixed_feedback

    def sag(step, goal):
        actual = original(step, goal)
        if step == table_unfold.ESCAPE_STEP:
            actual[1] -= 48
            actual[2] = max(START[2], goal[2] - 56)
            actual[5] += 21
            fixed.q = actual.copy()
        return actual

    monkeypatch.setattr(fixed, "fixed_feedback", sag)
    result, log = rescan._run(rig, fixed, monkeypatch, [("green", [153, -100]), ("red", [228, -176])])
    assert result["phase"] == "completed", result["message"]
    # Run the offline comparison after the round so the fake operator's lease stays live.
    motion, _, preview = _manual()
    prefix = preview["frames"][:motion.lift_end + 1]
    planned = motion.feedback(prefix[-1], LIFTED, checkpoint=True)
    assert planned[0] == LIFTED and planned[-1] == [*rescan.HIGH[:5], LIFTED[5]]
    assert all(q[5] == LIFTED[5] for q in planned)
    assert min(motion.world.clearance(q, ignore_arm_self=True)[0] for q in planned) > 0.005
    assert planned != preview["frames"][motion.lift_end:]

    lift = [q for step, q in log if step == table_unfold.ESCAPE_STEP]
    high = [q for step, q in log if step == table_unfold.HIGH_STEP]
    assert lift == prefix[1:] and all(q[:2] == START[:2] and q[3:] == START[3:] for q in lift)
    assert high == planned[1:]
    assert log[len(lift) + len(high)][0] == "张开夹爪"
    assert len(fixed.release_events) == 2
    assert all(e["detached"] and e["independent_contained"] for e in fixed.release_events)


@pytest.mark.parametrize("reason", ["cancel", "lost_control"])
def test_high_motion_search_obeys_live_guards(reason: str) -> None:
    motion, cancel, preview = _manual()
    calls = 0

    def guard() -> None:
        nonlocal calls
        calls += 1
        if calls == 8:
            if reason == "cancel":
                cancel.set()
            else:
                raise RuntimeError("模拟控制权失效")

    with pytest.raises((InterruptedError, RuntimeError), match="规划已取消|控制权失效"):
        motion.feedback(preview["frames"][motion.lift_end], LIFTED, checkpoint=True, motion_guard=guard)
    assert calls == 8


def test_no_silent_pregrasp_substitute_for_missing_r1_home() -> None:
    motion, _, _ = _manual()
    motion.planner.home = None
    with pytest.raises(table_unfold.UnsafeStart, match="待命位"):
        table_unfold.plan_departure(motion.planner, START, {"stone": {"xy": [153, -100]}}, lambda: None)


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_oem_lost_handover_sample_latches_without_high_commands(rig, fixed, monkeypatch):  # noqa: F811
    sort_read = rig.mgr.sort_read
    device = rig.mgr._follower_bus
    injected = False

    def lost(**_kwargs):
        raise OSError("模拟抬肘交接回读中断")

    def read():
        nonlocal injected
        if rig.task.state["step"] == table_unfold.ESCAPE_STEP and fixed.q[2] > rescan.START[2]:
            injected = True
            with monkeypatch.context() as patch:
                patch.setattr(device, "read_positions", lost)
                return sort_read()
        return sort_read()

    monkeypatch.setattr(rig.mgr, "sort_read", read)
    result, log = rescan._run(rig, fixed, monkeypatch, [("green", [153, -100])])
    assert injected and result["phase"] in ("error", "stopped")
    assert rig.mgr.get_snapshot()["estop"]
    assert log and all(step == table_unfold.ESCAPE_STEP for step, _ in log)
    assert not fixed.grasp_attempts
