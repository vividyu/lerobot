"""R1 folded-start exceptions are local to the initial mesh pieces and one outward J3 lift."""

import threading

import pytest

from studio.backend import photo_planner, table_config, table_unfold
from studio.backend.r1_escape import ElbowEscape
from studio.backend.table_return import TableReturn
from studio.backend.table_sim import TableSimulation

pytestmark = [pytest.mark.base, pytest.mark.skipif(photo_planner.mj is None, reason="MuJoCo unavailable")]

FOLD = [1037, 3146, 1014, 2037, 2083, 2628]
HIGH = [968, 3045, 1231, 2073, 2050, 2628]


def rig(obstacle=None):
    cfg = table_config.r1_template()
    if obstacle:
        cfg["table"]["obstacles"] = [obstacle]
    sim = TableSimulation(cfg)
    return TableReturn({"cal": sim.cal, "limits": sim.limits}, cfg)


@pytest.mark.parametrize("high_home", [True, False])
def test_outside_fold_window_only_reports_a_block_when_self_clearance_fails(high_home):
    motion = rig()
    start = [1002, 3141, 999, 1977, 2172, 2636]
    before = motion.world.clearance(start)
    with pytest.raises(table_unfold.UnsafeStart, match="J5 .*折叠范围"):
        motion.plan(start, [*HIGH[:5], start[5]], threading.Event(), high_home=high_home)
    assert motion.lift_end is None
    risk = motion.planner.risk
    assert {risk["first"], risk["second"]} == {"link2", "link4"}
    assert risk["distance_mm"] == pytest.approx(-3.28, abs=0.05)
    assert motion.world.clearance(start) == before
    # Same J5, but a separated arm. Normal routing must remain available.
    clear = [*start[:2], 1099, *start[3:]]
    arm = rig().planner
    assert not table_unfold.check_fold_entry(arm, clear)
    arm.check(clear)
    assert arm.risk is None


def test_clear_deep_shoulder_still_uses_high_and_keeps_measured_jaws():
    motion = rig()
    start = [1037, 3146, 1050, 2037, 2083, 2628]
    assert motion.world.clearance(start)[0] > 0.005
    planned = motion.plan(start, HIGH, threading.Event(), high_home=True)
    assert planned["elbow_departure"]
    frames = planned["frames"]
    actual = [1038, 3145, 1051, 2038, 2082, 2626]
    motion.confirm(actual, frames)
    assert frames[0] == actual
    for q in frames[:motion.lift_end + 1]:
        assert q[:2] == actual[:2] and q[3:] == actual[3:]
    lifted = frames[motion.lift_end].copy()
    lifted[2] -= 35
    lifted[5] += 1
    resumed = motion.feedback(frames[motion.lift_end], lifted, checkpoint=True)
    assert resumed[0] == lifted and resumed[-1][:5] == HIGH[:5]
    assert all(q[5] == lifted[5] for q in resumed)
    assert table_unfold.anchored_target(table_unfold.HIGH_STEP, lifted, HIGH) == resumed[-1]
    with pytest.raises(RuntimeError, match="夹爪开度"):
        table_unfold.anchored_target(table_unfold.HIGH_STEP, [*lifted[:5], HIGH[5] - 21], HIGH)


def test_tucked_shoulder_beyond_the_roll_window_never_gets_overlap_exemptions():
    motion = rig()
    start = [1002, 3141, 1050, 1977, 2172, 2636]
    assert not table_unfold.candidate(motion.planner, start)
    assert table_unfold.needs_high(motion.planner, start, motion.world)
    monitor = ElbowEscape(motion.planner, start)
    assert monitor.full_clearance and monitor.cleared and not monitor.close
    assert all(q[:2] == start[:2] and q[3:] == start[3:] for q in table_unfold.escape_segment(motion.planner, start))
    # Same wrist position with insufficient clearance cannot use an exception.
    with pytest.raises(ValueError, match="净距不足"):
        ElbowEscape(motion.planner, [*start[:2], 1025, *start[3:]])
    with pytest.raises(ValueError, match="净距不足"):
        ElbowEscape(motion.planner, [*start[:2], 999, *start[3:]])


def test_reject_inward_drift_before_first_write_without_reusing_the_old_lift():
    motion = rig()
    plan = motion.plan(FOLD, HIGH, threading.Event(), high_home=True)
    frames = plan["frames"]
    original = [q.copy() for q in frames]
    with pytest.raises(ValueError, match="反向移动|未持续分离|起姿范围"):
        motion.confirm([*FOLD[:2], FOLD[2] - 3, *FOLD[3:]], frames)
    assert frames == original


def test_lift_does_not_change_ordinary_collision_queries():
    motion = rig()
    arm = motion.planner
    before = arm.world.clearance(FOLD)
    assert before[0] < 0
    path = table_unfold.escape_segment(arm, FOLD)
    assert all(q[:2] == FOLD[:2] and q[3:] == FOLD[3:] for q in path)
    assert arm.world is motion.world and arm.world.clearance(FOLD) == before
    with pytest.raises(ValueError, match="模型重叠"):
        arm.check(FOLD)
    arm.check(path[-1])


@pytest.mark.parametrize("obstacle", [[-38, -16, 143, -32, -10, 149], [-37, 7, 177, -31, 13, 183]])
def test_fingers_and_swept_workcell_are_not_exempt(obstacle):
    motion = rig(obstacle)
    with pytest.raises(ValueError, match="固定障碍物"):
        motion.plan(FOLD, HIGH, threading.Event(), high_home=True)
    assert motion.planner.world is motion.world and motion.lift_end is None


def test_only_initial_near_contacts_can_open():
    arm = rig().planner
    # The deeper fold also brings a jaw inside the ordinary margin.
    with pytest.raises(ValueError, match="right_jaw_link.*净距不足"):
        ElbowEscape(arm, [*FOLD[:2], 999, *FOLD[3:]])
    assert 0 < arm.risk["distance_mm"] < 5 and arm.risk["ticks"][2] == 999
    arm.contact = {"actual": FOLD[5]}
    with pytest.raises(ValueError, match="空爪"):
        ElbowEscape(arm, FOLD)


def test_inward_drift_blocks_handover():
    arm = rig().planner
    monitor = ElbowEscape(arm, FOLD)
    q = [*FOLD[:2], 1029, *FOLD[3:]]
    monitor.check(q, measured=True)
    q[2] -= 8
    with pytest.raises(ValueError, match="未持续分离"):
        monitor.check(q, measured=True)
    assert arm.world.clearance(FOLD)[0] < 0


@pytest.mark.parametrize("elbow", [1080, 1075])
def test_measured_settling_is_swept_from_the_actual_fold(elbow: int):
    arm = rig().planner
    start = [1037, 3146, 1014, 2037, 2083, 2627]
    monitor = ElbowEscape(arm, start)
    monitor.check([1037, 3144, 1029, 2038, 2083, 2627], measured=True)
    # A small shoulder shift with a stationary elbow need not close any gap.
    monitor.check([1037, 3138, 1029, 2038, 2083, 2627], measured=True)
    # Observed J4 +7 while J3 lifted 66 ticks, or with 39 ticks preload.
    actual = [1037, 3144, elbow, 2044, 2083, 2627]
    monitor.check(actual, measured=True, final=True)
    assert monitor.cleared and monitor.previous == actual
    arm.check(actual)


def test_commanded_drift_and_dangerous_measured_drift_remain_blocked():
    arm = rig().planner
    monitor = ElbowEscape(arm, FOLD)
    # Same 7-tick wrist shift *without* elbow progress closes a tight gap.
    with pytest.raises(ValueError, match="未持续分离"):
        monitor.check([*FOLD[:3], 2044, *FOLD[4:]], measured=True)
    with pytest.raises(ValueError, match="指令包含其他关节"):
        monitor.check([*FOLD[:3], 2038, *FOLD[4:]])
    with pytest.raises(ValueError, match="J1 异常移动"):
        monitor.check([1087, *FOLD[1:]], measured=True)
    with pytest.raises(ValueError, match="折叠姿态范围"):
        monitor.check([FOLD[0], 3170, *FOLD[2:]], measured=True)
    with pytest.raises(ValueError, match="夹爪开度"):
        monitor.check([*FOLD[:5], FOLD[5] - 21], measured=True)


def test_elbow_escape_remains_cancellable_during_geometry_checks():
    motion = rig()
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        motion.plan(FOLD, HIGH, cancel, high_home=True)
    assert motion.planner.world is motion.world and motion.lift_end is None
