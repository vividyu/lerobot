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
    with pytest.raises(ValueError, match="起姿范围"):
        ElbowEscape(arm, [*FOLD[:2], 999, *FOLD[3:]])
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
