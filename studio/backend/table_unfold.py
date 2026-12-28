"""Measured empty-arm departure from the folded pose on a notched fixed-drop board."""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from . import photo_planner as physics
from .bus_manager import TICKS_TO_RAD
from .color_planner import FPS, ColorPlanner
from .photo_pose import HIGH_HOME_J3_OFFSET, MOTION_LIMITS
from .r1_escape import ElbowEscape, candidate
from .table_geometry import TableWorld, stationary_stone_height
from .wrist_clearance import check_roll_sweep

STEPS = ("展开 · 抬肘", "展开 · 抬肩", "展开 · 对正底座", "展开 · 转入板内", "展开 · 预定位")
OPEN_STEP = "展开 · 张开夹爪"
ESCAPE_STEP = "展开 · 单轴抬肘脱离"
HIGH_STEP = "展开 · 高位待命"
OPEN_TOLERANCE = 65


class UnsafeStart(ValueError):
    """The current arm pose or gripper state precludes all targets."""


@dataclass
class Departure:
    """Targets belong only to one observed start. Subsequent pickup uses the original world."""

    start: list[int]
    targets: list[list[int]]
    world: TableWorld
    open_first: bool = False
    via_high: bool = False

    @property
    def steps(self) -> tuple[str, ...]:
        if self.via_high:
            return (ESCAPE_STEP, HIGH_STEP)
        return (OPEN_STEP, *STEPS) if self.open_first else STEPS

    def opening(self, planner: ColorPlanner) -> list[list[int]]:
        """Run inside checking() so that the target remains a physical obstacle."""
        if not self.open_first or planner.contact:
            raise UnsafeStart("夹爪状态已变化，不能自动张爪。")
        planner.step = OPEN_STEP
        return planner.segment(self.start, None, planner.cfg["open_tick"], step=OPEN_STEP)

    @contextmanager
    def checking(self, planner: ColorPlanner, guard: Callable):
        """Treat the selected stone as an obstacle until departure is complete."""
        normal, old_guard = planner.world, planner.guard
        planner.world = self.world
        planner.guard = guard
        try:
            guard()
            yield
        finally:
            planner.world, planner.guard = normal, old_guard


def folded(planner: ColorPlanner, start: list[int]) -> bool:
    """The shoulder and elbow distinguish a folded arm from a normal approach."""
    if not planner.fixed or not planner.table.get("corner"):
        return False
    planner._check_limits(start)
    angles = np.degrees(planner._angles(start))
    return bool(-96 <= angles[1] <= -82 and -6 <= angles[2] <= 14)


def _targets(planner: ColorPlanner, start: list[int], pick: list[float]) -> list[list[int]]:
    # Joint angles, not home ticks or map poses. Keep J1 and the wrist still
    # until the elbow and shoulder have both lifted clear of the pedestal.
    def tick(axis: int, degrees: float) -> int:
        offset = math.radians(degrees) - planner.offsets[axis]
        return round(float(planner.zeros[axis] + offset / (planner.signs[axis] * TICKS_TO_RAD)))

    angles = np.degrees(planner._angles(start))
    if not (abs(angles[0]) <= 10 and 70 <= angles[3] <= 92 and abs(angles[4]) <= 10):
        raise UnsafeStart("当前起姿不在已验证的折叠范围，不能从左侧展开。")
    elbow = [*start[:2], tick(2, angles[2] - 14), *start[3:]]
    shoulder = [start[0], tick(1, -79), tick(2, -22), *start[3:]]
    straight = [tick(0, 0), *shoulder[1:]]
    inside = [straight[0], tick(1, 4), tick(2, -76.5), *start[3:]]
    above = planner._ik(
        np.array([*pick, planner.cfg["transit_z"] + 20]), math.pi / 2, planner.roll, start[5], 0,
    )
    return [elbow, shoulder, straight, inside, above]


def anchored_target(step: str, start: list[int], goal: list[int]) -> list[int]:
    """Hold stationary axes at the current encoder readings, including after a camera pause."""
    target = list(goal)
    if step == HIGH_STEP:
        return target
    index = STEPS.index(step)
    if index < 4:
        target[3:5] = start[3:5]
    if index < 2:
        target[0] = start[0]
    if index == 0:
        target[1] = start[1]
    return target


def segment(planner: ColorPlanner, start: list[int], target: list[int]) -> list[list[int]]:
    """Generate a checked 20 Hz joint segment with a constant jaw command."""
    planner.check(start)
    planner.check(target)
    check_roll_sweep(planner.cal, start[4], target[4])
    if abs(target[5] - start[5]) > 20:
        raise RuntimeError("展开时夹爪开度已变化，请检查夹持状态。")
    path = _interpolate(start, target)
    for a, b in zip(path, path[1:]):
        planner._sweep(np.asarray(a), np.asarray(b))
    return path


def _interpolate(start: list[int], target: list[int]) -> list[list[int]]:
    delta = np.subtract(target, start)
    span = int(np.abs(delta).max())
    if not span:
        return [list(start)]
    speed = min(180, MOTION_LIMITS["speed"])
    steps, ramp = physics.return_timing(span, speed, MOTION_LIMITS["acceleration"])
    count = math.ceil(steps * FPS / physics.PLAN_HZ)
    path = [list(start)]
    for i in range(1, count + 1):
        f = physics.return_progress(i / count, ramp)
        q = np.rint(start + f * delta).astype(int).tolist()
        q[5] = target[5]
        if np.max(np.abs(np.subtract(q[:5], path[-1][:5]))) > math.ceil(speed / FPS) + 1:
            raise ValueError("展开关节步长异常。")
        path.append(q)
    return path


def escape_segment(planner: ColorPlanner, start: list[int]) -> list[list[int]]:
    """Certify every rounded J3 step before allowing the first command."""
    planner.step = ESCAPE_STEP
    escape = ElbowEscape(planner, start)
    escape.check(start)
    frames = _interpolate(start, escape.goal)
    for q in frames[1:]:
        escape.check(q, final=q == escape.goal)
    return frames


def high_target(planner: ColorPlanner, grip: int) -> list[int]:
    """Use the saved home and the same J3 offset as the control panel."""
    home = planner.home
    if not isinstance(home, list) or len(home) != 6 or any(type(q) is not int for q in home):
        raise UnsafeStart("未保存有效待命位，无法经高位待命展开。")
    target = [*home[:5], grip]
    planner._check_limits(target)
    height = planner.tcp(target)[2]
    target[2] += HIGH_HOME_J3_OFFSET
    planner._check_limits(target)
    if planner.tcp(target)[2] <= height:
        raise UnsafeStart("已保存的待命位不适用高位展开，请复核待命位。")
    return target


def plan_departure(planner: ColorPlanner, start: list[int], scene: dict, guard: Callable) -> Departure | None:
    """Recognise the measured joint configuration independently of any board perimeter."""
    ordinary = folded(planner, start)
    tight = candidate(planner, start)
    if not ordinary and not tight:
        return None
    guard()
    normal = planner.world
    normal.carry(False)
    opened = planner.cfg["open_tick"]
    if planner.contact or start[5] < opened - OPEN_TOLERANCE:
        raise UnsafeStart("折叠展开要求空爪，请核实 J6 开度和是否持物。")
    # Planning the opening never gives permission to execute it. All five arm
    # joints remain at the measured pose until J6 has opened and been re-read.
    open_first = start[5] > opened + OPEN_TOLERANCE
    ready = [*start[:5], opened] if open_first else start
    # The target stone is also an obstacle until the arm has cleared the
    # exterior and reached the high, vertical pre-position.
    sr, tr, extras = normal.shape
    stone = (*scene["stone"]["xy"], sr, stationary_stone_height(planner.table))
    shape = (sr, tr, (*extras, stone))
    world = TableWorld(planner.cal, planner.cfg, shape, planner.reserve)
    if tight and world.clearance(start)[0] * 1000 <= MOTION_LIMITS["margin_mm"]:
        # Preflight the complete onward route from high home. No opening or
        # base rotation is allowed until the measured elbow is clear.
        high = high_target(planner, start[5])
        departure = Departure(list(start), [high], world, via_high=True)
        with departure.checking(planner, guard):
            try:
                lifted = escape_segment(planner, start)[-1]
                planner.step = HIGH_STEP
                segment(planner, lifted, high)
            except ValueError as exc:
                raise UnsafeStart(f"{planner.step} · {exc}") from exc
        planner.check(high)
        return departure
    if not ordinary:
        return None
    targets = _targets(planner, ready, scene["stone"]["xy"])
    departure = Departure(list(start), targets, world, open_first)
    current = start
    if open_first:
        with departure.checking(planner, guard):
            try:
                current = departure.opening(planner)[-1]
            except ValueError as exc:
                raise UnsafeStart(f"{OPEN_STEP} · {exc}") from exc
    for index, target in enumerate(targets):
        with departure.checking(planner, guard):
            planner.step = STEPS[index]
            try:
                current = segment(planner, current, target)[-1]
                if index == 0 and planner.tcp(current)[2] <= planner.tcp(start)[2]:
                    raise UnsafeStart("抬肘方向或高度不符，请核对关节标定。")
            except UnsafeStart:
                raise
            except ValueError as exc:
                raise ValueError(f"{STEPS[index]} · {exc}") from exc
    planner.check(current)
    guard()
    return departure
