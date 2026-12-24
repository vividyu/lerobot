"""Empty-arm departure from the surveyed left side of a notched fixed-drop board."""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from . import photo_planner as physics
from .bus_manager import TICKS_TO_RAD
from .color_planner import FPS, ColorPlanner
from .photo_pose import MOTION_LIMITS
from .table_geometry import TableWorld

STEPS = ("展开 · 抬肘", "展开 · 抬肩", "展开 · 对正底座", "展开 · 转入板内", "展开 · 预定位")
_MARGIN = MOTION_LIMITS["margin_mm"] / 1000


@dataclass
class Departure:
    """Targets belong only to one observed start. Subsequent pickup uses the original world."""

    start: list[int]
    targets: list[list[int]]
    corridor: TableWorld
    inside: TableWorld

    @contextmanager
    def checking(self, planner: ColorPlanner, index: int, guard: Callable):
        """Restore the full-height fences before the wrist turns down, even on cancellation."""
        normal, old_guard = planner.world, planner.guard
        planner.world = self.inside if index == len(STEPS) - 1 else self.corridor
        planner.guard = guard
        try:
            guard()
            yield
        finally:
            planner.world, planner.guard = normal, old_guard


def _targets(planner: ColorPlanner, start: list[int], pick: list[float]) -> list[list[int]]:
    # Joint angles, not home ticks or map poses. Keep J1 and the wrist still
    # until the elbow and shoulder have both lifted clear of the pedestal.
    def tick(axis: int, degrees: float) -> int:
        offset = math.radians(degrees) - planner.offsets[axis]
        return round(float(planner.zeros[axis] + offset / (planner.signs[axis] * TICKS_TO_RAD)))

    angles = np.degrees(planner._angles(start))
    if not (
        abs(angles[0]) <= 10 and -96 <= angles[1] <= -82 and -6 <= angles[2] <= 14
        and 70 <= angles[3] <= 92 and abs(angles[4]) <= 10
    ):
        raise ValueError("当前起姿不在已验证的折叠范围，不能从左侧展开。")
    elbow = [*start[:2], tick(2, angles[2] - 14), *start[3:]]
    shoulder = [start[0], tick(1, -79), tick(2, -22), *start[3:]]
    straight = [tick(0, 0), *shoulder[1:]]
    inside = [straight[0], tick(1, 4), tick(2, -76.5), *start[3:]]
    above = planner._ik(
        np.array([*pick, planner.cfg["transit_z"] + 20]), math.pi / 2, planner.roll, start[5], 0,
    )
    return [elbow, shoulder, straight, inside, above]


def segment(planner: ColorPlanner, start: list[int], target: list[int]) -> list[list[int]]:
    """Generate a checked 20 Hz joint segment with a constant jaw command."""
    planner.check(start)
    planner.check(target)
    if abs(target[5] - start[5]) > 20:
        raise RuntimeError("展开时夹爪开度已变化，请检查夹持状态。")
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
        planner._sweep(np.asarray(path[-1]), np.asarray(q))
        path.append(q)
    return path


def plan_departure(planner: ColorPlanner, start: list[int], scene: dict, guard: Callable) -> Departure | None:
    """Only a recognised virtual-fence conflict may enter the departure corridor."""
    if not planner.fixed or not planner.table.get("corner"):
        return None
    guard()
    planner._check_limits(start)
    normal = planner.world
    normal.carry(False)
    distance, first, second = normal.clearance(start)
    if distance > _MARGIN or not {first, second} & {"底板左边界", "卡口禁入区"}:
        return None
    if not planner.table.get("unfold"):
        raise ValueError("起姿进入卡口或底板左边界。请在底板设置核实左侧和上方净空后再允许展开。")
    # A fresh planner has no contact history after an interrupted transfer.
    # Never assume a partly closed gripper is empty or open it while folded.
    if planner.contact or abs(start[5] - planner.cfg["open_tick"]) > 65:
        raise ValueError("折叠展开要求空爪且接近全开，请核实 J6 开度和是否持物。")
    targets = _targets(planner, start, scene["stone"]["xy"])
    # The target stone is also an obstacle until the arm has cleared the
    # exterior and reached the high, vertical pre-position.
    sr, tr, extras = normal.shape
    stone = (*scene["stone"]["xy"], sr, planner.table["stone_height_mm"])
    shape = (sr, tr, (*extras, stone))
    corridor = TableWorld(planner.cal, planner.cfg, shape, planner.reserve, unfolding=True)
    inside = TableWorld(planner.cal, planner.cfg, shape, planner.reserve)
    departure = Departure(list(start), targets, corridor, inside)
    current = start
    for index, target in enumerate(targets):
        with departure.checking(planner, index, guard):
            try:
                current = segment(planner, current, target)[-1]
                if index == 0 and planner.tcp(current)[2] - planner.tcp(start)[2] < 30:
                    raise ValueError("抬肘方向或高度不符，请核对关节标定。")
            except ValueError as exc:
                raise ValueError(f"{STEPS[index]} · {exc}") from exc
    planner.check(current)
    guard()
    return departure
