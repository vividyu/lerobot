"""One-way J3 departure from a measured, empty R1 fold. No hardware I/O."""

from __future__ import annotations

import math
from copy import copy

import numpy as np

from .color_planner import FPS, ColorPlanner
from .photo_pose import MOTION_LIMITS
from .wrist_clearance import check_roll_sweep

_MARGIN = MOTION_LIMITS["margin_mm"] / 1000
# Local overlap envelope for the three close body pairs measured at the R1
# rest. It never applies to a new pair, a finger, the camera or the workcell.
_FLOORS = {
    frozenset(("link1", "gripper_link")): -0.004,
    frozenset(("link2", "link4")): -0.0025,
    frozenset(("link2", "gripper_link")): -0.001,
}
_FOLD_LIMITS = ((-10, 10), (-98, -82), (-6, 14), (70, 92), (-10, 10))
ORDINARY_SHOULDER_MIN = -96
_LIFT = 100  # includes up to 56 ticks of initial gravity preload
# Both return and sorting read at least once every three 20 Hz writes. A
# passive joint travelling more than a full-speed feedback interval is a
# gross excursion, even if it happens to leave more clearance at the elbow.
_PASSIVE_TRAVEL = MOTION_LIMITS["speed"] * 3 / FPS


def candidate(arm: ColorPlanner, start: list[int]) -> bool:
    """Recognise a tightly folded R1 separately from an ordinary standby."""
    if not arm.fixed or arm.table.get("board_model") != "u_r1" or not arm.table.get("corner"):
        return False
    arm._check_limits(start)
    angles = np.degrees(arm._angles(start))
    return all(lo <= angle <= hi for angle, (lo, hi) in zip(angles, _FOLD_LIMITS, strict=True))


def deep_shoulder(arm: ColorPlanner, start: list[int], *, settling: bool = False) -> bool:
    """Identify the tucked shoulder for a normal, full-clearance J3 lift.

    A stationary J5 need not be at the wrist zero when *all* rigid bodies
    already clear the ordinary margin. This never enables overlap exceptions.
    """
    if not arm.fixed or arm.table.get("board_model") != "u_r1" or not arm.table.get("corner"):
        return False
    arm._check_limits(start)
    angles = np.degrees(arm._angles(start))
    return (settling or bool(angles[1] < ORDINARY_SHOULDER_MIN)) and all(
        lo <= angle <= hi for angle, (lo, hi) in zip(angles[:4], _FOLD_LIMITS[:4], strict=True)
    )


def blocked_fold(arm: ColorPlanner, start: list[int]) -> str:
    """Explain an already blocked self-pair when the R1 elbow exit is unavailable.

    Call only after candidate() failed. A wrist angle alone never blocks an
    otherwise clear pose. Scene obstacles stay with their own path checks.
    """
    if not arm.fixed or arm.table.get("board_model") != "u_r1" or not arm.table.get("corner"):
        return ""
    world = arm.world
    gap, first, second = world.clearance(start)
    floor = _FLOORS.get(frozenset((first, second)))
    if not math.isfinite(gap) or gap > _MARGIN or floor is None:
        return ""
    if gap <= 0:
        # clearance() short-circuits at the first overlap, so the reported
        # pair can vary with scene geometry. Revisit the intersecting boxes
        # only for diagnosis, without changing the planner's clearance cache.
        bounds = world.pair_bounds(start, world.a, world.b)
        for index in np.flatnonzero(bounds == 0):
            i, j = int(world.a[index]), int(world.b[index])
            limit = _FLOORS.get(frozenset((world.names[i], world.names[j])))
            if limit is None:
                continue
            distance = world.pair_distance(i, j, 0.02)
            if distance < gap:
                gap, first, second, floor = distance, world.names[j], world.names[i], limit
    axes = [
        f"J{i} {angle:.2f}°（范围 {lo}° 至 {hi}°）"
        for i, (angle, (lo, hi)) in enumerate(zip(np.degrees(arm._angles(start)), _FOLD_LIMITS, strict=True), 1)
        if not lo <= angle <= hi
    ]
    limit = f"，低于抬肘起姿下限 {floor * 1000:.2f} mm" if gap < floor else ""
    message = (
        f"从臂起姿 · {first} 与 {second} 模型净距 {gap * 1000:.2f} mm{limit}。"
        f"{'、'.join(axes)}超出部件贴近时允许的折叠范围。请先核实起姿和关节标定。"
    )
    arm.step = "从臂起姿"
    arm._report_risk(start, first, second, gap, message)
    return message


class ElbowEscape:
    """Track individual, initially tight mesh pieces until full clearance.

    Use a private pair list for the ordinary continuous sweep. Only the tight
    pieces are checked separately, at sub-tick intervals on the way out.
    No change to the caller's collision world or its clearance cache.
    """

    def __init__(self, arm: ColorPlanner, start: list[int]) -> None:
        self.full_clearance = not candidate(arm, start)
        if (
            (self.full_clearance and not deep_shoulder(arm, start, settling=True))
            or arm.contact or start[5] < arm.cfg["open_tick"] - 65
        ):
            raise ValueError("仅允许从 R1 空爪折叠姿态抬肘。")
        self.arm = arm
        self.start = start.copy()
        self.goal = start.copy()
        self.goal[2] += _LIFT
        arm._check_limits(self.goal)
        check_roll_sweep(arm.cal, start[4], start[4])
        if arm.tcp(self.goal)[2] <= arm.tcp(start)[2]:
            raise ValueError("抬肘方向异常，请核对 J3 标定。")
        world = arm.world
        self.close: list[tuple[int, int, float]] = []
        self.previous = self.start
        if self.full_clearance:
            # No pair removal or relaxed fold floors on this route.
            arm.check(start)
            self.cleared = True
            return
        bounds = world.pair_bounds(start, world.a, world.b)
        keep = np.ones(len(bounds), dtype=bool)
        for index in np.flatnonzero(bounds <= _MARGIN):
            i, j = int(world.a[index]), int(world.b[index])
            floor = _FLOORS.get(frozenset((world.names[i], world.names[j])))
            if floor is None:
                continue
            distance = world.pair_distance(i, j, 0.02)
            if not math.isfinite(distance):
                raise ValueError("折叠脱离 · 无法核实起姿模型净距。")
            if distance < floor:
                message = (
                    f"折叠脱离 · {world.names[i]} 与 {world.names[j]} 超出起姿范围，"
                    f"模型净距 {distance * 1000:.2f} mm，低于抬肘起姿下限 {floor * 1000:.2f} mm。"
                )
                arm._report_risk(start, world.names[i], world.names[j], distance, message)
                raise ValueError(message)
            if distance <= _MARGIN:
                self.close.append((i, j, floor))
                keep[index] = False
        self.others = copy(world)
        self.others.a, self.others.b = world.a[keep], world.b[keep]
        self.others.cache = {}
        self.peak = self._distances(start)
        self.cleared = not self.close

    def _block(self, i: int, j: int, distance: float) -> None:
        w = self.arm.world
        raise ValueError(
            f"折叠脱离 · {w.names[i]} 与 {w.names[j]} 未持续分离或超出起姿范围，"
            f"模型净距 {distance * 1000:.2f} mm。"
        )

    def _distances(self, ticks) -> np.ndarray:
        world = self.arm.world
        world.pair_bounds(ticks, world.a, world.b)
        return np.array([world.pair_distance(i, j, 0.02) for i, j, _ in self.close])

    def check(self, ticks: list[int], *, measured: bool = False, final: bool = False) -> None:
        """Require outward progress, including measured drift between samples."""
        arm = self.arm
        arm._check_limits(ticks)
        a, b = np.array(self.previous), np.array(ticks)
        drift = np.abs(b - self.start)
        if drift[5] > (20 if measured else 0):
            raise ValueError("单轴抬肘时夹爪开度已变化，已停止。")
        # Commands must remain J3-only. On feedback, allow passive settling
        # inside the verified fold and sweep the actual multi-axis path below.
        # The elbow itself is leaving that fold, so only test the held axes.
        held = [*ticks[:2], self.start[2], *ticks[3:]]
        if not measured and held != self.start:
            raise ValueError("单轴抬肘指令包含其他关节运动，已停止。")
        if measured:
            # This bounds a sudden jump between reads, not a settled position bias.
            change = np.abs(b - a)
            axis = max((0, 1, 3, 4), key=change.__getitem__)
            if change[axis] > _PASSIVE_TRAVEL:
                raise ValueError(f"单轴抬肘时 J{axis + 1} 异常移动 {change[axis]} ticks，已停止。")
            in_window = deep_shoulder(arm, held, settling=True) if self.full_clearance else candidate(arm, held)
            if not in_window:
                raise ValueError("单轴抬肘时其他关节已离开折叠姿态范围，已停止。")
        if not self.start[2] - 2 <= ticks[2] <= self.goal[2] + 5:
            raise ValueError("J3 反向移动或超出抬肘行程，已停止。")
        world = arm.world
        try:
            if not self.cleared:
                arm.world = self.others
            arm.check(ticks)
            if not np.array_equal(a, b):
                arm._sweep(a, b)
        finally:
            arm.world = world
        if not self.cleared:
            count = max(1, int(np.abs(b[:5] - a[:5]).sum()) * 2)
            for index in range(1, count + 1):
                if arm.guard:
                    arm.guard()
                q = a + (b - a) * (index / count)
                gaps = self._distances(q)
                # Keep a running maximum so that encoder jitter cannot excuse
                # a slow closing motion. Once clear, never re-enter the fold.
                for k, (i, j, floor) in enumerate(self.close):
                    minimum = max(floor, self.peak[k] - (0.0007 if measured else 1e-6))
                    if not math.isfinite(gaps[k]) or gaps[k] < minimum:
                        self._block(i, j, gaps[k])
                self.peak = np.maximum(self.peak, np.minimum(gaps, _MARGIN + 0.001))
                if gaps.min() > _MARGIN + 0.001:
                    arm._sweep(q, b)
                    self.cleared = True
                    break
        if final:
            arm.check(ticks)
            if ticks[2] <= self.start[2] or arm.tcp(ticks)[2] <= arm.tcp(self.start)[2]:
                raise ValueError("J3 尚未抬离折叠区，未启动高位待命。")
        self.previous = list(ticks)
