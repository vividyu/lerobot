"""One-way J3 departure from a measured, empty R1 fold. No hardware I/O."""

from __future__ import annotations

import math
from copy import copy

import numpy as np

from .board_model import is_printed
from .color_planner import FPS, ColorPlanner
from .photo_pose import MOTION_LIMITS
from .wrist_clearance import check_roll_sweep

_MARGIN = MOTION_LIMITS["margin_mm"] / 1000
# Only pieces already close at the measured R1 rest may depart under a
# separation check. Other pieces of the same bodies retain the full margin.
_FOLD_PAIRS = {
    frozenset(("link1", "gripper_link")),
    frozenset(("link2", "link4")),
    frozenset(("link2", "gripper_link")),
}
# MuJoCo can vary slightly on the same relative geometry as the shoulder
# settles. Allow only numerical noise (0.0001 mm), including on feedback.
_DISTANCE_EPS = 1e-7
_FOLD_LIMITS = ((-10, 10), (-98, -82), (-6, 14), (70, 92), (-10, 10))
ORDINARY_SHOULDER_MIN = -96
_LIFT = 100  # includes up to 56 ticks of initial gravity preload
# Both return and sorting read at least once every three 20 Hz writes. A
# passive joint travelling more than a full-speed feedback interval is a
# gross excursion, even if it happens to leave more clearance at the elbow.
_PASSIVE_TRAVEL = MOTION_LIMITS["speed"] * 3 / FPS


def candidate(arm: ColorPlanner, start: list[int]) -> bool:
    """Recognise a tightly folded R1 separately from an ordinary standby."""
    if not arm.fixed or not is_printed(arm.table) or not arm.table.get("corner"):
        return False
    arm._check_limits(start)
    angles = np.degrees(arm._angles(start))
    return all(lo <= angle <= hi for angle, (lo, hi) in zip(angles, _FOLD_LIMITS, strict=True))


def deep_shoulder(arm: ColorPlanner, start: list[int], *, settling: bool = False) -> bool:
    """Identify the tucked shoulder for a normal, full-clearance J3 lift.

    A stationary J5 need not be at the wrist zero when *all* rigid bodies
    already clear the ordinary margin. This never enables overlap exceptions.
    """
    if not arm.fixed or not is_printed(arm.table) or not arm.table.get("corner"):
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
    if not arm.fixed or not is_printed(arm.table) or not arm.table.get("corner"):
        return ""
    world = arm.world
    gap, first, second = world.clearance(start)
    if not math.isfinite(gap) or gap > _MARGIN or frozenset((first, second)) not in _FOLD_PAIRS:
        return ""
    if gap <= 0:
        # clearance() short-circuits at the first overlap, so the reported
        # pair can vary with scene geometry. Revisit the intersecting boxes
        # only for diagnosis, without changing the planner's clearance cache.
        bounds = world.pair_bounds(start, world.a, world.b)
        for index in np.flatnonzero(bounds == 0):
            i, j = int(world.a[index]), int(world.b[index])
            if frozenset((world.names[i], world.names[j])) not in _FOLD_PAIRS:
                continue
            distance = world.pair_distance(i, j, 0.02)
            if distance < gap:
                gap, first, second = distance, world.names[j], world.names[i]
    axes = [
        f"J{i} {angle:.2f}°（范围 {lo}° 至 {hi}°）"
        for i, (angle, (lo, hi)) in enumerate(zip(np.degrees(arm._angles(start)), _FOLD_LIMITS, strict=True), 1)
        if not lo <= angle <= hi
    ]
    message = (
        f"从臂起姿 · {first} 与 {second} 模型净距 {gap * 1000:.2f} mm。"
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
        if arm.guard:
            arm.guard()
        self.full_clearance = not candidate(arm, start)
        if (
            (self.full_clearance and not deep_shoulder(arm, start, settling=True))
            or arm.contact or start[5] < arm.cfg["open_tick"] - 65
        ):
            raise ValueError("仅允许从 R1/R2 空爪折叠姿态抬肘。")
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
        self.elbow_peak = start[2]
        if self.full_clearance:
            arm.check(start)
            self.cleared = True
            return
        bounds = world.pair_bounds(start, world.a, world.b)
        if not np.isfinite(bounds).all():
            raise ValueError("折叠脱离 · 无法核实起姿模型净距。")
        keep = np.ones(len(bounds), dtype=bool)
        for index in np.flatnonzero(bounds <= _MARGIN):
            i, j = int(world.a[index]), int(world.b[index])
            if frozenset((world.names[i], world.names[j])) not in _FOLD_PAIRS:
                continue
            distance = world.pair_distance(i, j, 0.02)
            if not math.isfinite(distance):
                raise ValueError("折叠脱离 · 无法核实起姿模型净距。")
            if distance <= _MARGIN:
                self.close.append((i, j, distance))
                keep[index] = False
        self.others = copy(world)
        self.others.a, self.others.b = world.a[keep], world.b[keep]
        self.others.cache = {}
        self.peak = np.array([initial for _, _, initial in self.close])
        self.trend_peak = self.peak.copy()
        self.cleared = not self.close
        # Check the initial pose itself even if the first observation differs.
        self._ordinary_checks(start)

    def _ordinary_checks(self, ticks: list[int], previous: np.ndarray | None = None) -> None:
        """Apply the normal clearance and continuous sweep to every other pair."""
        arm = self.arm
        world = arm.world
        try:
            if not self.cleared:
                arm.world = self.others
            arm.check(ticks)
            if previous is not None and not np.array_equal(previous, ticks):
                arm._sweep(previous, np.asarray(ticks))
        finally:
            arm.world = world

    def _distances(self, ticks: np.ndarray) -> np.ndarray:
        world = self.arm.world
        if not np.isfinite(world.pair_bounds(ticks, world.a, world.b)).all():
            raise ValueError("折叠脱离 · 无法核实路径模型净距。")
        return np.array([world.pair_distance(i, j, 0.02) for i, j, _ in self.close])

    def _check_separation(self, a: np.ndarray, b: np.ndarray, *, measured: bool) -> None:
        """Track each tight piece until the full sweep can cover the rest of this interval."""
        arm = self.arm
        count = max(1, int(np.abs(b[:5] - a[:5]).sum()) * 2)
        for index in range(1, count + 1):
            if arm.guard:
                arm.guard()
            q = a + (b - a) * (index / count)
            gaps = self._distances(q)
            # For the *trend only*, resolve one count of J5 encoder chatter
            # against the original held roll and one count of elbow backlash
            # against its furthest reading. Neither reference walks backwards.
            # Evaluate the real geometry separately, including within a tick.
            trend = gaps
            if measured:
                ref = q.copy()
                if abs(q[4] - self.start[4]) <= 1:
                    ref[4] = self.start[4]
                if self.elbow_peak - 1 <= q[2] < self.elbow_peak:
                    ref[2] = self.elbow_peak
                if not np.array_equal(ref, q):
                    trend = self._distances(ref)
            for k, (i, j, _) in enumerate(self.close):
                peak, gap = self.peak[k], gaps[k]
                reentry = (peak > 0 >= gap) or (peak > _MARGIN >= gap)
                if (
                    not math.isfinite(gap) or not math.isfinite(trend[k]) or reentry
                    or trend[k] < self.trend_peak[k] - _DISTANCE_EPS
                ):
                    first, second = arm.world.names[j], arm.world.names[i]
                    distance = float(gap) if math.isfinite(gap) else None
                    detail = "模型净距无效" if distance is None else f"模型净距 {distance * 1000:.2f} mm"
                    message = f"折叠脱离 · {first} 与 {second} 未持续分离，{detail}。"
                    if measured:
                        message += f"相邻回读 {a.tolist()} → {b.tolist()}。"
                    arm._report_risk(q, first, second, distance, message)
                    raise ValueError(message)
            self.peak = np.maximum(self.peak, np.minimum(gaps, _MARGIN + 0.001))
            self.trend_peak = np.maximum(self.trend_peak, np.minimum(trend, _MARGIN + 0.001))
            if gaps.min() > _MARGIN + 0.001:
                arm._sweep(q, b)
                self.cleared = True
                return

    def check(self, ticks: list[int], *, measured: bool = False, final: bool = False) -> None:
        """Require outward progress, including measured drift between samples."""
        arm = self.arm
        arm._check_limits(ticks)
        a, b = np.array(self.previous), np.array(ticks)
        drift = np.abs(b - self.start)
        if arm.contact or ticks[5] < arm.cfg["open_tick"] - 65:
            raise ValueError("单轴抬肘时无法确认空爪，已停止。")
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
            if ticks[4] != self.previous[4]:
                check_roll_sweep(arm.cal, self.previous[4], ticks[4])
        # Bound chatter against the furthest read, even after clearance.
        # A sequence of small reversals must not walk the elbow backwards.
        if ticks[2] < self.elbow_peak - (2 if measured else 0):
            raise ValueError("J3 反向移动，未持续分离，已停止。")
        if ticks[2] > self.goal[2] + (5 if measured else 0):
            raise ValueError("J3 超出抬肘行程，已停止。")
        self._ordinary_checks(ticks, a)
        if not self.cleared:
            self._check_separation(a, b, measured=measured)
        if final:
            arm.check(ticks)
            if ticks[2] <= self.start[2] or arm.tcp(ticks)[2] <= arm.tcp(self.start)[2]:
                raise ValueError("J3 尚未抬离折叠区，未启动高位待命。")
            self.cleared = True
        self.elbow_peak = max(self.elbow_peak, ticks[2])
        self.previous = list(ticks)
