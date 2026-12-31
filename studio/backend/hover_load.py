"""One prevalidated motion with bounded, segment-local gravity feedforward."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from . import wrist_servo
from .color_planner import FPS, ColorPlanner
from .motion_feedback import MotionStallError
from .photo_pose import MOTION_LIMITS

Pose = list[int]
MAX_LEAD = 24


class _PauseStream(Exception):
    """Discard unissued targets after checking the measured pose and sweep."""


@dataclass
class HoverLoad:
    planner: ColorPlanner
    lift: bool
    plane: float
    prior: Sequence[dict] = ()
    interrupted: bool = field(default=False, init=False)
    history: list[dict] = field(default_factory=list, init=False)
    tail_recheck: bool = field(default=False, init=False)

    def _gain(self, q: Pose, axis: int) -> np.ndarray:
        # TCP is rounded to 0.1 mm. Estimate the local mm/tick derivative.
        a, b = q.copy(), q.copy()
        a[axis] -= 3
        b[axis] += 3
        return np.subtract(self.planner.tcp(b), self.planner.tcp(a)) / 6

    def _lead(self, start: Pose, end: Pose) -> tuple[int, int]:
        """Estimate the lag once, and only on the axis lifting against gravity."""
        gains = {j: self._gain(start, j) for j in (1, 2)}
        j = max(gains, key=lambda k: max(0, end[k] - start[k]) * gains[k][2])
        x, y, z = gains[j]
        if z <= 0.05 or end[j] <= start[j]:
            return j, 0
        # Error is measured against the last *issued* command. Never add a
        # previous feedforward value to a new one. Ignore unrelated arm poses.
        recent = [row for row in self.prior
                  if row.get("step") in {"接近玉石", "移至预抓高度", "夹爪视觉纠偏", wrist_servo.RESTORE_HOVER}
                  and row.get("error_ticks")]
        lag = max((-row["error_ticks"][j] for row in recent), default=0)
        if self.lift and j == 1 and recent:
            # The first shoulder lift after sag has no upward sample yet.
            # R14–16: 17–19 ticks at ~0.47–0.5 mm/tick. Prefer a measured
            # upward response once available, including an unloaded one.
            lag = next((-r["error_ticks"][j] for r in reversed(recent)
                        if r["step"] == wrist_servo.RESTORE_HOVER), min(19, round(9.5 / z)))
        elif not self.lift and recent and recent[-1]["step"] == wrist_servo.RESTORE_HOVER:
            # A preceding correction may have stopped before the supporting
            # joint was loaded. Estimate lost travel from its *measured* sag.
            for row in reversed(recent[:-1]):
                if row["step"] == "夹爪视觉纠偏" and row.get("actual") and row.get("nominal_xyz_mm"):
                    drop = row["nominal_xyz_mm"][2] - self.planner.tcp(row["actual"])[2]
                    lag = max(lag, round(drop / z))
                    break
        # Keep the entire command inside the hover area even if all play
        # vanishes. The measured path is checked independently during travel.
        room = self.plane + 3.5 - max(self.planner.tcp(start)[2], self.planner.tcp(end)[2])
        # A short side-step must not inherit the entire deficit of the
        # preceding long approach, especially when the load releases.
        bounds = (MAX_LEAD if self.lift else min(MAX_LEAD, (end[j] - start[j]) // 2),
                  (10 if self.lift else room) / z, 6.5 / max(.01, math.hypot(x, y)),
                  self.planner.limits[j, 1] - end[j])
        return j, max(0, int(min(lag, *bounds)))

    def _trajectory(self, frames: list[Pose], guard: Callable) -> tuple[list[Pose], dict]:
        """Blend one preload into the original IK curve at the planner rate."""
        j, bias = self._lead(frames[0], frames[-1])
        # Cubic smoothstep starts and finishes at rest. Reserve additional
        # time for its peak acceleration and speed, without pausing the arm.
        duration = max(math.sqrt(6 * bias / MOTION_LIMITS["acceleration"]),
                       1.5 * bias / MOTION_LIMITS["speed"])
        count = len(frames) - 1
        ramp = math.ceil(duration * FPS)
        # Load-bearing axis takes up play while the other axes ease into
        # motion. Both curves overlap and share a single timed stream.
        offset = math.ceil(ramp * .55)
        steps = max(count + offset, ramp)
        path, lead = [frames[0]], {}
        self.planner.check(frames[0])
        for i in range(1, steps + 1):
            guard()
            u = min(1., i / max(1, ramp))
            q = frames[min(count, max(0, i - offset))].copy()
            q[5] = frames[0][5]
            amount = round(bias * u * u * (3 - 2 * u))
            q[j] += amount
            z = self.planner.tcp(q)[2]
            if not wrist_servo.above_stone(self.planner.cfg, z) or z > self.plane + 14:
                raise MotionStallError("重力补偿轨迹超出预抓区域，未启动。")
            self.planner.check(q)
            self.planner._sweep(np.asarray(path[-1]), np.asarray(q))
            path.append(q)
            lead[tuple(q)] = [amount, 0] if j == 1 else [0, amount]
        return path, lead

    def run(
        self, frames: list[Pose], send: Callable, guard: Callable, measure: Callable,
        notify: Callable, *, pregrasp: bool = False,
    ) -> Pose:
        """Feedback may stop the stream, never append another command sequence."""
        guard()
        start = last = frames[0]
        origin, goal = (self.planner.tcp(q) for q in (start, frames[-1]))
        best = origin[2]
        if not self.lift and self.plane - best > wrist_servo.HOVER_SAG_MM:
            self.interrupted = True
            return start
        delta = np.subtract(goal[:2], origin[:2])
        closest = math.hypot(*delta)
        reversed_once = False
        path, offsets = self._trajectory(frames, guard)
        if len(path) == 1:
            return start
        notify(best, offsets[tuple(path[-1])])

        def watch(target: Pose, actual: Pose) -> None:
            nonlocal last, best, closest, reversed_once
            guard()
            measure(target, actual)
            last = target
            point = self.planner.tcp(actual)
            z = point[2]
            distance = math.dist(point[:2], goal[:2])
            self.history.append(dict(z_mm=z, anchor_xyz_mm=origin, xy_error_mm=round(distance, 3),
                                     compensation_ticks=offsets[tuple(target)], actual=actual.copy(), target=target))
            if (not wrist_servo.above_stone(self.planner.cfg, z)
                    or abs(actual[5] - start[5]) > 20 or z > self.plane + 4):
                raise MotionStallError("补偿时高度或夹爪状态异常。")
            if self.lift:
                if z < best - wrist_servo.HOVER_SAG_MM or math.dist(origin[:2], point[:2]) > 4:
                    raise MotionStallError("恢复高度时仍在下沉或横向漂移，已停止补偿。")
                best = max(best, z)
                if z >= self.plane - .4:
                    raise _PauseStream
            else:
                closest = min(closest, distance)
                reverse = wrist_servo.reversed_xy(origin, point, delta)
                if (self.plane - z > wrist_servo.HOVER_SAG_MM or distance > closest + 1.5
                        or (reverse and reversed_once)):
                    raise _PauseStream
                reversed_once = reverse

        guard()
        try:
            send(path, guard, watch)
            last = path[-1]
        except _PauseStream:
            self.interrupted = True
        guard()
        if self.lift:
            if best <= origin[2] + .5 and self.plane - best > wrist_servo.HOVER_SAG_MM:
                raise MotionStallError("恢复高度时未抬起，已停止补偿。")
        else:
            # ColorTask owns the stationary read and new wrist observations.
            self.tail_recheck = bool(pregrasp and self.history
                                     and self.history[-1]["z_mm"] >= self.plane - wrist_servo.HOVER_SAG_MM)
        return last
