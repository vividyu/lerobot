"""One prevalidated motion with bounded, segment-local gravity feedforward."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from . import wrist_servo
from .color_planner import FPS, ColorPlanner
from .photo_pose import MOTION_LIMITS

Pose = list[int]
MAX_LEAD = 24


@dataclass
class HoverLoad:
    planner: ColorPlanner
    plane: float
    prior: Sequence[dict] = ()
    history: list[dict] = field(default_factory=list, init=False)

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
                  if row.get("step") in {"接近玉石", "移至预抓高度", "夹爪视觉纠偏"}
                  and row.get("error_ticks")]
        lag = max((-row["error_ticks"][j] for row in recent), default=0)
        # Keep the entire command inside the hover area even if all play
        # vanishes. The measured path is checked independently during travel.
        room = self.plane + 3.5 - max(self.planner.tcp(start)[2], self.planner.tcp(end)[2])
        # A short side-step must not inherit the entire deficit of the
        # preceding long approach, especially when the load releases.
        bounds = (MAX_LEAD, (end[j] - start[j]) // 2,
                  room / z, 6.5 / max(.01, math.hypot(x, y)),
                  self.planner.limits[j, 1] - end[j])
        return j, max(0, int(min(lag, *bounds)))

    def _trajectory(self, frames: list[Pose], guard: Callable) -> tuple[list[Pose], dict]:
        """Blend one preload into the original IK curve at the planner rate."""
        try:
            j, bias = self._lead(frames[0], frames[-1])
        except (ArithmeticError, ValueError):
            return frames, {}  # Numerical estimate only. Never catch a collision or a bus failure below.
        if not bias:
            return frames, {}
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
                return frames, {}  # Use the already checked nominal path.
            self.planner.check(q)
            self.planner._sweep(np.asarray(path[-1]), np.asarray(q))
            path.append(q)
            lead[tuple(q)] = [amount, 0] if j == 1 else [0, amount]
        return path, lead

    def run(
        self, frames: list[Pose], send: Callable, guard: Callable, measure: Callable,
        notify: Callable,
    ) -> Pose:
        """Send one smooth path. Neither sag nor rebound starts a second stream."""
        guard()
        path, offsets = self._trajectory(frames, guard)
        if len(path) == 1:
            return path[0]
        notify(self.planner.tcp(path[0])[2], offsets.get(tuple(path[-1]), [0, 0]))

        def watch(target: Pose, actual: Pose) -> None:
            measure(target, actual)
            self.history.append(dict(z_mm=self.planner.tcp(actual)[2], actual=actual.copy(),
                                     compensation_ticks=offsets.get(tuple(target), [0, 0]), target=target))

        send(path, guard, watch)
        guard()
        return path[-1]
