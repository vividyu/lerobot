"""Short, feedback-governed R1 motions above the pick. No bias survives the leg."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from . import wrist_servo
from .color_planner import ColorPlanner
from .motion_feedback import MotionStallError

Pose = list[int]
MAX_LEAD = 24
INCREMENT = 4
MAX_WINDOWS = 36
AXIS_TOL_MM = 0.85


class _PauseStream(Exception):
    """Discard unissued targets after checking the measured pose and sweep."""


@dataclass
class HoverLoad:
    planner: ColorPlanner
    lift: bool
    plane: float
    interrupted: bool = False
    history: list[dict] = field(default_factory=list)
    tail_recheck: bool = field(default=False, init=False)

    def _gain(self, q: Pose, axis: int) -> np.ndarray:
        # FK is rounded to 0.1 mm. Use a short baseline for the derivative.
        a, b = q.copy(), q.copy()
        a[axis] -= 3
        b[axis] += 3
        return np.subtract(self.planner.tcp(b), self.planner.tcp(a)) / 6

    def needs_feedback(self, start: Pose, target: Pose, actual: Pose) -> bool:
        pos, plan, source = map(self.planner.tcp, (actual, target, start))
        z, planned, origin = pos[2], plan[2], source[2]
        # The load-bearing joint must start moving before its opposite
        # consumes the available height. React even to a small initial lag.
        if any(target[j] > start[j] and actual[j] <= start[j]
               and self._gain(actual, j)[2] > 0.05 for j in (1, 2)):
            return True
        if self.lift:
            return z < origin - 0.35 or planned - z > 0.65 or math.dist(pos[:2], source[:2]) > AXIS_TOL_MM
        if z < self.plane - wrist_servo.HOVER_SAG_MM or z < origin - 0.55:
            return True
        return math.dist(pos[:2], plan[:2]) > AXIS_TOL_MM or planned - z > 0.5

    def _entry(self, frames: list[Pose]) -> list[Pose]:
        """Use the first bus read to verify the supporting joint by itself."""
        start, end = frames[0], frames[-1]
        for j, other in ((1, 2), (2, 1)):
            if end[j] - start[j] < 3 or end[other] >= start[other] or self._gain(start, j)[2] <= 0.05:
                continue
            # Remove only repeated initial positions. Check each altered
            # pose and the transition back onto the nominal trajectory.
            lead = start.copy()
            lead[j] += 1
            prefix = [start, lead]
            for i, q in enumerate(frames[1:], 1):
                if q[j] >= lead[j]:
                    break
                if q != start:
                    held = q.copy()
                    held[j] = lead[j]
                    prefix.append(held)
            for a, b in zip(prefix, [*prefix[1:], frames[i]], strict=True):
                self.planner.check(b)
                self.planner._sweep(np.asarray(a), np.asarray(b))
            return [*prefix, *frames[i:]]
        return frames

    def _window(self, actual: Pose, last: Pose, goal: Pose, ref: Pose) -> list[Pose]:
        """Validate both the commanded path and possible catch-up from feedback."""
        frames = [last]
        expected = self.planner.tcp(ref)
        # Quantise a small lift as one coupled change. Independent rounding
        # can otherwise insert an elbow-only dip at either end of a window.
        for f in (0.25, 0.75, 1.0):
            rise = goal[1] - last[1]
            if self.lift and 0 < rise <= 2 and 0 < last[2] - goal[2] <= 2 * rise:
                f = int(f * rise) / rise
            q = [a + round((b - a) * f) for a, b in zip(last, goal, strict=True)]
            pos = self.planner.tcp(q)
            if (not wrist_servo.above_stone(self.planner.cfg, pos[2])
                    or pos[2] > self.plane + 14 or math.dist(pos[:2], expected[:2]) > 8):
                raise MotionStallError("补偿超出预抓区域，未继续加力。")
            self.planner.check(q)
            for source in (frames[-1], actual):
                if source != q:
                    self.planner._sweep(np.asarray(source), np.asarray(q))
            frames.append(q)
        return frames

    def _next(self, actual: Pose, last: Pose, ref: Pose, start: Pose) -> tuple[Pose, list[int]]:
        """Track a fixed Cartesian reference with measured, leg-local joint lead."""
        gains = np.column_stack([self._gain(actual, j) for j in (1, 2)])
        pos, origin = map(self.planner.tcp, (actual, start))
        # J4 play also changes the radius. Estimate the small residual at
        # this waypoint and solve for J2/J3 together, never for J1 or grip.
        projected = ref.copy()
        projected[3] += max(-4, min(4, actual[3] - last[3]))
        desired = self.planner.tcp(ref)
        if self.lift:
            desired[:2] = origin[:2]
        else:
            desired[2] = origin[2]
        residual = np.subtract(desired, self.planner.tcp(projected))
        trim = np.linalg.lstsq(gains, residual, rcond=0.1)[0].clip(-3, 3).round().astype(int)
        # Losing height is permitted only against *measured* headroom.
        # In particular, positive J3 commands do not fund a J2 reduction.
        waiting = any(ref[k] > start[k] and actual[k] <= start[k] for k in (1, 2))
        headroom = max(0.0, pos[2] - origin[2] + (0.0 if self.lift or waiting else 0.35))
        command = last.copy()
        for j in range(5):
            wanted = ref[j]
            if j == 3 and not self.lift and waiting:
                # Advancing the wrist alone pulls the TCP back while the
                # elbow takes up play. Wait for the loaded joint instead.
                continue
            if j in (1, 2):
                gain = gains[2, j - 1]
                loss = max(0, min(MAX_LEAD, last[j] - actual[j])) if gain > 0.05 else 0
                wanted += max(-MAX_LEAD, min(MAX_LEAD, loss + int(trim[j - 1])))
                if gain > 0.05 and wanted < last[j]:
                    drop = min(last[j] - wanted, int(headroom / gain), INCREMENT)
                    wanted = last[j] - drop
                    headroom -= gain * drop
            command[j] += max(-INCREMENT, min(INCREMENT, wanted - last[j]))
        if self.lift:
            # The shoulder can suddenly catch up. Do not raise past the
            # plane while the elbow is still catching up to its reference.
            predicted = [a + c - b for a, b, c in zip(actual, last, command, strict=True)]
            while (command[1] > last[1] and gains[2, 0] > 0.05
                   and self.planner.tcp(predicted)[2] > self.plane + 0.2):
                predicted[1] -= 1
                command[1] -= 1
        return command, [command[j] - ref[j] for j in (1, 2)]

    def run(
        self, frames: list[Pose], send: Callable, guard: Callable, measure: Callable, observe: Callable,
        wait: Callable, notify: Callable, *, pregrasp: bool = False,
    ) -> Pose:
        """Use the nominal segment until feedback requires re-planning."""
        start = frames[0]
        last = start

        def watch(target: Pose, actual: Pose) -> None:
            nonlocal last
            measure(target, actual)
            last = target
            if self.needs_feedback(start, target, actual):
                raise _PauseStream

        # A camera restart can supply a new, lower starting pose.
        if not self.lift and self.plane - self.planner.tcp(start)[2] > wrist_servo.HOVER_SAG_MM:
            self.interrupted = True
            return start
        try:
            send(self._entry(frames), guard, watch)
            return frames[-1]
        except _PauseStream:
            self.interrupted = True
        # Let a vibration settle. Never absorb camera, estop, transport or IK errors.
        guard()
        wait(0.08)
        guard()
        actual = observe()
        original = self.planner.tcp(start)
        here = self.planner.tcp(actual)
        delta = np.subtract(self.planner.tcp(frames[-1])[:2], original[:2])
        if not self.lift and (
            self.plane - here[2] > wrist_servo.HOVER_SAG_MM or wrist_servo.reversed_xy(original, here, delta)
        ):
            return last  # caller restores vertically and takes new observations
        if not wrist_servo.above_stone(self.planner.cfg, here[2]):
            raise MotionStallError("指尖净空不足，未继续纠偏。")
        # Retain the original IK reference. Re-running vertical IK from a
        # dipped pose would silently move the axis to the side.
        # Some consecutive IK samples are several ticks apart. Interpolate
        # the reference only, so play at J4 cannot strand the controller
        # between two samples whose spacing exceeds the remaining lookahead.
        path = [start]
        for a, b in zip(frames[:-1], frames[1:], strict=True):
            span = max(1, abs(a[1] - b[1]), abs(a[2] - b[2]))
            for k in range(1, span + 1):
                path.append([u + round((v - u) * k / span) for u, v in zip(a, b, strict=True)])
        goal = original[:2] if self.lift else self.planner.tcp(path[-1])[:2]
        index = still = 0
        anchor = actual
        best = here[2]
        closest = math.hypot(*delta)

        def checked_position(feedback: Pose):
            point = self.planner.tcp(feedback)
            if (not wrist_servo.above_stone(self.planner.cfg, point[2])
                    or abs(feedback[5] - start[5]) > 20 or point[2] > self.plane + 4):
                raise MotionStallError("补偿时高度或夹爪状态异常。")
            if self.lift and (point[2] < best - 2 or math.dist(point[:2], original[:2]) > 4):
                raise MotionStallError("恢复高度时仍在下沉或横向漂移，已停止补偿。")
            return point

        def reobserve(point: list[float]) -> bool:
            nonlocal closest
            if self.lift:
                return False
            # A sideways excursion can undo progress even with a positive
            # projection onto the original direction. Stop that correction
            # and hand control back to the stationary wrist observations.
            distance = math.dist(point[:2], goal)
            closest = min(closest, distance)
            return (
                self.plane - point[2] > wrist_servo.HOVER_SAG_MM
                or wrist_servo.reversed_xy(original, point, delta)
                or distance > closest + 1.0
            )

        def sample(target: Pose, feedback: Pose) -> None:
            nonlocal last
            measure(target, feedback)
            last = target
            point = checked_position(feedback)
            if not self.lift and self.plane - point[2] > wrist_servo.HOVER_SAG_MM:
                raise _PauseStream

        for _ in range(MAX_WINDOWS):
            guard()
            pos = checked_position(actual)
            if reobserve(pos):
                return last
            best = max(best, pos[2])
            xy_error = math.dist(pos[:2], goal)
            if self.lift and pos[2] >= self.plane - 0.6 and xy_error <= AXIS_TOL_MM:
                return last
            if (not self.lift and index == len(path) - 1 and xy_error <= AXIS_TOL_MM
                    and abs(pos[2] - original[2]) < 0.8):
                return last
            # Follow actual progress, not elapsed windows. A stalled elbow
            # must not advance the wrist/shoulder through the old trajectory.
            while index + 1 < len(path):
                upcoming = path[index + 1]
                if any(upcoming[j] > max(actual[j], start[j]) + INCREMENT for j in (1, 2)):
                    break
                index += 1
            ref = path[index]
            command, lead = self._next(actual, last, ref, start)
            if command == last and index == len(path) - 1:
                # A small residual in yaw/wrist play cannot be removed with
                # shoulder lead. After real progress return to a fresh pair,
                # never keep pushing the same command or declare alignment.
                if self.lift and pos[2] >= self.plane - 0.6 and pos[2] > original[2] + 1:
                    return last
                if not self.lift and xy_error < math.hypot(*delta) - 0.5:
                    return last
            if max(abs(command[j] - actual[j]) for j in (1, 2)) > MAX_LEAD + INCREMENT:
                raise MotionStallError("肩肘持续欠行程，已停止补偿。")
            segment = self._window(actual, last, command, ref)
            self.history.append(dict(z_mm=pos[2], anchor_xyz_mm=original, xy_error_mm=round(xy_error, 3),
                                     compensation_ticks=lead, actual=actual.copy(), target=command))
            notify(pos[2], lead)
            guard()
            try:
                send(segment, guard, sample)
            except _PauseStream:
                return last
            last = command
            guard()
            actual = observe()
            if max(abs(actual[j] - anchor[j]) for j in (1, 2)) > 2:
                still = 0
                anchor = actual
            else:
                still += 1
                if still >= 7:
                    # At the end of a horizontal correction the remaining
                    # displacement can be smaller than the loaded joint play.
                    # Only return to observation after real, directed travel.
                    # The last read is newer than the final stream sample.
                    guard()
                    end = checked_position(actual)
                    residual = math.dist(end[:2], goal)
                    moved = any(
                        abs(actual[j] - start[j]) > 2
                        and (actual[j] - start[j]) * (path[-1][j] - start[j]) > 0
                        for j in (1, 2)
                    )
                    if (
                        pregrasp and not self.lift and moved
                        and residual <= wrist_servo.ALIGN_MM
                        and residual < math.hypot(*delta) - 0.5
                        and not reobserve(end)
                    ):
                        self.tail_recheck = True
                        return last
                    raise MotionStallError("肩肘补偿后无有效进展，未继续横移或合爪。")
        raise MotionStallError("肩肘补偿未收敛，已停止。")
