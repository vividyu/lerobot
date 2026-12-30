"""Empty-gripper return within a reviewed desktop scene. No camera or bus access."""

from __future__ import annotations

import threading

import numpy as np

from . import photo_planner, r1_tray
from . import table_unfold
from .color_planner import FPS, ColorPlanner
from .motion_feedback import MotionFeedback
from .photo_pose import MOTION_LIMITS
from .table_geometry import TableWorld
from .wrist_clearance import check_roll_sweep, connected_roll_limits


class TableReturn:
    """Keep the same collision world for planning, confirmation and feedback."""

    def __init__(self, env: dict, cfg: dict) -> None:
        """Build the static workcell from a private copy of the approved survey."""
        self.planner = ColorPlanner(env["cal"], env["limits"], None, cfg)
        table = cfg["table"]
        if r1_tray.enabled(table):
            r1_tray.resolve_trays(table, require_confirmed=True)
        shape = (table["stone_radius_mm"], table["tray_radius_mm"], ())
        self.world = TableWorld(env["cal"], cfg, shape, 0, returning=True)
        self.planner.world = self.world
        self.planner.step = "空爪返程"
        self.lift_end: int | None = None
        self.escape: table_unfold.ElbowEscape | None = None
        self._relaxed_high_home: bool = False
        self._relaxed_target: list[int] | None = None
        self._relaxed_start: list[int] | None = None
        self._relaxed_lift_start: list[int] | None = None

    def _plan_relaxed_leg(self, start: list[int], target: list[int], cancel: threading.Event) -> dict:
        check_roll_sweep(self.planner.cal, start[4], target[4])
        limits = self.planner.limits.copy()
        limits[4] = connected_roll_limits(self.planner.cal, start[4], *limits[4])
        result = photo_planner.plan_motion(
            self.world, start, target, limits, {**MOTION_LIMITS, "fps": FPS}, cancel, env_only=True,
        )
        rolls = [frame[4] for frame in result["frames"]]
        gap = check_roll_sweep(self.planner.cal, min(rolls), max(rolls))
        if result.get("min_clearance_mm") is not None:
            result["min_clearance_mm"] = min(result["min_clearance_mm"], int(gap * 10) / 10)
        return result

    def plan(
        self, start: list[int], target: list[int], cancel: threading.Event, *, high_home: bool = False,
    ) -> dict:
        """Only an explicit high-home request can start with a guarded elbow lift."""
        self.lift_end = None
        self.escape = None
        self._relaxed_high_home = bool(high_home)
        self._relaxed_target = list(target)
        self._relaxed_start = list(start)
        self._relaxed_lift_start = None
        already_there = (
            max(abs(a - b) for a, b in zip(start[:5], target[:5], strict=True)) <= 3
            if self.planner.relaxed
            else start[:5] == target[:5]
        )
        if already_there:
            self.planner.check(start)
            gap = self.world.clearance(start, env_only=self.planner.relaxed)[0] * 1000
            return {
                "frames": [list(start)], "fps": FPS, "kind": "direct",
                "duration_s": 0.0,
                "min_clearance_mm": int(gap * 10) / 10 if np.isfinite(gap) else None,
                "elbow_departure": False,
                "already_there": True,
            }
        if self.planner.relaxed:
            self.planner.check(start)
            self.planner._check_limits(target)
            if cancel.is_set():
                raise InterruptedError("规划已取消")
            goal = [*target[:5], start[5]]
            is_folded = high_home and table_unfold.relaxed_folded(self.planner, start)
            if is_folded:
                self.planner.min_mm = float("inf")
                prefix = table_unfold.escape_segment(self.planner, start)
                suffix_res = self._plan_relaxed_leg(prefix[-1], goal, cancel)
                self.lift_end = len(prefix) - 1
                self.high_target = list(goal)
                self._relaxed_lift_start = list(start)
                frames = prefix + suffix_res["frames"][1:]
                min_mm = suffix_res.get("min_clearance_mm")
                if np.isfinite(self.planner.min_mm):
                    esc_mm = int(self.planner.min_mm * 10) / 10
                    min_mm = esc_mm if min_mm is None else min(min_mm, esc_mm)
                return {
                    "frames": frames, "fps": FPS, "kind": suffix_res["kind"],
                    "duration_s": (len(frames) - 1) / FPS,
                    "min_clearance_mm": min_mm,
                    "elbow_departure": True,
                }
            return self._plan_relaxed_leg(start, goal, cancel)
        via_high = table_unfold.needs_high(self.planner, start, self.world)
        if high_home and via_high:
            def guard():
                if cancel.is_set():
                    raise InterruptedError("规划已取消")

            self.planner.guard = guard
            try:
                guard()
                prefix, suffix = table_unfold.high_route(self.planner, start, target)
            finally:
                self.planner.guard = None
            self.lift_end = len(prefix) - 1
            frames = prefix + suffix[1:]
            return {
                "frames": frames, "fps": FPS, "kind": "direct",
                "duration_s": (len(frames) - 1) / FPS,
                "min_clearance_mm": int(self.planner.min_mm * 10) / 10,
                "elbow_departure": True,
            }
        self.planner.check(start)
        if cancel.is_set():
            raise InterruptedError("规划已取消")
        # Camera and tool share the upstream motion, so moving other joints
        # cannot bypass a blocked J5 angle. Constrain both RRT trees and every
        # interpolated edge without changing the operator's joint limits.
        check_roll_sweep(self.planner.cal, start[4], target[4])
        limits = self.planner.limits.copy()
        limits[4] = connected_roll_limits(self.planner.cal, start[4], *limits[4])
        # Validate each rounded edge at the actual write rate, including RRT turns.
        result = photo_planner.plan_motion(
            self.world, start, target, limits, {**MOTION_LIMITS, "fps": FPS}, cancel,
        )
        rolls = [frame[4] for frame in result["frames"]]
        gap = check_roll_sweep(self.planner.cal, min(rolls), max(rolls))
        result["min_clearance_mm"] = min(result["min_clearance_mm"], int(gap * 10) / 10)
        return result

    def confirm(self, actual: list[int], frames: list[list[int]]) -> None:
        """Only allow encoder chatter and check the actual first swept interval."""
        if self.planner.relaxed:
            self.planner.check(actual)
            check_roll_sweep(self.planner.cal, actual[4], actual[4])
            goal = self._relaxed_target or frames[-1]
            if actual != frames[0]:
                rebuilt = self.plan(actual, [*goal[:5], actual[5]], threading.Event(), high_home=self._relaxed_high_home)
                frames[:] = rebuilt["frames"]
            else:
                self._relaxed_start = list(actual)
                if self.lift_end is not None:
                    self._relaxed_lift_start = list(actual)
            self.previous = list(actual)
            return
        if any(abs(a - b) > 3 for a, b in zip(actual, frames[0], strict=True)):
            raise RuntimeError("返程起姿或夹爪开度已改变，请重新规划。")
        if self.lift_end is not None:
            self.high_target = frames[-1].copy()
            prefix, self.escape, suffix = table_unfold.anchor_lift(
                self.planner, frames[:self.lift_end + 1], actual, self.high_target,
            )
            if suffix is not None:
                # Replace the preview only after the complete new path passed.
                frames[:] = prefix + suffix[1:]
                self.lift_end = len(prefix) - 1
            self.previous = list(actual)
            self.monitor = MotionFeedback(table_unfold.ESCAPE_STEP, actual)
            return
        self.planner.check(actual)
        if len(frames) <= 1:
            self.previous = list(actual)
            self.monitor = MotionFeedback(self.planner.step, actual)
            return
        check_roll_sweep(self.planner.cal, actual[4], frames[1][4])
        self.planner._sweep(np.asarray(actual), np.asarray(frames[1]))
        self.previous = list(actual)
        self.monitor = MotionFeedback(self.planner.step, actual)

    def feedback(
        self, target: list[int], actual: list[int], *, final: bool = False, checkpoint: bool = False,
    ) -> list[list[int]] | None:
        """Validate the actual sweep and replan from the measured elbow handover."""
        if self.planner.relaxed:
            self.planner.check(actual)
            if actual[4] != self.previous[4]:
                check_roll_sweep(self.planner.cal, self.previous[4], actual[4])
            if actual != self.previous:
                self.planner._sweep(np.asarray(self.previous), np.asarray(actual))
            self.previous = list(actual)
            if checkpoint:
                lift_start = self._relaxed_lift_start or self._relaxed_start or actual
                if not table_unfold.elbow_lifted(self.planner, lift_start, actual):
                    raise RuntimeError("抬肘未检测到有效上升位移，未启动高位待命。")
                goal = [*(self.high_target or self._relaxed_target or target)[:5], actual[5]]
                rebuilt = self._plan_relaxed_leg(actual, goal, threading.Event())
                return rebuilt["frames"]
            if final and self._relaxed_start is not None:
                major_axes = [
                    i for i in range(5) if abs(target[i] - self._relaxed_start[i]) >= 40
                ]
                if major_axes and all(abs(actual[i] - self._relaxed_start[i]) <= 3 for i in major_axes):
                    raise RuntimeError("返程未检测到有效位移，请检查伺服状态。")
            return None
        self.monitor.sample(target, actual, final=final)
        if abs(actual[5] - target[5]) > 20:
            raise RuntimeError("返程时夹爪开度已改变，已停止。")
        if self.escape:
            if final:
                raise RuntimeError("未核验抬肘后的实测净距，已停止。")
            check_roll_sweep(self.planner.cal, self.previous[4], actual[4])
            self.escape.check(actual, measured=True, final=checkpoint)
            self.previous = list(actual)
            if checkpoint:
                # Never bridge a gravity offset with the first frame of the old preview.
                self.planner.step = table_unfold.HIGH_STEP
                target = table_unfold.anchored_target(table_unfold.HIGH_STEP, actual, self.high_target)
                path = table_unfold.segment(self.planner, actual, target)
                self.escape = None
                self.monitor = MotionFeedback(table_unfold.HIGH_STEP, actual)
                return path
            return None
        self.planner.check(actual)
        check_roll_sweep(self.planner.cal, self.previous[4], actual[4])
        self.planner._sweep(np.asarray(self.previous), np.asarray(actual))
        self.previous = list(actual)
        return None
