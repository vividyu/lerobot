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

    def plan(
        self, start: list[int], target: list[int], cancel: threading.Event, *, high_home: bool = False,
    ) -> dict:
        """Only an explicit high-home request can start with a guarded elbow lift."""
        self.lift_end = None
        self.escape = None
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
        check_roll_sweep(self.planner.cal, actual[4], frames[1][4])
        self.planner._sweep(np.asarray(actual), np.asarray(frames[1]))
        self.previous = list(actual)
        self.monitor = MotionFeedback(self.planner.step, actual)

    def feedback(
        self, target: list[int], actual: list[int], *, final: bool = False, checkpoint: bool = False,
    ) -> list[list[int]] | None:
        """Validate the actual sweep and replan from the measured elbow handover."""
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
