"""Empty-gripper return within a reviewed desktop scene. No camera or bus access."""

from __future__ import annotations

import threading

import numpy as np

from . import photo_planner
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
        shape = (table["stone_radius_mm"], table["tray_radius_mm"], ())
        self.world = TableWorld(env["cal"], cfg, shape, 0, returning=True)
        self.planner.world = self.world
        self.planner.step = "空爪返程"

    def plan(self, start: list[int], target: list[int], cancel: threading.Event) -> dict:
        """No nearby substitute for home, no self-collision exemption on departure."""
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
        self.planner.check(actual)
        check_roll_sweep(self.planner.cal, actual[4], frames[1][4])
        self.planner._sweep(np.asarray(actual), np.asarray(frames[1]))
        self.previous = list(actual)
        self.monitor = MotionFeedback(self.planner.step, actual)

    def feedback(self, target: list[int], actual: list[int], *, final: bool = False) -> None:
        """Check measured progress and the same home tolerance required to resume a round."""
        self.monitor.sample(target, actual, final=final)
        if abs(actual[5] - target[5]) > 20:
            raise RuntimeError("返程时夹爪开度已改变，已停止。")
        self.planner.check(actual)
        check_roll_sweep(self.planner.cal, self.previous[4], actual[4])
        self.planner._sweep(np.asarray(self.previous), np.asarray(actual))
        self.previous = list(actual)
        if final and any(abs(a - t) > 20 for a, t in zip(actual[:5], target[:5], strict=True)):
            raise RuntimeError("返程实测偏差超过 20 ticks，未到达目标，请检查从臂。")
