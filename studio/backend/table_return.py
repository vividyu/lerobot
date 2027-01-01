"""Desktop return planning, with separate manual and supervised execution policies."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable

import numpy as np

from . import photo_planner as physics, table_unfold
from .board_model import is_printed
from .bus_manager import ReplannedLift
from .color_planner import FPS, ColorPlanner
from .motion_feedback import MotionFeedback
from .photo_pose import MOTION_LIMITS
from .table_geometry import TableWorld
from .wrist_clearance import check_roll_sweep

# A single interruption must not turn into an unlimited series of new ascents.
MAX_EXIT_REPLANS = 3
MANUAL_RETRY_MARGIN_MM = 1.0


def direct_retry(
    world: physics.CollisionWorld, start: list[int], target: list[int], limits: list,
    cancel: threading.Event, *, fps: int, relaxed: bool = False,
) -> dict:
    """Retry smooth interpolation without a second RRT search or the nominal 5 mm buffer."""
    margin = MANUAL_RETRY_MARGIN_MM
    gap = check_roll_sweep(world.cal, start[4], target[4], margin_mm=margin)
    result = physics.plan_motion(
        world, start, target, limits, {**MOTION_LIMITS, "fps": fps, "margin_mm": margin}, cancel,
        direct_only=True, ignore_arm_self=relaxed,
    )
    if result["min_clearance_mm"] is not None:
        result["min_clearance_mm"] = min(result["min_clearance_mm"], math.floor(gap * 10) / 10)
    result["direct_retry"] = True
    return result


class TableReturn:
    """Use the same surveyed scene for planning, confirmation and feedback."""

    def __init__(self, env: dict, cfg: dict, *, manual: bool = False) -> None:
        """Build the static workcell from a private copy of the approved survey."""
        self.planner = ColorPlanner(
            env["cal"], env["limits"], None, cfg, home=env.get("home"), manual_return=manual,
        )
        table = cfg["table"]
        self.manual = manual
        self.payload = manual and bool(env.get("possible_load"))
        shape = (table["stone_radius_mm"], table["tray_radius_mm"], ())
        self.world = TableWorld(env["cal"], cfg, shape, 0, returning=True, manual_return=manual)
        self.world.carry(self.payload)
        self.planner.world = self.world
        self.planner.step = "空爪返程"
        self.lift_end: int | None = None
        self.escape: table_unfold.ElbowEscape | None = None
        self._relaxed_high_home: bool = False
        self._relaxed_target: list[int] | None = None
        self._relaxed_start: list[int] | None = None
        self._relaxed_leg_start: list[int] | None = None
        self._relaxed_lift_start: list[int] | None = None
        self._relaxed_escape_goal: list[int] | None = None
        self._planned_already_there: bool = False
        self._planned_elbow_departure: bool = False
        self._exit: ColorPlanner | None = None
        self._exit_origin: list[float] | None = None
        self._exit_stalled = 0
        self._exit_replans = 0

    def _check_cancel(self) -> None:
        if self.cancel.is_set():
            raise InterruptedError("规划已取消")

    def _inside_pick_volume(self, start: list[int]) -> bool:
        """Only a downward R1 tool already in the pick area can withdraw in place."""
        p = self.planner
        if not self.manual and (not p.relaxed or not is_printed(p.table) or p.contact):
            return False
        x, y, z = p.tcp(start)
        x0, y0, x1, y1 = p.table["pick_bounds"]
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            return False
        if abs(sum(p._angles(start)[1:4]) - math.pi / 2) >= math.radians(15):
            return False
        if self.manual:
            # A preferred withdrawal, independent of the virtual stock box.
            return z < min(p.cfg["transit_z"], p.cfg["pick_z"] + p.table["stone_height_mm"] + 5)
        gap, part, obstacle = self.world.clearance(start, ignore_arm_self=True)
        return (part in {"left_jaw_link", "right_jaw_link"} and obstacle == "取料区"
                and gap * 1000 <= MOTION_LIMITS["margin_mm"])

    @staticmethod
    def _vertical_prefix(
        lift: ColorPlanner, start: list[int], *, payload: bool | None = None,
    ) -> list[list[int]]:
        """Anchor each vertical segment at the measured position, pitch and aperture."""
        origin = lift.tcp(start)
        prefix = lift._direct(
            start, [*origin[:2], lift.cfg["transit_z"]], start[5], vertical=True, empty_exit=True,
            return_payload=payload,
        )
        for pose in prefix:
            if pose[0] != start[0] or pose[4:] != start[4:] or math.dist(lift.tcp(pose)[:2], origin[:2]) > 1:
                raise ValueError("空爪无法保持原方向垂直退出取料区。")
        return prefix

    def _pick_departure(self, start: list[int], target: list[int]) -> dict:
        """Clear the stock vertically before planning any lateral transfer."""
        full = self.planner
        lift = ColorPlanner(full.cal, full.limits, None, full.cfg, guard=self._check_cancel, manual_return=self.manual)
        lift.world = self.world if self.manual else TableWorld(
            full.cal, full.cfg, self.world.shape, 0, returning=True, pick_exit=True,
        )
        lift.step = "保持开度垂直退出取料区" if self.manual else "空爪垂直退出取料区"
        retried = False
        try:
            prefix = self._vertical_prefix(lift, start, payload=self.payload if self.manual else None)
        except ValueError:
            if not self.manual:
                raise
            self._check_cancel()
            # Near the board, retry only a vertical path. Never replace it with
            # a multi-axis swipe just because the nominal buffer is unavailable.
            retried = True
            lift.margin_mm = MANUAL_RETRY_MARGIN_MM
            lift.min_mm = math.inf
            prefix = self._vertical_prefix(lift, start, payload=self.payload)
        finally:
            if self.manual:
                self.world.carry(self.payload)
        try:
            suffix = table_unfold.plan_table_leg(
                full, prefix[-1], target, high=self._relaxed_high_home, cancel=self.cancel,
            )
        except ValueError:
            if not self.manual:
                raise
            suffix = self._retry(prefix[-1], target)
            full.min_mm = suffix["min_clearance_mm"] or 0
        if retried:
            suffix["vertical_retry"] = True
        self._exit, self._exit_origin = lift, full.tcp(start)
        self._exit_stalled = 0
        self._exit_replans = 0
        self.monitor = MotionFeedback(lift.step, start, relaxed=lift.relaxed)
        self.lift_end = len(prefix) - 1
        frames = prefix + suffix["frames"][1:]
        return {
            **suffix, "frames": frames, "fps": FPS, "duration_s": (len(frames) - 1) / FPS,
            "min_clearance_mm": math.floor(min(lift.min_mm, full.min_mm) * 10) / 10,
            "pick_exit": True, "elbow_departure": False,
        }

    def _retry(self, start: list[int], target: list[int]) -> dict:
        return direct_retry(
            self.world, start, target, self.planner.limits, self.cancel, fps=FPS, relaxed=self.planner.relaxed,
        )

    def plan_manual(
        self, start: list[int], target: list[int], cancel: threading.Event, *, high_home: bool,
    ) -> dict:
        """Build the entire motion before handoff. No execution-time geometry callback."""
        if not self.manual:
            raise ValueError("手动返程需要实体工位模型。")
        try:
            return self.plan(start, target, cancel, high_home=high_home)
        except ValueError:
            self._check_cancel()
            if self._inside_pick_volume(start):
                # A failed withdrawal may not turn into a sideways drag across the stock.
                raise
            return self._retry(start, target)

    def plan(
        self, start: list[int], target: list[int], cancel: threading.Event, *, high_home: bool = False,
    ) -> dict:
        """Plan any necessary vertical withdrawal or guarded high-home elbow lift first."""
        self.cancel = cancel
        self.planner.guard = self._check_cancel
        self._check_cancel()
        self.lift_end = None
        self._exit = self._exit_origin = None
        self.escape = None
        self._relaxed_high_home = bool(high_home)
        self._relaxed_target = list(target)
        self._relaxed_start = list(start)
        self._relaxed_leg_start = list(start)
        self._relaxed_lift_start = None
        self._relaxed_escape_goal = None
        self._planned_already_there = False
        self._planned_elbow_departure = False
        tolerance = 5 if self.manual else 3 if self.planner.relaxed else 0
        if max(abs(a - b) for a, b in zip(start[:5], target[:5], strict=True)) <= tolerance:
            if not self.manual:
                self.planner.check(start)
            wrist_gap = math.inf if self.manual else check_roll_sweep(self.planner.cal, start[4], start[4])
            self._planned_already_there = True
            gap = min(wrist_gap, self.world.clearance(start, ignore_arm_self=self.planner.relaxed)[0] * 1000)
            return {
                "frames": [list(start)], "fps": FPS, "kind": "direct",
                "duration_s": 0.0,
                "min_clearance_mm": int(gap * 10) / 10 if np.isfinite(gap) else None,
                "elbow_departure": False,
                "already_there": True,
            }
        if self._inside_pick_volume(start):
            return self._pick_departure(start, target)
        via_high = table_unfold.start_via_high(self.planner, start, self.world)
        if not high_home or not via_high:
            return table_unfold.plan_table_leg(self.planner, start, target, high=high_home, cancel=cancel)

        self.planner.min_mm = float("inf")
        prefix, suffix = table_unfold.high_route(self.planner, start, target, cancel=cancel)
        self.lift_end = len(prefix) - 1
        self.high_target = list(target)
        self._relaxed_lift_start = list(start)
        self._relaxed_escape_goal = list(prefix[-1])
        self._planned_elbow_departure = True
        frames = prefix + suffix["frames"][1:]
        return {
            "frames": frames, "fps": FPS, "kind": suffix["kind"],
            "duration_s": (len(frames) - 1) / FPS,
            "min_clearance_mm": int(self.planner.min_mm * 10) / 10,
            "elbow_departure": True,
        }

    def confirm(self, actual: list[int], frames: list[list[int]]) -> None:
        """Only allow encoder chatter and check the actual first swept interval."""
        if self.planner.relaxed:
            was_exit = self._exit is not None
            if not was_exit:
                self.planner.check(actual)
            check_roll_sweep(self.planner.cal, actual[4], actual[4])
            goal = self._relaxed_target or frames[-1]
            was_already_there = self._planned_already_there
            was_elbow = self._planned_elbow_departure
            if was_already_there:
                if max(abs(a - b) for a, b in zip(actual[:5], goal[:5], strict=True)) <= 15:
                    frames[:] = [list(actual)]
                    self.lift_end = None
                    self._relaxed_start = list(actual)
                    self._relaxed_leg_start = list(actual)
                    self.previous = list(actual)
                    return
                raise RuntimeError("从臂起姿已明显偏离原预览目标位，请重新规划返程后再执行。")
            if actual != frames[0]:
                rebuilt = self.plan(actual, [*goal[:5], actual[5]], self.cancel, high_home=self._relaxed_high_home)
                if bool(rebuilt.get("pick_exit")) != was_exit:
                    raise RuntimeError("取料区退出方式已改变，请重新预演返程。")
                if rebuilt.get("elbow_departure") and not was_elbow:
                    raise RuntimeError("起姿已进入折叠区，需要重新预演抬肘返程后再执行。")
                frames[:] = rebuilt["frames"]
            else:
                self._relaxed_start = list(actual)
                self._relaxed_leg_start = list(actual)
                if self.lift_end is not None and not was_exit:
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
        motion_guard: Callable[[], None] | None = None,
        settled_read: Callable[[], list[int]] | None = None,
    ) -> list[list[int]] | ReplannedLift | None:
        """Validate the actual sweep and replan from the measured lift handover."""
        if self.planner.relaxed:
            if self._exit is not None:
                return self._exit_feedback(target, actual, final, checkpoint, motion_guard, settled_read)
            self.planner.check(actual)
            if actual[4] != self.previous[4]:
                check_roll_sweep(self.planner.cal, self.previous[4], actual[4])
            if actual != self.previous:
                self.planner._sweep(np.asarray(self.previous), np.asarray(actual))
            self.previous = list(actual)
            if checkpoint:
                lift_start = self._relaxed_lift_start or self._relaxed_start or actual
                if not table_unfold.elbow_lifted(
                    self.planner, lift_start, actual, goal=self._relaxed_escape_goal,
                ):
                    raise RuntimeError("抬肘未检测到有效上升位移，未启动高位待命。")
                goal = [*(self.high_target or self._relaxed_target or target)[:5], actual[5]]
                rebuilt = table_unfold.plan_table_leg(
                    self.planner, actual, goal, cancel=self.cancel, motion_guard=motion_guard,
                )
                self._relaxed_leg_start = list(actual)
                return rebuilt["frames"]
            if final and self._relaxed_leg_start is not None:
                if not table_unfold.leg_moved(self._relaxed_leg_start, target, actual):
                    raise RuntimeError("返程段未检测到有效位移，请检查伺服状态。")
                if self._planned_elbow_departure and table_unfold.relaxed_folded(self.planner, actual):
                    raise RuntimeError("高位待命后仍处于折叠区，请核实从臂姿态。")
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
                path = table_unfold.plan_table_leg(
                    self.planner, actual, self.high_target, cancel=self.cancel, motion_guard=motion_guard,
                )["frames"]
                self.escape = None
                self.monitor = MotionFeedback(table_unfold.HIGH_STEP, actual)
                return path
            return None
        self.planner.check(actual)
        check_roll_sweep(self.planner.cal, self.previous[4], actual[4])
        self.planner._sweep(np.asarray(self.previous), np.asarray(actual))
        self.previous = list(actual)
        return None

    def _exit_feedback(
        self, target: list[int], actual: list[int], final: bool, checkpoint: bool,
        motion_guard: Callable[[], None] | None, settled_read: Callable[[], list[int]] | None,
    ) -> list[list[int]] | ReplannedLift | None:
        """No side travel until measured fingers clear the complete stock envelope."""
        lift, origin = self._exit, self._exit_origin
        assert lift is not None and origin is not None and self._relaxed_target is not None
        assert self._relaxed_start is not None
        self._check_cancel()
        if motion_guard:
            motion_guard()
        if final:
            raise RuntimeError("未核实夹爪已离开取料区，未启动横移。")

        def observe(q: list[int]) -> list[float]:
            lift.check(q)
            check_roll_sweep(lift.cal, self.previous[4], q[4])
            if q != self.previous:
                lift._sweep(np.asarray(self.previous), np.asarray(q))
            self.previous = list(q)
            if abs(q[5] - self._relaxed_start[5]) * lift.jaw_step * 1000 > MOTION_LIMITS["margin_mm"]:
                raise RuntimeError("退出取料区时夹爪开度明显改变，请核实空爪状态。")
            self.monitor.sample(target, q)
            return lift.tcp(q)

        def off_axis(xyz: list[float]) -> bool:
            return (math.dist(xyz[:2], origin[:2]) > MOTION_LIMITS["margin_mm"]
                    or xyz[2] < origin[2] - lift.table["uncertainty_mm"])

        pos = observe(actual)
        if not checkpoint:
            # A moving encoder can lag the command. Suspend writes for a settled
            # reread before replacing the vertical prefix. Never chase the old XY.
            if not settled_read or not off_axis(pos):
                return None
            actual = settled_read()
            self._check_cancel()
            if motion_guard:
                motion_guard()
            pos = observe(actual)
            if not off_axis(pos):
                return None
            if pos[2] >= lift.cfg["transit_z"] - 1:
                # Hand over now, without sending the remaining stale preview points.
                return ReplannedLift([actual])
        if not checkpoint or self._inside_pick_volume(actual):
            # A short lift may have made progress without clearing the stock.
            # Only a new vertical segment is legal here, never the old suffix.
            if checkpoint and pos[2] <= origin[2]:
                raise RuntimeError("未检测到夹爪上升，未启动横移。")
            rising = pos[2] > origin[2] + lift.table["uncertainty_mm"]
            self._exit_stalled = 0 if rising else self._exit_stalled + 1
            if self._exit_stalled >= 2:
                raise RuntimeError("取料区重新抬升后仍未检测到上升，未启动横移。")
            if self._exit_replans >= MAX_EXIT_REPLANS:
                raise RuntimeError("多次从实测位置抬升仍未稳定退出取料区，未启动横移。")
            prefix = self._vertical_prefix(lift, actual)
            self._exit_origin = pos
            self._exit_replans += 1
            return ReplannedLift(prefix)
        if pos[2] <= self.planner.tcp(self._relaxed_start)[2]:
            raise RuntimeError("未检测到夹爪上升，未启动横移。")
        goal = [*self._relaxed_target[:5], actual[5]]
        rebuilt = table_unfold.plan_table_leg(
            self.planner, actual, goal, high=self._relaxed_high_home,
            cancel=self.cancel, motion_guard=motion_guard,
        )
        self._exit = self._exit_origin = None
        self._relaxed_leg_start = list(actual)
        return rebuilt["frames"]
