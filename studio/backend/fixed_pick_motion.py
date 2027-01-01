"""Compile and replay one surveyed R1/R2 transfer. Only the five arm axes are recorded."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from . import r1_tray, sort_camera, table_unfold
from .board_model import is_printed
from .color_planner import FPS, LIFT_STEPS, ColorPlanner
from .color_task import CameraRecoveryFailedError, ColorCycle, route
from .photo_pose import MOTION_LIMITS, fingerprint
from .sort_round import for_color
from .table_geometry import DROP_RADIUS_MM, TableWorld
from .table_return import TableReturn
from .wrist_clearance import check_roll_sweep

# The right and lower ink edges coincide on both prints. Leave 17 mm of
# nominal border around a stone of radius 23 mm without moving the centre
# when its configured size, the destination or the tray profile changes.
_INSET_MM = 40.0
_RETURN = "回待命位"
_PROOF = "试提核验"
_LOADED = (_PROOF, "提起核验", "搬运至 B 点", "释放前缓降", "下降至释放高度")
_SEQUENCE = ("张开夹爪", "接近玉石", "移至预抓高度", "下降抓取", "合爪", *_LOADED, "松爪", "垂直撤离")
_MAX_STEP = math.ceil(MOTION_LIMITS["speed"] / FPS) + 1
_OPEN = ("张开夹爪", table_unfold.OPEN_STEP, "松爪")
_JAW = (*_OPEN, "合爪")
# Open feedback proves that the jaws moved. It cannot prove that a stone
# detached. Preserve its collision envelope even while withdrawing and parking.
_CARRY_ENVELOPE = (*_LOADED, "松爪", "垂直撤离", _RETURN)


def _configuration(cfg: dict) -> dict:
    """Never inherit a competition policy that allows empty closure or ignored collisions."""
    table = cfg.get("table") or {}
    if not is_printed(table) or not table.get("fixed_drop"):
        raise ValueError("需要 R1/R2 实体板和已标定的编号落点。")
    if sum(d["color"] == "green" for d in table.get("destinations", ())) != 1:
        raise ValueError("请核对绿色玉石唯一的目标盘。")
    local = for_color(cfg, "green")
    return {
        **local,
        "collision_only_mode": False,
        "table": {**local["table"], "collision_only_mode": False, "_collision_only_mode": False},
    }


def preset_xy(table: dict) -> list[float]:
    """Stone centre from the lower right of the printed pickup rectangle, in robot mm."""
    if not is_printed(table):
        raise ValueError("固定抓取点需要 R1 或 R2 实体板。")
    left, bottom, right, top = table["pick_bounds"]
    if min(right - left, top - bottom) <= 2 * _INSET_MM:
        raise ValueError("请核对实体板取料框尺寸。")
    return [round(right - _INSET_MM, 3), round(bottom + _INSET_MM, 3)]


def _pick_xy(arm: ColorPlanner, cfg: dict, env: dict, taught_ticks: list[int] | None) -> list[float]:
    if taught_ticks is not None:
        return teach_xy(cfg, env, taught_ticks)
    xy = preset_xy(cfg["table"])
    arm.validate_scene(xy, cfg["table"]["fixed_drop"]["xy"], DROP_RADIUS_MM)
    return xy


def teach_xy(cfg: dict, env: dict, taught_ticks: list[int]) -> list[float]:
    """Capture the vertical pick axis. The survey, never a hand-held pose, controls descent Z."""
    arm = ColorPlanner(**env, cfg=_configuration(cfg))
    if not isinstance(taught_ticks, list):
        raise ValueError("请先示教抓取位。")
    arm._check_limits(taught_ticks)
    if abs(sum(arm._angles(taught_ticks)[1:4]) - math.pi / 2) > math.radians(15):
        raise ValueError("示教时请将夹爪竖直朝下，对准玉石正上方。")
    if abs(taught_ticks[4] - arm.roll) > 20:
        raise ValueError(f"示教时请将 J5 对准已标定的抓取方向 {arm.roll} ticks。")
    x, y, z = arm.tcp(taught_ticks)
    if not (arm.table.get("corner") or {}).get("surface_z_mm", 0) < z <= cfg["transit_z"] + 2:
        raise ValueError("请在板面上方、搬运高度以内示教抓取位。")
    arm.validate_scene([x, y], arm.table["fixed_drop"]["xy"], DROP_RADIUS_MM)
    return [x, y]


def _scene(cfg: dict, pick: list[float]) -> dict:
    table = cfg["table"]
    slot = next(d for d in table["destinations"] if d["color"] == "green")
    tray = (
        r1_tray.resolve_tray(table, xy=slot["xy"], require_confirmed=True) if r1_tray.enabled(table) else None
    )
    return {
        "stone": {"xy": list(pick), "radius_mm": table["stone_radius_mm"]},
        "destination": {
            "kind": "fixed",
            "id": slot["id"],
            "xy": list(slot["xy"]),
            "outer_radius_mm": tray.outer_radius_mm if tray else DROP_RADIUS_MM,
        },
        "items": [],
    }


def _stages(arm: ColorPlanner, scene: dict) -> dict:
    pick, place = scene["stone"]["xy"], scene["destination"]["xy"]
    arm.set_scene(scene)
    stages = route(arm.cfg, pick, place)
    arm.check_release_target(place, scene, release_z=stages["下降至释放高度"][0][2])
    # Keep the partial lift even on custom workcells. It closes the support exemption
    # before the first horizontal loaded movement.
    if _PROOF not in stages:
        raise ValueError("请提高搬运高度，为合爪后的竖直试提留出空间。")
    return {step: stages[step] for step in _SEQUENCE}


def _prefix(arm: ColorPlanner, scene: dict, cancel: threading.Event) -> list[dict]:
    """Materialise the otherwise transient unfolded waypoints in the stone-present world."""
    departure = table_unfold.plan_departure(arm, arm.home, scene, arm.guard)
    if departure is None:
        return []
    segments = []
    with departure.checking(arm, arm.guard):
        if departure.via_high:
            frames = departure.lift_frames
            segments.append({"step": table_unfold.ESCAPE_STEP, "frames": frames})
            leg = table_unfold.plan_table_leg(arm, frames[-1], departure.targets[0], cancel=cancel)
            segments.append({"step": table_unfold.HIGH_STEP, "frames": leg["frames"]})
        else:
            current = departure.start
            if departure.open_first:
                frames = departure.opening(arm)
                segments.append({"step": table_unfold.OPEN_STEP, "frames": frames})
                current = frames[-1]
            for step, target in zip(table_unfold.STEPS, departure.targets, strict=True):
                arm.step = step
                segments.append({"step": step, "frames": table_unfold.segment(arm, current, target)})
                current = target
    return segments


def build_plan(cfg: dict, env: dict, taught_ticks: list[int] | None, cancel: threading.Event) -> dict:
    """Build immutable motion data without obtaining a hardware lease or touching a camera."""

    def guard() -> None:
        if cancel.is_set():
            raise InterruptedError("规划已取消。")

    guard()
    cfg = _configuration(cfg)
    arm = ColorPlanner(**env, cfg=cfg, guard=guard)
    if not isinstance(arm.home, list):
        raise ValueError("请先在控制页示教待命位。")
    arm._check_limits(arm.home)
    pick = _pick_xy(arm, cfg, env, taught_ticks)
    scene = _scene(cfg, pick)
    dest = scene["destination"]
    stages = _stages(arm, scene)
    segments = _prefix(arm, scene, cancel)
    current = segments[-1]["frames"][-1] if segments else list(arm.home)
    for step, (xyz, grip, vertical) in stages.items():
        guard()
        frames = arm.segment(current, xyz, grip, vertical=vertical, step=step)
        segments.append({"step": step, "frames": frames})
        current = frames[-1]
    home = [*arm.home[:5], cfg["open_tick"]]
    back = TableReturn(env, cfg)
    back.world.carry(True)
    result = back.plan(current, home, cancel)
    segments.append({"step": _RETURN, "frames": result["frames"]})
    plan = {
        "segments": segments,
        "taught_ticks": None if taught_ticks is None else list(taught_ticks),
        "pick_xy": pick,
        "place_xy": dest["xy"],
        "number": dest["id"],
        "fps": FPS,
        "duration_s": round(sum(len(s["frames"]) - 1 for s in segments) / FPS, 2),
    }
    _validate(plan, arm, back, scene, stages, guard)
    plan["min_clearance_mm"] = math.floor(min(arm.min_mm, back.planner.min_mm) * 100) / 100
    plan["trajectory_digest"] = fingerprint(segments)
    return plan


def _check_leg(
    arm: ColorPlanner,
    frames: list[list[int]],
    *,
    loaded: bool = False,
) -> None:
    """Certify rounded frames and the continuous sweeps. Bound both loaded jaw apertures."""
    poses = np.asarray(frames, dtype=float)
    jaw_radius = 0.0
    if loaded and arm.contact:
        openings = [frames[0][5], arm.contact["hold"], arm.contact["actual"]]
        poses[:, 5] = (min(openings) + max(openings)) / 2
        jaw_radius = (max(openings) - min(openings)) / 2
    if len(poses) > 1 and np.abs(np.diff(poses, axis=0)).max() > _MAX_STEP:
        raise ValueError(f"{arm.step} · 轨迹不连续或超过单步速度。")
    arm.min_mm = min(
        arm.min_mm, check_roll_sweep(arm.cal, min(q[4] for q in frames), max(q[4] for q in frames))
    )
    for q in frames:
        arm._check_limits(q)
    arm.check(frames[0])
    arm.check(frames[-1])
    for a, b in zip(poses, poses[1:], strict=False):
        arm._sweep(a, b, jaw_radius)


def _validate(
    plan: dict,
    arm: ColorPlanner,
    back: TableReturn,
    scene: dict,
    stages: dict,
    guard: Callable,
) -> None:
    """Verify even the last stored return frame before the first physical write."""
    dest = scene["destination"]
    if (
        plan["fps"] != FPS
        or plan["number"] != dest["id"]
        or plan["pick_xy"] != scene["stone"]["xy"]
        or plan["place_xy"] != dest["xy"]
    ):
        raise ValueError("抓取位、落点或采样频率已改变，请重新规划。")
    segments = plan["segments"]
    labels = tuple(leg["step"] for leg in segments)
    tail = (*_SEQUENCE, _RETURN)
    prefix = labels[: -len(tail)]
    if labels[-len(tail) :] != tail or prefix not in (
        (),
        table_unfold.STEPS,
        (table_unfold.OPEN_STEP, *table_unfold.STEPS),
        (table_unfold.ESCAPE_STEP, table_unfold.HIGH_STEP),
    ):
        raise ValueError("抓放和返程轨迹阶段不完整。")
    normal = arm.world
    # Include the stone until the tool has reached its vertical approach.
    arm.world = table_unfold._departure_world(arm, scene)
    previous = arm.home
    for leg in segments:
        guard()
        step, frames = leg["step"], leg["frames"]
        if not frames or frames[0] != previous:
            raise ValueError(f"{step} · 轨迹与上一段不连续。")
        if step == "下降抓取":
            arm.world = normal
        if step == _RETURN:
            arm = back.planner
        arm.step = step
        arm.world.carry(step in _CARRY_ENVELOPE, lifting=step in LIFT_STEPS)
        if step in _JAW:
            if any(q[:5] != previous[:5] for q in frames):
                raise ValueError(f"{step} · 夹爪动作不能改变其他关节。")
        elif any(q[5] != previous[5] for q in frames):
            raise ValueError(f"{step} · 轨迹不允许改变夹爪开度。")
        if step == table_unfold.ESCAPE_STEP:
            escape = table_unfold.ElbowEscape(arm, previous)
            for q in frames:
                escape.check(q, final=q == escape.goal)
            if frames[-1] != escape.goal:
                raise ValueError("抬肘行程与已核验的单轴展开不一致。")
        _check_leg(arm, frames)
        previous = frames[-1]
        if step in stages:
            xyz, grip, vertical = stages[step]
            if previous[5] != grip or (xyz and math.dist(arm.tcp(previous), xyz) > 2):
                raise ValueError(f"{step} · 未到达指定抓放位置。")
            if vertical and any(math.dist(arm.tcp(q)[:2], xyz[:2]) > 2 for q in frames):
                raise ValueError(f"{step} · 竖直段横向偏差过大。")
    if previous != [*arm.home[:5], arm.cfg["open_tick"]]:
        raise ValueError("返程目标与已保存的待命位不一致。")


def _join(actual: list[int], path: list[list[int]], grip: int) -> list[list[int]]:
    """Bound commanded steps without mistaking measured sag for a command jump."""
    # Keep the stored path immutable. The same speed profile as unfolding takes
    # up the residual at the segment boundary before the next recorded sweep.
    frames = table_unfold._interpolate(actual, [*path[0][:5], actual[5]])
    frames.extend([*q[:5], grip] for q in path[1:])
    return frames


class _FixedCycle(ColorCycle):
    """Use the same control lease, feedback, camera and contact guards as live picking."""

    def guard(self) -> None:
        if self.cancel.is_set():
            raise InterruptedError("分拣已停止。")
        self.validate()
        try:
            super().guard()
        except sort_camera.CameraGap as exc:
            # Unlike a live task, an approved replay cannot replan from a new scene.
            raise CameraRecoveryFailedError(f"{exc}，已停止固定抓放。") from exc

    def read(self) -> list[int]:
        self.guard()
        actual = self.bus.sort_read()
        self.guard()
        self.planner._check_limits(actual)
        return list(actual)

    def certify_load(self, closed: list[int], legs: list[dict], back: TableReturn) -> None:
        """Check every remaining loaded sweep at the measured aperture and payload eccentricity."""
        arm = self.planner
        self.scene = arm.measured_pick(closed, self.scene, require_open=False)
        arm.set_scene(self.scene)
        actual = closed
        for leg in legs:
            if leg["step"] not in _LOADED:
                break
            self.guard()
            arm.step = leg["step"]
            arm.world.carry(True, lifting=arm.step in LIFT_STEPS)
            held = _join(actual, leg["frames"], arm.contact["hold"])
            _check_leg(arm, held, loaded=True)
            actual = [*leg["frames"][-1][:5], arm.contact["actual"]]
        x, y, z = arm.tcp(actual)
        arm.check_release_target([x, y], self.scene, release_z=z)
        # The measured contact can move the payload below or off the nominal TCP.
        # Keep those dimensions for withdrawal in the fully reserved return world.
        back.world = back.planner.world = TableWorld(
            arm.cal,
            arm.cfg,
            arm.world.shape,
            arm.reserve,
            grasp_z=arm.world.grasp_z,
            returning=True,
        )
        back.world.carry(True)
        _check_leg(back.planner, legs[-1]["frames"])

    def open_check(self, actual: list[int]) -> None:
        """Require consecutive open readings before permitting an empty-arm withdrawal."""
        for _ in range(2):
            if abs(actual[5] - self.cfg["open_tick"]) > table_unfold.OPEN_TOLERANCE:
                raise RuntimeError("尚未确认夹爪张开，已停止。")
            self.cancel.wait(0.05)
            sample = self.read()
            self.check_grip(sample)
            self.planner.check(sample)
            check_roll_sweep(self.planner.cal, actual[4], sample[4])
            if actual != sample:
                self.planner._sweep(np.asarray(actual), np.asarray(sample))
            actual = sample
        if abs(actual[5] - self.cfg["open_tick"]) > table_unfold.OPEN_TOLERANCE:
            raise RuntimeError("松爪后开度异常，已停止。")

    def play(self, legs: list[dict], back: TableReturn, mark_load: Callable[[bool], None]) -> None:
        arm = self.planner
        normal = arm.world
        arm.world = table_unfold._departure_world(arm, self.scene)
        start = self.read()
        arm.step = "待命位"
        if max(abs(a - b) for a, b in zip(arm.home[:5], start[:5], strict=True)) > 18:
            raise RuntimeError("起姿偏离固定轨迹，请先回待命位。")
        if (
            min(abs(start[5] - tick) for tick in (arm.home[5], arm.cfg["open_tick"]))
            > table_unfold.OPEN_TOLERANCE
        ):
            raise RuntimeError("待命位夹爪开度与预演不符。")
        for i, leg in enumerate(legs):
            step, path = leg["step"], leg["frames"]
            escape = None
            self.report(step)
            if step == "下降抓取":
                arm.world = normal
            elif step == _RETURN:
                self.planner = arm = back.planner
            arm.step = step
            actual = self.read()
            self.check_grip(actual)
            if step in _JAW:
                actual = self.settled_read(actual)
                self.check_grip(actual)
                if step == "合爪":
                    self.scene = arm.measured_pick(actual, self.scene)
                    arm.set_scene(self.scene)
                    frames = arm.segment(actual, None, arm.cfg["close_tick"], step=step)
                    mark_load(True)
                    closed = self.contact_close(frames)
                    self.check_grip(closed)
                    self.certify_load(closed, legs[i + 1 :], back)
                    continue
                if step == "松爪":
                    x, y, z = arm.tcp(actual)
                    arm.check_release_target([x, y], self.scene, release_z=z)
                    arm.contact = None
                # Starting at the stored full-close setpoint would crush a stone.
                frames = arm.segment(actual, None, arm.cfg["open_tick"], step=step)
                if step == "松爪":
                    arm.world.carry(True)
                    _check_leg(arm, frames)
            else:
                unfolding = step.startswith("展开 · ")
                if unfolding:
                    grip = start[5]
                elif step in _LOADED:
                    grip = arm.contact["hold"]
                else:
                    grip = arm.cfg["open_tick"]
                if step not in _LOADED and abs(actual[5] - grip) > table_unfold.OPEN_TOLERANCE:
                    raise RuntimeError(f"{step} · 空爪开度已改变。")
                arm.world.carry(step in _CARRY_ENVELOPE, lifting=step in LIFT_STEPS)
                if step == table_unfold.ESCAPE_STEP:
                    # Preserve the recorded J3 increments, holding every other axis at
                    # its measured value. Never pull a settling shoulder back into a fold.
                    escape = table_unfold.ElbowEscape(arm, actual)
                    frames = [[*actual[:2], actual[2] + q[2] - path[0][2], *actual[3:]] for q in path]
                    if frames[-1] != escape.goal:
                        raise ValueError("抬肘行程与已核验的单轴展开不一致。")
                else:
                    frames = _join(actual, path, grip if step in _LOADED else actual[5])
                _check_leg(arm, frames, loaded=step in _LOADED)
            self.guard()
            end = self.execute_segment(
                step, frames, unfolding=step not in _JAW and step.startswith("展开 · "), escape=escape
            )
            self.check_grip(end)
            if step not in _JAW and not table_unfold.leg_moved(actual, frames[-1], end):
                raise RuntimeError(f"{step} · 未检测到有效运动，已停止固定抓放。")
            if step == _PROOF:
                arm.measured_lift(end, self.scene)
            elif step in _OPEN:
                self.open_check(end)
                if step == "松爪":
                    mark_load(False)
                start = end
        self.guard()


def execute_plan(
    plan: dict,
    cfg: dict,
    env: dict,
    bus: Any,
    guard: Callable,
    publish: Callable,
    mark_load: Callable[[bool], None],
    *,
    cameras: tuple[Any, Any],
    cancel: threading.Event,
) -> None:
    """Consume one gateway-selected plan in the existing exclusive sort worker."""
    guard()
    cfg = _configuration(cfg)
    if not isinstance(env.get("home"), list):
        raise ValueError("未保存待命位。")
    if fingerprint(plan["segments"]) != plan.get("trajectory_digest"):
        raise ValueError("轨迹文件已改变，请重新规划。")
    arm = ColorPlanner(**env, cfg=cfg)
    arm._check_limits(arm.home)
    scene = _scene(cfg, _pick_xy(arm, cfg, env, plan["taught_ticks"]))
    stages = _stages(arm, scene)
    back = TableReturn(env, cfg)
    cycle = _FixedCycle(
        bus, arm, cfg, scene, "green", cancel, publish, guard, *cameras
    )
    cycle.servo_enabled = False
    _validate(plan, arm, back, scene, stages, cycle.guard)
    cycle.play(plan["segments"], back, mark_load)
