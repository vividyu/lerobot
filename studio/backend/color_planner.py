"""Read-only top-down pick and place planner for the fixed-camera sorting workspace."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Callable
from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np

from . import photo_planner as physics, r1_tray, sort_policy, wrist_servo
from .board_model import is_printed
from .bus_manager import (
    _URDF_CHAIN,
    BASE_RIGHT_MID_X_MM,
    MOUNT_HALF_X_MM,
    MOUNT_HALF_Y_MM,
    TICKS_TO_RAD,
    _rot_axis_matrix,
    compute_tcp_pose,
    ticks_to_urdf_joints,
)
from .photo_pose import MOTION_LIMITS
from .sort_paths import CORRECTIONS, TRANSFERS, ClearanceError, alternatives, risk_geometry
from .table_geometry import (
    DROP_RADIUS_MM,
    TIP_ABOVE_TCP_MM,
    TableWorld,
    destination,
    release_target,
    scene_geometry,
    tool_offset,
    too_high_to_close,
    validate_table_geometry,
    validate_targets,
)
from .wrist_clearance import check_roll_sweep

if TYPE_CHECKING:
    from .table_unfold import Departure

FPS = 20
_ARM_SELF_BODIES = frozenset({
    "base_link", "link1", "link2", "link3", "link4", "link5",
    "camera_link", "gripper_link", "gripper_base_link", "left_jaw_link", "right_jaw_link",
})
_MARGIN = MOTION_LIMITS["margin_mm"]
LIFT_STEPS = ("", "试提核验", "提起核验")  # Unnamed, vertical loaded IK is also a lift.
_DOWN_RANGE = math.radians(15)
# Geometry from the same calibrated URDF chain used by Studio's live TCP.
_BASE, _SHOULDER, _ELBOW, _WRIST, _ROLL = [np.asarray(j[1]) * 1000 for j in _URDF_CHAIN]
_L1, _L2 = (math.hypot(v[0], v[2]) for v in (_ELBOW, _WRIST))
_A1, _A2 = (math.atan2(v[0], v[2]) for v in (_ELBOW, _WRIST))


def _lamp_frame(lamp: dict) -> tuple[np.ndarray, np.ndarray]:
    """Match lightboxGeometry.ts. X points into the box and Y runs from A to B."""
    yaw = math.radians(lamp["yaw_deg"])
    c, s = math.cos(yaw), math.sin(yaw)
    basis = np.array([[c, s], [s, -c]])
    front = np.array([lamp["origin_x_mm"], lamp["origin_y_mm"]]) + lamp["g_mm"] * basis[0]
    return front, basis


class _SortWorld(physics.CollisionWorld):
    """Add calibrated lightbox solids to the standard tabletop and self-collision pairs."""

    def __init__(self, cal: dict, lamp: dict):
        super().__init__(cal)
        front, basis = _lamp_frame(lamp)
        root = physics.mounted_robot()
        world = root.find("worldbody")
        for name, x0, x1, y0, y1, z0, z1 in physics.obstacles(lamp):
            size = np.array([x1 - x0, y1 - y0, z1 - z0]) / 2000
            if np.any(size <= 0):
                raise ValueError("灯箱边界尺寸无效，请重新标定。")
            x, y = front + basis.T @ np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            center = np.array([x + BASE_RIGHT_MID_X_MM, y, lamp["floor_z_mm"] + (z0 + z1) / 2])
            ET.SubElement(
                world,
                "geom",
                type="box",
                name=name,
                pos=physics.vec(center / 1000),
                size=physics.vec(size),
                euler=physics.vec([0, 0, math.radians(lamp["yaw_deg"])]),
            )

        # Static geoms are reordered by MuJoCo. Preserve the original pair exclusions by name.
        model = physics.compile_model(ET.tostring(root, encoding="unicode"))
        indices = np.array([model.geom(self.model.geom(i).name).id for i in range(self.model.ngeom)])
        self.model = model
        self.data = physics.mj.MjData(model)
        self.names = [
            model.body(int(body)).name if body else model.geom(i).name
            for i, body in enumerate(model.geom_bodyid)
        ]
        walls = np.setdiff1d(np.arange(model.ngeom), indices)
        arm = np.flatnonzero(model.geom_bodyid)
        self.a = np.r_[indices[self.a], np.repeat(walls, len(arm))]
        self.b = np.r_[indices[self.b], np.tile(arm, len(walls))]
        environment = (model.geom_bodyid[self.a] == 0) | (model.geom_bodyid[self.b] == 0)
        self.env_a, self.env_b = self.a[environment], self.b[environment]


class ColorPlanner:
    """One serially used MuJoCo world per plan. This class never touches a serial device."""

    def __init__(
        self,
        cal: dict,
        limits: list,
        lamp: dict | None,
        cfg: dict,
        *,
        reserve_mm: float = 0,
        guard: Callable[[], None] | None = None,
        home: list[int] | None = None,
        manual_return: bool = False,
    ):
        """Choose the explicitly surveyed workspace; never fall back from a broken calibration."""
        self.table = cfg.get("table")
        self.fixed = bool(self.table and self.table.get("fixed_drop"))
        self.tool = tool_offset(self.table)
        if self.table is not None:
            if not manual_return:
                validate_table_geometry(self.table, cfg, require_confirmed=True)
        elif not lamp or lamp.get("calibrated") is not True:
            raise ValueError("请先实测并保存灯箱边界。")
        self.cal = cal
        self.home = home
        self.margin_mm = _MARGIN
        self.cfg = cfg
        self.relaxed = sort_policy.collision_only(cfg)
        self.warnings: list[str] = []
        self.guard = guard
        self.min_mm = math.inf
        self.on_risk: Callable[[dict], None] | None = None
        self.risk: dict | None = None
        self.step = ""
        self._routes: dict[str, list[list[float]]] = {}
        self.last_legs: list[dict] = []
        self.path_summary: list[dict] = []
        self._nearest_sample: tuple[float, str, str] | None = None
        self._searching = False
        self.reserve = reserve_mm
        self.lamp = None if self.table else lamp
        self.limits = np.asarray(limits)
        self.roll = cfg["roll_tick"]
        self.grasp_plan: dict | None = None
        self.closed = cfg["close_tick"]
        self.contact: dict[str, int] | None = None
        self.zeros = np.asarray(cal["zero_ticks"][:5])
        self.signs = np.asarray(cal["sign"][:5])
        self.offsets = np.radians(cal["offset_deg"][:5])
        if self.limits.shape != (6, 2) or not np.isfinite(self.limits).all():
            raise ValueError("分拣需要六轴关节限位。")
        if not np.isin(self.signs, [-1, 1]).all():
            raise ValueError("请复核关节方向标定。")
        gap = abs(cal["gripper_closed_ticks"] - cal["gripper_open_ticks"])
        if gap < 2 or not 0 < cal["jaw_max_travel_m"] <= 0.06:
            raise ValueError("请先校准夹爪开度范围。")
        self.jaw_step = cal["jaw_max_travel_m"] / gap
        if self.fixed and not manual_return and (cfg["open_tick"], cfg["close_tick"]) != (
            cal["gripper_open_ticks"], cal["gripper_closed_ticks"]
        ):
            raise ValueError("定点抓放的开合目标与当前夹爪行程标定不符，请核对全开和全合位置。")
        self.world = _SortWorld(cal, lamp) if self.lamp else None
        self.departure: Departure | None = None
        self._pick: list[float] | None = None

    def select_payload(self, step: str, loaded: bool, *, lifting: bool = False) -> None:
        """Bind only the active tray to opening or straight withdrawal, never to transfer."""
        release_tray = None
        if (step == "松爪" or (step == "垂直撤离" and not loaded)) and r1_tray.enabled(self.table):
            release_tray = r1_tray.resolve_tray(self.table).id
        self.world.carry(loaded, lifting, release_tray=release_tray)

    def opened_at_drop(self, scene: dict, actual: list[int]) -> None:
        """Use the measured release position for this cycle and any camera recovery."""
        self.contact = None
        if r1_tray.enabled(self.table):
            scene["released_xy"] = self.tcp(actual)[:2]
            self.set_scene(scene)
        self.world.carry(False)

    def set_scene(self, scene: dict) -> None:
        """Bind only the observed scene. Corrected destinations remain separate."""
        if self.table:
            # The measured workspace is independent of optional grasp-angle search.
            geometry = scene_geometry(
                self.table, scene, use_outlines=True, relaxed=self.relaxed, warnings=self.warnings,
            )
            if "released_xy" in scene and r1_tray.enabled(self.table):
                # The encoder projection is an estimate, not a verified landing.
                # Leave the real jaws, neighbours and stationary stone in MuJoCo.
                radius, tray, extras = geometry
                size = max(self.table["stone_radius_mm"], scene["stone"].get("radius_mm", 0))
                stone = (*scene["released_xy"], size, self.table["stone_height_mm"])
                geometry = radius, tray, (*extras, stone)
            grasp_z = scene["stone"].get("grasp_z_mm", self.cfg["pick_z"])
            tray_key = r1_tray.version_key(self.table, require_confirmed=True) if r1_tray.enabled(self.table) else ()
            if (
                self.world is None
                or self.world.shape != geometry
                or self.world.grasp_z != grasp_z
                or getattr(self.world, "tray_key", ()) != tray_key
            ):
                self.world = TableWorld(self.cal, self.cfg, geometry, self.reserve, grasp_z=grasp_z)
            if not self.fixed:
                self.world.place_tray(destination(scene)["xy"])
            self._pick = list(scene["stone"]["xy"])

    def measured_pick(self, start: list[int], scene: dict, *, require_open: bool = True) -> dict:
        """Re-anchor the remaining route at the measured, still-open grasp pose."""
        if not self.table or self.world is None:
            raise ValueError("合爪前需要已核对的开放桌面场景。")
        self.check(start)
        x, y, z = self.tcp(start)
        stone = scene["stone"]
        r1 = is_printed(self.table)
        # The wrist has already corrected the command for hand-eye bias. Anchor
        # both open and closed feedback to that same command, not to one another.
        command = stone.get("grasp_command_xy", stone["xy"]) if r1 else stone["xy"]
        error = math.dist([x, y], command)
        # Retain enough pad overlap to grasp the selected contour. Normal
        # static error alone is not a reason to discard a still usable pose.
        allowed = stone["radius_mm"] - self.table["uncertainty_mm"]
        if r1:
            # The final reading uses the same tolerance as the wrist alignment.
            allowed = min(allowed, wrist_servo.ALIGN_MM)
        if not math.isfinite(error) or error > allowed:
            if self.relaxed and math.isfinite(error):
                sort_policy.add_note(
                    self.warnings, f"合爪前横向偏差 {error:.2f} mm（超过 {allowed:.2f} mm），继续合爪"
                )
            else:
                raise ValueError(f"合爪前横向偏差 {error:.2f} mm，超过 {allowed:.2f} mm，请重新定位。")
        surface = (self.table.get("corner") or {}).get("surface_z_mm", 0)
        if not math.isfinite(z) or z <= surface:
            raise ValueError(f"合爪前实测高度 {z:.1f} mm 异常，请复核板面和抓取高度。")
        if z + TIP_ABOVE_TCP_MM <= surface + _MARGIN:
            if self.relaxed:
                sort_policy.add_note(self.warnings, f"合爪前实测高度 {z:.1f} mm 偏低，继续合爪")
            else:
                raise ValueError(f"合爪前实测高度 {z:.1f} mm 异常，请复核板面和抓取高度。")
        if not self.fixed and z >= self.table["stone_height_mm"] + self.cfg["pick_z"]:
            if self.relaxed:
                sort_policy.add_note(self.warnings, "合爪前实测高度偏高，继续合爪")
            else:
                raise ValueError("实测高度不足以接触目标。")
        if self.fixed and too_high_to_close(self.table, z):
            if self.relaxed:
                sort_policy.add_note(self.warnings, f"实测指尖高度 {z:.1f} mm 偏高（可能空夹），继续合爪")
            else:
                raise ValueError("实测指尖过高，可能空夹，已停止合爪。")
        if require_open and abs(start[5] - self.cfg["open_tick"]) > 65:
            if self.relaxed:
                sort_policy.add_note(self.warnings, f"合爪前夹爪开度偏差（J6={start[5]}），继续合爪")
            else:
                raise ValueError("合爪前夹爪开度发生变化，请重新定位。")
        # A higher grip leaves a longer object hanging below the TCP. Never
        # shrink the nominal clearance envelope when the grip is lower.
        if z > self.cfg["pick_z"]:
            try:
                validate_table_geometry(self.table, {**self.cfg, "pick_z": z}, require_confirmed=True)
            except ValueError as exc:
                if self.relaxed:
                    sort_policy.add_note(self.warnings, f"合爪前实测高度 {z:.1f} mm 警报：{exc}")
                else:
                    raise ValueError(f"合爪前实测高度 {z:.1f} mm，{exc}") from exc
        measured = deepcopy(scene)
        measured["stone"].update(xy=[x, y], grasp_z_mm=z)
        if r1:
            measured["stone"].setdefault("observed_xy", list(stone["xy"]))
            offset = math.hypot(*stone.get("pick_offset_mm", (0, 0)))
            reach = max(offset + error, stone.get("carry_offset_mm", 0.0))
            measured["stone"].update(
                grasp_command_xy=list(command),
                carry_offset_mm=reach,
            )
        scene_geometry(self.table, measured, use_outlines=True, relaxed=self.relaxed, warnings=self.warnings)
        return measured

    def check_release_target(self, xy: list[float], scene: dict, *, release_z: float | None = None) -> None:
        """Validate the corrected release (radial + optional vertical rim/drop check)."""
        if self.table:
            release_target(
                xy, self.table, scene, self.reserve, release_z=release_z, cfg=self.cfg,
                relaxed=self.relaxed, warnings=self.warnings,
            )

    def measured_lift(self, actual: list[int], scene: dict) -> dict:
        """Allow initial support contact during vertical lift, restoring clearance before transfer."""
        if not self.fixed or self.world is None:
            raise ValueError("缺少接触证据，无法确认试提。")
        if not self.contact:
            if self.relaxed:
                sort_policy.add_note(self.warnings, "未检测到夹爪接触证据，按空夹继续搬运")
            else:
                raise ValueError("缺少接触证据，无法确认试提。")
        # This is the end-of-leg reading. Only a trial lift still has a vertical leg ahead.
        self.world.carry(True, lifting=self.step == "试提核验")
        self.check(actual)
        x, y, z = self.tcp(actual)
        stone = scene["stone"]
        if z - stone["grasp_z_mm"] < 8:
            if self.relaxed:
                sort_policy.add_note(
                    self.warnings, f"试提实际上升仅 {z - stone['grasp_z_mm']:.1f} mm（< 8 mm），继续搬运"
                )
            else:
                raise RuntimeError("试提实际上升不足 8 mm，已停止搬运。")
        # check(actual) above includes the lifted payload and all neighbours.
        # Continue from this measured position, not from the pre-lift centre.
        measured = deepcopy(scene)
        measured["stone"]["xy"] = [x, y]
        # The pickup bounds constrain acquisition, not the lifted payload.
        # Keep the source point for further scene/occupancy checks.
        measured["stone"].setdefault("source_xy", list(stone["xy"]))
        scene_geometry(self.table, measured, use_outlines=True, relaxed=self.relaxed, warnings=self.warnings)
        return measured

    def validate_scene(
        self, pick_xy: list[float], tray_xy: list[float], radius_mm: float, *,
        observed_xy: list[float] | None = None,
    ) -> None:
        """Check either the board's two work zones or the legacy lamp aperture."""
        if not math.isfinite(radius_mm) or radius_mm <= 0:
            raise ValueError("盘子半径无效。")
        points = np.array([pick_xy, tray_xy], dtype=float)
        if points.shape != (2, 2) or not np.isfinite(points).all():
            raise ValueError("玉石或盘子坐标无效。")
        if self.table:
            sr = self.world.shape[0] if self.world is not None else self.table["stone_radius_mm"]
            if r1_tray.enabled(self.table):
                outer = r1_tray.resolve_tray(self.table, xy=tray_xy, require_confirmed=True).outer_radius_mm
            else:
                outer = DROP_RADIUS_MM if self.fixed else max(radius_mm, self.table["tray_radius_mm"])
            validate_targets(
                self.table, pick_xy, tray_xy, sr, outer, observed_xy=observed_xy,
                relaxed=self.relaxed, warnings=self.warnings,
            )
            return
        c = self.lamp
        front, basis = _lamp_frame(c)
        (px, py), (tx, ty) = (points - front) @ basis.T
        half, depth, wall = c["width_mm"] / 2, c["depth_mm"], c["wall_thickness_mm"]
        if not (_MARGIN < px < depth - _MARGIN and abs(py) < half - _MARGIN):
            raise ValueError("玉石不在灯箱内部或过于靠近边缘。")
        dx = max(-c["threshold_depth_mm"] - tx, 0, tx - depth - wall)
        dy = max(abs(ty) - half - wall, 0)
        if math.hypot(dx, dy) <= radius_mm + _MARGIN:
            raise ValueError("盘子需要完整放在灯箱外，避开门槛和侧壁。")
        # Old surveys can describe just the pedestal. Preserve any larger surveyed keep-out.
        bx = abs(tray_xy[0] + BASE_RIGHT_MID_X_MM) - max(MOUNT_HALF_X_MM, c["base_plate_half_x_mm"])
        by = abs(tray_xy[1]) - max(MOUNT_HALF_Y_MM, c["base_plate_half_y_mm"])
        if math.hypot(max(0, bx), max(0, by)) <= radius_mm + _MARGIN:
            raise ValueError("盘子过于靠近机械臂底座。")

    def tcp(self, ticks: list[int]) -> list[float]:
        """Return tool position in the Studio coordinate frame, in millimetres."""
        pose = compute_tcp_pose(ticks_to_urdf_joints(ticks, self.cal), tool_offset=self.tool)
        return [pose["x_mm"], pose["y_mm"], pose["z_mm"]]

    def _check_limits(self, ticks: list[int]) -> None:
        if len(ticks) != 6:
            raise ValueError("需要完整六轴位置。")
        for i, (q, (lo, hi)) in enumerate(zip(ticks, self.limits, strict=True)):
            if type(q) is not int or not max(1, lo) <= q <= min(4094, hi):
                raise ValueError(f"分拣位置超出 J{i + 1} 限位，无法执行。")

    def _within_lift_support(self, xyz: list[float] | np.ndarray) -> bool:
        """Use the same pickup anchor for the lift start, a resumed lift and each readback."""
        drift = math.dist(xyz[:2], self._pick)
        if self.step in LIFT_STEPS:
            return drift <= 15 and xyz[2] >= self.world.grasp_z - 5
        # Manual withdrawal keeps its own tighter bounds.
        return drift <= 2 and xyz[2] >= self.world.grasp_z - self.table["uncertainty_mm"]

    def check(self, ticks: list[int]) -> None:
        """Reject an invalid joint pose or inadequate collision clearance."""
        self._check_limits(ticks)
        if self.table and self.world is not None and self.world.lifting:
            if not self._within_lift_support(self.tcp(ticks)):
                # Off-axis feedback no longer qualifies for initial contact.
                # Do not impose the pickup tolerance once the payload clears the board.
                self.world.carry(True)
                try:
                    self._distance(ticks)
                finally:
                    self.world.carry(True, lifting=True)
                return
        self._distance(ticks)

    def _report_risk(self, ticks, first, second, distance, message):
        if self._searching:
            return
        details = risk_geometry(self.world, ticks, first, second, distance)
        self.risk = dict(
            step=self.step, first=first, second=second,
            ticks=np.rint(ticks).astype(int).tolist(),
            distance_mm=distance * 1000 if distance is not None else None,
            message=message, **details,
        )
        if self.on_risk:
            self.on_risk(self.risk)

    def _distance(self, ticks: list[int] | np.ndarray) -> float:
        if self.guard is not None:
            self.guard()
        if self.world is None:
            raise ValueError("开放工位需要先核对取放场景。")
        distance, first, second = self.world.clearance(ticks)
        if self.relaxed and first in _ARM_SELF_BODIES and second in _ARM_SELF_BODIES:
            # Ignore ONLY arm-to-arm URDF self-pairs while preserving ALL external
            # rigid solids AND held payload ('夹持物') vs active arm links!
            distance, first, second = self.world.clearance(ticks, ignore_arm_self=True)
        self.min_mm = min(self.min_mm, distance * 1000)
        if not math.isfinite(distance):
            raise RuntimeError("模型净距无法计算。")
        if self._nearest_sample is None or distance < self._nearest_sample[0]:
            self._nearest_sample = (float(distance), first, second)
        if distance * 1000 <= self.margin_mm:
            kind = "净距不足（模型重叠）" if distance < 0 else "净距不足"
            message = f"模型预检 · {first} 与 {second} {kind}，估计净距 {distance * 1000:.2f} mm。"
            self._report_risk(ticks, first, second, distance, message)
            raise ClearanceError(message)
        return distance

    def _sweep(self, a: np.ndarray, b: np.ndarray, jaw_radius: float = 0.0) -> None:
        # Same 0.75 m chain bound as photo_planner, plus both prismatic jaws.
        # A clearance bound at the midpoint covers the edge, or we subdivide.
        mid = (a + b) / 2
        change = np.abs(b - a)
        travel = 0.75 * TICKS_TO_RAD * change[:5].sum() / 2 + self.jaw_step * change[5]
        opening = jaw_radius * self.jaw_step
        lower = self._distance(mid) - travel - opening - 0.00005
        if lower > self.margin_mm / 1000:
            self.min_mm = min(self.min_mm, lower * 1000)
            return
        if max(travel, opening) < 0.00005:
            _, first, second = self.world.clearance(mid, ignore_arm_self=self.relaxed)
            message = f"模型预检 · {first} 与 {second} 之间的路径余量无法确认。"
            self._report_risk(mid, first, second, None, message)
            raise ClearanceError(message)
        if opening > travel:
            offset = np.array([0, 0, 0, 0, 0, jaw_radius / 2])
            self._sweep(a - offset, b - offset, jaw_radius / 2)
            self._sweep(a + offset, b + offset, jaw_radius / 2)
        else:
            self._sweep(a, mid, jaw_radius)
            self._sweep(mid, b, jaw_radius)

    def _angles(self, ticks: list[int]) -> np.ndarray:
        return self.offsets + (np.asarray(ticks[:5]) - self.zeros) * self.signs * TICKS_TO_RAD

    def can_traverse(self, ticks: list[int]) -> bool:
        """Use the same attitude envelope at the staging exit and at Cartesian entry."""
        return abs(sum(self._angles(ticks)[1:4]) - math.pi / 2) <= _DOWN_RANGE

    def _ik(
        self,
        xyz: np.ndarray,
        pitch: float,
        roll: int,
        grip: int,
        q1_start: float,
    ) -> list[int]:
        """Invert the calibrated yaw, planar shoulder/elbow/wrist and the tilted J5 roll axis."""
        q5 = self.offsets[4] + (roll - self.zeros[4]) * self.signs[4] * TICKS_TO_RAD
        tool = _ROLL + _rot_axis_matrix(_URDF_CHAIN[4][2], q5)[:3, :3] @ self.tool * 1000
        x, y, z = xyz + [BASE_RIGHT_MID_X_MM, 0, 0] - _BASE
        lateral = _SHOULDER[1] + _ELBOW[1] + _WRIST[1] + tool[1]
        radial2 = x * x + y * y - lateral * lateral
        if radial2 <= 0:
            raise ValueError("目标过于靠近基座，夹爪无法对准。")
        radial = math.sqrt(radial2)
        q1 = math.atan2(lateral, radial) - math.atan2(y, x)
        q1 = q1_start + math.remainder(q1 - q1_start, 2 * math.pi)
        c, s = math.cos(pitch), math.sin(pitch)
        wrist_x = radial - _SHOULDER[0] - tool[0] * c - tool[2] * s
        wrist_z = z - _SHOULDER[2] + tool[0] * s - tool[2] * c
        cosine = (wrist_x**2 + wrist_z**2 - _L1**2 - _L2**2) / (2 * _L1 * _L2)
        if not -1 <= cosine <= 1:
            raise ValueError(f"目标不可达，请调整玉石或盘子位置。目标 XYZ 为 {xyz.round(1).tolist()} mm。")
        bend = math.acos(cosine)
        q2 = math.atan2(wrist_x, wrist_z) - math.atan2(_L2 * math.sin(bend), _L1 + _L2 * cosine) - _A1
        q3 = bend + _A1 - _A2
        q4 = pitch - q2 - q3
        delta = np.array([q1, q2, q3, q4]) - self.offsets[:4]
        arm = np.rint(self.zeros[:4] + delta / (self.signs[:4] * TICKS_TO_RAD)).astype(int)
        ticks = [*arm.tolist(), roll, grip]
        self._check_limits(ticks)
        if math.dist(self.tcp(ticks), xyz) > (5.0 if self.relaxed else 1.0):
            raise ValueError("逆解回算误差超出 1 mm，请检查标定。")
        return ticks

    def segment(
        self, start: list[int], xyz: list[float] | None, grip: int, *,
        vertical: bool = False, step: str = "", replan: bool = False, level: bool = False,
    ) -> list[list[int]]:
        """Plan from actual feedback. Each named table leg has one Cartesian constraint."""
        self.step = step
        self.last_legs = []
        if xyz is None or not step:
            kind = "jaw" if xyz is None else "vertical" if vertical else "direct"
            frames = self._direct(start, xyz, grip, vertical=vertical)
            self._record_leg(kind, frames, 0)
            return frames
        self._check_limits(start)
        source = self.tcp(start)
        if len(xyz) != 3 or not all(math.isfinite(x) for x in xyz):
            raise ValueError("目标 XYZ 必须是三个有效毫米坐标。")
        if step in TRANSFERS:
            return self._transfer(start, list(xyz), grip, replan)
        # Corrections stay in the measured horizontal plane.
        if step in CORRECTIONS or level:
            if self.table and (step == "夹爪视觉纠偏" or grip == self.cfg["open_tick"]):
                surface = (self.table.get("corner") or {}).get("surface_z_mm", 0)
                if source[2] + TIP_ABOVE_TCP_MM <= surface + self.table["stone_height_mm"] + self.table["uncertainty_mm"]:
                    raise ValueError("指尖未离开玉石，须先竖直抬升再纠偏。")
            target = [*xyz[:2], source[2]]
            kind = "level"
        elif vertical:
            target = [*source[:2], xyz[2]]
            kind = "vertical"
        else:
            raise ValueError(f"未定义的分拣路径类型 · {step}")
        if (
            self.table and kind == "vertical" and step in ("提起核验", "垂直撤离", "空夹撤离")
            and target[2] == self.cfg["transit_z"] and source[2] < target[2]
        ):
            target = self._reachable_lift(start, target, grip)
        frames = self._direct(start, target, grip, vertical=True)
        self._record_leg(kind, frames, 0)
        return frames

    def _transfer_floor(self) -> float:
        """Never choose an alternate traverse below an observation or release waypoint."""
        return max(
            self.cfg["place_z"] + (16 if self.fixed and not self.relaxed else 0),
            self.cfg["pick_z"] + self.cfg["hover_mm"],
            self.cfg["transit_z"] - 30,
        )

    def _reachable_lift(self, start: list[int], target: list[float], grip: int) -> list[float]:
        # Resolve an unreachable high *endpoint* before any commands. A collision
        # on the resulting lift still goes through the full sweep and fails closed.
        source_z = self.tcp(start)[2]
        for dz in (0, 10, 20, 30):
            z = target[2] - dz
            if dz and (z < self._transfer_floor() or z <= source_z):
                break
            try:
                point = [*target[:2], z]
                self._ik(np.asarray(point), math.pi / 2, start[4], grip, self._angles(start)[0])
                return point
            except ValueError:
                continue
        return target

    def _record_leg(self, kind: str, frames: list[list[int]], index: int) -> None:
        leg = dict(
            kind=kind, start=index, end=index + len(frames) - 1,
            from_xyz=self.tcp(frames[0]), to_xyz=self.tcp(frames[-1]),
            from_ticks=list(frames[0]), to_ticks=list(frames[-1]),
        )
        if self._nearest_sample is not None:
            distance, first, second = self._nearest_sample
            leg.update(sample_gap_mm=round(distance * 1000, 2), nearest=[first, second])
        self.last_legs.append(leg)

    def _approach_turn(self, start: list[int], target: list[float]) -> tuple[list[list[int]], bool] | None:
        """Bring an empty tilted hand over the pick area while turning it down."""
        from . import table_unfold

        if not self.fixed or not is_printed(self.table):
            return None
        if self.world is None:
            raise ValueError("开放工位需要先核对取放场景。")
        source = np.asarray(self.tcp(start)[:2])
        pick = np.asarray(target[:2])
        offset = source - pick
        distance = np.linalg.norm(offset)
        if distance < 1:
            return None
        # Leave only a short, level alignment stroke. The high handover stays
        # inside the surveyed pick box even when the stone is near an edge.
        low, high = np.asarray(self.table["pick_bounds"]).reshape(2, 2)
        handover = np.clip(pick + offset * min(0.2, 35 / distance), low, high)
        z = self.cfg["transit_z"]
        self.world.carry(False)
        self.check(start)
        saved = self.min_mm
        searching = self._searching
        self._searching = True
        try:
            # Use the high-standby MuJoCo planner, without another elbow lift
            # or any jaw motion. A rejected candidate never reaches the bus.
            self._nearest_sample = None
            goal = self._ik(np.r_[handover, z], math.pi / 2, self.roll, start[5], self._angles(start)[0])
            plan = table_unfold.plan_table_leg(self, start, goal, high=False)
            turn = plan["frames"]
            for frame in turn:
                self.check(frame)
                if self.tcp(frame)[2] < z - 1:
                    raise ValueError("接近抓取区时低于横移高度。")
            return turn, plan["kind"] == "direct"
        except ValueError:
            # The staging point is optional. Retain the original checked
            # alternatives for an unreachable or obstructed pick-area entry.
            self.min_mm = saved
            return None
        finally:
            self._searching = searching

    def _stage(self, start: list[int], grip: int, target: list[float]) -> tuple[list[list[int]], bool]:
        """Coordinate shoulder, elbow and wrist on the high empty-hand approach."""
        source = self.tcp(start)
        high = self.cfg["transit_z"]
        angles = self._angles(start)
        if abs(sum(angles[1:4]) - math.pi / 2) < math.radians(0.2) and start[4] == self.roll:
            return [start], False
        if self.contact or grip != self.cfg["open_tick"]:
            raise ValueError("只有空爪可以在准备区摆直。")
        # Raise along the measured tool axis attitude before repositioning a
        # low empty hand. No wrist sweep below the transfer plane.
        prefix = [start]
        if source[2] < high - 1:
            prefix = self._direct(start, [*source[:2], high], start[5], vertical=True, preserve=True)
            self._record_leg("vertical", prefix, 0)
            source = self.tcp(prefix[-1])
        approach = self._approach_turn(prefix[-1], target)
        if approach is not None:
            turn, direct = approach
            self._record_leg("orient", turn, len(prefix) - 1)
            return prefix + turn[1:], direct and len(prefix) == 1
        # A low, tucked shoulder cannot always rotate around the current TCP.
        # Try the measured XY first, then clear staging points along the base ray.
        yaw = angles[0]
        choices = [[*source[:2], max(high, source[2])]]
        if source[2] > high + 30:
            choices.insert(0, [*source[:2], high + 30])
        for radius in (180, 225, 155):
            choices.append([
                radius * math.cos(yaw) - BASE_RIGHT_MID_X_MM,
                -radius * math.sin(yaw), high + 30,
            ])
        if not self.table:
            front, basis = _lamp_frame(self.lamp)
            entry = self.lamp["threshold_depth_mm"] + 55.0
            choices = [choices[0], [*(front - entry * basis[0]), high]]
        saved = self.min_mm
        first_error = None
        for point in choices:
            self.min_mm = saved
            try:
                turn = self._direct(prefix[-1], point, grip, orient=True)
                if min(self.tcp(q)[2] for q in turn) < high - 1:
                    raise ValueError("摆直夹爪途中低于横移高度。")
            except ValueError as exc:
                if first_error is None:
                    first_error = exc
                continue
            self._record_leg("orient", turn, len(prefix) - 1)
            return prefix + turn[1:], False
        raise first_error

    def _blend_approach(self, frames: list[list[int]]) -> list[list[int]]:
        """Round the handover of a direct, empty-arm R1 approach, or keep its checked path."""
        if [leg["kind"] for leg in self.last_legs] != ["orient", "level"]:
            return frames
        join = self.last_legs[0]["end"]
        # Only overlap deceleration and acceleration. Never remove the
        # horizontal alignment leg, the turn feedback gate or a lift.
        overlap = min(FPS, join // 4, (len(frames) - 1 - join) // 2)
        if overlap < FPS // 2:
            return frames
        turn = np.array(frames[:join + 1], dtype=float)
        level = np.array(frames[join:], dtype=float)
        z = self.cfg["transit_z"]
        span = np.max(np.abs(turn[-1] - turn[0]))
        speed, acceleration = MOTION_LIMITS["speed"], MOTION_LIMITS["acceleration"]
        elbow = turn[-1, 2] - turn[0, 2]
        if elbow > 0 and self.tcp(frames[0])[2] > z + 30:
            # Give the shoulder a head start to avoid the upward J3 arc.
            # f - k*f*(1-f)^2 is monotone, with maximum slope 1 + k/3.
            # Restrict the phase change to the spare elbow speed.
            lag = min(0.6, 3 * (span / elbow - 1))
            _, ramp = physics.return_timing(span, speed, acceleration)
            f = np.array([physics.return_progress(i / join, ramp) for i in range(join + 1)])
            turn[:, 2] = turn[0, 2] + elbow * (f - lag * f * (1 - f)**2)

        # Superpose the first second of the level approach on the end of
        # the turn. Keep J5 on its validated roll path and the jaw at rest.
        for count in range(overlap, FPS // 2 - 1, -1):
            path = np.vstack((turn, level[count + 1:]))
            path[join - count:join + 1, :4] += level[:count + 1, :4] - level[0, :4]
            path = np.rint(path).astype(int)
            velocity = np.diff(path, axis=0)
            # Rounding to ticks adds at most one tick to a first difference,
            # two ticks to a second difference. Shorten the overlap if needed.
            if (np.abs(velocity).max() <= speed / FPS + 1
                    and np.abs(np.diff(velocity, axis=0)).max() <= acceleration / FPS**2 + 2
                    and abs(velocity[join, 5]) <= 1):
                break
        else:
            return frames

        # A different curve needs its own swept-volume certificate. The
        # original RRT fallback and any alternate traverses are never edited.
        candidate = path.tolist()
        old = self.last_legs, self._nearest_sample, self.min_mm
        searching, self._searching = self._searching, True
        self.last_legs = []
        try:
            for kind, index, leg in (("orient", 0, candidate[:join + 1]), ("level", join, candidate[join:])):
                self._nearest_sample = None
                for q in leg:
                    self.check(q)
                    if self.tcp(q)[2] < z - 1:
                        raise ValueError("接近抓取区时低于横移高度。")
                swept = np.asarray(leg, dtype=float)
                for a, b in zip(swept, swept[1:], strict=False):
                    self._sweep(a, b)
                self._record_leg(kind, leg, index)
            return candidate
        except ValueError:
            self.last_legs, self._nearest_sample, self.min_mm = old
            return frames
        finally:
            self._searching = searching

    def _transfer(self, start: list[int], target: list[float], grip: int, replan: bool) -> list[list[int]]:
        """Try the nominal level path, then independently checked height/XY alternatives."""
        step = self.step
        prefix, direct = self._stage(start, grip, target) if step == "接近玉石" else ([start], False)
        source = self.tcp(prefix[-1])
        prepared = list(self.last_legs)
        baseline = self.min_mm

        def through(points: list[list[float]]) -> list[list[int]]:
            self.last_legs = list(prepared)
            self.min_mm = baseline
            frames = prefix.copy()
            z = points[0][2]
            if abs(source[2] - z) > 0.5:
                lift = self._direct(frames[-1], [*source[:2], z], grip, vertical=True)
                self._record_leg("vertical", lift, len(frames) - 1)
                frames.extend(lift[1:])
            for xy in points:
                leg = self._direct(frames[-1], [*xy[:2], z], grip, vertical=True)
                self._record_leg("level", leg, len(frames) - 1)
                frames.extend(leg[1:])
            return frames

        previous = self._routes.pop(step, None)
        if not replan and previous and previous[0] == target and previous[1] == source:
            try:
                frames = through(previous[2:])
                self._routes[step] = previous
                return frames
            except ValueError:
                pass
        try:
            frames = through([target])
            return self._blend_approach(frames) if direct else frames
        except ValueError as exc:
            if not self.table:
                raise
            failure = exc
        warning = self.risk if isinstance(failure, ClearanceError) else None
        self._searching = True
        try:
            blocked_heights: set[float] = set()
            for path in alternatives(source, target, step, min_z=self._transfer_floor()):
                if self.guard:
                    self.guard()
                z = path[0][2]
                if z in blocked_heights:
                    continue
                if abs(source[2] - z) > 0.5:
                    try:
                        self._ik(np.array([*source[:2], z]), math.pi / 2, prefix[-1][4],
                                 grip, self._angles(prefix[-1])[0])
                    except ValueError:
                        blocked_heights.add(z)
                        continue
                try:
                    frames = through(path)
                except ValueError:
                    continue
                self._routes[step] = [target, source, *path]
                if warning:
                    self.risk = {**warning, "resolved": True, "message": "已通过其他路径的模型预检。"}
                    if self.on_risk:
                        self.on_risk(self.risk)
                return frames
            raise failure
        finally:
            self._searching = False

    def _direct(
        self,
        start: list[int],
        xyz: list[float] | None,
        grip: int,
        *,
        vertical: bool = False,
        empty_exit: bool = False,
        return_payload: bool | None = None,
        orient: bool = False,
        preserve: bool = False,
    ) -> list[list[int]]:
        """Return the complete checked 20 Hz command sequence, including the measured start."""
        self._nearest_sample = None
        self._check_limits(start)
        self._check_limits([*start[:5], grip])
        # A held stone prevents the fingers reaching their closed setpoint. Keep the
        # last close command throughout transfer instead of releasing at each leg.
        # Holding a measured J6 at its closed limit is not a new close command.
        if return_payload is not None and not empty_exit:
            raise ValueError("保持开度返程仅用于垂直退出。")
        carrying = xyz is not None and grip == self.closed and return_payload is None
        if carrying and self.contact:
            # Preserve the commanded setpoint. The sweep below separately
            # includes the actual aperture around the payload.
            grip = self.contact["hold"]
            self._check_limits([*start[:5], grip])
        initial = np.asarray([*start[:5], grip if carrying else start[5]])
        source = np.asarray(self.tcp(start))
        if empty_exit and (not vertical or carrying or self.contact or xyz is None or grip != start[5]
                           or list(xyz[:2]) != list(source[:2]) or xyz[2] <= source[2]):
            raise ValueError("取料区退出只能保持空爪开度原地垂直上升。")
        if self.table:
            if self.world is None:
                raise ValueError("开放工位需要先核对取放场景。")
            # The intended support contact at pickup is allowed only while
            # lifting straight up over the picked stone, never during transfer.
            lift = (
                carrying
                and vertical
                and self.step in LIFT_STEPS
                and math.dist(xyz[:2], source[:2]) <= 1
                and self._within_lift_support(source)
                and xyz[2] > source[2]
            )
            if return_payload is not None:
                self._pick = source[:2].tolist()
                self.world.carry(return_payload, lifting=return_payload)
            else:
                opening = self.step == "松爪" and xyz is None and (self.relaxed or self.fixed)
                rising = vertical and xyz is not None and xyz[2] > source[2] and list(xyz[:2]) == list(source[:2])
                self.select_payload(self.step if opening or rising else "", carrying or opening, lifting=lift)
        self.check(start)
        angles = self._angles(start)
        pitch = sum(angles[1:4])
        # Straight withdrawal must not reorient the wrist next to a loose stone.
        down = pitch if empty_exit or preserve else math.pi / 2
        roll = start[4] if empty_exit or preserve or (self.table and self.step and not orient) else self.roll
        linear = False
        if xyz is None:
            goal = [*start[:5], grip]
        else:
            target = np.asarray(xyz, dtype=float)
            if target.shape != (3,) or not np.isfinite(target).all():
                raise ValueError("目标 XYZ 必须是三个有效毫米坐标。")
            goal = self._ik(target, down, roll, grip, angles[0])
            linear = not orient
            if orient and (carrying or vertical or self.step != "接近玉石"):
                raise ValueError("只允许接近前在高位调整夹爪朝向。")
            if not self.step and not vertical and not carrying and not self.table:
                linear = max(abs(pitch - down), abs(start[4] - roll) * TICKS_TO_RAD) < math.radians(15)
                if not linear:
                    front, basis = _lamp_frame(self.lamp)
                    entry = self.lamp["threshold_depth_mm"] + 55.0
                    if (source[:2] - front) @ basis[0] < -entry and (target[:2] - front) @ basis[0] > 0:
                        via = front - entry * basis[0]
                        approach = self._direct(start, [*via, target[2]], grip)
                        ingress = self._direct(approach[-1], xyz, grip, vertical=True)
                        return approach + ingress[1:]
            elif not orient and not preserve and not empty_exit:
                # A measured perturbation is absorbed by the Cartesian IK. Do
                # not fall back to a sweeping joint arc on the competition path.
                if abs(pitch - down) > _DOWN_RANGE or abs(start[4] - roll) * TICKS_TO_RAD > _DOWN_RANGE:
                    raise ValueError("夹爪姿态偏离竖直抓取方向，请重新预定位。")
        # The world omits adjacent camera/tool mesh pairs. J5 interpolation
        # is monotone here, including the Cartesian IK branch below.
        self.min_mm = min(self.min_mm, check_roll_sweep(self.cal, start[4], goal[4], margin_mm=self.margin_mm))
        self.check(goal)
        delta = np.asarray(goal) - initial
        span = float(np.max(np.abs(delta)))
        if not span:
            return [list(start)]
        speed = MOTION_LIMITS["speed"]
        steps, ramp = physics.return_timing(span, speed, MOTION_LIMITS["acceleration"])
        count = math.ceil(steps * FPS / physics.PLAN_HZ)
        if linear:
            count = max(count, math.ceil(math.dist(source, target) * FPS / (70 * (1 - ramp))))
        # Nonlinear IK may stretch a Cartesian step. Increase the duration
        # before validating the final rounded commands, never clip a joint.
        while count <= FPS * 30:
            frames = [list(start)]
            for i in range(1, count):
                f = physics.return_progress(i / count, ramp)
                q = np.rint(initial + delta * f).astype(int).tolist()
                if linear:
                    q = self._ik(
                        source + (target - source) * f, pitch + (down - pitch) * f, q[4], q[5], angles[0]
                    )
                frames.append(q)
            frames.append(goal)
            largest = int(np.max(np.abs(np.diff([initial, *frames[1:]], axis=0))))
            if largest <= math.ceil(speed / FPS) + 1:
                break
            count = math.ceil(count * largest * FPS / speed)
        else:
            raise ValueError("逆解不连续或路径过长，请调整起姿或目标。")
        if not self.relaxed and (self.cfg.get("grasp_profiles") or self.cfg.get("adaptive_pick")) and abs(start[4] - goal[4]) > 20:
            hover_z = self.cfg["pick_z"] + self.cfg["hover_mm"]
            if any(self.tcp(q)[2] < hover_z - 1 for q in frames):
                raise ValueError("J5 转动途中低于预抓高度。")
        swept = np.asarray(frames, dtype=float)
        jaw_radius = 0.0
        if carrying:
            # Check all openings between the obstructed feedback and the command.
            openings = [start[5], grip]
            if self.contact:
                openings.append(self.contact["actual"])
            swept[:, 5] = (min(openings) + max(openings)) / 2
            jaw_radius = (max(openings) - min(openings)) / 2
        for a, b in zip(swept, swept[1:], strict=False):
            self._sweep(a, b, jaw_radius)
        return frames
