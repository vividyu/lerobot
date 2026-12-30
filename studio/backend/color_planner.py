"""Read-only top-down pick and place planner for the fixed-camera sorting workspace."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Callable
from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np

from . import photo_planner as physics, r1_tray, sort_policy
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
from .sort_paths import TRANSFERS, ClearanceError, alternatives, risk_geometry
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
    ):
        """Choose the explicitly surveyed workspace; never fall back from a broken calibration."""
        self.table = cfg.get("table")
        self.fixed = bool(self.table and self.table.get("fixed_drop"))
        self.tool = tool_offset(self.table)
        if self.table is not None:
            validate_table_geometry(self.table, cfg, require_confirmed=True)
        elif not lamp or lamp.get("calibrated") is not True:
            raise ValueError("请先实测并保存灯箱边界。")
        self.cal = cal
        self.home = home
        self.cfg = cfg
        self.relaxed = sort_policy.collision_only(cfg)
        self.warnings: list[str] = []
        self.guard = guard
        self.min_mm = math.inf
        self.on_risk: Callable[[dict], None] | None = None
        self.risk: dict | None = None
        self.step = ""
        self._routes: dict[str, list[list[float]]] = {}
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
        if self.fixed and (cfg["open_tick"], cfg["close_tick"]) != (
            cal["gripper_open_ticks"], cal["gripper_closed_ticks"]
        ):
            raise ValueError("定点抓放的开合目标与当前夹爪行程标定不符，请核对全开和全合位置。")
        self.world = _SortWorld(cal, lamp) if self.lamp else None
        self.departure: Departure | None = None
        self._pick: list[float] | None = None

    def set_scene(self, scene: dict) -> None:
        """Bind only the observed scene. Corrected destinations remain separate."""
        if self.table:
            # The measured workspace is independent of optional grasp-angle search.
            geometry = scene_geometry(
                self.table, scene, use_outlines=True, relaxed=self.relaxed, warnings=self.warnings,
            )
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
        r1 = self.table.get("board_model") == "u_r1"
        # The wrist has already corrected the command for hand-eye bias. Anchor
        # both open and closed feedback to that same command, not to one another.
        command = stone.get("grasp_command_xy", stone["xy"]) if r1 else stone["xy"]
        error = math.dist([x, y], command)
        # Retain enough pad overlap to grasp the selected contour. Normal
        # static error alone is not a reason to discard a still usable pose.
        allowed = stone["radius_mm"] - self.table["uncertainty_mm"]
        if r1:
            # Stay within the final 2 mm wrist alignment tolerance even for
            # large stones. A large radius is not permission for a missed descent.
            allowed = min(allowed, 2.0)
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
            # Planned offset, descent tolerance, wrist residual and survey uncertainty.
            limit = offset + allowed + 2.0 + self.table["uncertainty_mm"]
            for center in stone.get("wrist_centers_xy", ()):
                displacement = math.dist([x, y], center)
                if not math.isfinite(displacement) or displacement >= limit:
                    if self.relaxed and math.isfinite(displacement):
                        sort_policy.add_note(self.warnings, f"实测抓点与夹爪定位偏差 {displacement:.1f} mm，继续合爪")
                    else:
                        raise ValueError("实测抓点与夹爪双帧定位偏差过大。")
                reach = max(reach, displacement)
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
        """Continue vertically above a verified pickup without extending the support exemption."""
        if not self.fixed or self.world is None:
            raise ValueError("缺少接触证据，无法确认试提。")
        if not self.contact:
            if self.relaxed:
                sort_policy.add_note(self.warnings, "未检测到夹爪接触证据，按空夹继续搬运")
            else:
                raise ValueError("缺少接触证据，无法确认试提。")
        self.world.carry(True)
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

    def check(self, ticks: list[int]) -> None:
        """Reject an invalid joint pose or inadequate collision clearance."""
        self._check_limits(ticks)
        if self.table and self.world is not None and self.world.lifting:
            x, y, z = self.tcp(ticks)
            if math.dist([x, y], self._pick) > 2 or z < self.world.grasp_z - self.table["uncertainty_mm"]:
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
        if distance * 1000 <= _MARGIN:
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
        if lower > _MARGIN / 1000:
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
        vertical: bool = False, step: str = "", replan: bool = False,
    ) -> list[list[int]]:
        """Recheck saved waypoints from real feedback before committing any frame."""
        self.step = step
        if replan:
            # A resumed transfer may already have passed an old detour.
            self._routes.pop(step, None)
        if not self.table or xyz is None or step not in TRANSFERS:
            return self._direct(start, xyz, grip, vertical=vertical)

        def through(points):
            frames = [start]
            for point in points:
                leg = self._direct(frames[-1], point, grip, vertical=vertical)
                frames.extend(leg[1:])
            return frames

        target = list(xyz)
        # Cache only the particular route preflight selected for this target.
        previous = self._routes.get(step)
        source = self.tcp(start)
        if previous and previous[0] == target:
            try:
                return through(previous[1:])
            except ValueError:
                self._routes.pop(step)
        baseline = self.min_mm
        try:
            return self._direct(start, xyz, grip, vertical=vertical)
        except ClearanceError as collision:
            if xyz[2] < self.cfg["transit_z"] or source[2] < max(self.cfg["place_z"], self.cfg["pick_z"] + self.cfg["hover_mm"]):
                raise
            warning = self.risk
            self._searching = True
            try:
                for path in alternatives(source, target, step):
                    if self.guard:
                        self.guard()
                    self.min_mm = baseline
                    try:
                        frames = through(path)
                    except ValueError:
                        continue
                    self._routes[step] = [target, *path]
                    if warning:
                        self.risk = {**warning, "resolved": True, "message": "已通过其他路径的模型预检。"}
                        if self.on_risk:
                            self.on_risk(self.risk)
                    return frames
                raise collision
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
    ) -> list[list[int]]:
        """Return the complete checked 20 Hz command sequence, including the measured start."""
        self._check_limits(start)
        self._check_limits([*start[:5], grip])
        # A held stone prevents the fingers reaching their closed setpoint. Keep the
        # last close command throughout transfer instead of releasing at each leg.
        carrying = xyz is not None and grip == self.closed
        if carrying and self.contact:
            # A collision-checked close request is not an instruction to keep
            # squeezing after contact. Keep the payload active at this aperture.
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
                and math.dist(xyz[:2], self._pick) < 0.01
                and math.dist(source[:2], self._pick) <= 2
                and (xyz[2] >= self.cfg["transit_z"] or (self.fixed and xyz[2] == self.cfg["pick_z"] + 21))
                and (not self.fixed or source[2] <= self.world.grasp_z + 2)
                and xyz[2] > source[2]
            )
            # In collision-only mode, retain conservative payload-vs-structure collision
            # checks during opening and post-release retreat so a sticky stone still
            # respects rigid tray walls, board panels and fixed obstacles.
            sticky_guard = self.relaxed and self.step in ("松爪", "夹爪复核落点", "垂直撤离", "移出落点", "移出盘面")
            self.world.carry(carrying or sticky_guard, lift)
        self.check(start)
        angles = self._angles(start)
        pitch = sum(angles[1:4])
        # Straight withdrawal must not reorient the wrist next to a loose stone.
        down = pitch if empty_exit else math.pi / 2
        roll = start[4] if empty_exit else self.roll
        linear = False
        if xyz is None:
            goal = [*start[:5], grip]
        else:
            target = np.asarray(xyz, dtype=float)
            if target.shape != (3,) or not np.isfinite(target).all():
                raise ValueError("目标 XYZ 必须是三个有效毫米坐标。")
            goal = self._ik(target, down, roll, grip, angles[0])
            if (
                not self.relaxed
                and (self.cfg.get("grasp_profiles") or self.cfg.get("adaptive_pick"))
                and abs(start[4] - self.roll) > 20
            ):
                # Only turn the empty wrist on the high approach. Re-check at
                # the actual starting height, including a retreat after a retry.
                if (carrying or vertical or self.step != "接近玉石"
                        or min(source[2], target[2]) < self.cfg["transit_z"] - 1):
                    raise ValueError("备用 J5 档位只能在空爪高位接近时切换。")
            # Once poised, maintain a Cartesian line through visual corrections,
            # descent, lifting and transfer. Do not rotate a tilted gripper near the work.
            linear = max(abs(pitch - down), abs(start[4] - roll) * TICKS_TO_RAD) < math.radians(15)
            if (vertical or carrying) and not linear and not self.relaxed:
                raise ValueError("夹爪姿态偏离竖直抓取方向，请重新预定位。")
            if not linear and self.table and not self.relaxed:
                # A separate orientation segment keeps the long transfer
                # vertical. A folded or unreachable starting posture must fail.
                via = [*source[:2], max(source[2], target[2])]
                if math.dist(via, target) > 1:
                    turn = self._direct(start, via, grip)
                    approach = self._direct(turn[-1], xyz, grip, vertical=True)
                    return turn + approach[1:]
            elif not linear and not self.table:
                # Turn downward outside the aperture. A direct interpolation from
                # the folded standby pose can sweep the camera through the curtain.
                front, basis = _lamp_frame(self.lamp)
                entry = self.lamp["threshold_depth_mm"] + 55.0
                if (source[:2] - front) @ basis[0] < -entry and (target[:2] - front) @ basis[0] > 0:
                    via = front - entry * basis[0]
                    approach = self.segment(start, [*via, target[2]], grip)
                    ingress = self.segment(approach[-1], xyz, grip, vertical=True)
                    return approach + ingress[1:]
        # The world omits adjacent camera/tool mesh pairs. J5 interpolation
        # is monotone here, including the Cartesian IK branch below.
        self.min_mm = min(self.min_mm, check_roll_sweep(self.cal, start[4], goal[4]))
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
