"""Measured desktop geometry for colour transfer. No bus or camera access."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any

import cv2
import numpy as np

from . import photo_planner as physics, r1_tray, sort_policy
from .board_model import board_label, is_printed
from .bus_manager import (
    _GRIPPER_TIP_OFFSET,
    BASE_RIGHT_MID_X_MM,
    MOUNT_HALF_X_MM,
    MOUNT_HALF_Y_MM,
    MOUNT_THICKNESS_MM,
)
from .color_vision import COLORS, DROP_RADIUS_MM, MAX_OUTLINE_POINTS, in_pick_guide
from .photo_pose import MOTION_LIMITS

_MARGIN = MOTION_LIMITS["margin_mm"]
R1_ALIGN_MM = 5.0  # Shared by visual servoing, measured pickup and payload geometry.
# ArUco and OpenCV use float32 coordinates. This epsilon is only used for
# coplanar registration edges, never for collision clearance or path bounds.
_EDGE_EPS = 1e-4

# R1 and R2 drawings, in mm. The mount sits against the right and bottom datums.
# Its centre is (164, 60) from the printed top left. The existing "corner"
# fields describe the right edge and depth, not the clear slot width (169).
R1_BOUNDS = (-219.7, -540.0, 580.3, 60.0)
R1_CUT = (248.0, 120.0, 0.0)
R1_WING_MM = 79.0
R1_RELIEF_MM = 2.5
# R2 trims only the right and bottom edges. Both panels rest on the same
# desk as the 4 mm mount. Studio Z=0 stays at the top of that mount.
R2_BOUNDS = (-219.7, -490.0, 410.3, 60.0)
R2_THICKNESS_MM = 5.0
R2_CUT = (248.0, 120.0, R2_THICKNESS_MM - MOUNT_THICKNESS_MM)
PRINTED_DATUMS = {"u_r1": (R1_BOUNDS, R1_CUT), "u_r2": (R2_BOUNDS, R2_CUT)}

# Measured on the URDF jaw meshes. The nominal TCP runs along one edge of
# the pads. The centre is 12.5 mm further along link5 local Z, so the shift
# must follow wrist yaw/roll, including in the swept payload volume.
PAD_OFFSET = (*_GRIPPER_TIP_OFFSET[:2], _GRIPPER_TIP_OFFSET[2] + 0.0125)
TIP_ABOVE_TCP_MM = 4.0


def too_high_to_close(table: dict, z: float) -> bool:
    """Even with height uncertainty, the open fingertips must overlap the stone."""
    surface = (table.get("corner") or {}).get("surface_z_mm", 0.0)
    return z - surface + TIP_ABOVE_TCP_MM + table["uncertainty_mm"] >= table["stone_height_mm"]


def tool_offset(table: dict | None) -> tuple[float, float, float]:
    """Use the pad centre for fixed drops and the original TCP for tray transfers."""
    return PAD_OFFSET if table and table.get("fixed_drop") else _GRIPPER_TIP_OFFSET


def destination(scene: dict) -> dict:
    """Distinguish a specified board point from an observed tray."""
    return scene.get("destination") or scene["tray"]


def _vector(values: Any, size: int, label: str) -> tuple[float, ...]:
    if (
        not isinstance(values, (tuple, list))
        or len(values) != size
        or any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 4096 for v in values)
    ):
        raise ValueError(f"{label}必须是 {size} 个有效坐标。")
    return tuple(values)


def _edge(xy: list[float], bounds: list[float]) -> float:
    x, y = xy
    x0, y0, x1, y1 = bounds
    return min(x - x0, y - y0, x1 - x, y1 - y)


def _notch_tip(table: dict) -> tuple[float, float]:
    """Right and bottom registration datums, in Studio XY."""
    left, _, _, top = table["board_bounds"]
    cut = table["corner"]
    return left + cut["width_mm"], top - cut["depth_mm"]


def _cut_gap(table: dict, low_x: float, high_x: float, high_y: float) -> float:
    """Signed distance of a horizontal span to the material cut away above the slot floor.

    A bounding box only needs its highest Y edge: the opening continues up to the top
    of the board. A degenerate span gives the clearance for a circular footprint.
    """
    right, bottom = _notch_tip(table)
    printed = is_printed(table)
    left = table["board_bounds"][0] + R1_WING_MM if printed else -math.inf
    dx, dy = max(left - high_x, low_x - right), bottom - high_y
    gap = math.hypot(max(dx, 0), max(dy, 0)) + min(max(dx, dy), 0)
    if printed:
        # The upper halves of the two relief circles are already inside the slot.
        for center in (left + R1_RELIEF_MM, right - R1_RELIEF_MM):
            rx = max(low_x - center, center - high_x, 0)
            gap = min(gap, math.hypot(rx, max(dy, 0)) - R1_RELIEF_MM)
    return gap


def on_board(table: dict, points: np.ndarray) -> bool:
    """Require the complete bounding rectangle to lie on board material."""
    x0, y0, x1, y1 = table["board_bounds"]
    low_x, low_y = np.min(points, axis=0)
    high_x, high_y = np.max(points, axis=0)
    if not (x0 - _EDGE_EPS <= low_x <= high_x <= x1 + _EDGE_EPS
            and y0 - _EDGE_EPS <= low_y <= high_y <= y1 + _EDGE_EPS):
        return False
    if table.get("corner") is None:
        return True
    return bool(_cut_gap(table, low_x, high_x, high_y) >= -_EDGE_EPS)


def _mount_gap(x0: float, y0: float, x1: float, y1: float) -> float:
    """Smallest inset of the centred mounting plate from a rectangle in Studio XY."""
    return min(
        -BASE_RIGHT_MID_X_MM - MOUNT_HALF_X_MM - x0,
        x1 + BASE_RIGHT_MID_X_MM - MOUNT_HALF_X_MM,
        -MOUNT_HALF_Y_MM - y0,
        y1 - MOUNT_HALF_Y_MM,
    )


def _validate_mount(table: dict, cfg: dict) -> None:
    x0, y0, x1, y1 = table["board_bounds"]
    cut = table.get("corner")
    printed = is_printed(table)
    if cut is None:
        if printed:
            raise ValueError(f"{board_label(table)}缺少 U 型卡口定位参数。")
        if _mount_gap(x0, y0, x1, y1) <= _MARGIN:
            raise ValueError("底板没有完整容纳机械臂底座及下方固定座。")
        return
    label = f"{board_label(table)} U 型卡口" if printed else "左上角缺口"
    if not isinstance(cut, dict):
        raise ValueError(f"{label}配置无效。")
    width, depth, z = _vector(
        [cut.get(k) for k in ("width_mm", "depth_mm", "surface_z_mm")], 3, label
    )
    if printed:
        bounds, slot = PRINTED_DATUMS[table["board_model"]]
        if not np.allclose(table["board_bounds"], bounds, atol=1e-6, rtol=0):
            raise ValueError(
                f"{board_label(table)}应为 {bounds[2] - bounds[0]:g} × {bounds[3] - bounds[1]:g} mm，"
                "固定座中心距左侧 164 mm、距上侧 60 mm。"
            )
        if not np.allclose((width, depth, z), slot, atol=1e-6, rtol=0):
            raise ValueError(
                f"{label}右边距板左侧 {slot[0]:g} mm，槽深 {slot[1]:g} mm，"
                f"板面相对固定座高度为 {slot[2]:g} mm。"
            )
    if not (0 < width < x1 - x0 and 0 < depth < y1 - y0):
        raise ValueError(f"{label}宽、深必须大于零且小于底板宽、深。")
    if not -MOUNT_THICKNESS_MM <= z <= 100 or cfg["pick_z"] <= z:
        raise ValueError(f"板面高差应为 {-MOUNT_THICKNESS_MM:g}～100 mm，抓取 Z 必须高于板面。")
    # The fixed base can touch both datum edges. Its complete footprint must fit
    # in the missing rectangle, even when the mounting plate is offset or oversized.
    right, bottom = _notch_tip(table)
    left = x0 + R1_WING_MM if printed else x0
    if _mount_gap(left, bottom, right, y1) < -1e-6:
        raise ValueError(
            f"{label}未完整容纳底座下方的 {2 * MOUNT_HALF_X_MM:g}×{2 * MOUNT_HALF_Y_MM:g} mm 固定座，"
            "请核对缺口宽深和底座中心距左、上边的距离。"
        )


def _radius(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 500:
        raise ValueError("物体尺寸无效。")
    return float(value)


def validate_table_geometry(table: dict, cfg: dict, *, require_confirmed: bool = False) -> None:
    """Reject missing surveys and malformed volumes before creating any MuJoCo state."""
    if not isinstance(table, dict):
        raise ValueError("请先完成开放桌面标定。")
    for key in ("board_bounds", "pick_bounds", "place_bounds"):
        x0, y0, x1, y1 = _vector(table.get(key), 4, key)
        if x0 >= x1 or y0 >= y1:
            raise ValueError(f"{key} 的最小值应小于最大值。")
        if key == "board_bounds":
            _validate_mount(table, cfg)
        elif not on_board(table, np.array([[x0, y0], [x1, y1]])):
            if is_printed(table):
                raise ValueError(f"取放区必须位于 {board_label(table)}内，避开 U 型卡口和槽底避空。")
            raise ValueError("取放区必须位于底板内，避开左上角缺口。")
    p, d = table["pick_bounds"], table["place_bounds"]
    if min(p[2], d[2]) >= max(p[0], d[0]) and min(p[3], d[3]) >= max(p[1], d[1]):
        raise ValueError("取料和放盘中心范围不得重叠。")
    for key in (
        "stone_radius_mm",
        "stone_height_mm",
        "tray_radius_mm",
        "inner_radius_mm",
        "rim_height_mm",
        "uncertainty_mm",
    ):
        _radius(table.get(key))
    fixed = table.get("fixed_drop")
    space = table.get("unfold")
    if space is not None:
        if not (fixed and table.get("corner") and isinstance(space, dict)):
            raise ValueError("左侧展开空间仅适用于缺口底板定点抓放。")
        width, height = _vector([space.get("left_mm"), space.get("height_mm")], 2, "展开净空")
        if not 50 <= width <= 500 or not 200 <= height <= 800:
            raise ValueError("请核对左侧展开空间宽度和高度。")
    if not fixed and (
        table["inner_radius_mm"] >= table["tray_radius_mm"]
        or table["inner_radius_mm"] - table["stone_radius_mm"] < 12
    ):
        raise ValueError("请核对盘子内外半径与原石余量。")
    reserve = table.get("reserve_mm")
    if type(reserve) not in (float, int) or not 0 <= reserve <= 50:
        raise ValueError("地图纠偏预留范围应在 0～50 mm。")
    ticks = _vector(table.get("start_ticks"), 6, "地图起姿")
    if any(type(t) is not int or not 1 <= t <= 4094 for t in ticks):
        raise ValueError("地图起姿需要 6 个有效整数 ticks。")
    obstacles = table.get("obstacles")
    if not isinstance(obstacles, list) or len(obstacles) > 48:
        raise ValueError("请确认支架、灯具等障碍物清单，最多 48 项。")
    for i, item in enumerate(obstacles):
        bounds = _vector(item, 6, f"障碍物 {i + 1}")
        if any(bounds[j + 3] - bounds[j] < 0.1 for j in range(3)):
            raise ValueError("障碍物长宽高应大于等于 0.1 mm。")
    if fixed is not None:
        xy = _vector(fixed.get("xy"), 2, "B 点")
        if _edge(xy, d) < 0:
            raise ValueError("B 点超出已标定的放置区。")
        surface = (table.get("corner") or {}).get("surface_z_mm", 0)
        tip = cfg["pick_z"] - surface + TIP_ABOVE_TCP_MM
        if tip <= _MARGIN or tip + table["uncertainty_mm"] >= table["stone_height_mm"]:
            raise ValueError(f"指尖距板面约 {tip:.1f} mm，无法在保留净距的同时夹住玉石，请检查抓取高度。")
        if r1_tray.enabled(table):
            trays = r1_tray.resolve_trays(table, require_confirmed=require_confirmed)
            tray = r1_tray.resolve_tray(table, xy=xy, require_confirmed=require_confirmed)
            for item in trays:
                check_footprint(list(item.xy), item.outer_radius_mm, table, f"{item.id} 号实体盘")
            if table["stone_radius_mm"] + _MARGIN + table["uncertainty_mm"] >= tray.inner_radius_mm:
                raise ValueError(
                    f"{tray.id} 号实体盘有效内半径 ({tray.inner_radius_mm:.1f} mm) 不足以覆盖玉石和误差余量。"
                )
            if tray.confirmed:
                r1_tray.resolve_release_z(cfg, table, tray)
        else:
            check_footprint(xy, DROP_RADIUS_MM, table, "B 点")
            if cfg["place_z"] - cfg["pick_z"] <= table["uncertainty_mm"] + _MARGIN:
                raise ValueError("B 点释放时玉石底面与底板的净距不足。")
            if table["stone_radius_mm"] + _MARGIN + table["uncertainty_mm"] >= DROP_RADIUS_MM:
                raise ValueError("B 点空白范围不足以覆盖玉石和误差余量。")
    elif cfg["place_z"] - cfg["pick_z"] <= table["rim_height_mm"] + table["uncertainty_mm"] + _MARGIN:
        raise ValueError("原石底面与盘沿之间的释放净距不足，请检查高度和误差余量。")


def check_footprint(xy: list[float], radius: float, table: dict, label: str) -> None:
    """Check full footprints with a margin at board edges, the base and fixed obstacles."""
    x, y = _vector(xy, 2, label)
    budget = radius + _MARGIN + table["uncertainty_mm"]
    if _edge(xy, table["board_bounds"]) <= budget:
        raise ValueError(f"{label}轮廓过于靠近底板边界。")
    surface = 0.0
    if table.get("corner") is not None:
        if _cut_gap(table, x, x, y) <= budget:
            if is_printed(table):
                raise ValueError(f"{label}轮廓过于靠近 {board_label(table)}卡口或槽底避空。")
            raise ValueError(f"{label}轮廓过于靠近左上角缺口。")
        surface = table["corner"]["surface_z_mm"]
    dx = max(0, abs(x + BASE_RIGHT_MID_X_MM) - MOUNT_HALF_X_MM)
    dy = max(0, abs(y) - MOUNT_HALF_Y_MM)
    if math.hypot(dx, dy) <= budget:
        raise ValueError(f"{label}过于靠近机械臂底座或固定座。")
    for x0, y0, z0, x1, y1, z1 in table["obstacles"]:
        if z1 <= surface or z0 > surface + max(table["stone_height_mm"], table["rim_height_mm"]) + _MARGIN:
            continue
        if math.hypot(max(0, x - x1, x0 - x), max(0, y - y1, y0 - y)) <= budget:
            raise ValueError(f"{label}过于靠近固定障碍物。")


def validate_targets(
    table: dict, pick: list, tray: list, stone_radius: float, tray_radius: float, *,
    observed_xy: list | None = None, relaxed: bool = False, warnings: list[str] | None = None,
) -> None:
    """Use the surveyed stone centre for R1 eligibility, the TCP for physical clearance."""
    relaxed = relaxed or sort_policy.table_collision_only(table)
    fixed = table.get("fixed_drop")
    if fixed and math.dist(tray, fixed["xy"]) > _EDGE_EPS:
        raise ValueError("B 点与已确认的落点不一致。")
    center = pick
    if is_printed(table) and observed_xy is not None:
        # The printed line is a placement guide. A selected grasp offset, wrist
        # correction or a measured encoder residual can cross that line only
        # if both the original footprint and the shifted footprint are safe.
        center = observed_xy
        try:
            check_footprint(pick, _radius(stone_radius), table, "抓取点")
        except ValueError as exc:
            if not relaxed or any(k in str(exc) for k in ("底座", "固定座", "固定障碍物", "卡口")):
                raise
            sort_policy.add_note(warnings, str(exc))
    try:
        check_footprint(center, _radius(stone_radius), table, "原石")
    except ValueError as exc:
        if not relaxed or any(k in str(exc) for k in ("底座", "固定座", "固定障碍物", "卡口")):
            raise
        sort_policy.add_note(warnings, str(exc))
    if not in_pick_guide(table, center):
        if relaxed:
            sort_policy.add_note(warnings, "原石中心略超出标定取料框，交由 3D 碰撞检查放行")
        else:
            raise ValueError("原石超出开放桌面的标定中心范围。")
    label = "B 点" if fixed else "盘子"
    try:
        check_footprint(tray, _radius(tray_radius), table, label)
    except ValueError as exc:
        if not relaxed or any(k in str(exc) for k in ("底座", "固定座", "固定障碍物", "卡口")):
            raise
        sort_policy.add_note(warnings, str(exc))
    if _edge(tray, table["place_bounds"]) < 0:
        if relaxed:
            sort_policy.add_note(warnings, f"{label}略超出标定放置框，继续执行")
        else:
            raise ValueError(f"{label}超出开放桌面的标定中心范围。")
    if min(math.dist(pick, tray), math.dist(center, tray)) <= stone_radius + tray_radius + _MARGIN:
        if relaxed:
            sort_policy.add_note(warnings, "原石与落点距离较近，交由 MuJoCo 3D 碰撞引擎校验")
        else:
            raise ValueError("原石和落点间距不足。" if fixed else "原石和盘子间距不足。")


def _payload_radius(table: dict, stone: dict) -> float:
    # The held volume rotates about the commanded grasp point, which can
    # differ from the observed centre. Never spend release margin on that shift.
    offset = _vector(stone.get("pick_offset_mm", [0, 0]), 2, "抓点偏移")
    measured = stone.get("carry_offset_mm", 0.0)
    if not isinstance(measured, (int, float)) or not math.isfinite(measured) or measured < 0:
        raise ValueError("实测抓取偏差无效，请重新定位。")
    # Carry the largest of the planned and measured eccentricities, including
    # the open/closed readbacks. A later lift cannot shrink this envelope.
    return max(_radius(stone["radius_mm"]), table["stone_radius_mm"]) + max(math.hypot(*offset), measured)


def _outline_hull(table: dict, item: dict, *, target: bool = False) -> np.ndarray | None:
    """Enclose the observed footprint plus a full uncertainty disk in Studio mm."""
    points = item.get("outline_mm")
    if (
        not is_printed(table) or not table.get("fixed_drop") or not table.get("destinations")
        or item.get("kind") != "stone" or item.get("color") not in COLORS or item.get("unverified")
        or not isinstance(points, (list, tuple)) or not 3 <= len(points) <= MAX_OUTLINE_POINTS
    ):
        return None
    try:
        xy = _vector(item["xy"], 2, "物体中心")
        center = _vector(item.get("observed_xy", xy), 2, "观测中心")
        if not target and center != xy:
            return None
        vertices = np.float32([_vector(point, 2, "轮廓") for point in points])
        radius = float(np.linalg.norm(vertices - center, axis=1).max())
        hull = cv2.convexHull(vertices)
        if (
            not 4 <= radius <= 27.51
            or abs(_radius(item["outer_radius_mm"]) - radius) > 0.05
            or abs(_radius(item["radius_mm"]) - radius) > 0.05
            or cv2.pointPolygonTest(hull, center, True) < radius * 0.35
            or cv2.contourArea(vertices) < 0.82 * cv2.contourArea(hull)
        ):
            return None
        padding = _radius(table["uncertainty_mm"]) + max(0.0, _radius(table["stone_radius_mm"]) - radius)
    except (KeyError, ValueError, TypeError, OverflowError, cv2.error):
        return None
    return _expand_hull(hull, padding)


def _expand_hull(hull: np.ndarray, padding: float) -> np.ndarray:
    # Minkowski sum with a circumscribed 24-gon. Padding by an additional
    # micron covers float32 conversion of board coordinates and mesh vertices.
    angles = np.arange(24) * (2 * math.pi / 24)
    disk = np.column_stack((np.cos(angles), np.sin(angles))) * ((padding + 0.001) / math.cos(math.pi / 24))
    expanded = np.float32((hull + disk).reshape(-1, 2))
    return cv2.convexHull(expanded)[:, 0]


def _obstacle_hull(table: dict, item: dict) -> np.ndarray | None:
    """Only a complete, consistent image contour can replace the old enclosing disk."""
    explicit = item.get("obstacle") or item.get("color") == "obstacle"
    if not explicit and (not item.get("unverified") or not is_printed(table)):
        return None
    if explicit and (item.get("clipped") is not False or item.get("unverified") is not True):
        raise ValueError("障碍物轮廓被裁切或未核实，请检查相机视野。")
    if item.get("clipped") is not False:
        # Keep the old diameter allowance for partial stones and legacy frames.
        if item.get("clipped") and (
            _radius(item["radius_mm"]) + _EDGE_EPS
            < _radius(item.get("observed_radius_mm")) + 2 * _radius(table["stone_radius_mm"])
        ):
            raise ValueError("被裁切物体的遮挡余量不足。")
        return None
    points = item.get("outline_mm")
    if not isinstance(points, (list, tuple)) or not 3 <= len(points) <= MAX_OUTLINE_POINTS:
        raise ValueError("缺少完整的障碍物轮廓，请重新识别。")
    vertices = np.float32([_vector(point, 2, "障碍物轮廓") for point in points])
    hull = cv2.convexHull(vertices)
    center, radius = cv2.minEnclosingCircle(hull)
    if (
        cv2.contourArea(hull) < 0.01
        or math.dist(center, _vector(item["xy"], 2, "障碍物中心")) > 0.05
        or abs(_radius(item.get("observed_radius_mm")) - radius) > 0.05
        or min(_radius(item["radius_mm"]), _radius(item["outer_radius_mm"])) + 0.05 < radius
    ):
        raise ValueError("障碍物轮廓与观测位置或尺寸不一致。")
    padding = _radius(table["uncertainty_mm"])
    if not explicit:
        # An undersized, unidentified stone may be partly obscured. Do not
        # cut the survey allowance just because its visible patch is narrow.
        padding += max(0.0, _radius(table["stone_radius_mm"]) - radius)
    return _expand_hull(hull, padding)


def obstacle_clear(table: dict, item: dict, xy: list | np.ndarray, radius: float) -> bool:
    """Screen an observed circle against the same stationary envelope used by MuJoCo."""
    try:
        if isinstance(xy, np.ndarray):  # Live projection of the lifted claw.
            xy = xy.tolist()
        center, r = _vector(xy, 2, "目标中心"), _radius(radius)
        hull = _obstacle_hull(table, item)
        if hull is not None:
            return cv2.pointPolygonTest(hull, center, True) < -r
        return math.dist(center, _vector(item["xy"], 2, "物体中心")) > (
            r + max(_radius(item["radius_mm"]), _radius(table["stone_radius_mm"])) + table["uncertainty_mm"]
        )
    except (ValueError, KeyError, TypeError, OverflowError, cv2.error):
        return False


def _check_obstacle_bounds(table: dict, polygon: np.ndarray, height: float) -> None:
    """Keep the expanded footprint on board and out of the mount and surveyed solids."""
    bounds = _expand_hull(polygon[:, None, :], _MARGIN)
    if not on_board(table, bounds):
        raise ValueError("障碍物轮廓过于靠近底板边界或卡口。")
    surface = (table.get("corner") or {}).get("surface_z_mm", 0.0)

    def intersects(x0, y0, x1, y1):
        corners = np.float32([[x0, y0], [x0, y1], [x1, y0], [x1, y1]])
        diff = cv2.convexHull((bounds[:, None] - corners).reshape(-1, 2))
        return cv2.pointPolygonTest(diff, (0, 0), False) >= 0

    if intersects(
        -BASE_RIGHT_MID_X_MM - MOUNT_HALF_X_MM, -MOUNT_HALF_Y_MM,
        -BASE_RIGHT_MID_X_MM + MOUNT_HALF_X_MM, MOUNT_HALF_Y_MM,
    ):
        raise ValueError("障碍物过于靠近机械臂底座或固定座。")
    for x0, y0, z0, x1, y1, z1 in table["obstacles"]:
        if z1 > surface and z0 <= surface + height + _MARGIN and intersects(x0, y0, x1, y1):
            raise ValueError("障碍物轮廓与固定障碍物重叠。")


def can_check_pair(table: dict, stone: dict, other: dict) -> bool:
    """Screen separated R1 neighbours for a subsequent, mandatory full 3-D sweep."""
    source = _outline_hull(table, stone, target=True)
    neighbor = _outline_hull(table, other)
    if source is None or neighbor is None:
        return False
    # The signed distance to the Minkowski difference also covers intersecting
    # edges, containment and diagonal gaps without sampling any contact normals.
    difference = cv2.convexHull((source[:, None] - neighbor).reshape(-1, 2))
    if cv2.pointPolygonTest(difference, (0, 0), True) >= -_MARGIN:
        return False
    try:
        carried = _payload_radius(table, stone) + table["uncertainty_mm"]
    except (ValueError, TypeError, OverflowError):
        return False
    # Recheck the actual, possibly corrected TCP as well as the observed shape.
    return cv2.pointPolygonTest(neighbor, tuple(stone["xy"]), True) < -(carried + _MARGIN)


def release_target(
    xy: list[float],
    table: dict,
    scene: dict,
    reserve: float = 0,
    *,
    release_z: float | None = None,
    cfg: dict | None = None,
    relaxed: bool = False,
    warnings: list[str] | None = None,
) -> None:
    """The actual tray remains a measurement. A correction only shifts the tool target."""
    relaxed = relaxed or sort_policy.table_collision_only(table, cfg)
    x, y = _vector(xy, 2, "释放位置")
    tray, stone = destination(scene), scene["stone"]
    fixed = table.get("fixed_drop")
    radius = _payload_radius(table, stone)
    if fixed or table.get("corner") is not None:
        try:
            check_footprint(xy, radius + reserve, table, "带载释放点")
        except ValueError as exc:
            if not relaxed or "固定障碍物" in str(exc):
                raise
            sort_policy.add_note(warnings, str(exc))
    if fixed and math.dist(fixed["xy"], tray["xy"]) > _EDGE_EPS:
        raise ValueError("指定 B 点已改变，已禁止松爪。")
    if r1_tray.enabled(table):
        spec = r1_tray.resolve_tray(table, xy=tray["xy"], require_confirmed=True)
        d, radial_margin = r1_tray.pre_release_radial_margin(
            [x, y], spec, radius, table["uncertainty_mm"], _MARGIN, reserve
        )
        if radial_margin <= 1e-9:
            msg = (
                f"{spec.id} 号盘 · 预计带载落点偏心 {d:.1f} mm，距有效内沿 ({spec.inner_radius_mm:.1f} mm) 余量不足 "
                f"({radial_margin:.1f} mm)"
            )
            if relaxed:
                sort_policy.add_note(warnings, msg + "，继续释放")
            else:
                raise ValueError(msg + "，禁止松爪。")
        if release_z is not None and cfg is not None:
            grasp_z = stone.get("grasp_z_mm", cfg["pick_z"])
            vert = r1_tray.vertical_release_check(
                release_z, cfg["pick_z"], grasp_z, spec, table["uncertainty_mm"], _MARGIN
            )
            if not vert["rim_ok"]:
                msg = f"{spec.id} 号盘 · 预计玉石底面距盘沿余量偏小 ({vert['rim_clearance_mm']:.1f} mm)"
                if relaxed:
                    sort_policy.add_note(warnings, msg + "，由 3D 盘壁防碰保底并继续释放")
                else:
                    raise ValueError(
                        f"{spec.id} 号盘 · 预计玉石底面距盘沿余量不足 ({vert['rim_clearance_mm']:.1f} mm)，禁止松爪。"
                    )
            if not vert["drop_ok"]:
                msg = (
                    f"{spec.id} 号盘 · 预计最大落差 {vert['max_drop_mm']:.1f} mm 超过允许落差 "
                    f"{spec.max_drop_mm:.1f} mm"
                )
                if relaxed:
                    sort_policy.add_note(warnings, msg + "，继续释放")
                else:
                    raise ValueError(msg + "，禁止松爪。")
        return
    inner = DROP_RADIUS_MM if fixed else min(_radius(tray["radius_mm"]), table["inner_radius_mm"])
    dx = math.dist([x, y], _vector(tray["xy"], 2, "盘心"))
    if max(dx, reserve) + radius + _MARGIN + table["uncertainty_mm"] >= inner:
        if relaxed:
            sort_policy.add_note(warnings, "落点径向余量偏小，继续释放")
        else:
            raise ValueError("B 点释放余量不足。" if fixed else "带载预计落点与盘沿之间的余量不足。")


def stationary_stone_height(table: dict) -> float:
    """Cover R1 survey error for every stationary stone, including while unfolding."""
    return table["stone_height_mm"] + (table["uncertainty_mm"] if is_printed(table) else 0)


def scene_geometry(
    table: dict,
    scene: dict,
    *,
    use_outlines: bool = False,
    relaxed: bool = False,
    warnings: list[str] | None = None,
) -> tuple:
    """Resolve stationary obstacles, preserving hashable geometry for reuse across plans."""
    relaxed = relaxed or sort_policy.table_collision_only(table)
    stone, tray = scene["stone"], destination(scene)
    if stone.get("unverified") or stone.get("obstacle") or stone.get("color") == "obstacle":
        raise ValueError("障碍物或未核实轮廓不能作为抓取目标。")
    if bool(table.get("fixed_drop")) != (tray.get("kind") == "fixed"):
        raise ValueError("落点类型与当前任务不一致。")
    sr = _payload_radius(table, stone)
    tray_specs = (
        {spec.id: spec for spec in r1_tray.resolve_trays(table, require_confirmed=True)}
        if r1_tray.enabled(table)
        else {}
    )
    if tray_specs:
        target_spec = r1_tray.resolve_tray(table, xy=tray["xy"], require_confirmed=True)
        tr = target_spec.outer_radius_mm
    else:
        tr = (
            DROP_RADIUS_MM
            if table.get("fixed_drop")
            else max(_radius(tray["outer_radius_mm"]), table["tray_radius_mm"])
        )
    source = stone.get("source_xy", stone["xy"])
    center = stone.get("observed_xy")
    if is_printed(table) and center is not None:
        # Do not let a replan reset the wrist or encoder budget. After trial
        # lift, source stays at the actual pickup rather than following TCP.
        reference = _vector(center, 2, "观测中心")
        offset = _vector(stone.get("pick_offset_mm", [0, 0]), 2, "抓点偏移")
        command = _vector(stone.get("grasp_command_xy", source), 2, "抓取指令")
        if math.hypot(*offset) > 3 or math.dist(command, np.add(reference, offset)) > 30:
            if relaxed:
                sort_policy.add_note(warnings, "抓点偏移或夹爪纠偏幅度偏大，继续执行")
            else:
                raise ValueError("抓点偏移或夹爪视觉纠偏超限，请重新定位。")
        if math.dist(_vector(source, 2, "实际抓取点"), command) > R1_ALIGN_MM:
            if relaxed:
                sort_policy.add_note(warnings, "实测抓取点存在横向偏差，继续执行")
            else:
                raise ValueError("实测抓取点横向偏差超限，请重新定位。")
    validate_targets(table, source, tray["xy"], sr, tr, observed_xy=center, relaxed=relaxed, warnings=warnings)
    release_target(tray["xy"], table, scene, relaxed=relaxed, warnings=warnings)
    if len(scene["items"]) > 32:
        if relaxed:
            sort_policy.add_note(warnings, f"画面检测到 {len(scene['items'])} 个轮廓，继续执行")
        else:
            raise ValueError("画面物体过多，请整理桌面。")
    if relaxed:
        # Collision-only mode keeps all rigid physical structures in TableWorld
        # (arm links, wrist camera, desk, board, mount, surveyed table['obstacles'],
        # all 3 physical R1 trays, AND explicitly tagged rigid obstacles), while
        # ordinary desktop neighbour stones, occupied tray stones and glare blobs
        # emit non-blocking warnings instead of triggering MuJoCo halts.
        if any(slot.get("state") != "empty" for slot in scene.get("occupied_slots", [])):
            sort_policy.add_note(warnings, "检测到其他盘位可能已有玉石，仅作警报提示")
        rigid_extras = []
        for item in scene["items"]:
            if item is stone or item is tray:
                continue
            explicit = bool(item.get("obstacle") or item.get("color") == "obstacle")
            if explicit:
                xy = item["xy"]
                radius = max(_radius(item["radius_mm"]), table["stone_radius_mm"])
                # A labelled obstacle has no tray identity. Even a contour centred
                # in the hollow bowl can protrude beyond the rim or above it.
                height = float(item.get("height_mm") or 1000.0)
                obstacle = _obstacle_hull(table, item)
                if obstacle is not None:
                    _check_obstacle_bounds(table, obstacle, height)
                    rigid_extras.append((*xy, radius, height, tuple(map(tuple, obstacle.tolist()))))
                else:
                    check_footprint(xy, radius, table, "明确障碍物")
                    rigid_extras.append((*xy, radius, height))
                continue
            if item.get("kind") == "stone" and item.get("xy") is not None:
                dist = math.dist(stone["xy"], item["xy"]) - float(item.get("radius_mm", 0.0)) - sr
                if dist <= _MARGIN + 15.0:
                    sort_policy.add_note(warnings, "邻近玉石间距较近，已跳过夹指余量拦截并继续抓取")
        return sr, tr, tuple(rigid_extras)
    extras = []
    competition = bool(table.get("destinations"))
    stone_height = stationary_stone_height(table)
    # Observed stones already placed during the round may be outside the
    # current camera crop. Keep them in the collision model on every replan.
    for slot in scene.get("occupied_slots", []):
        if slot["state"] == "empty" or math.dist(slot["xy"], tray["xy"]) <= _EDGE_EPS:
            continue
        slot_spec = tray_specs.get(slot.get("id"))
        if is_printed(table) and slot["state"] == "unknown":
            xy = _vector(slot["xy"], 2, "未核实落点")
            radius = slot_spec.outer_radius_mm if slot_spec is not None else DROP_RADIUS_MM
        else:
            xy = _vector(slot.get("observed_xy") or slot["xy"], 2, "已占用落点")
            fallback_r = slot_spec.inner_radius_mm if slot_spec is not None else DROP_RADIUS_MM
            radius = max(_radius(slot.get("radius_mm") or fallback_r), table["stone_radius_mm"])
        extras.append((*xy, radius, stone_height))
    identified = set()
    peers = [(stone["xy"], sr), (tray["xy"], tr)]
    for item in scene["items"]:
        kind = item["kind"]
        if kind not in {"stone", "tray"}:
            raise ValueError("存在未确认的桌面物体。")
        is_tray = kind == "tray"
        target = tray if is_tray else stone
        explicit = item.get("obstacle") or item.get("color") == "obstacle"
        if not explicit and not item.get("unverified") and (
            item is target
            or (not competition and item.get("color") is not None and item["color"] == target.get("color"))
            or (
                item.get("color") == target.get("color")
                and item.get("uv") is not None and item["uv"] == target.get("uv")
            )
        ):
            # A wrist correction can replace one selected record, never
            # silently discard another same-colour obstacle.
            if kind in identified:
                raise ValueError("画面存在多个同色目标，请复核桌面物体。")
            identified.add(kind)
            continue
        radius = _radius(item["outer_radius_mm"] if is_tray else item["radius_mm"])
        radius = max(radius, table["tray_radius_mm"] if is_tray else table["stone_radius_mm"])
        xy = item["xy"]
        # One overhead mask supplies a footprint, not a height measurement.
        # A labelled obstacle spans the entire arm workspace, including transport.
        height = 1000.0 if explicit else (table["rim_height_mm"] if is_tray else stone_height)
        obstacle = _obstacle_hull(table, item)
        if obstacle is not None:
            _check_obstacle_bounds(table, obstacle, height)
            outline = obstacle
        else:
            check_footprint(xy, radius, table, "邻近物体")
            outline = _outline_hull(table, item) if use_outlines else None
        # Two neighbours may be touching each other without blocking this target.
        for index, (center, r) in enumerate(peers[:2] if competition else peers):
            if obstacle is not None:
                required = r + _MARGIN + table["uncertainty_mm"]
                centers = [center]
                if index == 0 and stone.get("observed_xy") is not None:
                    centers.append(stone["observed_xy"])
                if any(cv2.pointPolygonTest(obstacle, tuple(p), True) >= -required for p in centers):
                    raise ValueError("障碍物与抓取点或落点间距不足。")
                continue
            gap = math.dist(center, xy) - radius - r
            if index == 0 and outline is not None and gap <= _MARGIN + 2 * table["uncertainty_mm"]:
                if not can_check_pair(table, stone, item):
                    raise ValueError("桌面物体间距不足。")
            elif gap <= _MARGIN:
                raise ValueError("桌面物体间距不足。")
        peers.append((xy, radius))
        if outline is None:
            extras.append((*xy, radius, height))
        else:
            polygon = tuple(map(tuple, outline.tolist()))
            extras.append((*xy, radius, height, polygon))
    return sr, tr, tuple(extras)


class TableWorld(physics.CollisionWorld):
    """Immutable MuJoCo model with per-query tray placement and selectable payload pairs."""

    def __init__(
        self, cal: dict, cfg: dict, shape: tuple, reserve: float, *,
        grasp_z: float | None = None, unfolding: bool = False, returning: bool = False,
        pick_exit: bool = False, manual_return: bool = False,
    ):
        """Keep the standard robot geometry and add board, payload, stand and item pairs."""
        super().__init__(cal)
        stone_radius, tray_radius, extras = shape
        self.shape = shape
        self.grasp_z = cfg["pick_z"] if grasp_z is None else grasp_z
        table = cfg["table"]
        if pick_exit and not (returning and is_printed(table) and sort_policy.collision_only(cfg)):
            raise ValueError("仅 R1、R2 空爪返程可规划取料区垂直退出。")
        physical_only = returning and manual_return
        physical_trays = r1_tray.resolve_trays(table, require_confirmed=not physical_only) if r1_tray.enabled(table) else ()
        self.tray_key = r1_tray.version_key(table, require_confirmed=not physical_only) if physical_trays else ()
        uncertainty = table["uncertainty_mm"]
        cut = table.get("corner")
        root = physics.mounted_robot(cutout=cut is not None)
        world = root.find("worldbody")

        def box(name: str, bounds: list[float]) -> None:
            lo, hi = np.asarray(bounds, float).reshape(2, 3)
            center = ((lo + hi) / 2 + [BASE_RIGHT_MID_X_MM, 0, 0]) / 1000
            ET.SubElement(
                world,
                "geom",
                name=name,
                type="box",
                pos=physics.vec(center),
                size=physics.vec((hi - lo) / 2000),
            )

        x0, y0, x1, y1 = table["board_bounds"]
        surface = cut["surface_z_mm"] if cut else 0.0
        # The U adds a real left wing to the two rectangular L sections.
        # The board and mount stand on the same desk.
        panels = ("底板右侧", "底板左下侧")
        desk = -MOUNT_THICKNESS_MM if cut else 0.0
        # The board edge and cutout constrain where objects can be placed.
        # Only actual solids participate in sweeps. Legacy unfold dimensions
        # are compatible input, not evidence of a physical wall or ceiling.
        if cut:
            right, bottom = _notch_tip(table)
            # At the bare desktop height MuJoCo still needs a positive volume.
            # Extend downwards into the desk without raising the contact surface.
            underside = min(desk, surface - 0.01)
            box(panels[0], [right, y0, underside, x1, y1, surface])
            box(panels[1], [x0, y0, underside, right, bottom, surface])
            if is_printed(table):
                # Keep both R2.5 recesses conservatively filled for motion clearance;
                # _cut_gap excludes them exactly when checking board support.
                panels += ("底板左定位翼",)
                box(panels[2], [x0, bottom, underside, x0 + R1_WING_MM, y1, surface])
        for i, bounds in enumerate(table["obstacles"]):
            box(f"固定障碍物 {i + 1}", bounds)
        if physical_trays:
            # Always model all numbered physical trays (base floor S..S+F and hollow 16-segment
            # curved/tapered rim wall S+F..S+H) across every phase including empty-arm return.
            asset = root.find("asset")
            for spec in physical_trays:
                tx = (spec.xy[0] + BASE_RIGHT_MID_X_MM) / 1000.0
                ty = spec.xy[1] / 1000.0
                floor_h = max(float(spec.floor_height_mm or 0.0), 0.5)
                ET.SubElement(
                    world,
                    "geom",
                    name=f"实体盘 {spec.id} 盘底",
                    type="cylinder",
                    size=physics.vec([(spec.outer_radius_mm + uncertainty) / 1000.0, floor_h / 2000.0]),
                    pos=physics.vec([tx, ty, (surface + floor_h / 2.0) / 1000.0]),
                )
                for seg_idx, verts in enumerate(r1_tray.bowl_wall_segments(spec, uncertainty)):
                    mesh_name = f"tray_{spec.id}_wall_{seg_idx}"
                    ET.SubElement(asset, "mesh", name=mesh_name, vertex=physics.vec(verts.ravel() / 1000.0))
                    ET.SubElement(
                        world,
                        "geom",
                        name=f"实体盘 {spec.id} 盘壁 {seg_idx + 1}",
                        type="mesh",
                        mesh=mesh_name,
                        pos=physics.vec([tx, ty, surface / 1000.0]),
                    )
        if returning and not physical_only:
            # Reserve both areas even for a withdrawal. Only the two finger pairs
            # below can be excluded from the stock volume during the vertical leg.
            def reserve_area(name: str, rect: list, radius: float, height: float) -> None:
                x0, y0, x1, y1 = rect
                pad = radius + uncertainty
                box(name, [x0 - pad, y0 - pad, surface, x1 + pad, y1 + pad, surface + height + uncertainty])

            height = table["stone_height_mm"]
            reserve_area("取料区", table["pick_bounds"], stone_radius, height)
            if physical_trays:
                for spec in physical_trays:
                    h = height + uncertainty
                    base_z = surface + float(spec.floor_height_mm or 0.0)
                    ET.SubElement(
                        world, "geom", name=f"落点 {spec.id}", type="cylinder",
                        size=physics.vec([(spec.inner_radius_mm + uncertainty) / 1000.0, h / 2000.0]),
                        pos=physics.vec([
                            (spec.xy[0] + BASE_RIGHT_MID_X_MM) / 1000.0,
                            spec.xy[1] / 1000.0,
                            (base_z + h / 2.0) / 1000.0,
                        ]),
                    )
            elif table.get("fixed_drop"):
                for slot in table.get("destinations") or [table["fixed_drop"]]:
                    x, y = slot["xy"]
                    h = height + uncertainty
                    ET.SubElement(
                        world, "geom", name=f"落点 {slot.get('id', 'B')}", type="cylinder",
                        size=physics.vec([(DROP_RADIUS_MM + uncertainty) / 1000, h / 2000]),
                        pos=physics.vec([(x + BASE_RIGHT_MID_X_MM) / 1000, y / 1000, (surface + h / 2) / 1000]),
                    )
            else:
                reserve_area("放置区", table["place_bounds"], tray_radius, height + table["rim_height_mm"])
        for i, (x, y, radius, height, *outline) in enumerate(extras):
            base_z = surface
            if physical_trays:
                for spec in physical_trays:
                    if math.hypot(x - spec.xy[0], y - spec.xy[1]) <= spec.outer_radius_mm + 1.0:
                        base_z = surface + float(spec.floor_height_mm or 0.0)
                        break
            position = physics.vec([(x + BASE_RIGHT_MID_X_MM) / 1000, y / 1000, (base_z + height / 2) / 1000])
            if outline:
                # Mesh assets carry local coordinates. MuJoCo takes the convex
                # hull of both rings, including every extreme along the sides.
                key = f"neighbor_{i}"
                polygon = np.asarray(outline[0]) - [x, y]
                vertices = np.vstack([np.column_stack((polygon, np.full(len(polygon), z)))
                                      for z in (-height / 2, height / 2)])
                ET.SubElement(root.find("asset"), "mesh", name=key, vertex=physics.vec(vertices.ravel() / 1000))
                ET.SubElement(world, "geom", name=f"邻近物体 {i + 1}", type="mesh", mesh=key, pos=position)
                continue
            ET.SubElement(
                world,
                "geom",
                name=f"邻近物体 {i + 1}",
                type="cylinder",
                size=physics.vec([(radius + uncertainty) / 1000, height / 2000]),
                pos=position,
            )
        # The full plate is the forbidden volume up to the surveyed rim height.
        # Use a mocap body to share compiled geometry across goal positions without model mutation.
        if not returning and not table.get("fixed_drop"):
            body = ET.SubElement(world, "body", name="放置盘", mocap="true")
            half = table["rim_height_mm"] / 2000
            ET.SubElement(
                body,
                "geom",
                name="放置盘",
                type="cylinder",
                size=physics.vec([(tray_radius + uncertainty) / 1000, half]),
                pos=physics.vec([0, 0, half + surface / 1000]),
            )

        # At pick_z the bottom of the object rests on the table. Its centre need not
        # coincide with the TCP. The cylinder extends along the downward link5 X axis.
        carrier = world.find(".//body[@name='link5']")
        height = table["stone_height_mm"]
        # Bound both calibrated and measured attachment heights. A raised panel
        # changes the distance to the support plane, not the stone's height.
        mid_z = (self.grasp_z + cfg["pick_z"]) / 2
        half_height = (height + abs(self.grasp_z - cfg["pick_z"])) / 2
        offset = np.array(tool_offset(table)) + [(mid_z - surface - height / 2) / 1000, 0, 0]
        ET.SubElement(
            carrier,
            "geom",
            name="夹持物",
            type="cylinder",
            pos=physics.vec(offset),
            zaxis="1 0 0",
            size=physics.vec(
                [(stone_radius + uncertainty + reserve) / 1000, (half_height + uncertainty) / 1000]
            ),
        )
        model = physics.compile_model(ET.tostring(root, encoding="unicode"))
        old = self.model
        ids = np.array([model.geom(old.geom(i).name).id for i in range(old.ngeom)])
        payload = model.geom("夹持物").id
        added = np.setdiff1d(np.arange(model.ngeom), [*ids, payload])
        arm = ids[old.geom_bodyid != 0]
        self.model = model
        self.data = physics.mj.MjData(model)
        self.names = [
            model.body(int(body)).name if body else model.geom(i).name
            for i, body in enumerate(model.geom_bodyid)
        ]
        self.names[payload] = "夹持物"
        # The fixed base seats against the board. Every other pair
        # remains active, including the arm, its camera and the held stone.
        pairs = np.asarray([
            (i, j) for i in added for j in arm
            if not (cut and self.names[j] == "base_link" and self.names[i] in panels)
            # Only the two fingers may withdraw from the virtual stock volume.
            # Keep every physical pair, including the board directly underneath.
            and not (pick_exit and self.names[i] == "取料区"
                     and self.names[j] in {"left_jaw_link", "right_jaw_link"})
        ], dtype=int).reshape(-1, 2)
        a = np.r_[ids[self.a], pairs[:, 0]]
        b = np.r_[ids[self.b], pairs[:, 1]]
        supports = [model.geom("table").id]
        if cut:
            supports.extend(model.geom(name).id for name in panels)
        avoid = [
            model.geom("固定座").id,
            *(i for i in added if i not in supports),
            *(
                i
                for i in arm
                if self.names[i] in {"base_link", "link1", "link2", "link3", "link4", "camera_link"}
            ),
        ]
        self._pairs = [(a, b)]
        for extra in ([], supports):
            against = np.array(avoid + extra, dtype=int)
            self._pairs.append((np.r_[a, against], np.r_[b, np.full_like(against, payload)]))
        self._mode = -1
        self.release_tray: int | None = None
        self.carry(False)

    @property
    def lifting(self) -> bool:
        """Whether only the initial payload/support contact is exempt."""
        return self._mode == 1

    def carry(self, loaded: bool, lifting: bool = False, *, release_tray: int | None = None) -> None:
        """Select the payload and the local contact pairs for a numbered plastic tray."""
        mode = (1 if lifting else 2) if loaded else 0
        if (self._mode, self.release_tray) != (mode, release_tray):
            self.a, self.b = self._pairs[mode]
            if release_tray is not None:
                # While opening, only the virtual payload can touch the rim. Once
                # detached, only the withdrawing fingers may brush that same rim.
                rim = f"实体盘 {release_tray} 盘壁 "
                allowed = {"夹持物"} if loaded else {"left_jaw_link", "right_jaw_link"}
                keep = np.array([
                    not (self.names[i].startswith(rim) and self.names[j] in allowed)
                    for i, j in zip(self.a, self.b, strict=True)
                ])
                self.a, self.b = self.a[keep], self.b[keep]
            bodies = self.model.geom_bodyid
            fixed = (bodies == 0) | (self.model.body_mocapid[bodies] >= 0)
            mask = fixed[self.a] | fixed[self.b]
            self.env_a, self.env_b = self.a[mask], self.b[mask]
            # Relaxed clearance exempts ONLY arm-to-arm URDF self-pairs while keeping
            # BOTH all external rigid solids AND held payload ('夹持物') vs active arm links!
            arm_self = {
                "base_link", "link1", "link2", "link3", "link4", "link5",
                "camera_link", "gripper_link", "gripper_base_link", "left_jaw_link", "right_jaw_link",
            }
            relaxed_mask = np.array(
                [not (self.names[i] in arm_self and self.names[j] in arm_self) for i, j in zip(self.a, self.b, strict=True)],
                dtype=bool,
            )
            self.relaxed_a, self.relaxed_b = self.a[relaxed_mask], self.b[relaxed_mask]
            self._mode = mode
            self.release_tray = release_tray
            self.cache.clear()

    def place_tray(self, xy: list) -> None:
        """Move the measured tray independently of solved TCP positions."""
        self.data.mocap_pos[0] = [(xy[0] + BASE_RIGHT_MID_X_MM) / 1000, xy[1] / 1000, 0]
        self.cache.clear()
