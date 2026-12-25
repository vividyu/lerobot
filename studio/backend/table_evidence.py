"""Independent wrist and overhead observations for the open-table sorting cycle."""

from __future__ import annotations

import math

import cv2
import numpy as np

from . import color_vision as vision


def project_tool(tcp: list, board: dict, table: dict, plane: float) -> tuple[np.ndarray, float]:
    """Intersect the line of sight through the tool tip with a surveyed visual plane."""
    camera = np.asarray(board["camera_mm"], dtype=float)
    tip_z = tcp[2] - (table.get("corner") or {}).get("surface_z_mm", 0)
    if not np.isfinite([*tcp, *camera]).all() or camera[2] <= max(tip_z, plane):
        raise ValueError("全景相机与夹爪高度不匹配，无法核对遮挡。")
    scale = (camera[2] - plane) / (camera[2] - tip_z)
    return camera[:2] + scale * (tcp[:2] - camera[:2]), float(scale)


def check_pick_view(
    scene: dict, original: dict, tcp: list, board: dict, table: dict, *, lifted: bool
) -> None:
    """Defer only a local obstruction at the tool. Wrist evidence is mandatory in both phases."""
    projected, scale = project_tool(tcp, board, table, table["stone_height_mm"])
    same = [
        obj for obj in scene["items"]
        if obj["kind"] == "stone" and obj["color"] == original["color"]
        and (not table.get("destinations") or obj.get("selected"))
    ]
    # An invalid, edge-clipped or ambiguous contour is not a missing observation.
    if scene["stone"] is None and (same or not scene.get("stone_missing")):
        raise ValueError(scene["reason"] or "取料区目标不唯一。")
    if lifted:
        # A held stone can still project into the pick zone until the arm leaves it.
        # Limit the exemption to the measured tip, never to the entire search area.
        if same:
            radius = max(table["stone_radius_mm"], original["radius_mm"])
            allowance = scale * (radius + table["uncertainty_mm"]) + table["board_tol_mm"]
            obj = same[0]
            if (
                math.dist(obj["xy"], projected) > allowance
                or obj["outer_radius_mm"] > scale * radius + 2 * table["board_tol_mm"]
            ):
                raise ValueError("提起后取料区出现与夹持位置不符的同色原石，已停止。")
    elif not same and math.dist(original["xy"], projected) > scale * 35:
        raise ValueError("预抓时玉石消失，位置不在夹爪投影附近，请重新识别。")


def require_empty_jaws(frame: np.ndarray, cfg: dict, color: str) -> None:
    """Reject any substantial residual colour, including partial or clipped objects."""
    x, y, w, h = map(int, cfg["wrist"]["hold_box"])
    crop = frame[y : y + h, x : x + w]
    pixels, _ = vision.wrist_mask(frame, color, cfg)
    mask = pixels[y : y + h, x : x + w]
    if np.count_nonzero(mask) >= max(8, 0.005 * w * h):
        raise ValueError("夹持区仍有目标颜色，可能粘爪或视线受阻。")
    # A dark cover or blown-out patch is not evidence of empty fingers.
    levels = np.max(crop, axis=2)
    if np.mean((levels < 24) | (levels > 250)) > 0.12:
        raise ValueError("夹持区域过暗或过曝，无法确认脱爪。")


def require_clear_view(tcp: list, board: dict, table: dict, tray: dict) -> None:
    """Check actual withdrawal and its perspective projection, not just the commanded pose."""
    fixed = table.get("fixed_drop")
    center, scale = project_tool(tcp, board, table, table["stone_height_mm" if fixed else "rim_height_mm"])
    footprint = vision.DROP_RADIUS_MM if fixed else max(table["tray_radius_mm"], tray["outer_radius_mm"])
    radius = footprint + table["uncertainty_mm"]
    # Reserve 35 mm about the tip for the open fingers in addition to the full tray.
    if math.dist(tcp[:2], tray["xy"]) <= radius + 35 or math.dist(center, tray["xy"]) <= radius + scale * 35:
        raise ValueError("夹爪投影尚未离开 B 点。" if fixed else "夹爪投影尚未离开盘面，无法确认落盘。")


def landed_center(before, after, tray, stone, table, board) -> np.ndarray:
    """Require one new same-colour silhouette contained in the measured interior."""
    x, y, w, h = tray["box"]
    scale = board.get("preview", {}).get("scale", 0.8)
    yy, xx = np.ogrid[y : y + h, x : x + w]
    pixels = np.hypot(xx - tray["uv"][0], yy - tray["uv"][1])
    inside = pixels < scale * min(tray["radius_mm"], table["inner_radius_mm"])
    a = before[y : y + h, x : x + w]
    b = after[y : y + h, x : x + w]
    changed = np.max(cv2.absdiff(a, b), axis=2) > 28
    color = vision.target_pixels(after, stone["color"])[y : y + h, x : x + w]
    mask = np.uint8(inside & changed & color)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    radius = scale * max(stone["radius_mm"], table["stone_radius_mm"])
    usable = scale * (min(tray["radius_mm"], table["inner_radius_mm"]) - table["uncertainty_mm"])
    hits = [i for i, s in enumerate(stats[1:], 1) if s[-1] >= max(9, 0.15 * radius**2)]
    if len(hits) != 1:
        raise ValueError("盘内未发现唯一新增的同色玉石。")
    idx = hits[0]
    center = centers[idx] + [x, y]
    if math.dist(center, tray["uv"]) + radius >= usable or np.max(pixels[labels == idx]) >= usable:
        raise ValueError("玉石轮廓靠近盘沿，无法排除压边。")
    return center / scale
