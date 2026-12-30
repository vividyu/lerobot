"""Independent wrist and overhead observations for the open-table sorting cycle."""

from __future__ import annotations

import math

import cv2
import numpy as np

from . import color_vision as vision, r1_tray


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
) -> bool:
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
        return False
    if not same:
        if math.dist(original["xy"], projected) > scale * 35:
            raise ValueError("预抓时玉石消失，位置不在夹爪投影附近，请重新识别。")
        return True
    return False


def require_empty_jaws(
    frame: np.ndarray,
    cfg: dict,
    color: str,
    *,
    raw_frame: np.ndarray | None = None,
    segmenter: object | None = None,
) -> None:
    """Reject any substantial residual colour or YOLO detection inside the holding region."""
    x, y, w, h = map(int, cfg["wrist"]["hold_box"])
    crop = frame[y : y + h, x : x + w]
    if segmenter is not None:
        from . import seg_wrist

        if seg_wrist.active_model(segmenter) != "opencv":
            rep = seg_wrist.inspect_wrist_yolo(
                raw_frame, frame, color, np.asarray(cfg["wrist"]["hold_box"], float), cfg, segmenter,
            )
            if rep is not None and np.count_nonzero(rep["masks"]["merged"][y : y + h, x : x + w]) >= max(8, 0.005 * w * h):
                raise ValueError("夹持区仍检测到目标，可能粘爪或视线受阻。")
    pixels, _ = vision.wrist_mask(frame, color, cfg)
    mask = pixels[y : y + h, x : x + w]
    if np.count_nonzero(mask) >= max(8, 0.005 * w * h):
        raise ValueError("夹持区仍有目标颜色，可能粘爪或视线受阻。")
    # A dark cover or blown-out patch is not evidence of empty fingers.
    levels = np.max(crop, axis=2)
    if np.mean((levels < 24) | (levels > 250)) > 0.12:
        raise ValueError("夹持区域过暗或过曝，无法确认脱爪。")


def wrist_landing(
    frame: np.ndarray,
    cfg: dict,
    stone: dict,
    tcp: list,
    yaw_deg: float,
    *,
    raw_frame: np.ndarray | None = None,
    segmenter: object | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Use a positive wrist sighting at the pickup calibration standoff above the resting surface."""
    table = cfg["table"]
    tray = r1_tray.resolve_tray(table, require_confirmed=True) if r1_tray.enabled(table) else None
    expected_z = r1_tray.wrist_survey_z(cfg, tray)
    if not np.isfinite(tcp).all() or abs(tcp[2] - expected_z) > cfg["hover_mm"] / 4:
        raise ValueError(
            f"{tray.id} 号盘 · 夹爪不在近照标定高度 ({expected_z:.1f} mm) 范围内，无法换算落盘坐标。"
            if tray is not None
            else "夹爪不在近照标定范围，无法换算 B 点坐标。"
        )
    origin, matrix = vision.wrist_plane(cfg, yaw_deg)
    uv, contour = vision.wrist_object(
        frame, stone["color"], cfg=cfg, delivery=True, raw_frame=raw_frame, segmenter=segmenter,
    )
    xy = np.asarray(tcp[:2]) + matrix @ (uv - origin)
    edges = (contour[:, 0, :] - uv) @ matrix.T
    radius = float(np.linalg.norm(edges, axis=1).max())
    # Do not certify a small patch between the pads as the entire released stone.
    if not 0.55 * stone["radius_mm"] <= radius <= 1.5 * stone["radius_mm"]:
        raise ValueError("B 点近照与玉石尺寸不符，可能粘爪或遮挡。")
    if tray is not None:
        error, margin = r1_tray.post_release_radial_margin(
            xy.tolist(), tray, stone["radius_mm"], radius, table["uncertainty_mm"]
        )
        if margin <= 1e-9:
            raise ValueError(
                f"{tray.id} 号盘 · 玉石偏离盘心 {error:.1f} mm，超出有效内半径 {tray.inner_radius_mm:.1f} mm"
                f"（余量 {margin:.1f} mm），可能压沿或落偏。"
            )
        return xy, contour
    target = table["fixed_drop"]["xy"]
    error = math.dist(xy, target)
    if error + max(stone["radius_mm"], radius) + table["uncertainty_mm"] >= vision.DROP_RADIUS_MM:
        raise ValueError(f"玉石偏离 B 点 {error:.1f} mm，超出落点范围。")
    return xy, contour


def wrist_detached(
    frame: np.ndarray,
    cfg: dict,
    color: str,
    near_contour: np.ndarray,
    *,
    raw_frame: np.ndarray | None = None,
    segmenter: object | None = None,
) -> np.ndarray:
    """A released stone recedes during vertical withdrawal. A stuck one travels with the camera."""
    uv, contour = vision.wrist_object(
        frame, color, cfg=cfg, delivery=True, raw_frame=raw_frame, segmenter=segmenter,
    )
    # Compare in the image only. The hover calibration does not apply at transit height.
    if cv2.pointPolygonTest(near_contour, tuple(map(float, uv)), False) < 0:
        raise ValueError("抬高后同色目标已偏离近照轮廓，无法确认是同一块玉石。")
    if cv2.contourArea(contour) >= 0.90 * cv2.contourArea(near_contour):
        raise ValueError("抬高后玉石轮廓未缩小，可能粘爪。")
    return contour


def require_clear_view(tcp: list, board: dict, table: dict, tray: dict) -> None:
    """Check actual withdrawal and its perspective projection, not just the commanded pose."""
    center, scale = project_tool(tcp, board, table, table["rim_height_mm"])
    footprint = max(table["tray_radius_mm"], tray["outer_radius_mm"])
    radius = footprint + table["uncertainty_mm"]
    # Reserve 35 mm about the tip for the open fingers in addition to the full tray.
    if math.dist(tcp[:2], tray["xy"]) <= radius + 35 or math.dist(center, tray["xy"]) <= radius + scale * 35:
        raise ValueError("夹爪投影尚未离开盘面，无法确认落盘。")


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
