"""Two independent wrist scales, one for travel and one for the final release.

The global witness is opt-in. Never switch views implicitly on an occluded grasp.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from . import color_vision as vision


def _stone(mask: np.ndarray, cfg: dict) -> np.ndarray:
    x, y, w, h = map(int, cfg["wrist"]["hold_box"])
    crop = mask[y : y + h, x : x + w]
    contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates = [c for c in contours if cv2.contourArea(c) >= max(80, 0.025 * w * h)]
    if len(candidates) != 1:
        raise ValueError("夹持区域看不清唯一原石，禁止松爪。")
    c = candidates[0]
    i, j, u, v = cv2.boundingRect(c)
    if min(i, j, w - i - u, h - j - v) < 2 or not vision._compact(c):
        raise ValueError("夹持物偏移、越界或被遮挡，请复核。")
    centroid = vision._centroid(c)
    if not crop[round(centroid[1]), round(centroid[0])]:
        raise ValueError("夹持物中心不可见。")
    return np.array(centroid) + [x, y]


def _ring(
    mask: np.ndarray, stone: np.ndarray, scale: np.ndarray, expected: float, usable: float
) -> np.ndarray:
    contours, tree = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    rings = []
    for i, c in enumerate(contours):
        if tree[0, i, 3] != -1 or len(c) < 20:
            continue
        j = tree[0, i, 2]
        if j < 0:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if min(x, y, 640 - x - w, 480 - y - h) < 2:
            continue
        if not vision._compact(c):
            continue
        outer = vision._centroid(c)
        while j >= 0:
            inner = contours[j]
            if (
                cv2.contourArea(inner) > 0.32 * cv2.contourArea(c)
                and vision._compact(inner)
                and cv2.pointPolygonTest(inner, tuple(stone), False) > 0
            ):
                center = vision._centroid(inner)
                rim = np.linalg.norm((c[:, 0, :] - outer) @ scale.T, axis=1)
                inner_rim = np.linalg.norm((inner[:, 0, :] - center) @ scale.T, axis=1)
                if (
                    abs(np.median(inner_rim) - usable) <= max(2, usable * 0.10)
                    and abs(np.median(rim) - expected) <= max(3, expected * 0.14)
                    and np.linalg.norm(scale @ (np.asarray(outer) - center)) <= 2
                ):
                    rings.append(center)
            j = tree[0, j, 0]
    if len(rings) != 1:
        raise ValueError("夹爪相机未看清完整同色盘沿，请复核带载视角或标定。")
    return np.asarray(rings[0])


def _witness(raw, board, table, mode):
    spec = table["release"]["external"]
    cam = table["camera"]
    k = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]], dtype=float)
    r = cv2.Rodrigues(np.asarray(board["rvec"], dtype=float))[0]
    t = np.asarray(board["tvec"])
    ar = cv2.aruco
    corners, ids, _ = ar.ArucoDetector(ar.getPredefinedDictionary(ar.DICT_4X4_50)).detectMarkers(raw)

    def at(key, z):
        matches = (
            []
            if ids is None
            else [c for c, i in zip(corners, ids.flatten(), strict=True) if i == spec[key + "_id"]]
        )
        if len(matches) != 1:
            raise ValueError("全景夹爪或盘子标记缺失、重复，已禁止松爪。")
        norm = cv2.undistortPoints(matches[0], k, np.array(cam["dist"], float))
        pts = cv2.perspectiveTransform(
            norm, np.linalg.inv(np.column_stack([r[:, :2], t + r[:, 2] * z]))
        ).reshape(4, 2)
        u = pts[1] - pts[0]
        if not np.all(np.isfinite(pts)) or np.linalg.norm(u) < 2:
            raise ValueError("全景见证标记几何异常。")
        u = u / np.linalg.norm(u)
        return pts.mean(axis=0) + np.column_stack((u, [-u[1], u[0]])) @ spec[key + "_offset"]

    tool = at("tool", spec["tool_z_" + mode])
    tray = at("tray", spec["tray_z"])
    return tool, tray


def measure_release(wrist, cfg, scene, yaw, mode, *, raw=None, board=None) -> dict:
    """Measure the offset from the held stone to the plate in the same observation."""
    tab = cfg["table"]
    spec = tab["release"]
    stone, tray = scene["stone"], scene["tray"]
    mask = vision.target_pixels(wrist, stone["color"]).astype("uint8") * 255
    uv = _stone(mask, cfg)
    phase = spec[mode]
    matrix = np.asarray(phase["matrix"])
    offset = matrix @ (uv - phase["center"])
    angle = math.radians(spec["yaw_deg"] - yaw)
    a, b = math.cos(angle), math.sin(angle)
    rotation = np.array([[a, -b], [b, a]])
    if np.linalg.norm(offset) > spec["max_total_mm"] + tab["uncertainty_mm"]:
        raise ValueError("原石超出夹持中心允许偏差，请检查滑移。")
    if spec.get("external"):
        tool, destination = _witness(raw, board, tab, mode)
        if math.dist(destination, tray["xy"]) > 4:
            raise ValueError("盘标记与同色盘中心不一致，禁止松爪。")
        tool = tool + rotation @ offset
        delta = destination - tool
        uv = np.array([240, 240]) + tool * [0.8, -0.8]
        rim = np.array([240, 240]) + destination * [0.8, -0.8]
    else:
        rim = _ring(mask, uv, matrix, tab["tray_radius_mm"], tab["inner_radius_mm"])
        delta = rotation @ matrix @ (rim - uv)
    error = math.hypot(*delta)
    if not math.isfinite(error):
        raise ValueError("无法验证预计落点。")
    margin = (
        min(tray["radius_mm"], tab["inner_radius_mm"])
        - max(stone["radius_mm"], tab["stone_radius_mm"])
        - error
        - tab["uncertainty_mm"]
        - 5
    )
    return {
        "stage": "释放高度" if mode == "lower" else "带载观察",
        "error_mm": error,
        "delta": delta.tolist(),
        "stone_uv": uv.tolist(),
        "tray_uv": rim.tolist(),
        "margin_mm": margin,
        "source": "front" if spec.get("external") else "wrist",
    }
