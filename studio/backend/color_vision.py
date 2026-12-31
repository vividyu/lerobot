"""Color sorting on two surveyed planes and a fixed-height wrist view. No camera I/O."""

from __future__ import annotations

import math
from typing import Any, Literal

import cv2
import numpy as np

from . import contest_stones, r1_tray, sort_policy

# OpenCV hue occupies [0, 179]. Leave uncertain orange, cyan and violet out of the bands.
_HUE = {"red": (0, 9), "yellow": (20, 34), "green": (36, 85), "blue": (96, 133), "brown": (10, 19)}
COLORS = (*_HUE, "white")
_SHAPE = (480, 640, 3)
_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_NAMES = {"stone": "玉石", "tray": "盘子"}
# The wrist refines the pick before descent. The drop has no such correction.
PICK_CHECK_MM = 6.0
PLACE_CHECK_MM = 3.0
DROP_RADIUS_MM = 45.0
MAX_OUTLINE_POINTS = 128


def _array(data: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    values = np.asarray(data, dtype=object)
    if values.shape != shape or any(type(n) not in (int, float) for n in values.flat):
        raise ValueError(f"{name} 的数值或维度不正确")
    if any(not -10000 < v < 10000 for v in values.flat):
        raise ValueError(f"{name} 超出有效范围")
    return values.astype(np.float32)


def _in_frame(points: np.ndarray) -> bool:
    return bool(np.all(points >= 0) and np.all(points < [640, 480]))


def check_plane(data: Any, kind: Literal["pick", "place"]) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit only corners 1–4 and independently check point 5 in millimetres."""
    name, limit = ("玉石区", PICK_CHECK_MM) if kind == "pick" else ("盘子区", PLACE_CHECK_MM)
    points = _array(data, (5, 4), name)
    pixels = points[:4, :2].copy()
    world = points[:4, 2:].copy()
    if not _in_frame(pixels) or np.abs(world).max() > 1000:
        raise ValueError(f"{name} 标定坐标不在画面或机器人坐标范围内")
    for rect, check, area in ((pixels, points[4, :2], 2500), (world, points[4, 2:], 250)):
        if not cv2.isContourConvex(rect) or cv2.contourArea(rect) < area:
            raise ValueError(f"{name} 前四点必须按边界顺序围成足够大的凸四边形")
        if cv2.pointPolygonTest(rect, check.tolist(), True) < 2:
            raise ValueError(f"{name} 第五个复核点应独立选在区域内部")
    transform = cv2.getPerspectiveTransform(pixels, world)
    # Reject an internal horizon and extreme local amplification before using a fit.
    depth = pixels @ transform[2, :2] + transform[2, 2]
    if np.min(depth) * np.max(depth) <= 0:
        raise ValueError(f"{name} 标定出现奇异投影")
    jacobian = (transform[:2, :2] - world[:, :, None] * transform[2, :2]) / depth[:, None, None]
    scales = np.linalg.svd(jacobian, compute_uv=False)
    if np.min(scales) < 0.04 or np.max(scales) > 6:
        raise ValueError(f"{name} 视角或毫米比例异常，请核对标定点")
    measured = cv2.perspectiveTransform(points[None, 4:, :2], transform)[0, 0]
    error = float(np.linalg.norm(measured - points[4, 2:]))
    if not math.isfinite(error) or error > limit:
        raise ValueError(f"{name} 第五点复核误差 {error:.2f} mm，超过 {limit:g} mm")
    return pixels, transform, error


def _planes(cfg: dict) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    pick = check_plane(cfg.get("pick"), "pick")[:2]
    place = check_plane(cfg.get("place"), "place")[:2]
    if cv2.intersectConvexConvex(pick[0], place[0])[0] > 0:
        raise ValueError("玉石区与盘子区不能在画面中重叠")
    return pick, place


def _wrist(cfg: dict) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    wrist = cfg.get("wrist")
    if not isinstance(wrist, dict):
        raise ValueError("请先完成夹爪摄像头标定")
    center = _array(wrist.get("center"), (2,), "夹爪瞄准点")
    matrix = _array(wrist.get("matrix"), (2, 2), "夹爪纠偏矩阵")
    yaw = float(_array(wrist.get("yaw_deg"), (), "夹爪参考角"))
    box = _array(wrist.get("hold_box"), (4,), "夹持检测框")
    if not _in_frame(center) or abs(yaw) > 360:
        raise ValueError("夹爪瞄准点或参考角无效")
    if (
        np.any(box[:2] < 0)
        or np.any(box[2:] < 12)
        or np.any(box[:2] + box[2:] > [640, 480])
        or np.any(box != np.round(box))
        or np.prod(box[2:]) > 640 * 480 * 0.5
    ):
        raise ValueError("夹持检测框应位于画面内且不超过画面一半")
    major, minor = np.linalg.svd(matrix, compute_uv=False)
    if minor < 0.01 or major > 2 or major > 8 * minor:
        raise ValueError("夹爪纠偏矩阵不可用，请核对毫米与像素的换算")
    return center, matrix, yaw, box


def validate(cfg: dict) -> None:
    """Validate both work surfaces and the wrist's pixel-to-translation map."""
    if not isinstance(cfg, dict):
        raise ValueError("分拣标定必须是对象")
    _planes(cfg)
    _wrist(cfg)


def _check_frame(frame: np.ndarray) -> None:
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.shape != _SHAPE:
        raise ValueError("需要与标定一致的 640 × 480 彩色画面")


def _image(frame: np.ndarray, color: str) -> np.ndarray:
    _check_frame(frame)
    if color not in COLORS:
        raise ValueError("暂不支持此颜色")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


def _direct_mask(hsv: np.ndarray, color: str) -> np.ndarray:
    """Preserve measured colour evidence before opening, closing or smoothing."""
    if color == "white":
        result = cv2.inRange(hsv, (0, 0, 168), (179, 42, 255))
    elif color == "brown":
        # Warm, dark material under neutral-normalised light. Do not classify
        # bright orange, weakly coloured shadows or the red/yellow bands as brown.
        result = cv2.inRange(hsv, (10, 72, 36), (19, 255, 159))
    else:
        start, end = _HUE[color]
        result = cv2.inRange(hsv, (start, 62, 55), (end, 255, 255))
        if color == "red":
            result |= cv2.inRange(hsv, (170, 62, 55), (179, 255, 255))
    return result


def _mask(hsv: np.ndarray, color: str) -> np.ndarray:
    result = cv2.morphologyEx(_direct_mask(hsv, color), cv2.MORPH_OPEN, _KERNEL)
    return cv2.morphologyEx(result, cv2.MORPH_CLOSE, _KERNEL)


def _sharp_metrics(
    frame: np.ndarray, contour: np.ndarray, *, band: int = 1, fixed_pick: bool = False,
) -> dict[str, Any]:
    """Measure boundary colour-step strength without short-circuiting diagnostics."""
    x, y, w, h = cv2.boundingRect(contour)
    pad = band + 1
    x, y = max(x - pad, 0), max(y - pad, 0)
    crop = frame[y : y + h + 2 * pad, x : x + w + 2 * pad]
    dx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, scale=1 / 8)
    dy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, scale=1 / 8)
    i, j = contour[:, 0, 1] - y, contour[:, 0, 0] - x
    # Chroma subsampling may shift the HSV boundary by one pixel.
    kernel = _KERNEL if band == 1 else cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1,) * 2)
    slope = cv2.dilate(np.hypot(dx, dy).max(axis=2), kernel)[i, j]
    median = float(np.median(slope))
    strong_ratio = float(np.count_nonzero(slope >= 24) / max(1, slope.size))
    # Warping a small stone into the A plane softened its median edge to 16.5–17.3
    # in the overhead replay. Require clear edges on at least a quarter of the
    # perimeter so a uniformly blurred target or a single highlight cannot qualify.
    ok = median >= 18 or (fixed_pick and median >= 16 and np.count_nonzero(slope >= 24) * 4 >= slope.size)
    return {
        "edge_median": round(median, 3),
        "strong_ratio": round(strong_ratio, 4),
        "edge_band": int(band),
        "sharp_ok": bool(ok),
    }


def _sharp(frame: np.ndarray, contour: np.ndarray, *, band: int = 1, fixed_pick: bool = False) -> bool:
    """Require a visible color step on the object's own boundary, even against a textured backdrop."""
    return bool(_sharp_metrics(frame, contour, band=band, fixed_pick=fixed_pick)["sharp_ok"])


def _green_body(
    shade: np.ndarray, green: np.ndarray, saturation: np.ndarray, gray: np.ndarray, region: np.ndarray,
) -> np.ndarray | None:
    """Separate one green core from a diffuse, neutral shadow on the A plane."""
    # Preserve the pale rim and veins within two pixels of visible green. Never
    # fill a hole in the original silhouette or merge neighbouring silhouettes.
    support = cv2.morphologyEx(green & region, cv2.MORPH_CLOSE, _KERNEL, iterations=2)
    support = cv2.morphologyEx(support, cv2.MORPH_OPEN, _KERNEL)
    body = shade & cv2.dilate(support, _KERNEL, iterations=2)
    tail = (shade != 0) & (body == 0)
    if np.count_nonzero(tail) < 0.12 * cv2.countNonZero(shade):
        return None
    if cv2.connectedComponents(body)[0] != 2:
        return None
    core = body != 0
    if np.mean(green[core] != 0) < 0.65 or np.mean(saturation[core] >= 45) < 0.20:
        return None
    # A shadow fades into the board. A coloured neighbour, a flat dark patch
    # or a hard outer edge must stay in the silhouette for the usual checks.
    rim = tail & (cv2.erode(region, _KERNEL, borderValue=0) == 0)
    if not rim.any() or np.mean(saturation[tail] < 25) < 0.9 or np.mean(gray[rim] >= 95) < 0.9:
        return None
    if np.ptp(np.percentile(gray[tail], [10, 90])) < 12:
        return None
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1 / 8)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1 / 8)
    if np.percentile(cv2.magnitude(dx, dy)[tail], 90) > 16:
        return None
    return body


def _stone_masks(
    frame: np.ndarray, hsv: np.ndarray, color: str, cfg: dict | None, *, overhead: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return the stone mask and the subset reconstructed from a shadowed green core."""
    if contest_stones.enabled(cfg):
        if color in ("green", "red", "brown"):
            pigment = contest_stones.pigment(cfg, color)
            pixels = contest_stones.mask(frame, hsv, pigment, overhead=overhead)
            if overhead and pigment == "taupe" and cfg.get("_contest_history") is not None:
                contest_stones.recover_taupe(
                    frame, pixels, cfg["_contest_history"],
                    wide_left=cfg["table"].get("camera", {}).get("wide_left") is True,
                )
            return pixels, None
        if color == "white" and contest_stones.pigment(cfg, "brown") == "brown":
            # An ivory specimen is not a second white obstacle. Neutral,
            # bright foreign objects still participate in the scene check.
            return _mask(hsv, color) & ~contest_stones.mask(frame, hsv, "brown", overhead=overhead), None
    mask = _mask(hsv, color)
    if color != "green" or not cfg or (cfg.get("table") or {}).get("fixed_drop") is None:
        return mask, None

    # On the neutral-normalised board the green stone is dark, with a mix of
    # pale pixels, veins and highlights. Require green across its interior.
    # Lowering saturation globally also selects parts of the arm and shadows.
    green = cv2.inRange(hsv, (50, 25, 30), (83, 255, 255))
    # A raw camera template has no projected pick plane yet. Do not interpret
    # wrist or unregistered pixels as a rectified view of the board.
    survey = np.asarray(cfg.get("pick"), dtype=np.float32) if overhead else None
    pick = survey[:4, :2].copy() if survey is not None and survey.shape == (5, 4) else None
    corrected = None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    raw = cv2.inRange(gray, 28, 112) | mask
    silhouette = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, _KERNEL, iterations=2)
    if pick is not None:
        # A finger entering A from the edge may be only a few pixels from
        # the jade. Keep edge-connected pixels out of the closing operation
        # inside A so it can still fill fine veins without bridging to a finger.
        border = np.zeros_like(raw)
        polygon = np.rint(pick).astype(np.int32)
        cv2.polylines(border, [polygon], True, 255)
        if cv2.countNonZero(border & raw):
            count, labels = cv2.connectedComponents(raw)
            connected = np.zeros(count, dtype=np.uint8)
            connected[labels[border != 0]] = 255
            connected[0] = 0
            from_edge = connected[labels]
            interior = cv2.morphologyEx(raw & ~from_edge, cv2.MORPH_CLOSE, _KERNEL, iterations=2)
            cv2.fillConvexPoly(border, polygon, 255)
            cv2.copyTo(interior | from_edge, border, silhouette)
    silhouette = cv2.morphologyEx(silhouette, cv2.MORPH_OPEN, _KERNEL)
    for contour in cv2.findContours(silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(contour) < 30:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        crop = np.s_[y : y + h, x : x + w]
        region = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(region, [contour], -1, 255, -1, offset=(-x, -y))
        inner = cv2.erode(region, _KERNEL, borderValue=0)
        coverage = cv2.countNonZero(green[crop] & inner) / max(1, cv2.countNonZero(inner))
        if coverage < 0.35:
            continue
        shade = silhouette[crop] & region
        if pick is not None and all(
            cv2.pointPolygonTest(pick, pt, True) > 3
            for pt in ((x, y), (x + w - 1, y), (x, y + h - 1), (x + w - 1, y + h - 1))
        ):
            body = _green_body(shade, green[crop], hsv[crop][:, :, 1], gray[crop], region)
            if body is not None:
                if corrected is None:
                    corrected = np.zeros_like(mask)
                mask[crop] |= body
                corrected[crop] |= body
                continue
        if coverage >= 0.5:
            mask[crop] |= shade
    return mask, corrected


def _stone_mask(frame: np.ndarray, hsv: np.ndarray, color: str, cfg: dict | None) -> np.ndarray:
    """Preserve the original silhouette for wrist and empty-source evidence."""
    return _stone_masks(frame, hsv, color, cfg)[0]


def pick_pixels(frame: np.ndarray, color: str, cfg: dict) -> np.ndarray:
    """Preview a pick-plane mask without replacing independent landing evidence."""
    if cfg and "_seg_masks" in cfg and color in cfg["_seg_masks"]:
        return cfg["_seg_masks"][color] != 0
    return target_pixels(frame, color, cfg)


def target_pixels(frame: np.ndarray, color: str, cfg: dict | None = None) -> np.ndarray:
    """Colour evidence for independent checks, including at the drop plane."""
    return _stone_masks(frame, _image(frame, color), color, cfg, overhead=True)[0] != 0


def _compact_metrics(contour: np.ndarray) -> dict[str, Any]:
    """Compute independent compactness metrics without relaxing any geometric threshold."""
    area = float(cv2.contourArea(contour))
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    short, long = sorted(float(v) for v in cv2.minAreaRect(contour)[1])
    solidity = area / hull_area if hull_area > 0 else 0.0
    rect_fill = area / (short * long) if short > 0 and long > 0 else 0.0
    aspect = long / short if short > 0 else math.inf
    max_defect = 0.0
    if len(contour) >= 4:
        try:
            hull_idx = cv2.convexHull(contour, returnPoints=False)
            if hull_idx is not None and len(hull_idx) >= 3:
                defects = cv2.convexityDefects(contour, hull_idx)
                if defects is not None and len(defects):
                    max_defect = float(defects[:, 0, 3].max()) / 256.0
        except cv2.error:
            pass
    solidity_ok = hull_area > 0 and area >= 0.82 * hull_area
    aspect_ok = short > 0 and long < 2.4 * short
    fill_ok = short > 0 and area >= 0.5 * short * long
    return {
        "area": round(area, 2),
        "hull_area": round(hull_area, 2),
        "solidity": round(solidity, 4),
        "rect_fill": round(rect_fill, 4),
        "aspect": round(aspect, 4) if math.isfinite(aspect) else None,
        "max_defect_px": round(max_defect, 2),
        "solidity_ok": bool(solidity_ok),
        "aspect_ok": bool(aspect_ok),
        "fill_ok": bool(fill_ok),
        "compact_ok": bool(solidity_ok and aspect_ok and fill_ok),
    }


def _compact(contour: np.ndarray) -> bool:
    return bool(_compact_metrics(contour)["compact_ok"])


def _centroid(contour: np.ndarray) -> tuple[float, float]:
    moments = cv2.moments(contour)
    return moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]


def _project_contour(contour: np.ndarray, transform: np.ndarray) -> np.ndarray:
    shape = cv2.perspectiveTransform(contour.astype(np.float32), transform)
    if not np.isfinite(shape).all():
        raise ValueError("轮廓投影异常，请重新观察并检查标定")
    return shape


def _known_neighbor(point: list | tuple, reference: dict | None) -> bool:
    """The lifted target cannot take over a previously observed same-colour neighbour."""
    return reference is not None and any(
        math.dist(point, neighbor) < 18 for neighbor in reference.get("neighbors", [])
    )


def _item(
    frame: np.ndarray,
    contour: np.ndarray,
    hole: np.ndarray | None,
    transform: np.ndarray,
    kind: str,
    color: str,
    *,
    fixed_pick: bool = False,
    shadow_corrected: bool = False,
    held_projection: tuple[np.ndarray, float] | None = None,
    reference: dict | None = None,
    include_outline: bool = False,
    contest_history: tuple | None = None,
    contest_pigment: str | None = None,
) -> dict:
    shape = _project_contour(contour, transform)
    if not _compact(shape):
        raise ValueError("轮廓形状异常，请检查遮挡或相邻物体粘连")
    # The two-pixel reconstruction shifts the colour edge relative to the
    # luminance edge. Keep the same gradient requirements at that boundary.
    band = 3 if shadow_corrected else 1
    if not _sharp(frame, contour, band=band, fixed_pick=fixed_pick) and not (
        contest_history is not None
        and contest_stones.supported(frame, contour, contest_pigment or color, contest_history)
    ):
        raise ValueError("轮廓不清晰，请等对焦稳定并检查阴影")
    center = _centroid(shape)
    scale = 1.0
    if kind == "stone":
        if hole is not None:
            raise ValueError("中心为空，无法确定抓点")
        radius = float(np.linalg.norm(shape[:, 0, :] - center, axis=1).max())
        # A lifted stone is closer to the lens. Correct its apparent size only
        # where the measured gripper projects, never during pickup selection.
        if held_projection is not None and not _known_neighbor(center, reference):
            projected, magnification = held_projection
            if magnification > 1 and math.dist(center, projected) <= radius:
                scale = magnification
        if not 4 <= radius / scale <= 27.5 or cv2.pointPolygonTest(shape, center, True) < radius * 0.35:
            raise ValueError("玉石尺寸或抓点异常")
    else:
        # An outlined plate has an observable inner boundary. For a solid color
        # plate, leave a conservative rim allowance inside its outer outline.
        interior = shape if hole is None else cv2.perspectiveTransform(hole.astype(np.float32), transform)
        if min(cv2.minAreaRect(shape)[1]) < 45 or not _compact(interior):
            raise ValueError("盘子过小或盘内轮廓异常")
        if hole is not None:
            if math.dist(center, _centroid(interior)) > 0.12 * min(cv2.minAreaRect(shape)[1]):
                raise ValueError("盘内轮廓偏离中心，请检查遮挡")
            center = _centroid(interior)
        radius = cv2.pointPolygonTest(interior, center, True)
        radius -= max(4, radius * (0.2 if hole is None else 0.1))
        if radius < 12:
            raise ValueError("盘子内部空间不足")
    uv = cv2.perspectiveTransform(np.float32([[center]]), np.linalg.inv(transform))[0, 0]
    item = {
        "kind": kind,
        "color": color,
        "uv": uv.tolist(),
        "xy": list(center),
        "radius_mm": radius,
        "outer_radius_mm": float(np.linalg.norm(shape[:, 0, :] - center, axis=1).max()),
        "box": list(cv2.boundingRect(contour)),
    }
    # Only the enlarged hand-held object has left the calibrated plane.
    # A stationary peer still needs its full contour for clearance checks.
    if include_outline and kind == "stone" and scale == 1.0:
        # Preserve every jaw-axis extremum. Never shrink the outline by
        # decimating vertices or rounding millimetres to the nearest pixel.
        outline = shape if len(shape) <= MAX_OUTLINE_POINTS else cv2.convexHull(shape)
        if 3 <= len(outline) <= MAX_OUTLINE_POINTS:
            item["outline_mm"] = outline[:, 0, :].tolist()
            item["outline_uv"] = cv2.perspectiveTransform(outline, np.linalg.inv(transform))[:, 0].tolist()
    return item


def _destination(cfg: dict, plane: tuple[np.ndarray, np.ndarray]) -> dict:
    """Project the specified drop area (bare board or numbered R1 physical tray)."""
    pixels, transform = plane
    table = cfg["table"]
    xy = _array(table["fixed_drop"]["xy"], (2,), "B 点坐标")
    tray = r1_tray.resolve_tray(table, xy=xy.tolist(), require_confirmed=False) if r1_tray.enabled(table) else None
    outer = tray.outer_radius_mm if tray is not None else DROP_RADIUS_MM
    inner = tray.inner_radius_mm if tray is not None else DROP_RADIUS_MM
    boundary = xy + outer * np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    projected = cv2.perspectiveTransform(np.vstack([xy, boundary])[None], np.linalg.inv(transform))[0]
    if not _in_frame(projected) or any(
        cv2.pointPolygonTest(pixels, p.tolist(), False) < 0 for p in projected
    ):
        raise ValueError("实体盘外沿区域超出标定视野" if tray is not None else "B 点周围的空白区域超出标定视野")
    result = {
        "kind": "fixed",
        "xy": list(table["fixed_drop"]["xy"]),
        "uv": projected[0].tolist(),
        "box": list(cv2.boundingRect(projected[1:])),
        "radius_mm": inner,
        "outer_radius_mm": outer,
    }
    if tray is not None:
        result.update(
            id=tray.id,
            rim_height_mm=tray.rim_height_mm,
            floor_height_mm=tray.floor_height_mm,
            bottom_radius_mm=tray.bottom_radius_mm,
        )
    return result


def select_candidate(scene: dict, candidate: dict) -> None:
    """Bind one stone by location, keeping every other stone as a stationary obstacle."""
    stones = [obj for obj in scene["items"] if obj["kind"] == "stone"]
    selected = next(obj for obj in stones if obj["uv"] == candidate["uv"] and obj["color"] == candidate["color"])
    if selected.get("unverified"):
        raise ValueError("未核实轮廓不能作为抓取目标")
    for obj in stones:
        obj.pop("selected", None)
        obj.pop("neighbors", None)
    selected["selected"] = True
    selected["neighbors"] = [
        obj["xy"][:] for obj in stones if obj is not selected and obj["color"] == selected["color"]
    ]
    scene["stone"] = selected


def _unverified_stone(contour, transform, color, table, *, clipped):
    """Keep an ungraspable silhouette in the physical obstacle list."""
    shape = cv2.convexHull(_project_contour(contour, transform))
    if len(shape) > MAX_OUTLINE_POINTS:
        shape = cv2.boxPoints(cv2.minAreaRect(shape)).reshape(-1, 1, 2)
    center, radius = cv2.minEnclosingCircle(shape)
    uv = cv2.perspectiveTransform(np.float32([[center]]), np.linalg.inv(transform))[0, 0]
    # A partial silhouette can extend by up to one stone diameter beyond
    # the observed part. Its unseen centre is never an eligible grasp target.
    envelope = radius + 2 * table["stone_radius_mm"] if clipped else max(radius, table["stone_radius_mm"])
    return {
        "kind": "stone", "color": color, "xy": list(center), "uv": uv.tolist(),
        "radius_mm": envelope, "outer_radius_mm": envelope, "box": list(cv2.boundingRect(contour)),
        "unverified": True, "clipped": bool(clipped), "observed_radius_mm": radius,
        "outline_mm": shape[:, 0, :].tolist(),
        "outline_uv": cv2.perspectiveTransform(shape, np.linalg.inv(transform))[:, 0].tolist(),
        "obstacle": color == "obstacle",
    }


def in_pick_guide(table: dict, xy: list) -> bool:
    """Use the R1 display precision only for the printed centre guide, never for physical limits."""
    x0, y0, x1, y1 = table["pick_bounds"]
    x, y = xy
    if not math.isfinite(x) or not math.isfinite(y):
        return False
    distance = min(x - x0, y - y0, x1 - x, y1 - y)
    # Treat fractions of half a displayed tenth as on the line. Preserve
    # the original centroid for every collision, offset and correction check.
    return distance >= 0 or (table.get("board_model") == "u_r1" and distance > -0.05 + 1e-10)


def _candidates(items, candidates, table, reference, held_projection):
    """Rank by available lateral room, or recover only the previously selected object."""
    if reference is not None:
        def matches(item):
            point = item["xy"]
            if _known_neighbor(point, reference):
                return False
            if held_projection is not None:
                projected, scale = held_projection
                if math.dist(point, projected) <= scale * (table["stone_radius_mm"] + table["uncertainty_mm"]):
                    return True
            return math.dist(point, reference["xy"]) <= 18

        return [item for item in candidates if matches(item)]

    def rank(item):
        xy = item["xy"]
        gap = min(
            (math.dist(other["xy"], xy) - other["outer_radius_mm"] for other in items if other is not item),
            default=math.inf,
        )
        return (-gap, *xy)

    return sorted(
        (item for item in candidates if in_pick_guide(table, item["xy"])),
        key=rank,
    )


def scan(
    frame: np.ndarray, cfg: dict, color: str, *, held_projection: tuple[np.ndarray, float] | None = None,
    reference: dict | None = None,
) -> dict:
    """Locate the target and either a measured tray or an explicitly configured B point."""
    hsv = _image(frame, color)
    masks = {hue: _stone_masks(frame, hsv, hue, cfg, overhead=True) for hue in COLORS}
    items: list[dict[str, Any]] = []
    warnings: list[str] = list(cfg.get("_vision_warnings") or [])
    relaxed = sort_policy.collision_only(cfg)
    result: dict[str, Any] = {"items": items}
    if cfg.get("_lighting_artifacts"):
        result["lighting_artifacts"] = list(cfg["_lighting_artifacts"])
    errors = []
    table = cfg.get("table") or {}
    fixed = table.get("fixed_drop") is not None
    contest = fixed and bool(table.get("destinations"))
    for kind, (pixels, transform) in zip(_NAMES, _planes(cfg), strict=True):
        if kind == "tray" and fixed:
            result.update(tray=None, destination=_destination(cfg, (pixels, transform)))
            continue
        region = np.zeros(_SHAPE[:2], dtype=np.uint8)
        cv2.fillConvexPoly(region, np.rint(pixels).astype(np.int32), 255)
        edge = cv2.subtract(region, cv2.erode(region, _KERNEL, iterations=3, borderValue=0))
        problem = ""
        name = _NAMES[kind]
        objects = []
        unverified = []
        relaxed_fallbacks = []
        segmented = kind == "stone" and contest and "_seg_masks" in cfg
        # A merged green silhouette can span both stones while the red mask
        # still looks compact. Changing the requested colour must not erase it.
        r1 = contest and table.get("board_model") == "u_r1"
        protect_all = segmented or r1
        layers = masks
        if contest_stones.enabled(cfg) and not segmented:
            # Keep saturated red and brown objects which the competition
            # palette no longer selects as targets in the collision scene.
            legacy = _mask(hsv, "red") | _mask(hsv, "brown") | _mask(hsv, "green")
            recognized = masks["red"][0] | masks["brown"][0] | masks["green"][0]
            foreign = region & legacy & ~cv2.dilate(recognized, _KERNEL)
            for contour in cv2.findContours(foreign, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
                if cv2.contourArea(contour) >= 12:
                    clipped = bool(np.any(edge[contour[:, 0, 1], contour[:, 0, 0]]))
                    unverified.append(_unverified_stone(contour, transform, "unknown", table, clipped=clipped))
        if segmented:
            layers = {hue: (mask, None) for hue, mask in cfg["_seg_masks"].items()}
            for obstacle in cfg.get("_seg_obstacles", ()):
                item = _unverified_stone(
                    obstacle["outline"], transform, "obstacle", table, clipped=obstacle["clipped"],
                )
                # Draw the detected boundary. Preserve the larger perspective
                # envelope in millimetres for planning and occlusion tests.
                item["outline_uv"] = obstacle["visible"]
                unverified.append(item)
            for contour in cfg["_seg_unknown"]:
                clipped = bool(np.any(edge[contour[:, 0, 1], contour[:, 0, 0]]))
                unverified.append(_unverified_stone(contour, transform, "unknown", table, clipped=clipped))
        for hue, (mask, corrected) in layers.items():
            if hue == "white" and hue != color and r1 and "_glare" in cfg:
                mask = mask & ~cfg["_glare"]
            # Preserve nesting: a matching stone inside a colored rim is not
            # another plate. A two-level hierarchy would promote it to a root.
            contours, tree = cv2.findContours(region & mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
            for idx, contour in enumerate(contours):
                if tree[0, idx, 3] != -1 or cv2.contourArea(contour) < (40 if kind == "stone" else 240):
                    continue
                if np.any(edge[contour[:, 0, 1], contour[:, 0, 0]]):
                    # A bright board may itself be the white component around
                    # all four corners. Never exempt a local clipped neighbour,
                    # an enabled white target or a model-provided obstacle.
                    if (
                        protect_all and not segmented and hue == "white" and hue != color
                        and not any(slot["color"] == hue for slot in table["destinations"])
                        and cv2.countNonZero(region & mask) > cv2.countNonZero(region) / 2
                        # A one-pixel opening can round off an otherwise white corner.
                        and all(cv2.pointPolygonTest(contour, point, True) >= -1 for point in np.rint(pixels).tolist())
                    ):
                        continue
                    if hue == color:
                        problem = "目标贴边、超出标定区或背景同色"
                        if relaxed and kind == "stone" and cv2.contourArea(contour) < 0.45 * max(1, cv2.countNonZero(region)):
                            try:
                                shape = _project_contour(contour, transform)
                                center = _centroid(shape)
                                radius = float(np.linalg.norm(shape[:, 0, :] - center, axis=1).max())
                                if 3.0 <= radius <= 35.0 and math.isfinite(center[0]) and math.isfinite(center[1]):
                                    uv = cv2.perspectiveTransform(
                                        np.float32([[center]]), np.linalg.inv(transform)
                                    )[0, 0]
                                    fb = {
                                        "kind": "stone",
                                        "color": hue,
                                        "uv": uv.tolist(),
                                        "xy": list(center),
                                        "radius_mm": radius,
                                        "outer_radius_mm": radius,
                                        "box": list(cv2.boundingRect(contour)),
                                    }
                                    if r1:
                                        outline = shape if len(shape) <= MAX_OUTLINE_POINTS else cv2.convexHull(shape)
                                        if 3 <= len(outline) <= MAX_OUTLINE_POINTS:
                                            fb["outline_mm"] = outline[:, 0, :].tolist()
                                            fb["outline_uv"] = cv2.perspectiveTransform(
                                                outline, np.linalg.inv(transform)
                                            )[:, 0].tolist()
                                    relaxed_fallbacks.append((cv2.contourArea(contour), fb, "目标略贴近取料区边界"))
                            except (ValueError, ZeroDivisionError, cv2.error):
                                pass
                    if contest and (hue == color or protect_all):
                        unverified.append(_unverified_stone(contour, transform, hue, table, clipped=True))
                    continue
                # Account for a colored rim surrounding an uncolored plate interior.
                child = tree[0, idx, 2]
                hole = None
                while child != -1:
                    if cv2.contourArea(contours[child]) > cv2.contourArea(contour) * 0.15:
                        hole = contours[child]
                        break
                    child = tree[0, child, 0]
                try:
                    if (
                        kind == "stone" and not segmented and hue == "brown"
                        and table.get("camera", {}).get("wide_left") is True
                        and contest_stones.enabled(cfg) and contest_stones.pigment(cfg, hue) == "taupe"
                        and contest_stones.same_board_tint(frame, contour)
                    ):
                        raise ValueError("灰棕色轮廓与周围底板色调相同，请检查阴影")
                    trimmed = corrected is not None and bool(
                        np.all(corrected[contour[:, 0, 1], contour[:, 0, 0]])
                    )
                    item = _item(
                        frame, contour, hole, transform, kind, hue, fixed_pick=fixed and kind == "stone",
                        shadow_corrected=trimmed,
                        held_projection=held_projection if fixed and hue == color else None,
                        reference=reference,
                        include_outline=r1,
                        contest_history=cfg.get("_contest_history") if contest_stones.enabled(cfg) else None,
                        contest_pigment=contest_stones.pigment(cfg, hue) if contest_stones.enabled(cfg) else None,
                    )
                    if kind == "stone" and not mask[round(item["uv"][1]), round(item["uv"][0])]:
                        raise ValueError("玉石中心不可见")
                    objects.append((item, contour))
                except ValueError as exc:
                    if hue == color:
                        problem = str(exc)
                        if relaxed and kind == "stone":
                            try:
                                shape = _project_contour(contour, transform)
                                center = _centroid(shape)
                                radius = float(np.linalg.norm(shape[:, 0, :] - center, axis=1).max())
                                if 3.0 <= radius <= 35.0 and math.isfinite(center[0]) and math.isfinite(center[1]):
                                    uv = cv2.perspectiveTransform(
                                        np.float32([[center]]), np.linalg.inv(transform)
                                    )[0, 0]
                                    fb = {
                                        "kind": "stone",
                                        "color": hue,
                                        "uv": uv.tolist(),
                                        "xy": list(center),
                                        "radius_mm": radius,
                                        "outer_radius_mm": radius,
                                        "box": list(cv2.boundingRect(contour)),
                                    }
                                    if r1:
                                        outline = shape if len(shape) <= MAX_OUTLINE_POINTS else cv2.convexHull(shape)
                                        if 3 <= len(outline) <= MAX_OUTLINE_POINTS:
                                            fb["outline_mm"] = outline[:, 0, :].tolist()
                                            fb["outline_uv"] = cv2.perspectiveTransform(
                                                outline, np.linalg.inv(transform)
                                            )[:, 0].tolist()
                                    relaxed_fallbacks.append((cv2.contourArea(contour), fb, str(exc)))
                            except (ValueError, ZeroDivisionError, cv2.error):
                                pass
                    if contest and (hue == color or protect_all):
                        unverified.append(_unverified_stone(contour, transform, hue, table, clipped=False))
        # A contrasting plate interior (e.g. white inside a green rim) is not a
        # second plate. Suppress enclosed colors independently of hue order.
        for obj, _ in objects:
            if kind == "tray" and any(
                outer is not obj
                and cv2.pointPolygonTest(boundary, obj["uv"], False) > 0
                and math.prod(outer["box"][2:]) > math.prod(obj["box"][2:])
                for outer, boundary in objects
            ):
                continue
            items.append(obj)
        candidates = [obj for obj in items if obj["color"] == color and obj["kind"] == kind]
        if relaxed and kind == "stone" and not candidates and relaxed_fallbacks:
            _, best_fb, fb_reason = max(relaxed_fallbacks, key=lambda row: row[0])
            items.append(best_fb)
            candidates = [best_fb]
            sort_policy.add_note(warnings, f"玉石轮廓自适应匹配（{fb_reason}），继续抓取")
            problem = ""
        if contest and kind == "stone":
            items.extend(unverified)
            eligible = _candidates(items, candidates, table, reference, held_projection)
            if relaxed and not eligible and candidates:
                eligible = list(candidates)
                sort_policy.add_note(warnings, "玉石中心略偏出取料参考框，仍继续抓取")
                problem = ""
            if unverified:
                from .table_geometry import obstacle_clear

                def clear(xy, radius, obstacles=unverified):
                    return all(obstacle_clear(table, obstacle, xy, radius) for obstacle in obstacles)

                clear_candidates = [item for item in eligible if clear(item["xy"], item["radius_mm"])]
                obstructed = bool(eligible and not clear_candidates)
                if relaxed:
                    if obstructed:
                        sort_policy.add_note(warnings, "周围存在未核实轮廓或反光，已忽略并继续抓取")
                    elif eligible and problem:
                        sort_policy.add_note(warnings, f"忽略次要轮廓异常（{problem}），保留有效目标")
                    if eligible:
                        problem = ""
                else:
                    eligible = clear_candidates
                    # Scope a contour error to its own vicinity. During a lift,
                    # the actual tool projection also has to be free of ambiguity.
                    if reference is not None:
                        radius = max(table["stone_radius_mm"], reference.get("radius_mm", 0))
                        if clear(reference["xy"], radius) and (
                            held_projection is None or clear(held_projection[0], radius * held_projection[1])
                        ):
                            problem = ""
                        elif protect_all and not eligible:
                            problem = problem or "原抓点存在未核实轮廓，无法确认目标是否离开"
                    elif eligible:
                        problem = ""
                    if obstructed:
                        problem = problem or "周围存在未核实轮廓，请检查贴靠和阴影"
            if reference is None and not eligible and candidates:
                problem = problem or "玉石中心在取料区外"
            if segmented and not eligible and not problem and unverified:
                problem = "存在未核实轮廓，无法确认目标颜色或位置"
            result["candidates"] = candidates = eligible
        if len(candidates) > 1 and (not contest or reference is not None):
            if relaxed:
                if reference is not None:
                    candidates = sorted(candidates, key=lambda c: math.dist(c["xy"], reference["xy"]))
                else:
                    candidates = sorted(candidates, key=lambda c: -(c["box"][2] * c["box"][3]))
                sort_policy.add_note(warnings, f"{name}区检测到 {len(candidates)} 个同色目标，已自动选择最优一颗")
                problem = ""
            else:
                problem = "存在多个同色目标"
        elif relaxed and candidates and problem:
            sort_policy.add_note(warnings, f"{name}区存在次要轮廓告警（{problem}），继续抓取主目标")
            problem = ""
        if not candidates or problem:
            if kind == "stone" and not candidates and not problem:
                result["stone_missing"] = True
            errors.append(f"{name}区 · {problem or '未找到指定颜色'}")
            result[kind] = None
        elif contest:
            select_candidate(result, candidates[0])
        else:
            result[kind] = candidates[0]
    result["reason"] = "。".join(errors)
    if warnings:
        result["warnings"] = warnings
    return result


class WristVisionError(ValueError):
    """Carry per-candidate wrist diagnostics alongside the operator-facing rejection message."""

    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


def _taupe_shadow_recover(frame: np.ndarray, hsv: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Recover shadowed interior pixels strictly attached to confirmed taupe pigment."""
    if not base.any():
        return np.zeros_like(base)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    b, _, r = cv2.split(frame.astype(np.int16))
    low = cv2.inRange(hsv, (0, 8, 18), (28, 70, 46))
    low[(lab[:, :, 1] < 125) | (lab[:, :, 1] > 137) | (lab[:, :, 2] < 128) | (lab[:, :, 2] > 142) | (r - b < 4)] = 0
    if not low.any():
        return np.zeros_like(base)
    combined = cv2.morphologyEx(base | low, cv2.MORPH_CLOSE, _KERNEL, iterations=1)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, _KERNEL)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(combined)
    supported = np.bincount(labels[(base != 0) & (combined != 0)], minlength=count)
    keep = supported >= 0.45 * stats[:, cv2.CC_STAT_AREA]
    keep[0] = False
    kept = (keep.astype(np.uint8) * 255)[labels]
    return kept & ~base


def _wrist_layers(
    frame: np.ndarray, color: str, cfg: dict | None, *, pick_align: bool = False, transport: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Preserve direct evidence separately from the reconstructed wrist silhouette."""
    hsv = _image(frame, color)
    if contest_stones.enabled(cfg) and color in ("green", "red", "brown"):
        pigment = contest_stones.pigment(cfg, color)
        neutral_pick = pick_align and not transport and bool(
            (cfg or {}).get("table", {}).get("profiles", {}).get("wrist_pick", {}).get("board_neutral")
        )
        if neutral_pick and pigment in ("green", "red"):
            merged, base, raw_direct = contest_stones.wrist_pick(frame, hsv, pigment)
            return merged, base, merged & ~base, None, raw_direct
        base = _stone_mask(frame, hsv, color, cfg)
        raw_direct = contest_stones.direct(frame, hsv, pigment)
        if neutral_pick and pigment == "taupe":
            shaded = _taupe_shadow_recover(frame, hsv, base)
            if shaded.any():
                return base | shaded, base, shaded, None, raw_direct | shaded
        return base, base, None, None, raw_direct
    base = _stone_mask(frame, hsv, color, cfg)
    direct = _direct_mask(hsv, color)
    if color != "green" or not cfg or not (cfg.get("table") or {}).get("fixed_drop"):
        return base, base, None, None, direct
    # The fingers and cast shadows can be nearly black. Require both a majority
    # of green pixels and a separate high-contrast green core on the raw image.
    b, g, r = cv2.split(frame.astype(np.int16))
    green = cv2.inRange(hsv, (45, 46, 4), (84, 255, 135))
    green[(g - r < 3) | (g < b)] = 0
    core = (g - r >= 8) & (g - b >= 2) & (g >= 12)
    direct |= green | cv2.inRange(hsv, (50, 25, 30), (83, 255, 255))
    if pick_align or transport:
        # Recover pale green mineral veins inside a dark-green jade silhouette
        # without touching neutral white board, cast shadows or black fingers.
        # This proposes an outer contour only. The original pixels below
        # remain authoritative when the candidate is checked for a split.
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        vein = (
            (lab[:, :, 1] <= 126)
            & (lab[:, :, 0] >= 12)
            & (lab[:, :, 0] < 175)
            & (g - r >= 3)
            & (g >= b - 4)
        ).astype(np.uint8) * 255
        direct |= vein
        shade = cv2.morphologyEx(
            cv2.medianBlur(green | vein, 5),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )
        shade = cv2.morphologyEx(shade, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        dark = np.zeros_like(base)
        for contour in cv2.findContours(shade, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(contour) < 4000:
                continue
            region = cv2.drawContours(np.zeros_like(base), [contour], -1, 255, -1)
            inside = (region != 0) & (shade != 0)
            # For a held or released stone preserve the stricter dark-core
            # criteria. Count mineral veins only with independent majority
            # green support, never as a substitute for the core or jaw ROI.
            if transport:
                inside = region != 0
            if (
                np.mean(g[inside] < (30 if transport else 35)) >= (0.20 if transport else 0.15)
                and np.mean((green[inside] != 0) | (vein[inside] != 0)) >= (0.80 if transport else 0.70)
                and np.mean(green[inside] != 0) >= (0.60 if transport else 0.45)
                and np.mean(core[inside]) >= (0.20 if transport else 0.18)
            ):
                dark[inside] = shade[inside]
        return base | dark, base, dark, vein, direct
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    shade = cv2.morphologyEx(cv2.medianBlur(green, 5), cv2.MORPH_CLOSE, kernel)
    shade = cv2.morphologyEx(shade, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    dark = np.zeros_like(base)
    for contour in cv2.findContours(shade, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(contour) < 4000:
            continue
        inside = cv2.drawContours(np.zeros_like(base), [contour], -1, 255, -1) != 0
        if (
            np.mean(g[inside] < 30) >= 0.20
            and np.mean(green[inside] != 0) >= 0.60
            and np.mean(core[inside]) >= 0.20
        ):
            dark[inside] = shade[inside]
    return base | dark, base, dark, None, direct


def wrist_mask(frame: np.ndarray, color: str, cfg: dict | None) -> tuple[np.ndarray, np.ndarray | None]:
    """Rejoin dark green veins at wrist scale only. Keep independent candidates and central holes."""
    merged, _, dark, _, _ = _wrist_layers(frame, color, cfg)
    return merged, dark


def _pale_green_center(
    image: np.ndarray, support: np.ndarray, pocket: np.ndarray, u: int, v: int, area: float,
) -> bool:
    """A small enclosed mineral patch must itself be green, even at the centroid."""
    if cv2.countNonZero(pocket.astype(np.uint8)) > area * 0.02:
        return False
    # Never use the closed silhouette here. A neutral hole, even one pixel
    # wide, must not borrow colour from the surrounding stone.
    patch = support[v - 4 : v + 5, u - 4 : u + 5]
    if patch.shape != (9, 9) or cv2.countNonZero(patch) < 0.6 * patch.size:
        return False
    weak = contest_stones.direct(image, cv2.cvtColor(image, cv2.COLOR_BGR2HSV), "green")
    b, g, r = cv2.split(image.astype(np.int16))
    green = (weak != 0) & (g - r >= 6) & (g - b >= 3)
    return bool(green[v, u] and green[pocket].mean() >= 0.75)


def _direct_wrist_support(
    frame: np.ndarray, direct: np.ndarray, mask: np.ndarray, contour: np.ndarray, center: np.ndarray,
    *, pale_green: bool = False,
) -> tuple[bool, bool]:
    """Return center support and a split flag using unfiltered pixels inside the contour."""
    x, y, w, h = cv2.boundingRect(contour)
    # Include a narrow margin so a second lobe that failed the independent
    # dark-core threshold cannot disappear on the far side of a narrow gap.
    # Other accepted contours retain their own focus and duplication checks.
    margin = 12
    right, bottom = min(frame.shape[1], x + w + margin), min(frame.shape[0], y + h + margin)
    x, y = max(0, x - margin), max(0, y - margin)
    w, h = right - x, bottom - y
    region = cv2.drawContours(np.zeros((h, w), np.uint8), [contour], -1, 255, -1, offset=(-x, -y))
    crop = np.s_[y:bottom, x:right]
    support = direct[crop] & region
    nearby = cv2.dilate(region, np.ones((2 * margin + 1,) * 2, np.uint8))
    evidence = support | (direct[crop] & nearby & ~mask[crop])
    # Four-connected foreground keeps both horizontal and diagonal one-pixel
    # channels open. A substantial second island is not a surface vein.
    _, _, stats, _ = cv2.connectedComponentsWithStats(evidence, connectivity=4)
    areas = stats[1:, cv2.CC_STAT_AREA]
    split = bool(np.count_nonzero(areas >= max(32, areas.sum() * 0.05)) > 1)
    u, v = round(center[0]) - x, round(center[1]) - y
    if support[v, u]:
        return True, split
    # An enclosed thin dark vein can cross the centroid. Reject open
    # channels to the exterior, board-coloured holes and black fingers.
    voids = cv2.copyMakeBorder(support, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(voids, None, (u + 1, v + 1), 127, flags=8)
    if voids[0, 0] == 127:
        return False, split
    pocket = voids[1:-1, 1:-1] == 127
    # Even a small independent island can be merged by morphology. Do not
    # extend centre support when there is a second coherent patch nearby.
    if (
        pale_green and not split
        and np.count_nonzero(areas >= max(32, areas.sum() * 0.01)) == 1
        and _pale_green_center(frame[crop], support, pocket, u, v, cv2.contourArea(contour))
    ):
        return True, False
    level = np.max(frame[y : y + h, x : x + w][pocket], axis=1)
    short, long = sorted(cv2.minAreaRect(cv2.findNonZero(pocket.astype(np.uint8)))[1])
    vein = long >= 3 * max(short, 1) and short < min(w, h) * 0.10 and 4 <= np.median(level) < 35
    return bool(vein), split


def consistent_wrist_contours(
    first: np.ndarray, second: np.ndarray, *, max_shift_px: float | None = None,
) -> bool:
    """Compare the same stationary exposure pair, never two different heights."""
    a, b = cv2.contourArea(first), cv2.contourArea(second)
    if min(a, b) <= 0 or min(a, b) < 0.75 * max(a, b):
        return False
    centers = [_centroid(c) for c in (first, second)]
    if max_shift_px is not None and math.dist(*centers) > max_shift_px:
        return False
    # Compare measured exterior silhouettes after removing permitted subpixel
    # jitter and translation. Preserve orientation and scale.
    aligned = second + np.rint(np.subtract(*centers)).astype(np.int32)
    x, y, w, h = cv2.boundingRect(np.concatenate((first, aligned)))
    masks = [
        cv2.drawContours(np.zeros((h, w), np.uint8), [c], -1, 255, -1, offset=(-x, -y))
        for c in (first, aligned)
    ]
    return cv2.countNonZero(masks[0] & masks[1]) >= 0.70 * cv2.countNonZero(masks[0] | masks[1])


def inspect_wrist(
    frame: np.ndarray,
    color: str,
    box: np.ndarray | None = None,
    cfg: dict | None = None,
    *,
    delivery: bool = False,
    pick_align: bool = False,
    descent_reference_area: float | None = None,
    hover_reference_area: float | None = None,
    pregrasp: bool = False,
    raw_frame: np.ndarray | None = None,
    segmenter: Any = None,
) -> dict[str, Any]:
    """Inspect every wrist contour independently without short-circuiting shape vs sharpness."""
    if segmenter is not None:
        from . import seg_wrist

        yolo_report = seg_wrist.inspect_wrist_yolo(
            raw_frame, frame, color, box, cfg, segmenter,
            delivery=delivery, pick_align=pick_align, pregrasp=pregrasp,
            descent_reference_area=descent_reference_area,
        )
        if yolo_report is not None:
            return yolo_report
    use_pick = bool(pick_align and not delivery and box is None)
    green_pick = bool(
        use_pick and color == "green" and contest_stones.enabled(cfg)
        and cfg["table"].get("fixed_drop") and descent_reference_area is None
        and cfg["table"].get("profiles", {}).get("wrist_pick", {}).get("board_neutral")
    )
    max_box = 640 * 480 / 4
    if use_pick and descent_reference_area and (cfg or {}).get("table", {}).get("board_model") == "u_r1":
        # Only an already identified stone may grow in the near view. Edges,
        # direct colour support and the scale-normalised reference still apply.
        max_box = max(max_box, min(640 * 480 / 2, 3 * descent_reference_area))
    mask, base, dark, vein, direct = _wrist_layers(
        frame, color, cfg, pick_align=use_pick, transport=delivery or box is not None,
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    focus = None
    matrix = None
    if not delivery and box is None and cfg and (cfg.get("table") or {}).get("destinations"):
        focus, matrix, _, _ = _wrist(cfg)
    candidates: list[dict[str, Any]] = []
    valid: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]] = []
    rejected: list[dict[str, Any]] = []
    for index, contour in enumerate(contours):
        area = float(cv2.contourArea(contour))
        if area < 80:
            continue
        x, y, w, h = map(int, cv2.boundingRect(contour))
        center = _centroid(contour)
        shadow = dark is not None and bool(dark[round(center[1]), round(center[0])])
        compact = _compact_metrics(contour)
        sharp = _sharp_metrics(frame, contour, band=6 if shadow else 1)
        if not sharp["sharp_ok"] and contest_stones.enabled(cfg):
            pigment = contest_stones.pigment(cfg, color)
            sharp["sharp_ok"] = contest_stones.supported(
                frame, contour, pigment, None, wrist=True, wrist_evidence=direct if use_pick else None,
            )
        center_filled = bool(mask[round(center[1]), round(center[0])])
        entry: dict[str, Any] = {
            "index": index,
            "bbox": [x, y, w, h],
            "center_uv": [round(float(center[0]), 2), round(float(center[1]), 2)],
            "from_dark": shadow,
            "center_filled": center_filled,
            **compact,
            **sharp,
            "status": "valid",
            "reject_code": "",
            "reject_reason": "",
            "failed_checks": [],
        }
        if focus is not None and matrix is not None:
            # Only one stone may be near the calibrated aim point. An equally
            # coloured neighbour at the frame edge must not steer the wrist.
            dist_mm = float(np.linalg.norm(matrix @ (np.asarray(center) - focus)))
            entry["focus_dist_mm"] = round(dist_mm, 2)
            if dist_mm > 18:
                entry.update(
                    status="ignored",
                    reject_code="out_of_focus",
                    reject_reason=f"超出瞄准范围（{dist_mm:.1f} mm > 18 mm）",
                )
                candidates.append(entry)
                continue
        if box is not None:
            u, v, width, height = box
            if x + w <= u or x >= u + width or y + h <= v or y >= v + height:
                entry.update(status="ignored", reject_code="outside_box", reject_reason="位于夹持检测框外")
                candidates.append(entry)
                continue
            if x < u or y < v or x + w > u + width or y + h > v + height:
                entry["failed_checks"].append(("box_overflow", "同色轮廓越过夹持检测框"))
            elif area < width * height * 0.025:
                entry.update(status="ignored", reject_code="small_in_box", reject_reason="夹持框内面积不足")
                candidates.append(entry)
                continue
        if min(x, y, 640 - x - w, 480 - y - h) < 3 or w * h > max_box:
            entry["failed_checks"].append(("clipped_or_large", "夹爪画面中目标贴边、过大或背景同色"))
        if not compact["compact_ok"]:
            if not compact["solidity_ok"]:
                entry["failed_checks"].append(
                    ("shape_solidity", f"夹爪画面中目标轮廓完整度 {compact['solidity'] * 100:.1f}%，要求至少 82%")
                )
            elif not compact["aspect_ok"]:
                ratio = "∞" if compact["aspect"] is None else f"{compact['aspect']:.2f}"
                entry["failed_checks"].append(
                    ("shape_aspect", f"夹爪画面中目标轮廓长宽比 {ratio}，要求小于 2.4")
                )
            else:
                entry["failed_checks"].append(
                    ("shape_fill", f"夹爪画面中目标轮廓充实度 {compact['rect_fill'] * 100:.1f}%，要求至少 50%")
                )
        if not sharp["sharp_ok"]:
            entry["failed_checks"].append(
                ("blur", f"夹爪画面中目标轮廓模糊（边缘梯度 {sharp['edge_median']:.1f}，要求至少 18）")
            )
        if center_filled and cfg and (cfg.get("table") or {}).get("fixed_drop"):
            supported, split = _direct_wrist_support(
                frame, direct, mask, contour, center, pale_green=green_pick,
            )
            entry.update(center_supported=supported, split=split)
            if green_pick and supported and not direct[round(center[1]), round(center[0])]:
                entry["enclosed_texture"] = True
            if split:
                entry["failed_checks"].append(("split", "夹爪画面目标有贯通间隙或多个独立色块"))
            center_filled = supported
        if not center_filled:
            entry["failed_checks"].append(("center_empty", "夹爪画面中目标中心为空"))
        if entry["failed_checks"]:
            code, reason = entry["failed_checks"][0]
            entry.update(status="rejected", reject_code=code, reject_reason=reason)
            rejected.append(entry)
        else:
            valid.append((np.asarray(center), contour, entry))
        candidates.append(entry)

    # During a stationary recheck only, a tiny rejected fleck must not
    # override one valid stone matching the previously confirmed scale.
    # Never discard a second valid object, a split or a central hole in the stone.
    if green_pick and hover_reference_area and len(valid) == 1 and len(rejected) == 1:
        body, fleck = valid[0][2], rejected[0]
        if (
            0.75 * hover_reference_area <= body["area"] <= 1.33 * hover_reference_area
            and fleck["area"] < min(144, 0.01 * body["area"])
            and max(fleck["bbox"][2:]) <= 20
            and fleck["reject_code"] in {"shape_solidity", "blur"}
            and {code for code, _ in fleck["failed_checks"]} <= {"shape_solidity", "blur", "center_empty"}
            and fleck["strong_ratio"] < 0.1
            and fleck.get("focus_dist_mm", 0) > body.get("focus_dist_mm", 0)
        ):
            fleck.update(status="ignored", reject_code="hover_speck", reject_reason="已复核主体外的微小碎斑")
            rejected.clear()

    outcome = "ok"
    reject_code = ""
    error = ""
    selected = None
    if rejected:
        outcome = "rejected"
        reject_code = rejected[0]["reject_code"]
        error = rejected[0]["reject_reason"]
    elif len(valid) != 1:
        outcome = "missing" if not valid else "duplicate"
        reject_code = outcome
        error = f"夹爪画面需唯一同色目标，检测到 {len(valid)} 个"
    else:
        selected = valid[0]

    return {
        "ok": outcome == "ok",
        "outcome": outcome,
        "reject_code": reject_code,
        "error": error,
        "pick_align": use_pick,
        "delivery": bool(delivery),
        "color": color,
        "candidates": candidates,
        "selected": selected,
        "masks": {"base": base, "dark": dark, "vein": vein, "merged": mask},
    }


def wrist_object(
    frame: np.ndarray,
    color: str,
    box: np.ndarray | None = None,
    cfg: dict | None = None,
    *,
    delivery: bool = False,
    pick_align: bool = False,
    raw_frame: np.ndarray | None = None,
    segmenter: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the measured centre and its own contour. Never focus away a missed drop."""
    report = inspect_wrist(
        frame, color, box, cfg, delivery=delivery, pick_align=pick_align,
        raw_frame=raw_frame, segmenter=segmenter,
    )
    if not report["ok"]:
        raise WristVisionError(report["error"], report)
    center, contour, _ = report["selected"]
    return center, contour


def wrist_center(
    frame: np.ndarray, cfg: dict, color: str, *, pick_align: bool = False,
) -> np.ndarray:
    """Locate a unique visible target without applying a different height's hand-eye transform."""
    return wrist_object(frame, color, cfg=cfg, pick_align=pick_align)[0]


def r1_stock_mount(cfg: dict) -> bool:
    """Identify the R1 camera axes independently of the pickup-only contact landmark.

    An operator can correct the near-field parallax without rotating the camera.
    A separately surveyed hover plane or mounting still owns its original axes.
    """
    table, wrist = cfg.get("table") or {}, cfg.get("wrist") or {}
    return bool(
        table.get("board_model") == "u_r1" and table.get("fixed_drop") and table.get("contest_stones")
        and wrist.get("center") == [320, 240]
        and wrist.get("matrix") == [[0.2, 0], [0, -0.2]] and wrist.get("yaw_deg") == 0
        and wrist.get("hold_box") == [164, 242, 307, 215]
    )


def wrist_plane(cfg: dict, yaw_deg: float, *, tilt: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Return the aim pixel and pixel-to-base transform at the surveyed hover height."""
    center, matrix, reference, _ = _wrist(cfg)
    if not math.isfinite(yaw_deg):
        raise ValueError("当前夹爪参考角无效")
    if r1_stock_mount(cfg):
        # Camera fixed to link4: at J1=0 image right is -Y, down points
        # back towards the base (-X). Unproject radial foreshortening
        # before yaw. Contour magnification is handled once by the servo.
        if not math.isfinite(tilt) or abs(tilt) >= math.pi / 2:
            raise ValueError("腕摄未朝向抓取平面。")
        scale = matrix[0, 0]
        matrix = np.array([[0.0, -scale / math.cos(tilt)], [-scale, 0.0]])
    # The URDF axis for J1 is (0, 0, -1). Increasing ticks rotate the
    # wrist's local XY correction clockwise in the base frame.
    theta = math.radians(reference - yaw_deg)
    c, s = math.cos(theta), math.sin(theta)
    return center, np.array([[c, -s], [s, c]]) @ matrix


def correction_report(
    frame: np.ndarray,
    cfg: dict,
    color: str,
    yaw_deg: float,
    *,
    pick_align: bool = False,
    hover_reference_area: float | None = None,
    raw_frame: np.ndarray | None = None,
    segmenter: Any = None,
) -> tuple[dict, dict[str, Any]]:
    """Return both the base-frame residual and full wrist inspection diagnostics."""
    center, matrix = wrist_plane(cfg, yaw_deg)
    report = inspect_wrist(
        frame, color, cfg=cfg, pick_align=pick_align, raw_frame=raw_frame, segmenter=segmenter,
        hover_reference_area=hover_reference_area, pregrasp=pick_align,
    )
    if not report["ok"]:
        raise WristVisionError(report["error"], report)
    uv, _, _ = report["selected"]
    delta = matrix @ (uv - center)
    return {"uv": uv.tolist(), "delta": delta.tolist()}, report


def correction(
    frame: np.ndarray, cfg: dict, color: str, yaw_deg: float, *, pick_align: bool = False,
) -> dict:
    """Map image residual into base XY at the calibrated height and a fixed wrist roll."""
    return correction_report(frame, cfg, color, yaw_deg, pick_align=pick_align)[0]


def held_contour(
    frame: np.ndarray,
    cfg: dict,
    color: str,
    *,
    raw_frame: np.ndarray | None = None,
    segmenter: Any = None,
) -> np.ndarray | None:
    """Find one compact same-color patch strictly between the fingers after lifting."""
    _, _, _, box = _wrist(cfg)
    try:
        return wrist_object(frame, color, box, cfg, raw_frame=raw_frame, segmenter=segmenter)[1]
    except ValueError:
        return None


def holding(
    frame: np.ndarray,
    cfg: dict,
    color: str,
    *,
    raw_frame: np.ndarray | None = None,
    segmenter: Any = None,
) -> bool:
    """Check the independently calibrated holding region."""
    return held_contour(frame, cfg, color, raw_frame=raw_frame, segmenter=segmenter) is not None


def _neutral_background(bgr: np.ndarray, cfg: dict, context: str) -> bool:
    """Exclude a uniform cover that would otherwise look like an empty board."""
    target = cfg["table"]["profiles"][context]["target_gray"]
    return bool(
        min(bgr) >= max(55, 0.65 * target)
        and max(bgr) <= min(235, 1.65 * target)
        and np.ptp(bgr) <= 16
    )


def _stable_board_shadow(
    before: np.ndarray | None, frame: np.ndarray, cfg: dict, stone: dict, pixels: np.ndarray, background: np.ndarray,
) -> bool:
    """Prove a local penumbra was present on the registered R1 board before pickup."""
    table = cfg["table"]
    if table.get("board_model") != "u_r1" or before is None or before.shape != frame.shape:
        return False
    target = table["profiles"]["front_pick"]["target_gray"]
    # Only the narrow range between the exposure floor and the ordinary
    # empty-board test. Never compensate a black cover, colour cast or glare.
    if min(background) < max(55, 0.55 * target) or max(background) >= 0.65 * target or np.ptp(background) > 8:
        return False
    x, y, w, h = map(int, stone["box"])
    u, v = np.rint(stone["uv"]).astype(int)
    color = stone["color"]
    original = _stone_mask(before, _image(before, color), color, cfg)
    if not original[v, u] or cv2.countNonZero(original[y : y + h, x : x + w]) < w * h / 4:
        return False
    # Require a uniformly clear source, even for objects too small to meet
    # the usual colour/area thresholds. Include the original box boundary.
    cleared = frame[y - 3 : y + h + 3, x - 3 : x + w + 3]
    if np.max(np.abs(cleared - background)) > 8:
        return False

    # Seek an unchanged path through a soft gradient to well-lit board.
    # A new shadow, a hard edge or a uniformly dark image cannot provide it.
    polygon = np.rint(pixels).astype(np.int32)
    left, top, width, height = cv2.boundingRect(polygon)
    area = np.s_[top : top + height, left : left + width]
    x, y = x - left, y - top
    if min(x, y, width - x - w, height - y - h) < 6:
        return False
    support = cv2.fillConvexPoly(np.zeros((height, width), np.uint8), polygon - np.int32([left, top]), 255)
    support[y : y + h, x : x + w] = 0
    support[np.max(cv2.absdiff(before[area], frame[area]), axis=2) > 8] = 0
    for tile in (before[area], frame[area]):
        gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
        support[np.ptp(tile, axis=2) > 16] = 0
        support[(gray < min(background) - 8) | (gray > min(235, 1.65 * target))] = 0
        support[cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, None) > 12] = 0
    _, labels = cv2.connectedComponents(cv2.erode(support, None))
    # All sides of the former footprint must belong to this same surface.
    ring = np.zeros_like(labels, np.uint8)
    cv2.rectangle(ring, (x - 5, y - 5), (x + w + 4, y + h + 4), 255, 1)
    old_ring = before[area][ring != 0]
    if np.max(np.abs(old_ring - background)) > 8 or np.max(np.median(old_ring, axis=0)) >= 0.65 * target:
        return False
    ids = np.unique(labels[ring != 0])
    if len(ids) != 1 or ids[0] == 0:
        return False
    well_lit = np.minimum(before[area], frame[area]).min(axis=2) >= 0.9 * target
    anchors = np.uint8((labels == ids[0]) & well_lit)
    stats = cv2.connectedComponentsWithStats(anchors)[2]
    return bool(np.any(stats[1:, cv2.CC_STAT_AREA] >= w * h))


def source_empty(
    frame: np.ndarray, cfg: dict, color: str, stone: dict, *, before: np.ndarray | None = None,
) -> bool:
    """Check the old footprint after the arm clears it. This alone cannot verify a drop."""
    hsv = _image(frame, color)
    pixels, transform = _planes(cfg)[0]
    if stone.get("kind") != "stone" or stone.get("color") != color:
        return False
    x, y, w, h = map(int, stone["box"])
    if w < 5 or h < 5 or x < 3 or y < 3 or x + w + 3 > 640 or y + h + 3 > 480:
        return False
    u, v = stone["uv"]
    if not x <= u < x + w or not y <= v < y + h or cv2.pointPolygonTest(pixels, (u, v), True) < 3:
        return False
    xy = cv2.perspectiveTransform(np.float32([[[u, v]]]), transform)[0, 0]
    if np.linalg.norm(xy - stone["xy"]) > 1:
        return False
    if np.count_nonzero(_stone_mask(frame, hsv, color, cfg)[y : y + h, x : x + w]) > 0.02 * w * h:
        return False
    # Reject a covered lens or another object occupying the old footprint.
    # Estimate the bare surface from a narrow neighboring ring.
    crop = frame[y - 3 : y + h + 3, x - 3 : x + w + 3]
    boundary = np.ones(crop.shape[:2], dtype=bool)
    boundary[3:-3, 3:-3] = False
    background = np.median(crop[boundary], axis=0)
    if (cfg.get("table") or {}).get("fixed_drop") and not _neutral_background(background, cfg, "front_pick"):
        return _stable_board_shadow(before, frame, cfg, stone, pixels, background)
    if max(background) < 24:
        return False
    residual = np.max(np.abs(crop[3:-3, 3:-3] - background), axis=2)
    return bool(np.count_nonzero(residual > 42) < 0.12 * w * h)
