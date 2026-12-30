"""Evidence for a nominated, bare-board destination in the rectified overhead image."""

from __future__ import annotations

import math

import cv2
import numpy as np

from . import color_vision as vision


def _area(cfg: dict, *, geometry_only: bool = False) -> tuple[dict, np.ndarray, np.ndarray]:
    """Use the calibrated destination plane, including custom board scales."""
    table = cfg["table"]
    for slot in table.get("destinations") or []:
        problem = cfg.get("unverified_slots", {}).get(slot["id"])
        if not geometry_only and problem and slot["xy"] == table["fixed_drop"]["xy"]:
            raise ValueError(problem)
    plane = vision._planes(cfg)[1]
    destination = vision._destination(cfg, plane)
    x, y, w, h = destination["box"]
    uv = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0) + np.float32([x, y])
    xy = cv2.perspectiveTransform(uv, plane[1])
    distance = np.linalg.norm(xy - destination["xy"], axis=2)
    area = np.zeros((480, 640), np.uint8)
    area[y : y + h, x : x + w] = distance <= destination["radius_mm"]
    return destination, plane[1], area.astype(bool)


def _neutral(image: np.ndarray, area: np.ndarray, cfg: dict) -> np.ndarray:
    """Check a neutral, evenly lit background and reject local obstructions."""
    values = image[area].astype(np.float32)
    if len(values) < 200:
        raise ValueError("B 点空白区域不足，无法检查遮挡")
    background = np.median(values, axis=0)
    if not vision._neutral_background(background, cfg, "front_place"):
        raise ValueError("B 点底板过暗、过亮或偏色，无法确认空白")
    bad = np.zeros(area.shape, np.uint8)
    deviation = np.abs(values - background).max(axis=1)
    chroma = np.ptp(values, axis=1) / values.max(axis=1).clip(min=1)
    bad[area] = (deviation > 24) | (chroma > 0.095)
    _, _, stats, _ = cv2.connectedComponentsWithStats(bad)
    if np.mean(bad[area]) > 0.02 or np.any(stats[1:, cv2.CC_STAT_AREA] >= 8):
        raise ValueError("B 点有物体、阴影或遮挡，请清空落点")
    return background


def _colored_trays_enabled(cfg: dict) -> bool:
    table = cfg.get("table") or {}
    return table.get("board_model") == "u_r1" and bool(table.get("colored_trays"))


def _tray_inner_area(cfg: dict, *, geometry_only: bool = False) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Return destination, pixel->mm transform, inner tray bottom mask and outer annulus mask."""
    destination, transform, _ = _area(cfg, geometry_only=geometry_only)
    table = cfg["table"]
    inner_r = min(float(table.get("inner_radius_mm", 35.0)) - 7.0, 28.0)
    inner_r = max(inner_r, 18.0)
    x, y, w, h = destination["box"]
    uv = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0) + np.float32([x, y])
    xy = cv2.perspectiveTransform(uv, transform)
    distance = np.linalg.norm(xy - destination["xy"], axis=2)
    inner = np.zeros((480, 640), np.uint8)
    inner[y : y + h, x : x + w] = distance <= inner_r
    ring = np.zeros((480, 640), np.uint8)
    ring[y : y + h, x : x + w] = (distance >= max(14.0, inner_r - 10.0)) & (distance <= inner_r)
    return destination, transform, inner.astype(bool), ring.astype(bool)


def _tray_luminance_residual(lab: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Remove smooth directional shading across a concave bowl interior."""
    yy, xx = np.nonzero(mask)
    design = np.column_stack((xx.astype(np.float32), yy.astype(np.float32), np.ones(len(xx), np.float32)))
    coef, *_ = np.linalg.lstsq(design, lab[yy, xx, 0], rcond=None)
    resid = np.zeros(mask.shape, np.float32)
    resid[yy, xx] = np.abs(lab[yy, xx, 0] - design @ coef)
    return resid


def _colored_tray_empty(image: np.ndarray, area: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Verify a coloured physical bowl interior is uniformly empty without requiring neutral grey."""
    values = image[area].astype(np.float32)
    if len(values) < 200:
        raise ValueError("实体盘内部区域不足，无法检查遮挡")
    med_bgr = np.median(values, axis=0)
    if min(med_bgr) < 28 or max(med_bgr) > 240:
        raise ValueError("实体盘过暗或过曝，无法确认空盘")
    x, y, w, h = cv2.boundingRect(area.astype(np.uint8))
    tile = image[y : y + h, x : x + w]
    mask = area[y : y + h, x : x + w]
    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB).astype(np.float32)
    med_lab = np.median(lab[mask], axis=0)
    if med_lab[0] < 40:
        raise ValueError("实体盘过暗，无法确认空盘")
    de_ab = np.hypot(lab[:, :, 1] - med_lab[1], lab[:, :, 2] - med_lab[2])
    resid_l = _tray_luminance_residual(lab, mask)
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    edge = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    chroma_bad = (mask & (de_ab > 10.0)).astype(np.uint8)
    _, _, c_stats, _ = cv2.connectedComponentsWithStats(chroma_bad)
    if float(chroma_bad[mask].mean()) > 0.025 or np.any(c_stats[1:, cv2.CC_STAT_AREA] >= 30):
        raise ValueError("实体盘内有物体或异色遮挡")

    sharp_bad = (
        (mask & ((de_ab > 10.0) | (resid_l > 22.0))) | (eroded & (edge > 22))
    ).astype(np.uint8)
    _, _, s_stats, _ = cv2.connectedComponentsWithStats(sharp_bad)
    if float(sharp_bad[mask].mean()) > 0.035 or np.any(s_stats[1:, cv2.CC_STAT_AREA] >= 35):
        raise ValueError("实体盘内有物体、阴影或遮挡")
    return med_bgr, med_lab


def _colored_tray_objects(
    image: np.ndarray, area: np.ndarray, ring: np.ndarray, transform: np.ndarray, cfg: dict,
) -> list[dict]:
    """Segment discrete stones resting inside a coloured physical tray."""
    x, y, w, h = cv2.boundingRect(area.astype(np.uint8))
    tile = image[y : y + h, x : x + w]
    mask = area[y : y + h, x : x + w]
    ring_m = ring[y : y + h, x : x + w]
    if mask.sum() < 200:
        return []
    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_pixels = lab[ring_m] if ring_m.sum() >= 120 else lab[mask]
    bowl_lab = np.median(ref_pixels, axis=0)
    de_ab = np.hypot(lab[:, :, 1] - bowl_lab[1], lab[:, :, 2] - bowl_lab[2])
    de_lab = np.linalg.norm(lab - bowl_lab, axis=2)
    fg = (mask & ((de_ab > 10.0) | (de_lab > 28.0))).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, vision._KERNEL)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, vision._KERNEL, iterations=2)

    full_fg = np.zeros(area.shape, np.uint8)
    full_fg[y : y + h, x : x + w] = fg
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    color_masks = {
        c: vision._stone_masks(image, hsv, c, cfg, overhead=True)[0]
        for c in ("green", "red", "brown")
    }
    found = []
    for contour in cv2.findContours(full_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        c_area = cv2.contourArea(contour)
        if c_area < 40:
            continue
        region = cv2.drawContours(np.zeros_like(full_fg), [contour], -1, 255, -1)
        votes = sorted((cv2.countNonZero(region & m) / max(1, cv2.countNonZero(region)), c) for c, m in color_masks.items())
        best_share, best_color = votes[-1]
        color = best_color if best_share >= 0.35 else "neutral"
        try:
            shape = vision._project_contour(contour, transform)
            center = vision._centroid(shape)
            radius = float(np.linalg.norm(shape[:, 0, :] - center, axis=1).max())
            if not 4 <= radius <= 27.5 or not vision._compact(shape):
                continue
            rem = area & ~cv2.dilate(region, vision._KERNEL, iterations=3).astype(bool)
            if rem.sum() >= 200:
                _colored_tray_empty(image, rem)
        except ValueError:
            continue
        uv = cv2.perspectiveTransform(np.float32([[center]]), np.linalg.inv(transform))[0, 0]
        found.append({
            "kind": "stone",
            "color": color,
            "uv": uv.tolist(),
            "xy": list(center),
            "radius_mm": radius,
            "outer_radius_mm": radius,
        })
    return found


def require_empty(image: np.ndarray, cfg: dict) -> None:
    """Check the entire reserved footprint before authorising a pickup or transfer."""
    vision._check_frame(image)
    if _colored_trays_enabled(cfg):
        _, _, inner, _ = _tray_inner_area(cfg)
        _colored_tray_empty(image, inner)
        return
    _, _, area = _area(cfg)
    _neutral(image, area, cfg)


def inspect_slots(image: np.ndarray, runtime_cfg: dict) -> list[dict]:
    """Inspect each corrected tile independently. Occupancy is not delivery evidence."""
    return _inspect_slots(image, runtime_cfg, pre_pick=False)


def observed_slots(image: np.ndarray, runtime_cfg: dict) -> list[dict]:
    """Report positive evidence of occupancy before picking, including a standalone B point.

    A covered slot is unknown, never evidence of an object or a successful delivery.
    """
    return _inspect_slots(image, runtime_cfg, pre_pick=True)


def lighting_only(slot: dict) -> bool:
    """A measured lighting ambiguity is neither an obstacle nor a landing receipt."""
    return slot.get("state") == "unknown" and slot.get("obstruction") is False


def target_issue(table: dict, slots: list[dict]) -> str:
    """Bind R1 to its printed number and reject obstacles without requiring a blank image."""
    target = table["fixed_drop"]["xy"]
    rows = [row for row in slots if row.get("xy") == target]
    if any(row.get("state") == "occupied" for row in rows):
        return "落点已被占用" if table.get("destinations") else "B 点已被占用，请先清空落点。"
    if table.get("board_model") == "u_r1":
        expected = next((s["id"] for s in table.get("destinations") or [] if s["xy"] == target), None)
        row = rows[0] if len(rows) == 1 else {}
        if expected is None or row.get("id") != expected or sum(s.get("id") == expected for s in slots) != 1:
            return "落点编号或坐标不匹配，无法核对空闲区域。"
        if row.get("state") != "empty" and not lighting_only(row):
            return "目标落点有遮挡或画面无效，请检查落点是否空闲。"
    return ""


def _isolated_objects(
    image: np.ndarray, area: np.ndarray, transform: np.ndarray, cfg: dict, color: str | None,
) -> list[dict]:
    """Require a sharp, closed outline and a clear surround inside the footprint."""
    if color is None:
        # A dark neutral stone may have no useful hue. Reject penumbrae and
        # silhouettes extending in from outside the slot, such as the arm.
        background = np.median(image[area], axis=0)
        if not vision._neutral_background(background, cfg, "front_place"):
            return []
        mask = np.zeros(area.shape, np.uint8)
        mask[area] = (background - image[area]).min(axis=1) > 32
        interior = cv2.erode(area.astype(np.uint8), vision._KERNEL)
    else:
        mask = vision.target_pixels(image, color, cfg).astype(np.uint8)
        interior = area
    found = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(contour) < 40 or not interior[contour[:, 0, 1], contour[:, 0, 0]].all():
            continue
        try:
            item = vision._item(
                image, contour, None, transform, "stone", color or "neutral", fixed_pick=color is not None,
            )
            u, v = np.rint(item["uv"]).astype(int)
            if not mask[v, u]:
                continue
            region = cv2.drawContours(np.zeros_like(mask), [contour], -1, 1, -1)
            _neutral(image, area & ~cv2.dilate(region, vision._KERNEL, iterations=3).astype(bool), cfg)
        except ValueError:
            continue
        found.append(item)
    return found


def _visible_obstruction(image: np.ndarray, area: np.ndarray, cfg: dict) -> bool:
    """Look for physical edges or material in a non-uniform R1 landing circle.

    Broad neutral ramps from a light or shadow can cross the entire circle.
    Use local contrast inside the footprint, never the printed perimeter.
    """
    x, y, w, h = cv2.boundingRect(area.astype(np.uint8))
    tile = image[y:y + h, x:x + w]
    mask = area[y:y + h, x:x + w]
    if mask.sum() < 200:
        return True
    bg = np.median(tile[mask], axis=0)
    if not vision._neutral_background(bg, cfg, "front_place"):
        return True
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    inner = cv2.erode(mask.astype(np.uint8), None, borderValue=0).astype(bool)
    edge = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, None)
    # Apply the same contrast, chroma and connected area criteria as _neutral
    # to sharp silhouettes, retaining colour even on a clipped background.
    marked = (inner & (edge > 24)) | (mask & (np.ptp(tile, axis=2) > 0.095 * tile.max(axis=2)))
    stats = cv2.connectedComponentsWithStats(marked.astype(np.uint8))[2]
    return bool(np.any(stats[1:, cv2.CC_STAT_AREA] >= 8))


def _inspect_slots(image: np.ndarray, runtime_cfg: dict, *, pre_pick: bool) -> list[dict]:
    vision._check_frame(image)
    table = runtime_cfg["table"]
    zones = runtime_cfg.get("drop_zones", {})
    slots = table.get("destinations") or []
    if pre_pick and not slots and table.get("fixed_drop"):
        slots = [{"id": 1, "xy": table["fixed_drop"]["xy"]}]
        zones = {1: runtime_cfg["place"]}
    result = []
    for slot in slots:
        row = {"id": slot["id"], "xy": list(slot["xy"]), "state": "unknown"}
        result.append(row)
        plane = zones.get(slot["id"])
        check_obstacles = pre_pick and table.get("board_model") == "u_r1"
        reason = runtime_cfg.get("unverified_slots", {}).get(slot["id"])
        if reason:
            row["reason"] = reason
            if not check_obstacles:
                continue
        if plane is None:
            continue
        cfg = {**runtime_cfg, "place": plane, "table": {**table, "fixed_drop": {"xy": slot["xy"]}}}
        colored_trays = _colored_trays_enabled(cfg)
        if colored_trays:
            _, transform, inner, ring = _tray_inner_area(cfg, geometry_only=check_obstacles)
            area = inner
        else:
            _, transform, area = _area(cfg, geometry_only=check_obstacles)
            ring = area
        if reason:
            # Even on a locally overexposed tile, check for a real obstruction.
            # Never infer vacancy or a successful deposit from clipped pixels.
            quality = runtime_cfg.get("drop_quality", {}).get(slot["id"], {})
            if colored_trays:
                try:
                    _colored_tray_empty(image, area)
                    row["obstruction"] = bool(quality.get("pale_obstruction"))
                except ValueError:
                    row["obstruction"] = True
            else:
                row["obstruction"] = bool(quality.get("pale_obstruction")) or _visible_obstruction(image, area, cfg)
            continue
        if colored_trays:
            try:
                _colored_tray_empty(image, area)
            except ValueError:
                pass
            else:
                row["state"] = "empty"
                continue
            found = _colored_tray_objects(image, area, ring, transform, cfg)
            if len(found) == 1:
                item = found[0]
                row.update(state="occupied", observed_xy=item["xy"], radius_mm=item["radius_mm"])
                if item["color"] in vision.COLORS:
                    row["color"] = item["color"]
            elif check_obstacles:
                row["obstruction"] = True
            continue
        try:
            _neutral(image, area, cfg)
        except ValueError:
            pass
        else:
            row["state"] = "empty"
            continue
        # A shadow, a covered camera or an object crossing the footprint
        # cannot prove either vacancy or the position of a previous stone.
        found = [
            obj for color in vision.COLORS for obj in _isolated_objects(image, area, transform, cfg, color)
        ]
        if pre_pick and not found:
            found = _isolated_objects(image, area, transform, cfg, None)
        if len(found) == 1:
            item = found[0]
            row.update(state="occupied", observed_xy=item["xy"], radius_mm=item["radius_mm"])
            if item["color"] in vision.COLORS:
                row["color"] = item["color"]
        elif check_obstacles:
            row["obstruction"] = bool(found) or _visible_obstruction(image, area, cfg)
    return result


def landed_center(before: np.ndarray, after: np.ndarray, cfg: dict, original_stone: dict) -> list[float]:
    """Verify a newly arrived stone independently of the pickup and wrist evidence."""
    color = original_stone["color"]
    vision._check_frame(before)
    mask = vision.target_pixels(after, color, cfg)
    colored_trays = _colored_trays_enabled(cfg)
    if colored_trays:
        destination, transform, area, _ = _tray_inner_area(cfg)
        old = _colored_tray_empty(before, area)[0]
    else:
        destination, transform, area = _area(cfg)
        old = _neutral(before, area, cfg)
    changed = np.max(cv2.absdiff(before, after), axis=2) > 20
    # Include the edge band around B. Pixels outside the rectified placement tile
    # may be on a different exposure, including a white board around the tile.
    zone = np.zeros(area.shape, np.uint8)
    cv2.fillConvexPoly(zone, np.rint(np.asarray(cfg["place"])[:4, :2]).astype(np.int32), 1)
    contours, hierarchy = cv2.findContours(zone & mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    matches = []
    for i, contour in enumerate(contours):
        if hierarchy[0, i, 3] >= 0 or cv2.contourArea(contour) < 40:
            continue
        region = np.zeros_like(area, dtype=np.uint8)
        cv2.drawContours(region, [contour], -1, 1, -1)
        inside = region.astype(bool)
        if not np.any(inside & area & changed):
            continue
        if np.mean((mask & changed)[inside]) < 0.8 or np.any(inside & ~area):
            raise ValueError("B 点玉石变化不足、遮挡或轮廓越界")
        item = vision._item(after, contour, None, transform, "stone", color)
        u, v = np.rint(item["uv"]).astype(int)
        if not mask[v, u] or abs(item["radius_mm"] - original_stone["radius_mm"]) > 4:
            raise ValueError("B 点目标中心或尺寸与抓取的玉石不符")
        matches.append((item, region))
    if len(matches) != 1:
        raise ValueError("B 点未发现唯一新增的同色玉石")
    landed, region = matches[0]
    error = math.dist(landed["xy"], destination["xy"])
    if error + landed["radius_mm"] + cfg["table"]["uncertainty_mm"] >= destination["radius_mm"]:
        raise ValueError(f"玉石偏离 B 点 {error:.1f} mm，超出落点范围")
    free = area & ~cv2.dilate(region, vision._KERNEL, iterations=3).astype(bool)
    new = _colored_tray_empty(after, free)[0] if colored_trays else _neutral(after, free, cfg)
    if max(np.abs(old - new)) > 20:
        raise ValueError("B 点背景变化过大，无法核实落点")
    return landed["xy"]
