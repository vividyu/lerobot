"""Evidence for a nominated, bare-board destination in the rectified overhead image."""

from __future__ import annotations

import math

import cv2
import numpy as np

from . import color_vision as vision, r1_tray
from .board_model import is_printed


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
    return r1_tray.enabled(cfg.get("table"))


def _tray_inner_area(cfg: dict, *, geometry_only: bool = False) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Return destination, pixel->mm transform, full inner mask (<= Rin) and ring annulus mask."""
    destination, transform, _, _, full_inner, ring, _, _, _ = _tray_geometry_masks(
        cfg, geometry_only=geometry_only
    )
    return destination, transform, full_inner, ring


def _tray_geometry_masks(
    cfg: dict, *, geometry_only: bool = False,
) -> tuple[dict, np.ndarray, r1_tray.TraySpec, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build consistent sub-region masks around one numbered R1 physical tray."""
    destination, transform, _ = _area(cfg, geometry_only=geometry_only)
    table = cfg["table"]
    tray = r1_tray.resolve_tray(table, xy=destination["xy"], require_confirmed=False)
    # Expand past Rout so the circular rim transition and surrounding board ring stay covered.
    cx, cy = destination["xy"]
    pad_mm = tray.outer_radius_mm + 13.0
    corners = np.float32([
        [cx - pad_mm, cy - pad_mm], [cx + pad_mm, cy - pad_mm],
        [cx + pad_mm, cy + pad_mm], [cx - pad_mm, cy + pad_mm],
    ])
    proj = cv2.perspectiveTransform(corners[None], np.linalg.inv(transform))[0]
    x0 = max(0, int(math.floor(float(proj[:, 0].min()))))
    y0 = max(0, int(math.floor(float(proj[:, 1].min()))))
    x1 = min(640, int(math.ceil(float(proj[:, 0].max()))) + 1)
    y1 = min(480, int(math.ceil(float(proj[:, 1].max()))) + 1)
    uv = np.indices((y1 - y0, x1 - x0), dtype=np.float32)[::-1].transpose(1, 2, 0) + np.float32([x0, y0])
    xy = cv2.perspectiveTransform(uv, transform)
    rel = xy - np.float32(destination["xy"])
    dist_tile = np.linalg.norm(rel, axis=2)

    core_r = tray.inner_sample_radius_mm
    inner_r = tray.inner_radius_mm
    outer_r = tray.outer_radius_mm

    dist_full = np.full((480, 640), 1e6, np.float32)
    dist_full[y0:y1, x0:x1] = dist_tile
    core = dist_full <= core_r
    full_inner = dist_full <= inner_r
    ring = (dist_full >= max(core_r + 1.0, inner_r - 7.0)) & (dist_full <= max(inner_r + 1.0, outer_r - 2.0))
    rim_band = (dist_full >= max(core_r, inner_r - 4.0)) & (dist_full <= outer_r + 3.5)
    surround = (dist_full >= outer_r + 4.0) & (dist_full <= outer_r + 12.5)
    return destination, transform, tray, core, full_inner, ring, rim_band, surround, dist_full


def _tray_luminance_residual(lab: np.ndarray, mask: np.ndarray, dist: np.ndarray | None = None) -> np.ndarray:
    """Remove smooth directional + radial shading across a concave curved bowl interior."""
    yy, xx = np.nonzero(mask)
    cols = [xx.astype(np.float32), yy.astype(np.float32), np.ones(len(xx), np.float32)]
    if dist is not None:
        r = dist[yy, xx].astype(np.float32)
        cols.extend([r, r * r * 0.01])
    design = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(design, lab[yy, xx, 0], rcond=None)
    resid = np.zeros(mask.shape, np.float32)
    resid[yy, xx] = np.abs(lab[yy, xx, 0] - design @ coef)
    return resid


def _check_tray_presence(
    image: np.ndarray,
    destination: dict,
    transform: np.ndarray,
    tray: r1_tray.TraySpec,
    core: np.ndarray,
    rim_band: np.ndarray,
    surround: np.ndarray,
    dist_full: np.ndarray,
) -> tuple[bool, str, str]:
    """Verify independent physical evidence that the numbered bowl is present at its calibrated center.

    Returns (present, visibility, reason). Rejects uniform flat covers (even square box fills),
    missing bowls (bare board), dark/clipped covers, and visibly shifted bowls.
    """
    union = core | rim_band | surround
    if union.sum() < 400 or core.sum() < 150 or surround.sum() < 150:
        return False, "unreadable", f"{tray.id} 号实体盘视野不完整，无法确认盘在位"
    x, y, w, h = cv2.boundingRect(union.astype(np.uint8))
    tile = image[y : y + h, x : x + w]
    core_m = core[y : y + h, x : x + w]
    rim_m = rim_band[y : y + h, x : x + w]
    surr_m = surround[y : y + h, x : x + w]
    dist_m = dist_full[y : y + h, x : x + w]

    # Reject dark/clipped covers immediately as visibility loss.
    core_vals = tile[core_m].astype(np.float32)
    if float(np.median(core_vals)) < 28.0 or float(np.median(core_vals.max(axis=1))) > 245.0:
        return False, "dark" if float(np.median(core_vals)) < 28.0 else "overexposed", f"{tray.id} 号实体盘过暗或过曝"

    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB).astype(np.float32)
    cgrad = cv2.morphologyEx(tile, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(axis=2)

    uv = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0) + np.float32([x, y])
    xy = cv2.perspectiveTransform(uv, transform)
    rel = xy - np.float32(destination["xy"])
    angles = np.degrees(np.arctan2(rel[:, :, 1], rel[:, :, 0])) % 360.0

    # Check 8 angular sectors (4 cardinal + 4 tighter ±12° diagonal cones). A square cover aligned
    # to ±Rout has its corners at >= 1.22*Rout along the 4 diagonal cones (outside rim_band), while
    # a real circular coloured bowl exhibits rim gradient AND chromatic separation against the neutral board.
    body_r_lo = max(10.0, tray.inner_sample_radius_mm * 0.5)
    body_r_hi = max(tray.inner_radius_mm, tray.outer_radius_mm - 1.5)
    body_m = (dist_m >= body_r_lo) & (dist_m <= body_r_hi)
    good_sectors = 0
    good_diagonals = 0
    chroma_sectors = 0
    for idx in range(8):
        half_w = 12.0 if idx % 2 == 1 else 22.5
        lo = idx * 45.0 - half_w
        hi = idx * 45.0 + half_w
        if lo < 0:
            sec = (angles >= lo + 360.0) | (angles < hi)
        else:
            sec = (angles >= lo) & (angles < hi)
        b_sec = sec & body_m
        r_sec = sec & rim_m
        s_sec = sec & surr_m
        if b_sec.sum() < 10 or r_sec.sum() < 10 or s_sec.sum() < 10:
            continue
        b_lab = np.median(lab[b_sec], axis=0)
        s_lab = np.median(lab[s_sec], axis=0)
        de_lab = float(np.linalg.norm(b_lab - s_lab))
        de_ab = float(math.hypot(b_lab[1] - s_lab[1], b_lab[2] - s_lab[2]))
        rim_edge = float(np.percentile(cgrad[r_sec], 92))
        if de_ab >= 4.5:
            chroma_sectors += 1
        # Must show BOTH real circular rim edge AND material contrast vs outer board.
        sector_ok = rim_edge >= 8.0 and (de_lab >= 10.0 or de_ab >= 5.5)
        if sector_ok:
            good_sectors += 1
            if idx % 2 == 1:
                good_diagonals += 1

    if good_sectors < 6 or good_diagonals < 3 or chroma_sectors < 5:
        return (
            False,
            "occluded",
            f"{tray.id} 号实体盘未确认在位（外沿轮廓支撑 {good_sectors}/8，斜向 {good_diagonals}/4，"
            f"色差支撑 {chroma_sectors}/8，可能缺盘、移位或被遮挡）",
        )
    return True, "ok", ""


def _colored_tray_empty(
    image: np.ndarray,
    area: np.ndarray,
    *,
    full_inner: np.ndarray | None = None,
    dist_full: np.ndarray | None = None,
    wall_ring: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Verify a coloured physical bowl interior (core + full inner band up to Rin) is empty."""
    values = image[area].astype(np.float32)
    if len(values) < 200:
        raise ValueError("实体盘内部区域不足，无法检查遮挡")
    med_bgr = np.median(values, axis=0)
    if min(med_bgr) < 28 or max(med_bgr) > 240:
        raise ValueError("实体盘过暗或过曝，无法确认空盘")
    check_mask = full_inner if full_inner is not None and full_inner.sum() >= 200 else area
    union_mask = check_mask | wall_ring if wall_ring is not None else check_mask
    x, y, w, h = cv2.boundingRect(union_mask.astype(np.uint8))
    tile = image[y : y + h, x : x + w]
    core_m = area[y : y + h, x : x + w]
    full_m = check_mask[y : y + h, x : x + w]
    dist_m = dist_full[y : y + h, x : x + w] if dist_full is not None else None
    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB).astype(np.float32)
    med_lab = np.median(lab[core_m], axis=0)
    if med_lab[0] < 40:
        raise ValueError("实体盘过暗，无法确认空盘")
    # Guard against a large centred stone completely filling the bottom core disk:
    # compare core chroma against the bowl's own outer wall ring (which stays uncovered).
    if wall_ring is not None:
        wall_m = wall_ring[y : y + h, x : x + w]
        if wall_m.sum() >= 100:
            wall_lab = np.median(lab[wall_m], axis=0)
            if math.hypot(med_lab[1] - wall_lab[1], med_lab[2] - wall_lab[2]) > 7.5:
                raise ValueError("实体盘中心与盘壁色差明显，盘内已有物体")
            # Anchor colour deviation against the bowl wall so a half-filled core cannot average out.
            ref_lab = wall_lab
        else:
            ref_lab = med_lab
    else:
        ref_lab = med_lab
    de_ab = np.hypot(lab[:, :, 1] - ref_lab[1], lab[:, :, 2] - ref_lab[2])
    resid_core = _tray_luminance_residual(lab, core_m)
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    edge = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    eroded_core = cv2.erode(core_m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    chroma_core = (core_m & (de_ab > 10.0)).astype(np.uint8)
    _, _, c_stats, _ = cv2.connectedComponentsWithStats(chroma_core)
    if float(chroma_core[core_m].mean()) > 0.025 or np.any(c_stats[1:, cv2.CC_STAT_AREA] >= 30):
        raise ValueError("实体盘内有物体或异色遮挡")

    sharp_core = (
        (core_m & ((de_ab > 10.0) | (resid_core > 22.0))) | (eroded_core & (edge > 22))
    ).astype(np.uint8)
    _, _, s_stats, _ = cv2.connectedComponentsWithStats(sharp_core)
    if float(sharp_core[core_m].mean()) > 0.035 or np.any(s_stats[1:, cv2.CC_STAT_AREA] >= 35):
        raise ValueError("实体盘内有物体、阴影或遮挡")

    # Also inspect the outer inner-wall annulus (core_r < r <= Rin) so off-centre / edge stones
    # near the bowl wall are never missed while smooth curved-wall shading stays tolerated.
    outer_inner = full_m & ~core_m
    if outer_inner.sum() >= 60:
        resid_full = _tray_luminance_residual(lab, full_m, dist_m)
        edge_chroma = (outer_inner & (de_ab > 11.5)).astype(np.uint8)
        _, _, ec_stats, _ = cv2.connectedComponentsWithStats(edge_chroma)
        if float(edge_chroma[outer_inner].mean()) > 0.04 or np.any(ec_stats[1:, cv2.CC_STAT_AREA] >= 25):
            raise ValueError("实体盘内边缘带检测到物体或异色遮挡")
        edge_lum = (outer_inner & (resid_full > 28.0)).astype(np.uint8)
        _, _, el_stats, _ = cv2.connectedComponentsWithStats(edge_lum)
        if float(edge_lum[outer_inner].mean()) > 0.05 or np.any(el_stats[1:, cv2.CC_STAT_AREA] >= 35):
            raise ValueError("实体盘内边缘带检测到异物或阴影遮挡")
    return med_bgr, med_lab


def _colored_tray_objects(
    image: np.ndarray, area: np.ndarray, ring: np.ndarray, transform: np.ndarray, cfg: dict,
    *, core: np.ndarray | None = None,
) -> list[dict]:
    """Segment discrete stones resting inside the full effective interior (<= Rin) of a coloured tray."""
    union = area | ring
    x, y, w, h = cv2.boundingRect(union.astype(np.uint8))
    tile = image[y : y + h, x : x + w]
    mask = area[y : y + h, x : x + w]
    ring_m = ring[y : y + h, x : x + w]
    if mask.sum() < 200:
        return []
    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_pixels = lab[ring_m] if ring_m.sum() >= 100 else lab[mask]
    bowl_lab = np.median(ref_pixels, axis=0)
    de_ab = np.hypot(lab[:, :, 1] - bowl_lab[1], lab[:, :, 2] - bowl_lab[2])
    de_lab = np.linalg.norm(lab - bowl_lab, axis=2)
    fg = (mask & ((de_ab > 7.5) | (de_lab > 18.0))).astype(np.uint8) * 255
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
    check_base = core if core is not None else area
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
            rem = check_base & ~cv2.dilate(region, vision._KERNEL, iterations=3).astype(bool)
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
        dest, transform, tray, core, full_inner, ring, rim_band, surround, dist_full = _tray_geometry_masks(cfg)
        present, _, reason = _check_tray_presence(image, dest, transform, tray, core, rim_band, surround, dist_full)
        if not present:
            raise ValueError(reason)
        _colored_tray_empty(image, core, full_inner=full_inner, dist_full=dist_full, wall_ring=ring)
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
    if is_printed(table):
        expected = next((s["id"] for s in table.get("destinations") or [] if s["xy"] == target), None)
        row = rows[0] if len(rows) == 1 else {}
        if expected is None or row.get("id") != expected or sum(s.get("id") == expected for s in slots) != 1:
            return "落点编号或坐标不匹配，无法核对空闲区域。"
        if r1_tray.enabled(table):
            if row.get("present") is False:
                return row.get("reason") or f"{expected} 号实体盘未确认在位，请检查是否缺盘、移位或被遮挡。"
            if row.get("visibility") not in (None, "ok"):
                return row.get("reason") or f"{expected} 号实体盘画面不可用，无法确认空盘。"
            if row.get("state") != "empty":
                return row.get("reason") or f"{expected} 号实体盘无法确认空闲，请检查盘内状态。"
            return ""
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
        check_obstacles = pre_pick and is_printed(table)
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
            dest, transform, tray, core, full_inner, ring, rim_band, surround, dist_full = _tray_geometry_masks(
                cfg, geometry_only=check_obstacles
            )
            area = full_inner
        else:
            _, transform, area = _area(cfg, geometry_only=check_obstacles)
            ring = area
        if reason:
            # Even on a locally overexposed tile, check for a real obstruction.
            # Never infer vacancy or a successful deposit from clipped pixels.
            quality = runtime_cfg.get("drop_quality", {}).get(slot["id"], {})
            if colored_trays:
                present, vis, pres_reason = _check_tray_presence(
                    image, dest, transform, tray, core, rim_band, surround, dist_full
                )
                row.update(present=present, occupancy="unknown", visibility="overexposed")
                if not present:
                    row["obstruction"] = True
                    row["reason"] = pres_reason or reason
                else:
                    try:
                        _colored_tray_empty(image, core, full_inner=full_inner, dist_full=dist_full)
                        row["obstruction"] = bool(quality.get("pale_obstruction"))
                    except ValueError:
                        row["obstruction"] = True
            else:
                row["obstruction"] = bool(quality.get("pale_obstruction")) or _visible_obstruction(image, area, cfg)
            continue
        if colored_trays:
            present, vis, pres_reason = _check_tray_presence(
                image, dest, transform, tray, core, rim_band, surround, dist_full
            )
            row.update(present=present, occupancy="unknown", visibility=vis)
            if not present:
                row["reason"] = pres_reason
                if check_obstacles:
                    row["obstruction"] = True
                continue
            try:
                _colored_tray_empty(image, core, full_inner=full_inner, dist_full=dist_full, wall_ring=ring)
            except ValueError as exc:
                row["reason"] = str(exc)
            else:
                row.update(state="empty", occupancy="empty", reason="")
                continue
            found = _colored_tray_objects(image, full_inner, ring, transform, cfg, core=core)
            if len(found) == 1:
                item = found[0]
                row.update(
                    state="occupied",
                    occupancy="occupied",
                    observed_xy=item["xy"],
                    radius_mm=item["radius_mm"],
                    reason="",
                )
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
        destination, transform, tray, core, area, ring, rim_band, surround, dist_full = _tray_geometry_masks(cfg)
        present, _, reason = _check_tray_presence(before, destination, transform, tray, core, rim_band, surround, dist_full)
        if not present:
            raise ValueError(reason)
        old = _colored_tray_empty(before, core, full_inner=area, dist_full=dist_full, wall_ring=ring)[0]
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
