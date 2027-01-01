"""Residual white balance for R1 instance colour votes after prepare_front."""

from __future__ import annotations

import cv2
import numpy as np

from . import color_vision, table_vision
from .board_model import is_printed

_IDENTITY = [1.0, 1.0, 1.0]


def _measure(
    tile: np.ndarray,
    profile: dict,
    occlusion: np.ndarray | None = None,
    glare: np.ndarray | None = None,
) -> dict:
    # prepare_front has already normalised exposure and applied the operator's
    # manual channel gains. Remove those gains for *measurement* only.
    expected = np.asarray(profile["gain_bgr"], dtype=np.float32)
    balanced = tile.astype(np.float32) / expected
    level = balanced.mean(axis=2)
    target = profile["target_gray"]
    contrast = cv2.morphologyEx(tile, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    # Reject printed boundaries, coloured stones, shadows and saturated highlights.
    neutral = (
        (contrast.max(axis=2) <= 16)
        & (level >= max(55, 0.65 * target))
        & (level <= min(235, 1.65 * target))
        & (tile.max(axis=2) < 245)
        & (100 * np.ptp(balanced, axis=2) <= min(profile["max_cast_pct"], 20) * level)
    )
    visible = np.ones_like(neutral) if occlusion is None else occlusion == 0
    if glare is not None:
        visible &= glare == 0
    neutral &= visible
    height, width = level.shape
    patches = []
    for row in range(3):
        for col in range(3):
            area = np.s_[
                height * row // 3 : height * (row + 1) // 3, width * col // 3 : width * (col + 1) // 3
            ]
            valid = neutral[area]
            if visible[area].mean() >= 0.35 and valid.sum() >= 0.35 * visible[area].sum():
                patches.append(np.median(balanced[area][valid], axis=0))
    glare_mask = glare if glare is not None and np.any(glare != 0) else None
    glare_stats = table_vision.effective_clip_stats(tile, glare_mask)
    clip = float(glare_stats["effective_clip_pct"]) if glare_mask is not None else table_vision._clip_pct(tile)
    report = {
        "ok": False,
        "gain_bgr": _IDENTITY.copy(),
        "coverage_pct": round(100 * float(neutral.mean()), 2),
        "patches": len(patches),
        "clip_pct": round(clip, 2),
        "raw_clip_pct": round(float(glare_stats["raw_clip_pct"]), 2),
        "glare_area_px": int(glare_stats["glare_px"]),
        "effective_area_px": int(glare_stats["effective_px"]),
    }
    if glare_mask is not None and glare_stats["insufficient"]:
        return {**report, "reason": "反光覆盖过大，有效区域不足"}
    if clip > profile["max_clip_pct"]:
        return {**report, "reason": "分区过曝"}
    if len(patches) < 5 or visible.mean() < 0.5 or neutral.sum() < 0.35 * visible.sum():
        return {**report, "reason": "底板中性区域不足，可能偏色、光照不足或被遮挡"}

    # Give each patch equal weight. A large stone in one patch should not
    # contribute a white point for its neighbours.
    samples = np.asarray(patches, dtype=np.float64)
    levels = samples.mean(axis=1)
    ratios = samples / levels[:, None]
    point = np.median(ratios, axis=0)
    cast = float(100 * np.ptp(point))
    uniformity = float(100 * np.ptp(levels) / np.median(levels))
    report.update(
        gray_bgr=np.median(samples * expected, axis=0).round(2).tolist(),
        cast_pct=round(cast, 2),
        spread_pct=round(uniformity, 2),
    )
    if uniformity > 25 or np.ptp(ratios, axis=0).max() > 0.06:
        return {**report, "reason": "分区亮度或色偏不均匀"}
    gains = point.mean() / point
    if np.abs(gains - 1).max() > 0.12:
        return {**report, "reason": "分区偏色超出微调范围"}
    if cast > 2:
        report["gain_bgr"] = gains.round(5).tolist()
    return {**report, "ok": True, "reason": ""}


def calibrate(view: np.ndarray, runtime: dict, *, pick_occlusion: np.ndarray | None = None) -> dict:
    """Measure independent residual casts in the rectified pick and landing tiles.

    This report concerns colour classification only. It cannot clear a failed
    lighting check, an unverified slot or an occupied landing site.
    """
    color_vision._check_frame(view)
    table = runtime["table"]
    if not is_printed(table):
        return {"ok": False, "reason": "分区校色仅适用于 R1/R2 底板。", "zones": {}}
    zones = {}
    unverified = runtime.get("unverified_slots", {})
    drops = runtime.get("drop_zones", {})
    for index in range(4):
        name = f"drop_{index}" if index else "pick"
        survey = drops.get(index, drops.get(str(index))) if index else runtime.get("pick")
        reason = unverified.get(index) or unverified.get(str(index))
        if not reason and survey is None:
            reason = "缺少底板分区定位"
        if reason:
            zones[name] = {"ok": False, "reason": reason, "gain_bgr": _IDENTITY.copy()}
            continue
        # Match the same integer pixels as table_vision._zone_view.
        points = np.rint(np.asarray(survey)[:4, :2]).astype(np.int32)
        x, y, w, h = cv2.boundingRect(points)
        if min(w, h) < 15 or x < 0 or y < 0 or x + w > view.shape[1] or y + h > view.shape[0]:
            zones[name] = {"ok": False, "reason": "分区超出图像", "gain_bgr": _IDENTITY.copy()}
            continue
        context = "front_place" if index else "front_pick"
        area = np.s_[y : y + h, x : x + w]
        if index and table.get("colored_trays"):
            zones[name] = {
                "ok": True,
                "reason": "",
                "gain_bgr": _IDENTITY.copy(),
                "colored_tray": True,
                "box": [x, y, w, h],
            }
            continue
        occlusion = pick_occlusion[area] if not index and pick_occlusion is not None else None
        glare = runtime["_glare"][area] if (not index and "_glare" in runtime) else None
        report = _measure(view[area], table["profiles"][context], occlusion, glare)
        zones[name] = {**report, "box": [x, y, w, h]}
    problems = [f"{key} · {zone['reason']}" for key, zone in zones.items() if not zone["ok"]]
    return {"ok": not problems, "reason": "、".join(problems), "zones": zones}


def corrected(view: np.ndarray, report: dict) -> np.ndarray:
    """Return a copy for colour votes only. Never change the model input."""
    result = view.copy()
    for zone in report["zones"].values():
        if not zone["ok"] or zone["gain_bgr"] == _IDENTITY:
            continue
        x, y, w, h = zone["box"]
        area = np.s_[y : y + h, x : x + w]
        result[area] = table_vision.corrected_preview(view[area], zone)
    return result
