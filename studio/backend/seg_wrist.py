"""Wrist YOLO-Seg inference on the current raw exposure."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from . import color_vision, contest_stones


def active_model(segmenter: Any, *, pregrasp_color: str | None = None) -> str:
    """Use the selected pickup model only for its supported colours."""
    if segmenter is None or not hasattr(segmenter, "active_wrist"):
        return "opencv"
    model_id = str(segmenter.active_wrist() or "opencv")
    if model_id != "opencv" and hasattr(segmenter, "wrist_pick_colors"):
        colors = segmenter.wrist_pick_colors(model_id)
        if colors and pregrasp_color not in colors:
            return "opencv"
    return model_id


def inspect_wrist_yolo(
    raw_frame: np.ndarray | None,
    norm_frame: np.ndarray,
    color: str,
    box: np.ndarray | None = None,
    cfg: dict | None = None,
    segmenter: Any = None,
    *,
    delivery: bool = False,
    pick_align: bool = False,
    pregrasp: bool = False,
    descent_reference_area: float | None = None,
) -> dict[str, Any] | None:
    """Run wrist YOLO-Seg on the raw wrist exposure when a wrist model is active.

    Returns None when wrist segmentation is set to 'opencv', allowing the caller
    to fall back cleanly to the classical HSV/Lab pipeline.
    """
    use_pick = bool(pick_align and not delivery and box is None)
    model_id = active_model(segmenter, pregrasp_color=color if use_pick else None)
    if model_id == "opencv":
        return None
    scoped = bool(hasattr(segmenter, "wrist_pick_colors") and segmenter.wrist_pick_colors(model_id))
    if scoped and raw_frame is None:
        raise ValueError("夹爪抓取模型需要当前曝光的腕摄原图。")
    source = raw_frame if raw_frame is not None else norm_frame
    color_vision._check_frame(source)
    color_vision._check_frame(norm_frame)

    detections = segmenter.predict_wrist(source, model_id)
    h, w = source.shape[:2]
    obstacle_mask = np.zeros((h, w), np.uint8)
    merged = np.zeros((h, w), np.uint8)
    stone_objs: list[dict[str, Any]] = []
    for obj in detections:
        obj_color = obj.get("color")
        pts = obj.get("points") or []
        if len(pts) < 3:
            continue
        contour = np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)
        if obj_color == "obstacle":
            if float(obj.get("score", 0.0)) >= 0.35:
                cv2.drawContours(obstacle_mask, [contour], -1, 255, -1)
            continue
        score = float(obj.get("score", 0.0))
        if not 0.50 <= score <= 1.0:
            continue
        if (scoped or obj_color is not None) and obj_color != color:
            continue
        stone_objs.append({"contour": contour, "score": score})

    max_area = color_vision._wrist_area_limit(cfg, descent_reference_area if use_pick else None)
    candidates: list[dict[str, Any]] = []
    valid: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]] = []
    rejected: list[dict[str, Any]] = []

    for index, item in enumerate(stone_objs):
        contour = item["contour"]
        area = float(cv2.contourArea(contour))
        if area < 80:
            continue
        x, y, bw, bh = map(int, cv2.boundingRect(contour))
        center = color_vision._centroid(contour)
        cand_mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(cand_mask, [contour], -1, 255, -1)
        merged |= cand_mask

        entry: dict[str, Any] = {
            "index": index,
            "bbox": [x, y, bw, bh],
            "center_uv": [round(float(center[0]), 2), round(float(center[1]), 2)],
            "from_dark": False,
            "from_yolo": True,
            "yolo_score": round(item["score"], 4),
            "area": area,
            "status": "valid",
            "reject_code": "",
            "reject_reason": "",
            "failed_checks": [],
        }

        if (not use_pick and not delivery and box is None
                and not color_vision._within_wrist_aim(cfg, center, entry, False)):
            candidates.append(entry)
            continue

        if box is not None:
            u, v, width, height = box
            if x + bw <= u or x >= u + width or y + bh <= v or y >= v + height:
                entry.update(status="ignored", reject_code="outside_box", reject_reason="位于夹持检测框外")
                candidates.append(entry)
                continue
            if x < u or y < v or x + bw > u + width or y + bh > v + height:
                entry["failed_checks"].append(("box_overflow", "同色轮廓越过夹持检测框"))
            elif area < width * height * 0.025:
                entry.update(status="ignored", reject_code="small_in_box", reject_reason="夹持框内面积不足")
                candidates.append(entry)
                continue

        if cv2.countNonZero(cand_mask & obstacle_mask) > 0:
            entry["failed_checks"].append(("obstacle_overlap", "夹爪画面中目标与障碍物重叠"))
        if use_pick and area > max_area:
            entry["failed_checks"].append(("clipped_or_large", "夹爪画面中目标面积过大"))
        if not use_pick:
            # Holding and release verification still need complete, clear evidence.
            if min(x, y, w - x - bw, h - y - bh) < 3 or bw * bh > max_area:
                entry["failed_checks"].append(("clipped_or_large", "夹爪画面中目标贴边、过大或背景同色"))
            sharp = color_vision._sharp_metrics(norm_frame, contour, band=2)
            if not sharp["sharp_ok"] and source is not norm_frame:
                sharp = max(sharp, color_vision._sharp_metrics(source, contour, band=2), key=lambda s: s["edge_median"])
            if not sharp["sharp_ok"] and contest_stones.enabled(cfg):
                sharp["sharp_ok"] = contest_stones.supported(
                    norm_frame, contour, contest_stones.pigment(cfg, color), None, wrist=True,
                )
            entry.update(color_vision._compact_metrics(contour))
            entry.update(sharp)
            color_vision._check_wrist_appearance(entry, pick=False)
            u, v = np.clip(np.rint(center).astype(int), 0, [w - 1, h - 1])
            entry["center_filled"] = bool(cand_mask[v, u])
            if not entry["center_filled"]:
                entry["failed_checks"].append(("center_empty", "夹爪画面中目标中心为空"))

        if entry["failed_checks"]:
            code, reason = entry["failed_checks"][0]
            entry.update(status="rejected", reject_code=code, reject_reason=reason)
            rejected.append(entry)
        else:
            valid.append((np.asarray(center), contour, entry))
        candidates.append(entry)

    outcome = "ok"
    reject_code = ""
    error = ""
    selected = None
    obstacle = next((item for item in rejected if item["reject_code"] == "obstacle_overlap"), None)
    if obstacle:
        outcome = "rejected"
        reject_code = obstacle["reject_code"]
        error = obstacle["reject_reason"]
    elif use_pick and valid:
        selected = max(valid, key=lambda item: item[2]["area"])
    elif rejected:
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
        "detector": "yolo",
        "model_id": model_id,
        "pick_align": use_pick,
        "delivery": bool(delivery),
        "color": color,
        "candidates": candidates,
        "selected": selected,
        "masks": {"base": merged, "dark": None, "vein": None, "merged": merged},
    }
