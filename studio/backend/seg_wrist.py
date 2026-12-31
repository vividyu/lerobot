"""Wrist eye-in-hand YOLO-Seg inference bridge.

Provides lighting-invariant close-range stone segmentation when a verified
wrist ONNX segmentation model is explicitly activated, while retaining every
geometric, focus, obstacle and aim-radius safety check of color_vision.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from . import color_vision, contest_stones


def active_model(segmenter: Any, *, pregrasp_color: str | None = None) -> str:
    """Do not let a hover model change exposure, descent, carry or release checks."""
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
    hover = (
        pregrasp and use_pick and descent_reference_area is None
        and (cfg or {}).get("table", {}).get("board_model") == "u_r1"
    )
    model_id = active_model(segmenter, pregrasp_color=color if hover else None)
    if model_id == "opencv":
        return None
    scoped = bool(hasattr(segmenter, "wrist_pick_colors") and segmenter.wrist_pick_colors(model_id))
    if scoped and raw_frame is None:
        raise ValueError("夹爪预抓模型需要当前曝光的腕摄原图。")
    source = raw_frame if raw_frame is not None else norm_frame
    color_vision._check_frame(source)
    color_vision._check_frame(norm_frame)

    max_box = 640 * 480 / 4
    if use_pick and descent_reference_area and (cfg or {}).get("table", {}).get("board_model") == "u_r1":
        max_box = max(max_box, min(640 * 480 / 2, 3 * descent_reference_area))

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
        if float(obj.get("score", 0.0)) < 0.50:
            continue
        if (scoped or obj_color is not None) and obj_color != color:
            continue
        stone_objs.append({"contour": contour, "score": float(obj.get("score", 0.0)), "color": obj_color})

    focus = None
    matrix = None
    if not delivery and box is None and cfg and (cfg.get("table") or {}).get("destinations"):
        focus, matrix, _, _ = color_vision._wrist(cfg)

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

        compact = color_vision._compact_metrics(contour)
        sharp = color_vision._sharp_metrics(norm_frame, contour, band=2)
        if not sharp["sharp_ok"]:
            raw_sharp = color_vision._sharp_metrics(source, contour, band=2)
            if raw_sharp["edge_median"] > sharp["edge_median"]:
                sharp = raw_sharp
        if not sharp["sharp_ok"] and contest_stones.enabled(cfg):
            pigment = contest_stones.pigment(cfg, color)
            sharp["sharp_ok"] = contest_stones.supported(norm_frame, contour, pigment, None, wrist=True)

        cx_i = min(w - 1, max(0, round(center[0])))
        cy_i = min(h - 1, max(0, round(center[1])))
        center_filled = bool(cand_mask[cy_i, cx_i])
        entry: dict[str, Any] = {
            "index": index,
            "bbox": [x, y, bw, bh],
            "center_uv": [round(float(center[0]), 2), round(float(center[1]), 2)],
            "from_dark": False,
            "from_yolo": True,
            "yolo_score": round(item["score"], 4),
            "center_filled": center_filled,
            **compact,
            **sharp,
            "status": "valid",
            "reject_code": "",
            "reject_reason": "",
            "failed_checks": [],
        }

        if focus is not None and matrix is not None:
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
        if min(x, y, 640 - x - bw, 480 - y - bh) < 3 or bw * bh > max_box:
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
        if not center_filled:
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
        "detector": "yolo",
        "model_id": model_id,
        "pregrasp_only": scoped,
        "pick_align": use_pick,
        "delivery": bool(delivery),
        "color": color,
        "candidates": candidates,
        "selected": selected,
        "masks": {"base": merged, "dark": None, "vein": None, "merged": merged},
    }
