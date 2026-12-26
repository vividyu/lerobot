"""R1 pick-plane fusion. Wrist, tray evidence and the calibrated motion limits stay independent."""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from . import color_vision, seg_light, table_vision
from .seg_runtime import COLORS, Segmenter, project, projection


def _instances(
    image: np.ndarray, engine: Segmenter, model_id: str, mapping: dict, table: dict, region: np.ndarray
) -> list[dict]:
    instances = []
    for obj in engine.predict(image, model_id):
        world = project(obj["points"], mapping)
        xy = table_vision.preview_xy(table, world)
        if not np.isfinite(xy).all() or np.max(np.abs(xy)) > 10000:
            raise ValueError("玉石轮廓投影异常，请复核底板和内参。")
        mask = cv2.fillPoly(np.zeros_like(region), [np.rint(xy).astype(np.int32)], 255) & region
        if cv2.countNonZero(mask) >= 12:
            center, radius = cv2.minEnclosingCircle(np.float32(world))
            instances.append(
                {"color": obj["color"], "mask": mask, "xy": center, "radius": radius, "score": obj["score"]}
            )
    return instances


def _same(a: list, b: list) -> bool:
    if len(a) != len(b):
        return False
    pending = list(b)
    for item in a:
        matches = [
            i
            for i, other in enumerate(pending)
            if item["color"] == other["color"]
            and math.dist(item["xy"], other["xy"]) <= 4
            and abs(item["radius"] - other["radius"]) <= 4
            and cv2.countNonZero(item["mask"] & other["mask"])
            >= 0.65 * cv2.countNonZero(item["mask"] | other["mask"])
        ]
        if len(matches) != 1:
            return False
        pending.pop(matches[0])
    return True


def _fuse(view: np.ndarray, runtime: dict, instances: list, region: np.ndarray) -> tuple[dict, list]:
    """Require independent hue support. Keep unmatched silhouettes as obstacles, never as grasps."""
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    evidence = {
        c: color_vision._stone_masks(view, hsv, c, runtime, overhead=True)[0] & region for c in COLORS
    }
    masks = {c: np.zeros_like(region) for c in COLORS}
    unknown = np.zeros_like(region)
    used = np.zeros_like(region)
    for item in instances:
        mask = item["mask"]
        n = cv2.countNonZero(mask)
        votes = sorted((cv2.countNonZero(mask & m) / n, c) for c, m in evidence.items())
        share, color = votes[-1]
        if (
            item["score"] < 0.50
            or share < 0.25
            or share < 1.5 * votes[-2][0]
            or item["color"] not in (None, color)
            or n < 40
        ):
            unknown |= mask
            continue
        if cv2.countNonZero(masks[color]) or cv2.countNonZero(mask & used) > n * 0.12:
            raise table_vision.ExposureError("玉石重复或实例重叠，无法核实三块实物，请重新观察。")
        masks[color] = mask
        used |= mask
    # A model miss may not erase a physical neighbour observed by the colour detector.
    for c in COLORS:
        residual = evidence[c] & ~cv2.dilate(masks[c], np.ones((5, 5), np.uint8))
        unknown |= residual
    # Neutral or out-of-palette objects can be invisible to both classifiers.
    # Retain compact dark silhouettes. Thin printed strokes should not become stones.
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    floor = float(np.median(gray[region != 0]))
    residual = cv2.inRange(gray, 0, max(0, int(floor - 40))) & region
    residual &= ~cv2.dilate(used, np.ones((7, 7), np.uint8))
    residual = cv2.morphologyEx(residual, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    for outline in cv2.findContours(residual, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        area = cv2.contourArea(outline)
        if area < 40:
            continue
        # A soft shadow at the edge of a supported stone can leave a small
        # neutral island after subtraction. Never discard a model or colour
        # detection, a hard edge, or a residual that could be another stone.
        tile = view[outline[:, 0, 1], outline[:, 0, 0]]
        if (
            area < 90
            and np.ptp(tile, axis=1).max() <= 8
            and not color_vision._sharp(view, outline, fixed_pick=True)
        ):
            near = cv2.dilate(used, np.ones((13, 13), np.uint8))
            if np.any(near[outline[:, 0, 1], outline[:, 0, 0]]):
                continue
        cv2.drawContours(unknown, [outline], -1, 255, -1)
    contours, _ = cv2.findContours(unknown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return masks, [c for c in contours if cv2.contourArea(c) >= 12]


def apply(
    engine: Segmenter | None,
    sample: table_vision.FrontSample | np.ndarray,
    view: np.ndarray,
    runtime: dict,
    board: dict,
    quality: dict,
) -> None:
    """Populate only ephemeral features for a verified, fresh, stationary R1 exposure."""
    table = runtime["table"]
    if engine is None or table.get("board_model") != "u_r1" or not table.get("destinations"):
        return
    model_id = engine.active()
    if model_id == "opencv":
        return
    if not isinstance(sample, table_vision.FrontSample) or len(sample.exposures) < 3:
        raise table_vision.ExposureError("玉石识别需要至少三帧新的全景画面。")
    start = time.monotonic()
    mapping = projection(board, table)
    region = cv2.fillConvexPoly(
        np.zeros(view.shape[:2], np.uint8), np.rint(np.asarray(runtime["pick"])[:4, :2]).astype(np.int32), 255
    )
    latest = _instances(sample.frame, engine, model_id, mapping, table, region)
    matches = 1
    for frame in reversed(sample.exposures[:-1]):
        if _same(latest, _instances(frame, engine, model_id, mapping, table, region)):
            matches += 1
        if matches == 3:
            break
    if matches < 3:
        raise table_vision.ExposureError("多帧玉石位置、轮廓或类别不稳定，等待画面稳定后重试。")
    light = seg_light.calibrate(view, runtime)
    if not light["zones"]["pick"]["ok"]:
        raise table_vision.ExposureError("取料区 " + light["zones"]["pick"]["reason"])
    masks, unknown = _fuse(seg_light.corrected(view, light), runtime, latest, region)
    elapsed = time.monotonic() - start
    if elapsed > 0.65 or engine.active() != model_id:
        raise ValueError("视觉复核超时或模型变化，旧画面已作废。")
    runtime["_seg_masks"] = masks
    runtime["_seg_unknown"] = unknown
    quality.update(
        seg_light=light,
        segmentation={
            "model_id": model_id,
            "stable_frames": matches,
            "instances": len(latest),
            "unknown": len(unknown),
            "elapsed_ms": round(elapsed * 1000, 1),
        },
    )
