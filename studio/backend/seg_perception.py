"""R1 pick-plane fusion. Wrist, tray evidence and the calibrated motion limits stay independent."""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from . import color_vision, contest_stones, photo_planner, pick_lighting, seg_light, sort_policy, table_vision
from .board_model import is_printed
from .bus_manager import BASE_RIGHT_MID_X_MM, ticks_to_urdf_joints
from .seg_runtime import COLORS, Segmenter, projection


def _instances(
    image: np.ndarray, engine: Segmenter, model_id: str, mapping: dict, table: dict, region: np.ndarray
) -> list[dict]:
    instances = []
    k = np.asarray(mapping["k"], dtype=float)
    dist = np.asarray(mapping["dist"], dtype=float)
    inverse = np.asarray(mapping["inverse"], dtype=float)
    plane = table_vision._view(table)
    x, y, width, height = cv2.boundingRect(region)
    for obj in engine.predict(image, model_id):
        explicit = obj["color"] == "obstacle"
        # Cull out-of-view contours before dividing by depth. A contour
        # straddling both the pick zone and horizon cannot prove empty space.
        pixels = np.asarray(obj["points"], dtype=float).reshape(-1, 1, 2)
        corrected = cv2.undistortPoints(pixels, k, dist, P=k)[:, 0]
        rays = corrected @ inverse[:, :2].T + inverse[:, 2]
        u, v, z = (rays @ plane.T).T
        if not np.isfinite(rays).all():
            raise ValueError("玉石轮廓投影异常，请复核底板和内参。")
        if not explicit and (
            np.all(z <= 0) or np.all(u < (x - 1) * z) or np.all(u > (x + width) * z)
            or np.all(v < (y - 1) * z) or np.all(v > (y + height) * z)
        ):
            continue
        if (z <= 1e-9).any():
            raise ValueError("取料区轮廓跨越相机投影边界，请复核底板和内参。")
        world = rays[:, :2] / z[:, None]
        xy = np.column_stack((u, v)) / z[:, None]
        if not np.isfinite(xy).all() or np.max(np.abs(xy)) > 10000:
            raise ValueError("玉石轮廓投影异常，请复核底板和内参。")
        mask = cv2.fillPoly(np.zeros_like(region), [np.rint(xy).astype(np.int32)], 255)
        if explicit:
            # Do not truncate an obstacle at the pick ROI. Bound perspective
            # displacement between the registered stone plane and the board.
            ground = mapping["ground"]
            floor = corrected @ ground[:, :2].T + ground[:, 2]
            if not np.isfinite(floor).all() or np.min(floor[:, 2]) <= 1e-9:
                raise ValueError("障碍物跨越投影边界，请复核相机位置。")
            footprint = np.vstack((world, floor[:, :2] / floor[:, 2:]))
            outline = cv2.convexHull(np.float32(footprint @ plane[:2, :2].T + plane[:2, 2]))
            if cv2.contourArea(outline) < 1 or not mask.any():
                raise ValueError("障碍物轮廓不完整或在底板视野外。")
            center, radius = cv2.minEnclosingCircle(np.float32(footprint))
            clipped = np.any(pixels <= 0) or np.any(pixels >= np.array(image.shape[1::-1]) - 1)
            instances.append({
                "color": "obstacle", "mask": mask, "xy": center, "radius": radius, "score": obj["score"],
                "outline": outline, "visible": xy.tolist(), "clipped": bool(clipped),
            })
            continue
        mask &= region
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


def _tool_parts(world, ticks: list, board: dict, table: dict, region: np.ndarray) -> list[np.ndarray]:
    """Project the measured wrist and fingers into the registered stone plane."""
    # Use separate data so image processing cannot mutate the planner's pose.
    model = world.model
    pose = photo_planner.mj.MjData(model)
    angles = ticks_to_urdf_joints(ticks, world.cal)
    pose.qpos[:] = [angles[key] for key in world.keys]
    photo_planner.mj.mj_fwdPosition(model, pose)
    camera = np.asarray(board["camera_mm"], dtype=float)
    origin = np.array([BASE_RIGHT_MID_X_MM, 0, (table.get("corner") or {}).get("surface_z_mm", 0)])
    plane = table_vision._view(table)
    parts = []
    links = {"link4", "camera_link", "link5", "gripper_link", "gripper_base_link",
             "left_jaw_link", "right_jaw_link"}
    for index, name in enumerate(world.names):
        if name not in links:
            continue
        mesh = model.geom_dataid[index]
        if mesh < 0:
            continue
        offset = model.mesh_vertadr[mesh]
        verts = model.mesh_vert[offset : offset + model.mesh_vertnum[mesh]]
        xyz = (verts @ pose.geom_xmat[index].reshape(3, 3).T + pose.geom_xpos[index]) * 1000 - origin
        depth = camera[2] - xyz[:, 2:]
        if np.min(depth) <= 0:
            continue
        xy = camera[:2] + (xyz[:, :2] - camera[:2]) * ((camera[2] - table["stone_height_mm"]) / depth)
        uv = xy @ plane[:2, :2].T + plane[:2, 2]
        if not np.isfinite(uv).all() or np.max(np.abs(uv)) > 10000:
            continue
        hull = cv2.convexHull(np.rint(uv).astype(np.int32))
        part = cv2.fillConvexPoly(np.zeros_like(region), hull, 255) & region
        if cv2.countNonZero(part) >= 40:
            parts.append(part)
    return parts


def _neutral_shadow(view: np.ndarray, region: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    floor = float(np.median(gray[region != 0]))
    neutral = cv2.inRange(cv2.cvtColor(view, cv2.COLOR_BGR2HSV), (0, 0, 0), (179, 40, int(floor - 28)))
    return cv2.morphologyEx(neutral & region, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _match_tool(
    view: np.ndarray, board: dict, table: dict, region: np.ndarray, world, ticks: list, reviewed: dict,
    *, exposures: tuple, lighting: dict,
) -> np.ndarray | None:
    """Defer only a compact neutral silhouette matching a known tool part, never a whole ROI."""
    if world is None:
        return None
    dark = _neutral_shadow(view, region)
    if cv2.countNonZero(dark) < 40:
        return None
    parts = _tool_parts(world, ticks, board, table, region)
    if not parts:
        return None
    parts.append(np.bitwise_or.reduce(parts))
    # Compare both area and boundary. No blanket TCP-radius exemption: an
    # extra object, protrusion or disconnected dark patch is still evidence.
    shapes = [(part, cv2.countNonZero(part)) for part in parts]
    hidden = np.zeros_like(region)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    for i in range(1, count):
        n = stats[i, cv2.CC_STAT_AREA]
        if n < 40:
            continue
        obj = cv2.inRange(labels, i, i)
        for shape, size in shapes:
            if cv2.countNonZero(shape & obj) < 0.75 * max(n, size):
                continue
            if cv2.countNonZero(obj & ~cv2.dilate(shape, np.ones((5, 5), np.uint8))):
                continue
            hidden |= obj
            break
    if not cv2.countNonZero(hidden):
        return None
    # A silhouette through a stationary neighbour cannot prove its unchanged
    # position, even if the detector still predicts the same mask.
    plane = table_vision._view(table)
    for item in reviewed["items"]:
        if item.get("selected") or item is reviewed["stone"] or item["kind"] != "stone":
            continue
        if item.get("outline_mm") and not item.get("clipped"):
            points = np.asarray(item["outline_mm"]) @ plane[:2, :2].T + plane[:2, 2]
            hull = cv2.convexHull(np.rint(points).astype(np.int32))
            area = cv2.fillConvexPoly(np.zeros_like(region), hull, 255)
            padding = table["uncertainty_mm"]
            if item.get("unverified") and not item.get("obstacle"):
                padding += max(0, table["stone_radius_mm"] - item["observed_radius_mm"])
            area = cv2.dilate(area, None, iterations=math.ceil(padding * plane[0, 0]) + 1)
        else:
            center = np.asarray(item["xy"]) @ plane[:2, :2].T + plane[:2, 2]
            radius = math.ceil((item["outer_radius_mm"] + table["uncertainty_mm"]) * plane[0, 0])
            area = cv2.circle(np.zeros_like(region), tuple(np.rint(center).astype(int)), radius, 255, -1)
        if cv2.countNonZero(area & hidden):
            raise table_vision.ExposureError("夹爪投影遮挡邻石，无法复核其位置。")
    # A newly arrived object must not vanish simply because it happens to
    # coincide with the predicted jaw on the last frame of the burst.
    _, points, z = table_vision._zones(table)[0]
    k, dist = table_vision._camera(table)
    for raw in exposures:
        area, tile = table_vision._zone_view(raw, board, k, points, z, plane, distortion=dist)
        observed = _neutral_shadow(table_vision.corrected_preview(tile, lighting), region[area])
        missing = hidden[area] & ~cv2.dilate(observed, np.ones((3, 3), np.uint8))
        if cv2.countNonZero(missing) >= 12:
            raise table_vision.ExposureError("连续三帧夹爪投影不稳定，无法排除新增物体。")
    return hidden


def _align_stone(mask: np.ndarray, pigment: np.ndarray, frame: np.ndarray, history: tuple | None) -> np.ndarray:
    """Refine a quantised instance rim only where three colour views agree."""
    if not history or len(history[2]) != 2:
        return mask
    x, y, w, h = cv2.boundingRect(mask)
    u, v, past = history
    if x <= u + 5 or y <= v + 5 or x + w + 5 >= u + past[0].shape[1] or y + h + 5 >= v + past[0].shape[0]:
        return mask
    _, labels = cv2.connectedComponents(pigment)
    ids = np.unique(labels[mask != 0])
    seeds = ids[ids != 0]
    if len(seeds) != 1:
        return mask
    component = cv2.inRange(labels, int(seeds[0]), int(seeds[0]))
    union = component | mask
    if cv2.countNonZero(component & mask) < 0.75 * cv2.countNonZero(union):
        return mask
    # Do not absorb a separate object, fill a central hole or expand along a shadow.
    if np.any(component & ~cv2.dilate(mask, None, iterations=5)):
        return mask
    expanded = component & ~cv2.dilate(mask, None, iterations=2)
    if cv2.countNonZero(expanded) < 12 and cv2.countNonZero(mask & ~component) < 12:
        return mask
    boundary = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
    if not color_vision._sharp(frame, boundary, fixed_pick=True):
        return mask
    # Discard only predicted pixels indistinguishable from neutral board
    # in three exposures. Model evidence that is dark or tinted must stay.
    # Correct at most the two-pixel rim of a resampled prototype.
    # Never erode the core or drop evidence from a labelled obstacle.
    r, c = np.nonzero(mask & ~component & ~cv2.erode(mask, None, iterations=2))
    add_y, add_x = np.nonzero(component & ~mask)
    discard = np.ones(len(r), dtype=bool)
    latest = frame[v : v + past[0].shape[0], u : u + past[0].shape[1]]
    for tile in (latest, *past):
        if tile.shape != past[0].shape:
            return mask
        board = np.median(tile.reshape(-1, 3), axis=0)
        if np.ptp(board) > 10 or board.min() < 110:
            return mask
        discard &= np.max(np.abs(tile[r - v, c - u] - board), axis=1) <= 10
        if add_y.size and np.mean(np.max(np.abs(tile[add_y - v, add_x - u] - board), axis=1) > 16) < 0.85:
            return mask
    union[r[discard], c[discard]] = 0
    return union


def _physical_stone_contrast(view: np.ndarray, mask: np.ndarray, region: np.ndarray) -> bool:
    """Confirm a high-confidence multi-class mask is a real discrete object, not board or glare."""
    inside = mask != 0
    if not np.any(inside):
        return False
    ring = (cv2.dilate(mask, np.ones((11, 11), np.uint8)) > 0) & ~inside & (region != 0)
    if np.count_nonzero(ring) < 16:
        ring = (cv2.dilate(mask, np.ones((11, 11), np.uint8)) > 0) & ~inside
    if np.count_nonzero(ring) < 16:
        return False
    in_bgr = np.median(view[inside], axis=0)
    out_bgr = np.median(view[ring], axis=0)
    lab = cv2.cvtColor(view, cv2.COLOR_BGR2LAB)
    in_lab = np.median(lab[inside], axis=0).astype(float)
    out_lab = np.median(lab[ring], axis=0).astype(float)
    # Reject neutral bright highlights / specular glare patches.
    if in_lab[0] > out_lab[0] + 15.0 and float(np.ptp(in_bgr)) < 10.0:
        return False
    chroma_step = math.hypot(float(in_lab[1] - out_lab[1]), float(in_lab[2] - out_lab[2]))
    luma_step = abs(float(in_lab[0] - out_lab[0]))
    if chroma_step < 4.0 and luma_step < 18.0:
        return False
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return False
    outline = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(outline)
    pad = 2
    x0, y0 = max(0, x - pad), max(0, y - pad)
    crop = view[y0 : min(view.shape[0], y + h + pad), x0 : min(view.shape[1], x + w + pad)]
    dx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, scale=1 / 8)
    dy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, scale=1 / 8)
    slope = cv2.dilate(np.hypot(dx, dy).max(axis=2), np.ones((3, 3), np.uint8))
    return float(np.median(slope[outline[:, 0, 1] - y0, outline[:, 0, 0] - x0])) >= 10.0


def _fuse(
    view: np.ndarray, runtime: dict, instances: list, region: np.ndarray, tool: np.ndarray | None = None,
) -> tuple[dict, list]:
    """Require independent hue support or high-confidence multi-class evidence without colour conflict."""
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    evidence = {
        c: color_vision._stone_masks(view, hsv, c, runtime, overhead=True)[0] & region for c in COLORS
    }
    foreign = (color_vision._mask(hsv, "yellow") | color_vision._mask(hsv, "blue")) & region
    # A trained class can be corroborated by raw pigment inside its own
    # outline even when the classical contour extractor cannot close a blob.
    votes_by_color = evidence
    competition = contest_stones.enabled(runtime)
    if competition:
        votes_by_color = {
            c: pixels | (contest_stones.direct(view, hsv, contest_stones.pigment(runtime, c)) & region)
            for c, pixels in evidence.items()
        }
    masks = {c: np.zeros_like(region) for c in COLORS}
    unknown = np.zeros_like(region)
    obstacles = np.zeros_like(region)
    runtime["_seg_obstacles"] = []
    for item in instances:
        if item["color"] == "obstacle":
            runtime["_seg_obstacles"].append(item)
            obstacles |= item["mask"]
    accepted = []
    ambiguous = np.zeros_like(region)
    for item in instances:
        if item["color"] == "obstacle":
            continue
        mask = item["mask"]
        n = cv2.countNonZero(mask)
        support = evidence if item["color"] is None else votes_by_color
        votes = sorted((cv2.countNonZero(mask & m) / max(1, n), c) for c, m in support.items())
        share, color = votes[-1]
        if cv2.countNonZero(mask & obstacles) or item["score"] < 0.50 or n < 40:
            unknown |= mask
            continue
        hsv_ok = share >= 0.25 and share >= 1.5 * votes[-2][0] and item["color"] in (None, color)
        if not hsv_ok:
            model_color = item["color"]
            other_share = max((s for s, c in votes if c != model_color), default=0.0)
            foreign_share = cv2.countNonZero(mask & foreign) / max(1, n)
            glare_hit = "_glare" in runtime and cv2.countNonZero(mask & runtime["_glare"]) > 0
            yolo_lighting_ok = (
                model_color in COLORS
                and item["score"] >= 0.75
                and other_share < 0.12
                and foreign_share < 0.20
                and not glare_hit
                and _physical_stone_contrast(view, mask, region)
            )
            if not yolo_lighting_ok:
                unknown |= mask
                continue
            color = model_color
        if competition:
            aligned = _align_stone(mask, evidence[color], view, runtime.get("_contest_history"))
            # Never resolve two touching instances by shrinking either mask,
            # and never merge a second instance or cross into an obstacle.
            if aligned is not mask:
                boundary = cv2.dilate(aligned | mask, None)
                if not any(cv2.countNonZero(other["mask"] & boundary) for other in instances if other is not item):
                    mask = aligned
                    n = cv2.countNonZero(mask)
        # Only separated components can share a colour layer without
        # becoming one grasp target.
        near = cv2.dilate(mask, None)
        for other, previous in accepted:
            if not cv2.countNonZero(near & previous):
                continue
            if color == other:
                # Even a diagonal contact joins contours in findContours. Retain
                # both as one obstacle, without vetoing distant colours.
                ambiguous |= mask | previous
                continue
            shared = mask & previous
            if cv2.countNonZero(shared) > 0.12 * min(n, cv2.countNonZero(previous)):
                raise table_vision.ExposureError("玉石实例重叠，无法核实边界，请重新观察。")
            # Never give a shared pixel to two grasps, even on small overlaps.
            ambiguous |= shared
        masks[color] |= mask
        accepted.append((color, mask))
    for mask in masks.values():
        mask &= ~ambiguous
    unknown |= ambiguous
    used = np.bitwise_or.reduce(list(masks.values()))
    # A model miss may not erase a physical neighbour observed by the colour detector.
    for c in COLORS:
        residual = evidence[c] & ~cv2.dilate(masks[c], np.ones((5, 5), np.uint8))
        unknown |= residual
    # The target classes do not define the obstacle palette. Keep foreign
    # hues, bright/dark neutral silhouettes, and colours outside all six
    # stone classes. A white board is not itself a discrete white object.
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    floor = float(np.median(gray[region != 0]))
    unknown |= (color_vision._mask(hsv, "yellow") | color_vision._mask(hsv, "blue")) & region
    white = color_vision._stone_masks(view, hsv, "white", runtime, overhead=True)[0] & region
    if "_glare" in runtime:
        white &= ~runtime["_glare"]
    if cv2.countNonZero(white) < cv2.countNonZero(region) / 2:
        # Internal white veins can belong to a colour-supported stone.
        unknown |= white & ~cv2.erode(used, np.ones((3, 3), np.uint8))
    dark = cv2.inRange(gray, 0, max(0, int(floor - 40)))
    if tool is not None:
        dark &= ~tool  # Never subtract model masks or chromatic evidence.
    bright = cv2.inRange(gray, int(floor + 30), 255)
    if "_glare" in runtime:
        bright &= ~runtime["_glare"]
    saturated = cv2.inRange(hsv, (0, 60, 48), (179, 255, 255))
    residual = (dark | bright | saturated) & region
    residual &= ~cv2.dilate(used, np.ones((7, 7), np.uint8))
    residual = cv2.morphologyEx(residual, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    for outline in cv2.findContours(residual, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        area = cv2.contourArea(outline)
        if area < 40:
            continue
        # A soft shadow at the edge of a supported stone can leave a small
        # neutral island after subtraction. Never discard a model or colour
        # detection, a hard edge, or a residual that could be another stone.
        if (
            np.all(dark[outline[:, 0, 1], outline[:, 0, 0]])
            and pick_lighting.penumbra(view, outline, used, runtime)
        ):
            continue
        cv2.drawContours(unknown, [outline], -1, 255, -1)
    # Keep explicit detections separate, including those outside the pick zone.
    unknown &= ~obstacles
    contours, _ = cv2.findContours(unknown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return masks, [c for c in contours if cv2.contourArea(c) >= 12]


def apply(
    engine: Segmenter | None,
    sample: table_vision.FrontSample | np.ndarray,
    view: np.ndarray,
    runtime: dict,
    board: dict,
    quality: dict,
    *,
    tool: tuple | None = None,
) -> None:
    """Populate only ephemeral features for a verified, fresh, stationary R1 exposure."""
    table = runtime["table"]
    if (
        engine is None
        or not is_printed(table) or not table.get("destinations")
    ):
        return
    model_id = engine.active()
    if model_id == "opencv":
        return
    relaxed = sort_policy.collision_only(runtime)
    if not isinstance(sample, table_vision.FrontSample) or (len(sample.exposures) < 3 and not (relaxed and len(sample.exposures) >= 1)):
        raise table_vision.ExposureError("玉石识别需要至少三帧新的全景画面。")
    if relaxed and len(sample.exposures) < 3:
        sort_policy.add_note(
            runtime.setdefault("_vision_warnings", []),
            f"分割通道使用 {len(sample.exposures)} 帧新鲜全景继续识别",
        )
    start = time.monotonic()
    mapping = projection(board, table)
    mapping["ground"] = np.linalg.inv(table_vision._homography(board, np.asarray(mapping["k"]), 0))
    region = cv2.fillConvexPoly(
        np.zeros(view.shape[:2], np.uint8), np.rint(np.asarray(runtime["pick"])[:4, :2]).astype(np.int32), 255
    )
    latest = _instances(sample.frame, engine, model_id, mapping, table, region)
    checked = [latest]
    for frame in reversed(sample.exposures[-3:-1]):
        earlier = _instances(frame, engine, model_id, mapping, table, region)
        if not all(_same(previous, earlier) for previous in checked):
            if relaxed and latest:
                sort_policy.add_note(
                    runtime.setdefault("_vision_warnings", []),
                    "最近几帧玉石分割轮廓略有波动，沿用最新帧继续",
                )
                break
            raise table_vision.ExposureError("最近连续三帧玉石位置、轮廓或类别不稳定，等待画面稳定后重试。")
        checked.append(earlier)
    occlusion = None
    if tool is not None:
        occlusion = _match_tool(
            view, board, table, region, *tool,
            exposures=sample.exposures[-3:-1], lighting=quality["front_pick"],
        )
    light = seg_light.calibrate(view, runtime, pick_occlusion=occlusion)
    pick_light = light["zones"]["pick"]
    if not pick_light["ok"]:
        multi_class = bool(latest) and all(obj["color"] is not None for obj in latest)
        soft_light_only = (
            bool(table["profiles"]["front_pick"].get("board_neutral"))
            and multi_class
            and pick_light.get("clip_pct", 100) <= table["profiles"]["front_pick"]["max_clip_pct"]
            and pick_light.get("reason") in ("分区亮度或色偏不均匀", "分区偏色超出微调范围")
        )
        if relaxed and multi_class:
            sort_policy.add_note(
                runtime.setdefault("_vision_warnings", []),
                f"取料区分割光照告警（{pick_light['reason']}），保留已识别目标继续",
            )
            quality["warnings"] = list(runtime["_vision_warnings"])
        elif not soft_light_only:
            raise table_vision.ExposureError("取料区 " + pick_light["reason"])
    fused_view = seg_light.corrected(view, light) if pick_light["ok"] else view
    masks, unknown = _fuse(fused_view, runtime, latest, region, occlusion)
    elapsed = time.monotonic() - start
    if elapsed > 0.65 or engine.active() != model_id:
        raise ValueError("视觉复核超时或模型变化，旧画面已作废。")
    runtime["_seg_masks"] = masks
    runtime["_seg_unknown"] = unknown
    quality.update(
        seg_light=light,
        segmentation={
            "model_id": model_id,
            "stable_frames": len(checked),
            "tool_pixels": cv2.countNonZero(occlusion) if occlusion is not None else 0,
            "instances": len(latest),
            "unknown": len(unknown),
            "obstacles": len(runtime["_seg_obstacles"]),
            "elapsed_ms": round(elapsed * 1000, 1),
        },
    )
