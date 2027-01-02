"""Open-table metrology. Survey marks 7, 8 and 9 never participate in the pose fit.

XY is in Studio's TCP frame, while visual heights are relative to the tag plane.
Detection coordinates stay in a fixed 640 x 480 image across all observations.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from . import color_vision as vision, pick_lighting, r1_tray, sort_policy
from .board_model import board_label, is_printed
from .table_geometry import on_board

_CENTRES = [
    [-190, 245],
    [60, 245],
    [390, 245],
    [390, -245],
    [60, -245],
    [-190, -245],
    [-180, 0],
    [320, -110],
    [320, 110],
]
_LABELS = {
    "front_pick": "全景取料",
    "front_place": "全景放盘",
    "wrist_pick": "夹爪取料",
    "wrist_place": "夹爪放置",
}
_RANGE = {"exposure": (-20, 10000), "white_balance": (1500, 15000), "gain": (0, 1000), "focus": (0, 10000)}
# Legacy rectangular-board projection. Corner boards use their own top-left datum.
_VIEW = np.array([[0.8, 0, 240], [0, -0.8, 240], [0, 0, 1.0]])
_SIZE = (640, 480)
_BURST_SIZE = 5
_FOCUS_TIMEOUT = 1.25  # seconds after the first exposure, excluding camera startup
_MAX_EXPOSURES = 40
_FOCUSED_EDGE_RATIO = 0.68  # measured ~0.59 while focusing, ~0.85 when settled


def default_vision() -> dict:
    """Provisional template for the 700 x 600 mm board, never a measured calibration."""
    return {
        "camera": {"fx": 465.0, "fy": 465.0, "cx": 320.0, "cy": 240.0, "dist": [0.0] * 5},
        "marker_xy": [xy.copy() for xy in _CENTRES],
        "marker_size_mm": 48.0,
        "board_tol_mm": 3.0,
        "drift_tol_mm": 2.0,
        "profiles": {
            key: {
                "gray_roi": [164, 128, 14, 14] if key.startswith("front") else [12, 12, 24, 24],
                "target_gray": 100.0,
                "gain_bgr": [1.0, 1.0, 1.0],
                "max_clip_pct": 7.0,
                "min_sharpness": 5.0,
                "max_cast_pct": 25.0,
            }
            for key in _LABELS
        },
        "camera_controls": {"front": {}, "wrist": {}},
    }


def _number(v: Any, low: float, high: float, label: str) -> float:
    if type(v) not in (int, float) or not low <= v <= high:
        raise ValueError(f"{label}应在 {low} 至 {high} 之间")
    return float(v)


def _array(value: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    try:
        return vision._array(value, shape, label).astype(float)
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"{label}无效") from exc


def _camera(table: dict) -> tuple[np.ndarray, np.ndarray]:
    cam = table.get("camera")
    if not isinstance(cam, dict):
        raise ValueError("缺少全景相机内参")
    fx = _number(cam.get("fx"), 100, 5000, "全景焦距 fx")
    fy = _number(cam.get("fy"), 100, 5000, "全景焦距 fy")
    if not isinstance(cam.get("wide_left", False), bool):
        raise ValueError("全局摄像头宽幅取景参数无效")
    cx = _number(cam.get("cx"), 0, 639, "全景主点 cx")
    if cam.get("wide_left") and (not is_printed(table) or cx != 416):
        raise ValueError("R1、R2 宽幅取景需要匹配主点 cx=416 的标定")
    cy = _number(cam.get("cy"), 0, 479, "全景主点 cy")
    dist = _array(cam.get("dist"), (5,), "镜头畸变参数")
    if max(abs(dist)) > 5 or not 0.5 <= fx / fy <= 2:
        raise ValueError("请检查全景焦距和畸变参数")
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), dist


def _sample(roi: list) -> tuple[slice, slice]:
    if not isinstance(roi, list) or len(roi) != 4 or any(type(v) is not int for v in roi):
        raise ValueError("参考块需要四个整数像素坐标 u、v、宽、高")
    u, v, width, height = roi
    if min(width, height) < 5 or min(u, v) < 0 or u + width > 640 or v + height > 480:
        raise ValueError("参考块须在画面内且至少 5 × 5 像素")
    return slice(v, v + height), slice(u, u + width)


def _gray_card(table: dict, context: str) -> np.ndarray | None:
    """Full card outline, registered on the tag plane rather than a particular camera pose."""
    value = table["profiles"][context].get("gray_board_mm")
    if value is None:
        return None
    if not context.startswith("front_"):
        raise ValueError("板面灰块只适用于全景摄像头")
    label = _LABELS[context] + "灰块"
    u, v, w, h = _array(value, (4,), label)
    if min(w, h) <= 0 or min(u, v) < 0:
        raise ValueError(f"{label}应从底板左上角向右、向下测量，宽、深须大于零")
    left, _, _, top = table["board_bounds"]
    xy = np.array([left + u, top - v])
    quad = xy + np.array([[0, 0], [w, 0], [w, -h], [0, -h]])
    if not on_board(table, quad):
        raise ValueError(f"{label}超出底板或进入左上角缺口")
    return quad


def _profile(table: dict, context: str) -> dict:
    profiles = table.get("profiles")
    profile = profiles.get(context) if isinstance(profiles, dict) else None
    if context not in _LABELS or not isinstance(profile, dict):
        raise ValueError("请分别配置全景与夹爪的取料和放置参数")
    _sample(profile.get("gray_roi"))
    _number(profile.get("target_gray"), 40, 160, "校正灰度")
    _number(profile.get("max_clip_pct"), 0.01, 20, "过曝上限 (%)")
    _number(profile.get("min_sharpness"), 0.1, 10000, "清晰度下限")
    _number(profile.get("max_cast_pct"), 1, 50, "偏色上限 (%)")
    gains = _array(profile.get("gain_bgr"), (3,), "蓝绿红增益")
    if min(gains) < 0.5 or max(gains) > 2:
        raise ValueError("各通道增益应在 0.5 至 2 之间")
    if "board_neutral" in profile and type(profile["board_neutral"]) is not bool:
        raise ValueError("板面自动白平衡开关须为布尔值")
    samples = profile.get("color_samples", {})
    if not isinstance(samples, dict) or not set(samples) <= set(vision.COLORS):
        raise ValueError("色卡仅支持红、黄、绿、蓝、白、棕的采样框")
    for roi in samples.values():
        _sample(roi)
    return profile


def _auto_reference(table: dict, context: str) -> bool:
    """Resolve old surveys at use time, preserving their calibration fingerprints."""
    profile = table["profiles"][context]
    return profile.get("gray_board_mm") is None and profile.get(
        "board_neutral", context.startswith("front_") and is_printed(table)
    )


def _controls(table: dict, camera: str) -> dict:
    controls = table.get("camera_controls", {})
    if not isinstance(controls, dict) or not set(controls) <= {"front", "wrist"}:
        raise ValueError("相机参数应分别绑定到 front 和 wrist")
    fields = controls.get(camera, {})
    if camera not in ("front", "wrist") or not isinstance(fields, dict) or not set(fields) <= _RANGE.keys():
        raise ValueError("摄像头参数不正确")
    return {key: _number(val, *_RANGE[key], key) for key, val in fields.items()}


def configure_camera(cap: Any, table: dict, camera: str) -> dict:
    """Make manual requests only when explicitly configured for this camera."""
    settings = _controls(table, camera)
    if not settings:
        return {"mode": "software", "values": {}}
    if not hasattr(cap, "configure"):
        raise RuntimeError("摄像头不支持参数回读，请检查后改用软件复核。")
    return {"mode": "manual", "values": cap.configure(settings)}


def _marks(table: dict) -> np.ndarray:
    # PnP sees a plane-local Z=0 in both drawings. R2's +1 mm mount offset
    # belongs to robot TCP/collision coordinates only, never add it to marker Z.
    centres = _array(table.get("marker_xy"), (9, 2), "九个定位码中心")
    size = _number(table.get("marker_size_mm"), 10, 120, "标记黑框边长")
    corners = table.get("marker_corners")
    signs = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])
    if corners is not None:
        # The full survey overrides the nominal centre/side approximation.
        marks = _array(corners, (9, 4, 3), "九个定位码的四角 XYZ")
        if np.any(marks[:, :, 2] != 0):
            raise ValueError("九个定位码须共面，板面 Z=0")
        xy = marks[:, :, :2]
        relative = xy - xy.mean(axis=1, keepdims=True)
        edges = np.linalg.norm(xy - np.roll(xy, 1, axis=1), axis=2)
        if (relative * signs <= 0).any() or np.max(abs(edges - size)) > 0.1 * size:
            raise ValueError("请按左上、右上、右下、左下顺序录入黑框四角，核对边长")
        return marks
    xy = centres[:, None, :] + signs * size / 2
    return np.dstack((xy, np.zeros((9, 4))))


def _zones(table: dict) -> list[tuple[str, np.ndarray, float]]:
    zones = []
    for key, radius, height in (
        ("pick", "stone_radius_mm", "stone_height_mm"),
        ("place", "tray_radius_mm", "rim_height_mm"),
    ):
        x0, y0, x1, y1 = _array(table.get(key + "_bounds"), (4,), "中心区域")
        if x0 >= x1 or y0 >= y1:
            raise ValueError("中心区域边界顺序不正确")
        # Include the entire silhouette plus the 3 px edge rejection band.
        pad = _number(table.get(radius), 1, 200, "外接半径") + 8
        z = _number(table.get(height), 0, 250, "可见面高度")
        if key == "place" and table.get("fixed_drop"):
            # Observe the full landing footprint at the top of the stone.
            x0, y0 = x1, y1 = table["fixed_drop"]["xy"]
            pad = vision.DROP_RADIUS_MM + 8
            z = _number(table.get("stone_height_mm"), 0, 250, "玉石高度")
        slots = table.get("destinations") if key == "place" else None
        # Separate tiles keep gaps between numbered areas out of the landing
        # evidence. R1 physical trays project at each tray's rim height and
        # expand past Rout so the full rim and outer board annulus stay visible.
        colored_map = (
            {spec.id: spec for spec in r1_tray.resolve_trays(table, require_confirmed=False)}
            if key == "place" and r1_tray.enabled(table)
            else {}
        )
        for slot in slots or [None]:
            slot_pad = pad
            slot_z = z
            if slot is not None:
                x0, y0 = x1, y1 = _array(slot.get("xy"), (2,), "编号落点")
                spec = colored_map.get(slot.get("id"))
                if spec is not None:
                    slot_pad = spec.outer_radius_mm + 8.0
                    slot_z = spec.rim_height_mm
            pts = [
                [x0 - slot_pad, y1 + slot_pad],
                [x1 + slot_pad, y1 + slot_pad],
                [x1 + slot_pad, y0 - slot_pad],
                [x0 - slot_pad, y0 - slot_pad],
                [(x0 + x1) / 2, (y0 + y1) / 2],
            ]
            zones.append((key, np.array(pts), slot_z))
    return zones


def _paper(marks: np.ndarray, table: dict | None = None) -> np.ndarray:
    """Both printed boards have an 8 mm quiet zone around a 46 mm black frame."""
    xy = marks[:, :, :2]
    extra = 16 / 46 if is_printed(table) else 1 / 3
    return xy + (xy - xy.mean(axis=1, keepdims=True)) * extra


def _view(table: dict) -> np.ndarray:
    """Keep the preview independent of camera motion and unused board extensions."""
    if table.get("corner") is None:
        return _VIEW
    left, _, _, top = table["board_bounds"]
    # Keep 0.8 px/mm on the 800 x 600 layout. Only zoom out if an actual
    # marker or search region would be cropped on a custom layout.
    points = np.vstack([*_paper(_marks(table), table), *(area for _, area, _ in _zones(table))])
    width, height = np.max((points - [left, top]) * [1, -1], axis=0)
    scale = min(0.8, 639 / max(1, width), 479 / max(1, height))
    return np.array([[scale, 0, -left * scale], [0, -scale, top * scale], [0, 0, 1.0]])


def preview_xy(table: dict, points: np.ndarray) -> np.ndarray:
    """Use the same rectified pixels for the external witness and the live feed."""
    view = _view(table)
    return points @ view[:2, :2].T + view[:2, 2]


def _survey(points: np.ndarray, view: np.ndarray) -> list[list[float]]:
    return np.column_stack((_project(points, view), points)).tolist()


def validate_vision(table: dict) -> None:
    """Require independent placement of all nine tags and two non-overlapping search areas."""
    _camera(table)
    if table.get("trial_markers") is True and (
        not table.get("fixed_drop") or table.get("marker_corners") is not None
    ):
        raise ValueError("手贴码试验仅适用于按中心标定的定点抓放")
    _number(table.get("board_tol_mm"), 0.1, 3, "独立复核误差 (mm)")
    _number(table.get("drift_tol_mm"), 0.1, 3, "允许移位 (mm)")
    marks = _marks(table)
    _array(table.get("board_bounds"), (4,), "底板边界")
    zones = _zones(table)
    tags = _paper(marks, table) if table.get("corner") is not None else marks[:, :, :2]
    for i, tag in enumerate(tags, 1):
        if not on_board(table, tag):
            raise ValueError(f"标记 {i:02} 超出底板或进入左上角缺口，请检查白边")
    for key, points, _ in zones:
        if not on_board(table, points):
            raise ValueError(f"{_LABELS['front_' + key]}完整搜索区域超出底板或进入左上角缺口")
    view = _view(table)
    for _, place, _ in zones[1:]:
        vision._planes({"pick": _survey(zones[0][1], view), "place": _survey(place, view)})
    if not all(vision._in_frame(np.rint(_project(points, view))) for _, points, _ in zones):
        raise ValueError("完整取放区域超出俯视图")
    for i, tag in enumerate(tags):
        if any(
            cv2.intersectConvexConvex(tag.astype("f"), poly.astype("f"))[0] > 0
            for poly in [*tags[:i], *(zone[1][:4] for zone in zones)]
        ):
            raise ValueError(f"定位码 {i + 1:02} 与其他码重叠或遮挡取放区域")
    for context in _LABELS:
        _profile(table, context)
        card = _gray_card(table, context)
        if card is not None and any(
            cv2.intersectConvexConvex(card.astype("f"), poly.astype("f"))[0] > 0
            for poly in [*_paper(marks, table), *(zone[1][:4] for zone in zones)]
        ):
            raise ValueError(f"{_LABELS[context]}灰块与搜索区域或标记纸重叠")
    for camera in ("front", "wrist"):
        _controls(table, camera)


def _check_frame(frame: np.ndarray) -> None:
    if not isinstance(frame, np.ndarray) or frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
        raise ValueError("需要与标定一致的 640 × 480 彩色画面")


class MissingMarks(ValueError):
    """A fresh exposure may recover an obscured or out-of-focus tag."""


def _read_marks(frame: np.ndarray, *, printed: bool = False, relaxed: bool = False) -> dict[int, np.ndarray]:
    if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "ArucoDetector"):
        raise RuntimeError("请安装包含 ArUco 的 OpenCV 4.7 或更新版本")
    aruco = cv2.aruco
    params = aruco.DetectorParameters()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 4 if printed else 3
    if printed:
        # Oblique 4x4 tags at the far edge sometimes lose a cell to border
        # interpolation. At 8 samples per cell the default 13% margin
        # excludes a whole pixel on each side, without relaxing bit checks.
        params.perspectiveRemovePixelPerCell = 8
    if printed and hasattr(params, "relativeCornerRefinmentWinSize"):
        # On R1 the distant 4x4 tags can be only 20 px high. The OpenCV default
        # (0.3 module) then uses a 1 px half-window, easily pulled by JPEG noise.
        # Stay inside the printed black border and fit the two adjoining edges.
        params.relativeCornerRefinmentWinSize = 0.75
    detector = aruco.ArucoDetector(aruco.getPredefinedDictionary(aruco.DICT_4X4_50), params)
    corners, ids, _ = detector.detectMarkers(frame)
    seen = {}
    for tag, quad in zip(ids.flatten() if ids is not None else [], corners, strict=True):
        i = int(tag)
        if not 1 <= i <= 9:
            continue
        if i in seen:
            raise ValueError(f"底板标记 {i:02} 重复")
        points = quad.reshape(4, 2).astype(float)
        if np.linalg.norm(np.roll(points, 1, axis=0) - points, axis=1).min() < 14:
            raise ValueError(f"底板标记 {i:02} 太小，请调整机位")
        seen[i] = points
    absent = sorted({7, 8, 9} - seen.keys())
    if absent and not relaxed:
        raise MissingMarks(f"缺少独立复核码 {absent}，已识别 {sorted(seen)}")
    if relaxed and len(seen) < 4:
        raise MissingMarks(f"可见定位码不足 4 个，当前仅识别 {sorted(seen)}")
    return seen


def _table_marks(frame: np.ndarray, table: dict, *, relaxed: bool = False) -> dict[int, np.ndarray]:
    if is_printed(table):
        return _read_marks(frame, printed=True, relaxed=relaxed)
    return _read_marks(frame, relaxed=relaxed)


def _spread(ids: list[int]) -> None:
    if len(ids) < 4 or not all(set(ids) & group for group in ({1, 2, 3}, {4, 5, 6}, {1, 6}, {3, 4})):
        raise MissingMarks(f"底板需要至少 4 个分布在上下左右的定位码，当前 {ids}")


@dataclass(frozen=True)
class FrontSample:
    """Latest pixels remain authoritative. Retain matching R1 exposures to reject unstable detections."""

    frame: np.ndarray
    corners: dict[int, np.ndarray]
    latest: dict[int, np.ndarray]
    used: int
    total: int
    exposures: tuple[np.ndarray, ...] = ()


def raw_frame(source: np.ndarray | FrontSample) -> np.ndarray:
    """Keep raw previews and object detection on exactly the same exposure."""
    return source.frame if isinstance(source, FrontSample) else source


def _sharpness(frame: np.ndarray) -> float:
    # A saturated stone can match the gray board in luminance. Preserve chromatic edges.
    _, edge_std = cv2.meanStdDev(cv2.Laplacian(frame, cv2.CV_32F))
    return float(edge_std.max() ** 2)


def _marker_focus(frame: np.ndarray, marks: dict[int, np.ndarray]) -> float:
    """Two-pixel edge contrast relative to the black and white ink in each tag."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ratios = []
    for quad in marks.values():
        x, y, w, h = cv2.boundingRect(quad.astype("f"))
        patch = gray[max(0, y - 3) : y + h + 3, max(0, x - 3) : x + w + 3]
        gradient = cv2.max(
            cv2.absdiff(patch[2:, 1:-1], patch[:-2, 1:-1]),
            cv2.absdiff(patch[1:-1, 2:], patch[1:-1, :-2]),
        )
        black, white = np.percentile(patch, [5, 95])
        ratios.append(np.percentile(gradient, 95) / max(1, white - black))
    return float(np.median(ratios))


def sample_front(
    read: Callable[[], np.ndarray], table: dict, *, allow_card: bool = False, relaxed: bool = False,
) -> FrontSample | np.ndarray:
    """Collect a short stationary burst, extending it only while the camera settles."""
    minimum = max(_profile(table, ctx)["min_sharpness"] for ctx in ("front_pick", "front_place"))
    require_sequence = is_printed(table)
    recent: deque[tuple[int, float, dict[int, np.ndarray]]] = deque(maxlen=_BURST_SIZE)
    images: deque[tuple[int, dict, np.ndarray]] = deque(maxlen=_BURST_SIZE)
    recent_valid: deque[tuple[int, float, dict[int, np.ndarray], np.ndarray]] = deque(maxlen=_BURST_SIZE)
    reason = "画面模糊或缺少纹理"
    deadline = None
    last_total = 0
    for total in range(1, _MAX_EXPOSURES + 1):
        frame = read()  # stale frames, control loss and cancellation must propagate immediately
        last_total = total
        now = time.monotonic()
        if deadline is None:
            deadline = now + _FOCUS_TIMEOUT
        if now > deadline:
            break
        _check_frame(frame)
        sharpness = _sharpness(frame)
        if sharpness < minimum and not relaxed:
            reason = "画面模糊或缺少纹理"
            continue
        try:
            latest = _table_marks(frame, table, relaxed=relaxed)
            _spread(sorted(i for i in latest if i <= 6))
        except MissingMarks as exc:
            reason = str(exc)
            continue
        except cv2.error as exc:
            raise ValueError("底板定位失败，请检查全景画面与内参") from exc
        if relaxed:
            recent_valid.append((total, now, latest, frame.copy()))
        focus = _marker_focus(frame, latest)
        recent.append((total, focus, latest))
        if require_sequence:
            images.append((total, latest, frame.copy()))
        if total < _BURST_SIZE:
            continue
        # A tag must be visible in the current image and in every contributing exposure.
        # Never build a seemingly complete board from disjoint partial views.
        matching = [
            (score, marks) for index, score, marks in recent
            if total - index < _BURST_SIZE and latest.keys() <= marks.keys()
        ]
        # During autofocus the whole burst can be soft, so relative ranking alone is
        # insufficient. Wait briefly for strong edges; the threshold is a settling
        # hint, not a permanent rejection of lower-contrast cameras.
        focused = [marks for score, marks in matching if score >= _FOCUSED_EDGE_RATIO]
        if focus >= _FOCUSED_EDGE_RATIO and len(focused) >= 3:
            group = focused
        elif (total == _MAX_EXPOSURES or now >= deadline - 0.08) and len(matching) >= 3:
            group = [marks for _, marks in matching]
        elif relaxed and total >= _BURST_SIZE and len(matching) >= 3:
            group = [marks for _, marks in matching]
        else:
            reason = "对焦或定位码可见范围尚未稳定"
            continue
        # Registration can combine the best tags in a burst. Motion perception
        # may only vote on the uninterrupted suffix ending at the current frame.
        consecutive = []
        for index, marks, img in reversed(images):
            if index != total - len(consecutive) or not any(marks is current for current in group):
                break
            consecutive.append(img)
        if require_sequence and len(consecutive) < 3 and not relaxed:
            reason = f"未取得连续三帧有效的 {board_label(table)}画面"
            continue
        corners = {i: np.median([marks[i] for marks in group], axis=0) for i in latest}
        return FrontSample(frame, corners, latest, len(group), total, tuple(reversed(consecutive)))
    if relaxed and recent_valid:
        last_idx, last_ts, last_marks, last_frame = recent_valid[-1]
        # Never disguise a stale frame after sustained marker loss as a fresh observation.
        fresh_enough = (last_total - last_idx) <= 3 and (time.monotonic() - last_ts) <= 0.45
        if fresh_enough:
            tail = [entry for entry in recent_valid if last_idx - entry[0] < _BURST_SIZE and last_marks.keys() <= entry[2].keys()]
            corners = {i: np.median([entry[2][i] for entry in tail], axis=0) for i in last_marks}
            exposures = tuple(entry[3] for entry in tail[-3:])
            return FrontSample(last_frame, corners, last_marks, len(tail), last_total, exposures)
        reason = f"持续失去定位码（共采 {last_total} 帧，最后有效为第 {last_idx} 帧，{reason}）"
    if allow_card:
        # A light-meter test can deliberately obscure the board. It never authorises a pick.
        return frame
    message = f"全局摄像头多帧复核失败，{reason}。请检查焦点、光照及遮挡。"
    if not recent and require_sequence:
        # A dark/soft frame may have skipped marker detection. Only an actual
        # absence of enough tags for registration permits fixed-pick fallback.
        _check_frame(frame)
        try:
            marks = _table_marks(frame, table, relaxed=True)
            _spread(sorted(i for i in marks if i <= 6))
        except MissingMarks as exc:
            raise MissingMarks(message) from exc
    raise ValueError(message)


def _homography(board: dict, k: np.ndarray, z: float) -> np.ndarray:
    rotation = cv2.Rodrigues(np.asarray(board["rvec"], dtype=float))[0]
    return k @ np.column_stack((rotation[:, :2], np.asarray(board["tvec"]) + z * rotation[:, 2]))


def _project(pts: np.ndarray, h: np.ndarray) -> np.ndarray:
    # These calibrated transforms have positive depth on the visible board.
    # OpenCV otherwise maps a zero denominator to (0, 0) and folds negative
    # depths back onto the plane, including during offline model comparison.
    depth = np.asarray(pts, dtype=float) @ h[2, :2] + h[2, 2]
    if not np.isfinite(depth).all() or np.any(depth <= np.finfo(np.float32).eps):
        raise ValueError("工作面投影深度无效，请复核相机方向和标定。")
    xy = cv2.perspectiveTransform(pts[None].astype(float), h)[0]
    if not np.isfinite(xy).all():
        raise ValueError("工作面投影无效")
    return xy


def _sticker_rotation(expected: np.ndarray, measured: np.ndarray) -> tuple[np.ndarray, float]:
    """Rotate a square about its surveyed centre. Never fit translation, scale or shear."""
    centre = expected.mean(axis=0)
    a = expected - centre
    b = measured - measured.mean(axis=0)
    cross = np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    angle = np.arctan2(cross, np.sum(a * b))
    c, s = np.cos(angle), np.sin(angle)
    return centre + a @ np.array([[c, s], [-s, c]]), float(np.degrees(angle))


def _printed_consensus(src: np.ndarray, dst: np.ndarray, tolerance: float) -> bool:
    """Test every printed corner before allowing RANSAC to discard a whole tag."""
    plane, _ = cv2.findHomography(src, dst, 0)
    if plane is None:
        return False
    # Least squares minimises average error. On a tilted board one near corner
    # can miss the pixel bound even when a common plane fits *all* the corners.
    # Give the worst residuals more weight for up to three further fits. This
    # plane only selects the tags. PnP and metric checks use the original pixels.
    xy1 = np.column_stack((src, np.ones(len(src))))
    weights = np.ones(len(src))
    for iteration in range(4):
        depth = xy1 @ plane[2]
        if not np.isfinite(depth).all() or np.any(depth <= 0):
            return False
        error = np.linalg.norm((xy1 @ plane[:2].T) / depth[:, None] - dst, axis=1)
        if error.max() <= tolerance:
            return True
        if iteration == 3 or not np.isfinite(error).all():
            break
        if iteration == 0:
            rows = np.zeros((len(src), 2, 8))
            rows[:, 0, :3] = rows[:, 1, 3:6] = xy1
            rows[:, :, 6:] = -dst[:, :, None] * src[:, None, :]
        weights *= error / error.max()
        scale = (np.sqrt(weights) / depth)[:, None]
        coefficients, _, rank, _ = np.linalg.lstsq(
            (rows * scale[:, :, None]).reshape(-1, 8), (dst * scale).ravel(), rcond=None
        )
        if rank != 8:
            break
        plane = np.append(coefficients, 1.0).reshape(3, 3)
    return False


def _frame_overflow(points: np.ndarray) -> str:
    """Report the worst crop across the raw and rectified 640 × 480 views."""
    u, v = points.min(axis=0)
    right, bottom = points.max(axis=0) - [639, 479]
    return "、".join(
        f"{side}约 {int(np.ceil(amount))} px"
        for side, amount in (("左侧", -u), ("右侧", right), ("上方", -v), ("下方", bottom))
        if amount > 0
    )


def _pose(
    frame: np.ndarray | FrontSample, table: dict, reference: dict | None, *, relaxed: bool = False,
    reference_errors: dict[str, str] | None = None,
) -> dict:
    k, dist = _camera(table)
    marks = _marks(table)
    burst = frame if isinstance(frame, FrontSample) else None
    seen = burst.corners if burst else _table_marks(frame, table, relaxed=relaxed)
    fit = sorted(i for i in seen if i <= 6)
    _spread(fit)
    undist = {i: cv2.undistortPoints(pts[:, None], k, dist, P=k)[:, 0] for i, pts in seen.items()}
    trial = table.get("trial_markers") is True
    if not trial:
        # A minimal RANSAC sample can discard a whole printed tag even when
        # every corner fits the same plane. Verify full consensus first, using
        # only 01–06. The independent 07–09 checks below must stay out of it.
        src = np.vstack([marks[i - 1, :, :2] for i in fit])
        dst = np.vstack([undist[i] for i in fit])
        tolerance_px = 1.8
        if not is_printed(table) or not _printed_consensus(src, dst, tolerance_px):
            _, mask = cv2.findHomography(src, dst, cv2.RANSAC, tolerance_px)
            if mask is None:
                raise ValueError("底板标记无法拟合")
            fit = [i for i, valid in zip(fit, mask.reshape(-1, 4), strict=True) if valid.all()]
            _spread(fit)
    world = np.vstack([marks[i - 1] for i in fit])
    active = np.vstack([table["pick_bounds"], table["place_bounds"]]).reshape(-1, 2)
    if np.any(world[:, :2].min(axis=0) > active.min(axis=0)) or np.any(
        world[:, :2].max(axis=0) < active.max(axis=0)
    ):
        raise ValueError("当前定位码分布范围不足以覆盖取放中心区域")
    pixels = np.vstack([seen[i] for i in fit])
    ok, r, t = cv2.solvePnP(world, pixels, k, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if ok and trial:
        # A single slanted edge can otherwise reject an entire sticker in RANSAC.
        # Refine the pose with every visible 01–06 sticker. 07–09 never enter either fit.
        back = np.linalg.inv(_homography({"rvec": r.ravel(), "tvec": t.ravel()}, k, 0))
        for index, i in enumerate(fit):
            square = world[4 * index : 4 * index + 4, :2]
            square[:] = _sticker_rotation(square, _project(undist[i], back))[0]
        ok, r, t = cv2.solvePnP(world, pixels, k, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("无法确定相机位姿")
    rotation = cv2.Rodrigues(r)[0]
    camera = -rotation.T @ t
    if (
        not np.isfinite(camera).all()
        or camera[2, 0] < 150
        or rotation[2, 2] > -0.45
        or ((marks @ rotation.T + t.reshape(1, 1, 3))[:, :, 2] <= 0).any()
    ):
        raise ValueError("相机位姿翻转或倾角异常")
    board = {
        "ids": sorted(seen),
        "fit_ids": fit,
        "rvec": r.ravel().tolist(),
        "tvec": t.ravel().tolist(),
        "camera_mm": camera.ravel().tolist(),
    }
    if table.get("corner") is not None:
        view = _view(table)
        board["preview"] = {"scale": float(view[0, 0]), "origin": view[:2, 2].tolist()}
    reproj = cv2.projectPoints(world, r, t, k, dist)[0].reshape(-1, 2)
    board["rms_px"] = round(float(np.sqrt(np.mean(np.sum((reproj - pixels) ** 2, axis=1)))), 3)
    pose_warnings: list[str] = []
    absent_witnesses = sorted({7, 8, 9} - seen.keys())
    if relaxed and absent_witnesses:
        sort_policy.add_note(
            pose_warnings, f"缺少独立复核码 {absent_witnesses}，已按其余 {sorted(seen)} 号定位码解算底板位姿"
        )
    if board["rms_px"] > (4.0 if relaxed else 1.5):
        raise ValueError("全景角点重投影误差过大")
    elif relaxed and board["rms_px"] > 1.5:
        pose_warnings.append(f"全景角点重投影误差偏大 ({board['rms_px']:.2f} px)，继续使用最新位姿")
    back = np.linalg.inv(_homography(board, k, 0))
    errors = {}
    fit_errors = {}
    # Only the corners of hand-placed fitting tags get a 1 mm allowance at the
    # default tolerance. Respect stricter surveys, centres and all independent checks.
    fit_limit = 4.0 if burst and trial and table["board_tol_mm"] == 3.0 else table["board_tol_mm"]
    if burst:
        board["samples"] = {"used": burst.used, "total": burst.total}
    if trial:
        board.update(marker_angles_deg={}, center_errors_mm={})
    for i in seen:
        measured = _project(undist[i], back)
        expected = marks[i - 1, :, :2]
        if burst:
            last = cv2.undistortPoints(burst.latest[i][:, None], k, dist, P=k)[:, 0]
            shift = float(np.linalg.norm((_project(last, back) - measured).mean(axis=0)))
            if not shift <= table["drift_tol_mm"]:
                if relaxed:
                    sort_policy.add_note(pose_warnings, f"采样期间标记 {i:02} 偏移 {shift:.2f} mm，继续使用最新位姿")
                else:
                    raise ValueError(f"采样期间标记 {i:02} 移动 {shift:.2f} mm，请固定相机和底板后重试")
        if trial:
            center_error = float(np.linalg.norm(measured.mean(axis=0) - expected.mean(axis=0)))
            expected, angle = _sticker_rotation(expected, measured)
            if not center_error <= table["board_tol_mm"]:
                if relaxed:
                    sort_policy.add_note(pose_warnings, f"标记 {i:02} 中心误差 {center_error:.2f} mm 超限，继续执行")
                else:
                    raise ValueError(f"标记 {i:02} 中心误差 {center_error:.2f} mm 超限")
            if not abs(angle) <= 4:
                if relaxed:
                    sort_policy.add_note(pose_warnings, f"标记 {i:02} 旋转 {angle:.2f}°，继续执行")
                else:
                    raise ValueError(f"标记 {i:02} 旋转 {angle:.2f}° 超过手贴码试验上限 4°")
            edges = np.linalg.norm(measured - np.roll(measured, 1, axis=0), axis=1)
            if np.max(abs(edges - table["marker_size_mm"])) > 0.1 * table["marker_size_mm"]:
                if relaxed:
                    sort_policy.add_note(pose_warnings, f"标记 {i:02} 边长偏差略大，继续执行")
                else:
                    raise ValueError(f"标记 {i:02} 边长或形状异常")
            board["marker_angles_deg"][str(i)] = round(angle, 3)
            board["center_errors_mm"][str(i)] = round(center_error, 3)
        delta = measured - expected
        error = float(np.linalg.norm(delta, axis=1).max())
        limit = fit_limit if i <= 6 else table["board_tol_mm"]
        if not error <= limit:
            if relaxed and error <= max(12.0, limit * 3.0):
                sort_policy.add_note(pose_warnings, f"标记 {i:02} 复核误差 {error:.2f} mm（允许 {limit:g} mm），继续执行")
            else:
                raise ValueError(f"标记 {i:02} 复核误差 {error:.2f} mm 超限（角点允许 {limit:g} mm）")
        if i <= 6:
            fit_errors[str(i)] = round(error, 3)
        else:
            errors[str(i)] = round(error, 3)
    board.update(
        fit_errors_mm=fit_errors,
        fit_limit_mm=fit_limit,
        errors_mm=errors,
        max_error_mm=max(errors.values()) if errors else max(fit_errors.values(), default=0.0),
        centers_uv={str(i): pts.mean(axis=0).tolist() for i, pts in seen.items()},
    )
    drift = 0.0
    gray_quads = {}
    for ctx in ("front_pick", "front_place"):
        card = _gray_card(table, ctx)
        if card is None:
            if _auto_reference(table, ctx):
                continue
            u, v, w, h = table["profiles"][ctx]["gray_roi"]
            gray_quads[ctx] = np.float32([[u, v], [u + w, v], [u + w, v + h], [u, v + h]])
            continue
        uv = cv2.projectPoints(np.column_stack((card, np.zeros(4))), r, t, k, dist)[0][:, 0]
        if not vision._in_frame(uv) or not cv2.isContourConvex(uv.astype("f")):
            if relaxed:
                sort_policy.add_note(pose_warnings, f"{_LABELS[ctx]}灰块超出相机画面，已跳过灰块校验")
                continue
            raise ValueError(f"{_LABELS[ctx]}灰块超出相机画面或投影异常")
        if np.linalg.norm(np.roll(uv, -1, axis=0) - uv, axis=1).min() < 12:
            if relaxed:
                sort_policy.add_note(pose_warnings, f"{_LABELS[ctx]}灰块投影偏小，已跳过灰块校验")
                continue
            raise ValueError(f"{_LABELS[ctx]}灰块投影太小，最短边至少需要 12 像素")
        gray_quads[ctx] = uv.astype("f")
        if reference is not None:
            moved = _project(card, np.linalg.inv(_homography(reference, k, 0)) @ _homography(board, k, 0))
            drift = max(drift, float(np.linalg.norm(moved - card, axis=1).max()))
    cropped = []
    slots = table.get("destinations")
    for index, (key, points, z) in enumerate(_zones(table)):
        if camera[2, 0] <= z + 50:
            raise ValueError("全景相机低于工作面")
        raw = cv2.projectPoints(np.column_stack((points, np.full(5, z))), r, t, k, dist)[0][:, 0]
        projected = np.vstack((raw, _project(points, _homography(board, k, z))))
        if not vision._in_frame(projected):
            area = "玉石区" if key == "pick" else "放置区"
            if key == "place" and slots:
                area = f"{slots[index - 1]['id']} 号落点"
            cropped.append(f"{area}（{_frame_overflow(projected)}）")
            continue
        for ctx, ref in gray_quads.items():
            if cv2.intersectConvexConvex(ref, raw[:4].astype("f"))[0] > 0:
                if reference_errors is not None:
                    reference_errors[ctx] = "灰块与搜索区域重叠，请重新取样"
                elif relaxed and not is_printed(table):
                    sort_policy.add_note(pose_warnings, f"{_LABELS[ctx]}灰块与搜索区域重叠，继续执行")
                else:
                    raise ReferenceQualityError(f"{_LABELS[ctx]}灰块与搜索区域重叠，请重新取样")
        if reference is not None:
            moved = _project(points, np.linalg.inv(_homography(reference, k, z)) @ _homography(board, k, z))
            drift = max(drift, float(np.linalg.norm(moved - points, axis=1).max()))
    if cropped:
        raise ValueError("取放搜索范围超出相机画面 · " + "、".join(cropped) + "。请调整全局摄像头取景。")
    if drift > table["drift_tol_mm"]:
        if relaxed:
            sort_policy.add_note(pose_warnings, f"全景相机偏移 {drift:.2f} mm（超 {table['drift_tol_mm']} mm），沿用最新位姿继续")
        else:
            raise ValueError(f"全景相机已移动 {drift:.2f} mm，请重新识别")
    board["drift_mm"] = round(drift, 3)
    if pose_warnings:
        board["warnings"] = pose_warnings
    return board


def locate(
    frame: np.ndarray | FrontSample, table: dict, reference: dict | None = None, *, relaxed: bool = False,
    reference_errors: dict[str, str] | None = None,
) -> dict:
    """Solve a fresh board pose and compare task-plane drift against a reviewed frame."""
    _check_frame(raw_frame(frame))
    validate_vision(table)
    try:
        return _pose(frame, table, reference, relaxed=relaxed, reference_errors=reference_errors)
    except (cv2.error, np.linalg.LinAlgError) as exc:
        raise ValueError("底板定位失败，请检查全景画面与内参") from exc


def _correct(frame: np.ndarray, gains: np.ndarray) -> np.ndarray:
    lut = np.clip(np.rint(np.arange(256)[:, None] * gains), 0, 255).astype(np.uint8)
    return cv2.LUT(frame, lut.reshape(256, 1, 3))


def _clip_pct(frame: np.ndarray) -> float:
    # Ignore a single saturated channel on deliberately vivid colour targets.
    white = cv2.inRange(frame, (250, 250, 250), (255, 255, 255))
    return 100.0 * cv2.countNonZero(white) / white.size


def _sample_card(
    frame: np.ndarray, table: dict, board: dict, card: np.ndarray
) -> tuple[np.ndarray, list, bool]:
    """Sample the central half on each axis and verify all four physical edges in the raw frame."""
    k, dist = _camera(table)
    r, t = np.asarray(board["rvec"]), np.asarray(board["tvec"])
    centre = card.mean(axis=0)
    inner = centre + (card - centre) / 2
    along = np.linspace(0, 1, 16)[:, None]
    grid = inner[0] + along * (inner[1] - inner[0]) + along[:, None] * (inner[3] - inner[0])
    # Project an actual grid including lens distortion, not an enclosing pixel
    # rectangle. A small rotation would otherwise admit the surrounding board.
    edges = np.roll(card, -1, axis=0) - card
    outline = card[:, None] + (0.2 + 0.6 * along) * edges[:, None]
    xy = np.vstack([grid, outline]).reshape(-1, 2)
    uv = cv2.projectPoints(np.column_stack((xy, np.zeros(len(xy)))), r, t, k, dist)[0].reshape(-1, 16, 2)
    border = uv[16:]
    direction = border[:, -1:] - border[:, :1]
    normal = direction[:, :, ::-1] * [-1.0, 1.0]
    normal *= 2.5 / np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-6)
    sites = np.vstack([uv[:16], border + normal, border - normal])
    if not vision._in_frame(sites) or np.any(sites > [639, 479]):
        raise ValueError("全景灰块边缘超出画面，请在四周留出至少 3 像素背景")
    pixels = cv2.remap(frame, sites.astype("f"), None, cv2.INTER_LINEAR)
    ref = pixels[:16]
    # A missing card can have exactly the same chroma as the surrounding
    # neutral board. In that case the grey value alone cannot confirm a sample.
    inside, outside = np.split(pixels[16:].mean(axis=2), 2)
    gray = np.median(ref.mean(axis=2))
    contrast = np.abs(np.median(inside - outside, axis=1))
    visible = np.all(contrast >= max(3.0, gray * 0.05)) and np.all(
        np.abs(np.median(inside, axis=1) - gray) <= max(8.0, gray * 0.10)
    )
    quad = uv[[0, 0, 15, 15], [0, 15, 15, 0]]
    return ref, quad.round(2).tolist(), bool(visible)


class FocusError(ValueError):
    """Only focus failed on an otherwise usable wrist image."""


class ExposureError(ValueError):
    """Only exposure failed. The caller may take another frame while stationary."""


class ReferenceQualityError(ValueError):
    """A captured, registered frame has no usable colour reference."""


def _require_quality(report: dict) -> None:
    if not report["ok"]:
        if report.get("focus_only"):
            raise FocusError(report["reason"])
        error = ExposureError if report.get("exposure_only") else ValueError
        raise error(report["reason"])


def _expand_poly(poly: np.ndarray, margin_mm: float) -> np.ndarray:
    """Expand a convex board-plane polygon outward from its centroid."""
    pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    centre = pts.mean(axis=0)
    delta = pts - centre
    lengths = np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-6)
    return (pts + delta / lengths * margin_mm).astype(np.float32)


def _front_grid(table: dict, board: dict) -> np.ndarray:
    """Project disjoint blank 20 mm squares through this burst's registered camera."""
    marks = _marks(table)
    forbidden = [_expand_poly(poly, 10.0) for poly in _paper(marks, table)]
    forbidden.extend(_expand_poly(zone[1][:4], 12.0) for zone in _zones(table))
    for x0, y0, _, x1, y1, _ in table.get("obstacles", []):
        forbidden.append(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
    centres = marks[:, :, :2].mean(axis=1)
    x_min, y_min = centres.min(axis=0)
    x_max, y_max = centres.max(axis=0)
    squares = []
    for x in np.arange(x_min, x_max - 20, 24):
        for y in np.arange(y_min, y_max - 20, 24):
            quad = np.float32([[x, y + 20], [x + 20, y + 20], [x + 20, y], [x, y]])
            if on_board(table, quad) and not any(cv2.intersectConvexConvex(quad, p)[0] > 0 for p in forbidden):
                squares.append(quad[0])
    if not squares:
        return np.empty((0, 8, 8, 2), dtype=np.float32)
    along = np.linspace(0, 20, 8)
    offsets = np.stack(np.meshgrid(along, -along), axis=-1)
    xy = np.asarray(squares)[:, None, None, :] + offsets
    k, dist = _camera(table)
    xyz = np.column_stack((xy.reshape(-1, 2), np.zeros(xy.size // 2)))
    uv = cv2.projectPoints(xyz, np.asarray(board["rvec"]), np.asarray(board["tvec"]), k, dist)[0]
    uv = uv.reshape(xy.shape).astype("f")
    inside = ((uv >= 6) & (uv <= [633, 473])).all(axis=(1, 2, 3))
    span = np.ptp(uv, axis=(1, 2)).min(axis=1)
    return uv[inside & (span >= 5)]


@dataclass(frozen=True)
class _BoardReference:
    """One exposure's consensus and a bounded set of outlines for the raw image."""

    sample: np.ndarray | None
    quad: list | None
    reason: str
    regions: list[dict]
    valid_count: int
    total_count: int


def _front_board_sample(frame: np.ndarray, grid: np.ndarray, profile: dict) -> _BoardReference:
    """Give each valid patch one vote. Never use the old fixed ROI when consensus fails."""
    if not len(grid):
        return _BoardReference(None, None, "未找到可见的底板空白区，请检查相机视野和障碍物", [], 0, 0)
    pixels = cv2.remap(frame, grid.reshape(-1, 8, 2), None, cv2.INTER_LINEAR).reshape(-1, 64, 3)
    lo, levels, hi = np.percentile(pixels, [10, 50, 90], axis=1)
    target = profile["target_gray"]
    gain = target * np.asarray(profile["gain_bgr"]) / np.maximum(levels, 1.0)
    causes = {
        "光照不足": levels.min(axis=1) < max(28.0, 0.55 * target),
        "底板取样区过亮": (hi.max(axis=1) >= 250) | (gain.min(axis=1) < 0.5),
        "底板空白区不均匀或被遮挡": (hi - lo).max(axis=1) > 32,
        "底板取样区偏色": 100 * np.ptp(levels, axis=1) > profile["max_cast_pct"] * levels.mean(axis=1),
    }
    reasons = np.full(len(grid), "", dtype=object)
    for reason, mask in causes.items():
        reasons[mask & (reasons == "")] = reason
    valid = reasons == ""
    if valid.any():
        distance = np.abs(levels - np.median(levels[valid], axis=0)).max(axis=1)
        reasons[valid & (distance > 20)] = "与其他采样区亮度或颜色不一致"
    good, bad = np.flatnonzero(reasons == ""), np.flatnonzero(reasons != "")
    corners = grid[:, [0, 0, 7, 7], [0, 7, 7, 0]].astype(float).round(2)
    # Keep the overlay legible even if a hand covers the entire field.
    regions = []
    for group in (good, bad):
        for i in group[np.linspace(0, len(group) - 1, min(len(group), 8), dtype=int)]:
            regions.append({"quad_uv": corners[i].tolist(), "ok": not reasons[i], "reason": reasons[i]})
    if len(good) < 3:
        problem = max(causes, key=lambda msg: np.count_nonzero(reasons == msg))
        if valid.sum() >= 3:
            problem = "底板空白区亮度或色偏不一致"
        elif not np.any(reasons == problem):
            problem = "底板空白区参考不足"
        return _BoardReference(None, None, f"{problem}（至少需要 3 处一致的采样）", regions, len(good), len(grid))
    # The median of per-square BGR medians resists a local shadow or a bright stripe.
    neutral = np.median(levels[good], axis=0)
    best = good[np.abs(levels[good] - neutral).max(axis=1).argmin()]
    sample = np.rint(neutral).astype(np.uint8).reshape(1, 1, 3)
    return _BoardReference(sample, corners[best].tolist(), "", regions, len(good), len(grid))


def _wrist_adaptive_board_sample(frame: np.ndarray, profile: dict) -> tuple[np.ndarray | None, str]:
    """Find consistent neutral white-board background across outer wrist margins.

    Avoids the central target area and bottom gripper fingers so shadows,
    arm pose shifts and ambient light changes without wrist LED remain balanced.
    """
    target = profile["target_gray"]
    gain_bgr = np.asarray(profile["gain_bgr"], dtype=float)
    max_cast = profile["max_cast_pct"]
    w, h = 16, 16
    sites: list[tuple[int, int]] = []
    for y in (24, 56, 88):
        for x in (40, 100, 160, 220, 280, 340, 400, 460, 520, 580):
            sites.append((x, y))
    for y in (128, 168, 208, 248, 280):
        for x in (32, 80, 128, 496, 544, 592):
            sites.append((x, y))

    patches = []
    reasons: dict[str, int] = {"dark": 0, "bright": 0, "cast": 0, "uneven": 0}
    for x, y in sites:
        patch = frame[y : y + h, x : x + w]
        lo, gray, hi = np.percentile(patch, (10, 50, 90), axis=(0, 1))
        if min(gray) < max(28.0, 0.45 * target):
            reasons["dark"] += 1
            continue
        if max(hi) >= 250 or min(target * gain_bgr / np.maximum(gray, 1.0)) < 0.5:
            reasons["bright"] += 1
            continue
        if max(hi - lo) > 35:
            reasons["uneven"] += 1
            continue
        if 100.0 * float(np.ptp(gray)) > max_cast * max(float(gray.mean()), 1.0):
            reasons["cast"] += 1
            continue
        patches.append(patch)

    if len(patches) < 4:
        top = max(reasons, key=reasons.get)
        mapping = {
            "dark": "光照不足",
            "bright": "底板取样区过亮",
            "cast": "灰块偏色",
            "uneven": "灰块被遮挡或不均匀",
        }
        return None, mapping[top] if reasons[top] > 0 else "灰块被遮挡或不均匀"

    levels = np.median(patches, axis=(1, 2))
    distance = np.abs(levels - np.median(levels, axis=0)).max(axis=1)
    if np.count_nonzero(distance <= 20) < 4:
        return None, "灰块被遮挡或不均匀"
    return patches[int(distance.argmin())], ""


def _wrist_board_sample(frame: np.ndarray, profile: dict) -> np.ndarray | None:
    """Find consistent neutral background near a bright fixed-point wrist sample."""
    u, v, w, h = profile["gray_roi"]
    patches = []
    # Avoid the centre of the image (jade and fingers). Only use local evidence
    # near the surveyed reference, never the brightest pixels of the whole frame.
    for y in (v - 2 * h, v, v + 2 * h):
        for x in (u - 2 * w, u, u + 2 * w):
            if x < 0 or y < 0 or x + w > frame.shape[1] or y + h > frame.shape[0]:
                continue
            patch = frame[y : y + h, x : x + w]
            lo, gray, hi = np.percentile(patch, (10, 50, 90), axis=(0, 1))
            if min(gray) < max(28, 0.55 * profile["target_gray"]) or max(hi) >= 250:
                continue
            if max(hi - lo) > 35 or 100 * np.ptp(gray) > profile["max_cast_pct"] * gray.mean():
                continue
            if min(profile["target_gray"] * np.asarray(profile["gain_bgr"]) / gray) < 0.5:
                continue  # Too bright to normalise with the permitted gain.
            patches.append(patch)
    if len(patches) < 3:
        return None
    levels = np.median(patches, axis=(1, 2))
    distance = np.abs(levels - np.median(levels, axis=0)).max(axis=1)
    if np.count_nonzero(distance <= 18) < 3:
        return None
    return patches[int(distance.argmin())]


def _lighting(
    frame: np.ndarray,
    table: dict,
    context: str,
    *,
    card: bool = False,
    region: np.ndarray | None = None,
    board: dict | None = None,
    neutral: _BoardReference | None = None,
    reference_issue: str = "",
) -> tuple[np.ndarray, dict]:
    _check_frame(frame)
    profile = _profile(table, context)
    gray_card = _gray_card(table, context)
    warnings = [reference_issue] if reference_issue else []
    regions: list[dict] = []
    quad = None
    board_neutral = _auto_reference(table, context)
    ref_source = None
    if gray_card is not None:
        if board is None:
            raise ValueError("无法定位板面灰块，请重新核对全景标记")
        ref, quad, visible = _sample_card(frame, table, board, gray_card)
        if not visible:
            warnings.append("灰块边缘不清、移位或被遮挡，请核对位置和背景对比度")
    elif board_neutral and context.startswith("front_"):
        if neutral is None:
            if board is None:
                neutral = _BoardReference(None, None, "未能定位底板，无法自动校色", [], 0, 0)
            else:
                neutral = _front_board_sample(frame, _front_grid(table, board), profile)
        ref, quad, regions = neutral.sample, neutral.quad, neutral.regions
        if neutral.reason:
            warnings.append(neutral.reason)
        ref_source = "front_board" if ref is not None else "unavailable"
    elif board_neutral and context in ("wrist_pick", "wrist_place"):
        sampled, fail_reason = _wrist_adaptive_board_sample(frame, profile)
        if sampled is not None:
            ref = sampled
            ref_source = "wrist_board_adaptive"
        else:
            ref = frame[_sample(profile["gray_roi"])]
            warnings.append(fail_reason)
    else:
        ref = frame[_sample(profile["gray_roi"])]
    # With no consensus return an unchanged diagnostic view and no calibration gain.
    # A fixed rectangle from a different camera pose is never an implicit fallback.
    unavailable = ref is None
    if unavailable:
        ref = frame
    gray = np.median(ref, axis=(0, 1))
    target = profile["target_gray"]
    fixed_wrist = bool(table.get("fixed_drop")) and context in ("wrist_pick", "wrist_place")
    bright = max(gray) > 215 or max(gray) > 1.85 * target
    board_ref = None
    if (
        ref_source is None
        and fixed_wrist
        and bright
        and 100 * np.ptp(gray) <= profile["max_cast_pct"] * gray.mean()
    ):
        # A white board is not a grey card. Cross-check neighbouring tiles
        # before deciding whether the exposure is usable for colour correction.
        board_ref = _wrist_board_sample(frame, profile)
        if board_ref is not None:
            ref = board_ref
            gray = np.median(ref, axis=(0, 1))
            ref_source = "wrist_board"
    chroma = 100.0 * float(np.ptp(gray)) / max(float(np.mean(gray)), 1.0)
    gain = target / np.maximum(gray, 1.0) * profile["gain_bgr"]
    gain = np.ones(3) if unavailable else np.clip(gain, 0.5, 2.0)
    corrected = _correct(frame if card or region is None else region, gain)
    levels = np.median(_correct(ref, gain), axis=(0, 1))
    clipped = _clip_pct(frame)
    local_clip = _clip_pct(region) if region is not None else clipped
    sharp = _sharpness(frame)
    min_ratio = 0.45 if ref_source == "wrist_board_adaptive" else 0.55
    if min(gray) < 28 or min(gray) < min_ratio * target:
        if "光照不足" not in warnings:
            warnings.append("光照不足")
    elif bright and ref_source is None:
        warnings.append("底板取样区过亮" if fixed_wrist else "灰块过亮")
    if not unavailable and chroma > profile["max_cast_pct"] and "灰块偏色" not in warnings:
        warnings.append("灰块偏色")
    if (
        not unavailable
        and "灰块被遮挡或不均匀" not in warnings
        and np.ptp(np.percentile(ref, [10, 90], axis=(0, 1)), axis=0).max() > 35
    ):
        warnings.append("灰块被遮挡或不均匀")
    reference_ok = not warnings
    if context.startswith("front_") and not board_neutral:
        u, v, w, h = profile["gray_roi"]
        outline = quad if quad is not None else [[u, v], [u + w, v], [u + w, v + h], [u, v + h]]
        regions = [{"quad_uv": outline, "ok": reference_ok, "reason": "、".join(warnings)}]
    if max(clipped, local_clip) > profile["max_clip_pct"]:
        warnings.append("过曝")
    if sharp < profile["min_sharpness"]:
        warnings.append("画面模糊或缺少纹理")
    samples = {}
    if card:
        for name, roi in profile.get("color_samples", {}).items():
            patch = _sample(roi)
            bgr = corrected[patch]
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            ratio = float(np.mean(vision._mask(hsv, name) != 0))
            samples[name] = {
                "ok": ratio >= 0.8,
                "raw_bgr": np.median(frame[patch], axis=(0, 1)).tolist(),
                "bgr": np.median(bgr, axis=(0, 1)).tolist(),
                "hsv": np.median(hsv, axis=(0, 1)).tolist(),
                "coverage_pct": round(100 * ratio, 1),
            }
            if ratio < 0.8:
                warnings.append(f"{name} 色块不符")
    quality = {
        "context": context,
        "ok": not warnings,
        "focus_only": context == "wrist_pick" and warnings == ["画面模糊或缺少纹理"],
        "local_clip_only": warnings == ["过曝"] and clipped <= profile["max_clip_pct"],
        "exposure_only": bool(warnings) and set(warnings) <= {"光照不足", "灰块过亮", "底板取样区过亮", "过曝"},
        "reason": _LABELS[context] + " · " + "、".join(warnings) if warnings else "",
        "gray_bgr": gray.tolist(),
        "corrected_gray_bgr": levels.tolist(),
        "cast_pct": round(chroma, 2),
        "gain_bgr": gain.round(4).tolist(),
        "clip_pct": round(max(clipped, local_clip), 3),
        "frame_clip_pct": round(clipped, 3),
        "zone_clip_pct": round(local_clip, 3) if region is not None else None,
        "sharpness": round(sharp, 2),
        "sample_colors": samples,
    }
    if quad is not None:
        quality["gray_quad_uv"] = quad
    if context.startswith("front_"):
        quality["reference_ok"] = reference_ok
        quality["gray_regions"] = regions
        if neutral is not None:
            quality["gray_valid_count"] = neutral.valid_count
            quality["gray_total_count"] = neutral.total_count
    if ref_source is not None:
        quality["reference_source"] = ref_source
    return corrected, quality


def _zone_view(
    source: np.ndarray, board: dict, k: np.ndarray, points: np.ndarray, z: float, view: np.ndarray,
    *, distortion: np.ndarray | None = None, paper: np.ndarray | None = None,
) -> tuple[tuple[slice, slice], np.ndarray]:
    """Sample a plane from either the undistorted preview or the original camera pixels."""
    pixels = np.rint(_project(points[:4], view)).astype(np.int32)
    x, y, width, height = cv2.boundingRect(pixels)
    transform = view @ np.linalg.inv(_homography(board, k, z))
    transform[:2] -= np.outer([x, y], transform[2])
    area = slice(y, y + height), slice(x, x + width)
    if distortion is None:
        return area, cv2.warpPerspective(source, transform, (width, height))

    # A small jade stone can be only ~25 camera pixels across. Composing the
    # undistortion and plane transform avoids smoothing its edge twice.
    maps = cv2.initUndistortRectifyMap(k, distortion, None, transform @ k, (width, height), cv2.CV_32FC1)
    region = cv2.remap(source, *maps, cv2.INTER_CUBIC)
    if paper is not None:
        # Tags lie on the board, below the stone. Project their full outlines
        # into the raised tile without changing the original camera frame.
        to_tile = transform @ _homography(board, k, 0)
        for corners in paper:
            polygon = np.rint(_project(corners, to_tile)).astype(np.int32)
            cv2.fillConvexPoly(region, polygon, (100, 100, 100))
    return area, region


def _reflection_edges(tile: np.ndarray, inside: np.ndarray | None = None) -> np.ndarray | None:
    """Bound a narrow, uninterrupted specular band across a whole R1 landing tile."""
    low = tile.min(axis=2)
    # A white object, or a genuinely blown-out strip with no recoverable
    # detail, cannot be distinguished from a covered destination.
    if cv2.erode((low == 255).astype(np.uint8), None).any():
        return None
    # Use a median only to locate the edges. A JPEG ripple at a shoulder
    # otherwise moves the apparent edge by several pixels. All occupancy,
    # contrast and interruption tests below still use the original samples.
    bright = cv2.morphologyEx(
        (cv2.medianBlur(low, 3) >= 246).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 3), np.uint8)
    ).astype(bool)
    if not bright.any(axis=1).all():
        return None
    h, w = low.shape
    left = bright.argmax(axis=1)
    right = w - 1 - bright[:, ::-1].argmax(axis=1)
    width = right - left + 1
    # Both edges must continue beyond the reserved circle into the margins.
    # Reject broad glare, curved blobs and a widening around a pale stone.
    if left.min() < 2 or right.max() >= w - 2 or width.min() < 3 or width.max() > 0.30 * w:
        return None
    edges = np.column_stack((left, right))
    lines = np.column_stack((np.arange(h), np.ones(h)))
    fitted = lines @ np.linalg.lstsq(lines, edges, rcond=None)[0]
    if np.abs(edges - fitted).max() > 2.5:
        return None

    # The printed circle is outside this footprint. Its interior must be
    # neutral with soft shoulders, no colour, dark holes or sharp silhouettes.
    y, x = np.ogrid[:h, :w]
    if inside is None:
        # Standalone tile checks without a survey. Production passes the
        # projected 45 mm footprint below, including its subpixel origin.
        inside = ((x - (w - 1) / 2) / w) ** 2 + ((y - (h - 1) / 2) / h) ** 2 <= 0.43**2
    distance = np.maximum(left[:, None] - x, x - right[:, None])
    core = inside & (distance < -2)
    if not core.any() or (low[core] < 246).any() or (inside & (distance <= 0) & ~bright).any():
        return None
    # MJPEG can alternate complementary colours in neighbouring 2x2
    # blocks. Check their local colour as well as the raw peak, keeping
    # luminance, edge and hole tests on the unsmoothed image.
    if np.ptp(tile[inside], axis=1).max() > 25:
        return None
    # A single interpolated pixel can cross the rounded colour limit by
    # one level. A second pixel, a stronger peak or colour on the band is
    # not a quantization speckle. Never relax the raw contrast checks.
    local = cv2.GaussianBlur(tile.astype(np.float32), (5, 5), 0)
    chroma = np.ptp(local, axis=2)
    speckle = inside & (np.rint(chroma) > 12)
    if speckle.any() and (
        speckle.sum() > 1 or chroma[speckle].max() > 13 or distance[speckle].min() <= 2
    ):
        return None
    # Check against the unlit substrate as well. A low-contrast white stone
    # next to the band need not break the bright centre line.
    bare = inside & (distance > 8)
    if not bare.any():
        return None
    background = np.median(low[bare])
    # A one-channel dip from chroma ringing is not a dark silhouette.
    # Keep isolated luminance dips, deeper dips and connected shadows blocking.
    dark = inside & (low < background - 13)
    if dark.any() and (
        dark.sum() > 3 or low[dark].min() < background - 16
        or tile[dark].mean(axis=1).min() < background - 6
    ):
        return None
    residual = bare & (np.abs(low - background) > 6)
    if cv2.erode(residual.astype(np.uint8), None, iterations=2).any():
        return None
    if cv2.erode((core & (low < 250)).astype(np.uint8), None).any():
        return None
    levels = low.astype(np.int16)
    # A long reflection is flat along its length. Across its width the
    # shoulders can be steeper than the background, but only when rising
    # into the light. A hard step cannot explain a gradual reflection.
    if (inside[1:] & inside[:-1] & (np.abs(np.diff(levels, axis=0)) > 16)).any():
        return None
    step = np.diff(levels, axis=1)
    strong = inside[:, 1:] & inside[:, :-1] & (np.abs(step) > 16)
    if strong.any():
        # A gradient spans two samples. It may enter the shoulder on the
        # second one, especially if JPEG rounding delays the 246 crossing.
        # Require the transition to reach the brighter half of the ramp.
        shoulder = np.minimum(np.abs(distance[:, :-1]), np.abs(distance[:, 1:])) <= 2
        toward_light = step * np.diff(distance, axis=1) < 0
        contrast = np.median(low[core]) - background
        shoulder &= np.maximum(levels[:, :-1], levels[:, 1:]) >= background + contrast / 2
        gradual = 3 * np.abs(step) <= 2 * contrast
        if (strong & ~(shoulder & toward_light & gradual)).any():
            return None
    return edges


def _pale_object(region: np.ndarray, inside: np.ndarray) -> bool:
    """Find enclosed pale patches on a bright strip before gain correction loses detail."""
    low = region.min(axis=2)
    # A stone on the light can be either brighter or darker than the strip.
    # A level set crossing the tile is not a closed silhouette. RETR_LIST
    # also finds holes, including the dim centre of a pale object on white.
    for level in range(202, 256, 4):
        contours = cv2.findContours((low > level).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        for outline in contours:
            area = cv2.contourArea(outline)
            if area < 40:
                continue
            x, y, w, h = cv2.boundingRect(outline)
            if x == 0 or y == 0 or x + w == low.shape[1] or y + h == low.shape[0]:
                continue
            if min(w, h) < 0.45 * max(w, h) or area < 0.48 * w * h:
                continue
            mask = cv2.drawContours(np.zeros_like(low), [outline], -1, 1, -1)
            core = low[inside & (cv2.erode(mask, None, iterations=2) > 0)]
            ring = low[cv2.dilate(mask, None, iterations=3) > cv2.dilate(mask, None)]
            if not core.size or not ring.size:
                continue
            # Require consistent contrast around the outline. A highlight
            # sliding across a soft ramp normally has a brighter side.
            value = np.median(core)
            contrast = 3 if value == 255 else 8 if value >= 246 else 5
            if np.mean(ring <= value - contrast) >= 0.9 or np.mean(ring >= value + contrast) >= 0.9:
                return True
    return False


def _review_reflection(
    report: dict, sample: np.ndarray | FrontSample, table: dict, board: dict, points: np.ndarray,
    z: float, region: np.ndarray,
) -> dict:
    """Resolve local lighting only. Retain pixels and the full independent vacancy check."""
    if (
        not report["local_clip_only"] or not is_printed(table)
    ):
        return report
    # boundingRect includes both end pixels. A fraction of the rounded
    # tile width can include printed marks outside the reserved circle.
    projection = _view(table)
    uv = _project(points, projection)
    cx, cy = uv[4] - np.rint(uv[:4]).min(axis=0)
    drop_r = vision.DROP_RADIUS_MM
    if r1_tray.enabled(table):
        try:
            drop_r = r1_tray.resolve_tray(table, xy=points[4].tolist(), require_confirmed=False).outer_radius_mm
        except ValueError:
            pass
    radius = drop_r * abs(projection[0, 0])
    y, x = np.ogrid[:region.shape[0], :region.shape[1]]
    inside = (x - cx) ** 2 + (y - cy) ** 2 <= radius**2
    if inside.sum() < 200:
        return report
    if _pale_object(region, inside):
        return {**report, "pale_obstruction": True}
    if not isinstance(sample, FrontSample) or len(sample.exposures) < 3:
        return report
    transpose = not (region.min(axis=2) >= 246).any(axis=1).all()
    if transpose:
        inside = inside.T
    current = _reflection_edges(region.swapaxes(0, 1) if transpose else region, inside)
    if current is None:
        return report
    k, dist = _camera(table)
    for exposure in sample.exposures[-3:-1]:
        _, prior = _zone_view(cv2.undistort(exposure, k, dist), board, k, points, z, projection)
        edges = _reflection_edges(prior.swapaxes(0, 1) if transpose else prior, inside)
        if edges is None:
            return report
        # Interpolation may move a single edge sample by three pixels.
        # Require both sides of the stripe to remain stationary as a whole.
        delta = np.abs(current - edges)
        if delta.max() > 3 or (delta > 2).mean() > 0.02:
            return report
    return {
        **report, "ok": True, "local_clip_only": False, "exposure_only": False,
        "reason": "", "reflection_verified": True,
    }


def effective_clip_stats(
    tile: np.ndarray,
    glare_mask: np.ndarray | None = None,
    *,
    min_visible_ratio: float = 0.25,
) -> dict[str, float | int | bool]:
    """Compute clipped-pixel ratio over the verified non-glare effective area only.

    Never dilute remaining overexposure by counting verified glare pixels in the denominator.
    """
    total_px = int(tile.shape[0] * tile.shape[1])
    if total_px <= 0:
        return {
            "total_px": 0,
            "glare_px": 0,
            "effective_px": 0,
            "raw_clip_pct": 100.0,
            "effective_clip_pct": 100.0,
            "insufficient": True,
        }
    white = cv2.inRange(tile, (250, 250, 250), (255, 255, 255)) > 0
    raw_clip_pct = 100.0 * float(np.count_nonzero(white)) / float(total_px)
    if glare_mask is None:
        return {
            "total_px": total_px,
            "glare_px": 0,
            "effective_px": total_px,
            "raw_clip_pct": raw_clip_pct,
            "effective_clip_pct": raw_clip_pct,
            "insufficient": False,
        }
    valid = glare_mask == 0
    effective_px = int(np.count_nonzero(valid))
    glare_px = total_px - effective_px
    if effective_px <= 0 or (effective_px / float(total_px)) < min_visible_ratio:
        return {
            "total_px": total_px,
            "glare_px": glare_px,
            "effective_px": effective_px,
            "raw_clip_pct": raw_clip_pct,
            "effective_clip_pct": 100.0,
            "insufficient": True,
        }
    rest_white = int(np.count_nonzero(white & valid))
    effective_clip_pct = 100.0 * float(rest_white) / float(effective_px)
    return {
        "total_px": total_px,
        "glare_px": glare_px,
        "effective_px": effective_px,
        "raw_clip_pct": raw_clip_pct,
        "effective_clip_pct": effective_clip_pct,
        "insufficient": False,
    }


def _review_pick_glare(
    report: dict,
    sample: np.ndarray | FrontSample,
    table: dict,
    board: dict,
    points: np.ndarray,
    z: float,
    area: tuple[slice, slice],
    region: np.ndarray,
    view_shape: tuple[int, int],
) -> tuple[dict, np.ndarray | None]:
    """Verify a stationary overhead reflection strip crossing out of the R1 pick zone.

    Only clears local_clip_only when the unglared effective remainder stays within max_clip_pct.
    Retains the glare mask so no stone or vacancy is ever inferred inside clipped pixels.
    """
    if (
        not is_printed(table)
        or not isinstance(sample, FrontSample)
        or len(sample.exposures) < 3
        or np.count_nonzero(region.min(axis=2) >= 246) < 60
    ):
        return report, None
    k, dist = _camera(table)
    projection = _view(table)
    corners = points[:4]
    wide = corners + np.sign(corners - corners.mean(axis=0)) * 80
    tiles = []
    expanded = area
    for raw in sample.exposures[-3:]:
        expanded, tile = _zone_view(raw, board, k, wide, z, projection, distortion=dist)
        tiles.append(tile)
    glare = pick_lighting.glare(tiles, area, expanded, view_shape)
    if glare is None:
        return report, None
    stats = effective_clip_stats(region, glare[area])
    meta = {
        "raw_clip_pct": round(float(stats["raw_clip_pct"]), 3),
        "glare_area_px": int(stats["glare_px"]),
        "effective_area_px": int(stats["effective_px"]),
        "glare_excluded_clip_pct": round(float(stats["effective_clip_pct"]), 3),
    }
    if report.get("local_clip_only"):
        if stats["insufficient"]:
            report = {**report, **meta, "reason": "反光覆盖过大，有效取料区域不足"}
        elif float(stats["effective_clip_pct"]) <= table["profiles"]["front_pick"]["max_clip_pct"]:
            report = {
                **report,
                **meta,
                "ok": True,
                "local_clip_only": False,
                "exposure_only": False,
                "reason": "",
                "reflection_verified": True,
            }
        else:
            report = {**report, **meta}
    else:
        report = {**report, **meta}
    return report, glare


def lighting_check(frame: np.ndarray | FrontSample, table: dict, context: str) -> dict:
    """Read gray/colour references before a run. Never require colour cards during a pick."""
    region = board = None
    area = points = z = None
    raw = raw_frame(frame)
    reference_errors: dict[str, str] = {}
    if context in ("front_pick", "front_place"):
        try:
            board = locate(frame, table, reference_errors=reference_errors)
        except ValueError:
            if _profile(table, context).get("gray_board_mm") is not None:
                raise
            # A temporary colour card can obscure board markers. Exposure can
            # still be measured globally, but prepare_front always needs a pose.
            board = None
        if board:
            k, dist = _camera(table)
            _, points, z = _zones(table)[0 if context == "front_pick" else 1]
            direct = context == "front_pick" and bool(table.get("fixed_drop"))
            area, region = _zone_view(
                raw if direct else cv2.undistort(raw, k, dist), board, k, points, z, _view(table),
                distortion=dist if direct else None, paper=_paper(_marks(table), table) if direct else None,
            )
    report = _lighting(
        raw, table, context, card=True, region=region, board=board, reference_issue=reference_errors.get(context, "")
    )[1]
    if board and context == "front_place":
        report = _review_reflection(report, frame, table, board, points, z, region)
    elif board and context == "front_pick" and area is not None and region is not None:
        report, _ = _review_pick_glare(report, frame, table, board, points, z, area, region, (_SIZE[1], _SIZE[0]))
    return report


def corrected_preview(frame: np.ndarray, quality: dict) -> np.ndarray:
    """Recreate the calibrated BGR preview for a lighting report."""
    return _correct(frame, np.asarray(quality["gain_bgr"]))


def prepare_wrist(frame: np.ndarray, cfg: dict, context: str) -> tuple[np.ndarray, dict]:
    """Normalise a fresh wrist exposure for either alignment or release."""
    if context not in ("wrist_pick", "wrist_place"):
        raise ValueError("需要选定夹爪光照配置")
    calibrated, quality = _lighting(frame, cfg["table"], context)
    if sort_policy.collision_only(cfg):
        if not quality["ok"]:
            quality = {**quality, "warnings": [quality["reason"]], "bypassed": True}
        return calibrated, quality
    _require_quality(quality)
    return calibrated, quality


def prepare_front(
    frame: np.ndarray | FrontSample, cfg: dict, reference: dict | None = None, *, inspection: bool = False,
    defer_pick_quality: bool = False,
) -> tuple[np.ndarray, dict, dict, dict]:
    """Fixed playback may check the tray first. Only inspection may ignore a failed reference."""
    relaxed = not inspection and sort_policy.collision_only(cfg)
    table = cfg["table"]
    issues: dict[str, str] = {}
    board = locate(frame, table, reference, relaxed=relaxed, reference_errors=issues if inspection else None)
    # Reuse coordinates within a stationary burst only. Every exposure gets fresh pixel statistics.
    grid = None
    references: dict[str, _BoardReference] = {}
    vision_warnings: list[str] = list(board.get("warnings") or [])
    sample = frame
    frame = raw_frame(frame)
    k, dist = _camera(table)
    undistorted = cv2.undistort(frame, k, dist)
    h0 = _homography(board, k, 0)
    projection = _view(table)
    view = cv2.warpPerspective(undistorted, projection @ np.linalg.inv(h0), _SIZE)
    # Do not turn the white border of a neighbouring tag into a candidate at a raised plane.
    # Use the projected survey, not a contour search on the current colours.
    paper = _paper(_marks(table), table)
    for corners in paper:
        fixed = np.rint(_project(corners, h0)).astype(np.int32)
        cv2.fillConvexPoly(undistorted, fixed, (100, 100, 100))
    runtime = cfg.copy()
    quality = {}
    slots = table.get("destinations")
    colored_map = (
        {spec.id: spec for spec in r1_tray.resolve_trays(table, require_confirmed=False)}
        if r1_tray.enabled(table)
        else {}
    )
    if slots:
        runtime["drop_zones"] = {}
        runtime["drop_quality"] = {}
        runtime["unverified_slots"] = {}
        if colored_map:
            runtime["drop_planes"] = {}
            runtime["_board_pose"] = {"rvec": board["rvec"], "tvec": board["tvec"]}
    for index, (key, points, z) in enumerate(_zones(table)):
        context = "front_" + key
        if _auto_reference(table, context) and context not in references:
            if grid is None:
                grid = _front_grid(table, board)
            references[context] = _front_board_sample(frame, grid, table["profiles"][context])
        survey = _survey(points, projection)
        slot = slots[index - 1] if slots and key == "place" else None
        active = not slot or slot["xy"] == table["fixed_drop"]["xy"]
        if slot:
            runtime["drop_zones"][slot["id"]] = survey
            if slot["id"] in colored_map:
                spec = colored_map[slot["id"]]
                runtime["drop_planes"][slot["id"]] = {
                    "tray_id": spec.id,
                    "rim_z": spec.rim_height_mm,
                    "floor_z": spec.vision_floor_mm,
                    "stone_z": spec.vision_floor_mm + float(table["stone_height_mm"]),
                    "outer_radius_mm": spec.outer_radius_mm,
                    "inner_radius_mm": spec.inner_radius_mm,
                    "bottom_radius_mm": spec.bottom_radius_mm,
                }
        if active:
            runtime[key] = survey
        direct = key == "pick" and bool(table.get("fixed_drop"))
        area, region = _zone_view(
            frame if direct else undistorted, board, k, points, z, projection,
            distortion=dist if direct else None, paper=paper if direct else None,
        )
        corrected, report = _lighting(
            frame, table, context, region=region, board=board, neutral=references.get(context),
            reference_issue=issues.get(context, ""),
        )
        if direct and is_printed(table) and isinstance(sample, FrontSample):
            # Verify any stationary overhead glare crossing out of the pick zone
            # before building the 3-frame history and running exposure gates.
            report, glare = _review_pick_glare(
                report, sample, table, board, points, z, area, region, view.shape[:2]
            )
            if glare is not None:
                runtime["_glare"] = glare
                pick_lighting.record(runtime, "glare", glare)
            # Register only earlier pick crops that independently pass exposure
            # checks over the verified non-glare effective area. Never mix
            # historical pixels into the current image, particularly after a pickup.
            earlier = []
            valid_frames = 1 if report["ok"] else 0
            max_pick_clip = table["profiles"]["front_pick"]["max_clip_pct"]
            for prior in sample.exposures[-3:-1]:
                _, crop = _zone_view(
                    prior, board, k, points, z, projection, distortion=dist, paper=paper,
                )
                previous = (
                    _front_board_sample(prior, grid, table["profiles"][context])
                    if context in references and grid is not None else None
                )
                prior_image, prior_report = _lighting(prior, table, context, region=crop, board=board, neutral=previous)
                if prior_report["ok"]:
                    earlier.append(prior_image)
                    valid_frames += 1
                elif glare is not None and prior_report.get("local_clip_only"):
                    p_stats = effective_clip_stats(crop, glare[area])
                    if not p_stats["insufficient"] and float(p_stats["effective_clip_pct"]) <= max_pick_clip:
                        earlier.append(prior_image)
                        valid_frames += 1
            if report.get("reflection_verified"):
                report = {**report, "valid_frames": valid_frames}
            runtime["_contest_history"] = area[1].start, area[0].start, earlier
        if slot:
            report = _review_reflection(report, sample, table, board, points, z, region)
            runtime["drop_quality"][slot["id"]] = report
        if inspection:
            if not report["ok"]:
                sort_policy.add_note(vision_warnings, report["reason"])
        elif is_printed(table) and not report["reference_ok"]:
            raise ReferenceQualityError(report["reason"])
        elif key == "place" and table.get("fixed_drop") and report["local_clip_only"]:
            # A clipped patch belongs to that destination only. Never use its
            # normalised pixels as proof that the space is empty or a drop succeeded.
            runtime.setdefault("unverified_slots", {})[slot["id"] if slot else 1] = "落点局部过曝。"
            if relaxed:
                sort_policy.add_note(vision_warnings, f"{slot['id'] if slot else 1} 号落点局部过曝，继续执行")
        elif relaxed:
            if not report["ok"]:
                sort_policy.add_note(vision_warnings, report["reason"])
                report = {**report, "warnings": [report["reason"]], "bypassed": True}
        elif not (defer_pick_quality and key == "pick"):
            _require_quality(report)
        if active:
            quality[context] = report
        view[area] = corrected
    if slots and runtime.get("place") not in runtime["drop_zones"].values():
        raise ValueError("当前落点不在已保存的编号区内")
    if vision_warnings:
        runtime["_vision_warnings"] = vision_warnings
        quality["warnings"] = vision_warnings
    return view, runtime, board, quality
