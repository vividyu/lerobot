"""CPU-only inference for local segmentation packages. No Torch or arm control here."""

from __future__ import annotations

import contextlib
import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from . import color_vision, seg_data, table_vision
from .board_model import is_printed
from .photo_pose import fingerprint

COLORS = seg_data.COLORS


def _letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    h, w = image.shape[:2]
    ratio = size / max(h, w)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    left, top = (size - nw) // 2, (size - nh) // 2
    padded = np.full((size, size, 3), 114, np.uint8)
    padded[top : top + nh, left : left + nw] = cv2.resize(image, (nw, nh))
    blob = cv2.dnn.blobFromImage(padded, 1 / 255.0, swapRB=True)
    return blob, (left, top, nw, nh)


def _decode(
    outputs: list[np.ndarray],
    shape: tuple,
    size: int,
    pad: tuple,
    single: bool,
    classes: list[str] | None = None,
) -> list[dict]:
    """Decode YOLO26 segment export with external NMS, retaining per-instance masks."""
    names = seg_data.class_names(single, classes)
    nc = len(names)
    n = sum((size // stride) ** 2 for stride in (8, 16, 32))
    if [a.shape for a in outputs] != [(1, 36 + nc, n), (1, 32, size // 4, size // 4)] or not all(
        np.isfinite(a).all() for a in outputs
    ):
        raise ValueError("分割模型输出异常，请核对输入尺寸和模型版本。")
    rows = outputs[0][0].T
    proto = outputs[1][0]
    probabilities = rows[:, 4 : 4 + nc]
    if np.any(probabilities < 0) or np.any(probabilities > 1.001):
        raise ValueError("分割模型输出的类别置信度异常。")
    scores = probabilities.max(axis=1)
    indices = np.flatnonzero(scores >= 0.35)
    if not len(indices):
        return []
    if len(indices) > 1024:
        raise ValueError("分割输出候选异常，请检查模型。")
    boxes = rows[indices, :4].copy()
    if np.any(boxes[:, 2:] <= 0):
        raise ValueError("分割框尺寸异常。")
    boxes[:, :2] -= boxes[:, 2:] / 2
    labels = probabilities[indices].argmax(axis=1)
    # Never let a higher scoring stone suppress obstacle evidence, including
    # an ambiguous single anchor with two plausible classifications.
    groups = [np.arange(len(indices))]
    if "obstacle" in names:
        obstacle_id = names.index("obstacle")
        obstacle = probabilities[indices, obstacle_id] >= 0.35
        labels[obstacle] = obstacle_id
        scores[indices[obstacle]] = probabilities[indices[obstacle], obstacle_id]
        groups = [np.flatnonzero(~obstacle), np.flatnonzero(obstacle)]
    keep = []
    for group in groups:
        if len(group):
            chosen = cv2.dnn.NMSBoxes(boxes[group].tolist(), scores[indices[group]].tolist(), 0.349, 0.6)
            keep.extend(group[np.asarray(chosen, dtype=int).ravel()])
    if len(keep) > 64:
        raise ValueError("检测实例过多，无法可靠分离。")
    h, w = shape[:2]
    left, top, nw, nh = pad
    result = []
    for k in keep:
        row = rows[indices[k]]
        color = None if single else names[labels[k]]
        x, y, bw, bh = boxes[k]
        logits = (row[-32:] @ proto.reshape(32, -1)).reshape(proto.shape[1:])
        if not np.isfinite(logits).all():
            raise ValueError("分割掩膜异常。")
        logits = cv2.resize(logits, (size, size))[top : top + nh, left : left + nw]
        mask = (cv2.resize(logits, (w, h)) > 0).astype(np.uint8)
        x0, y0 = max(0, math.floor((x - left) * w / nw)), max(0, math.floor((y - top) * h / nh))
        x1, y1 = max(0, math.ceil((x + bw - left) * w / nw)), max(0, math.ceil((y + bh - top) * h / nh))
        if x0 >= x1 or y0 >= y1:
            continue
        mask[:, :x0] = mask[:, x1:] = mask[:y0] = mask[y1:] = 0
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if color != "obstacle" and contours:
            contours = [max(contours, key=cv2.contourArea)]
        for contour in contours:
            if cv2.contourArea(contour) < 12:
                continue
            # Include disjoint obstacle fragments and retain concavities. A
            # large perimeter must not smooth away a narrow protrusion.
            epsilon = max(0.8, cv2.arcLength(contour, True) * 0.007)
            points = cv2.approxPolyDP(contour, min(1.5, epsilon), True)
            if len(points) > 256:
                points = cv2.approxPolyDP(contour, epsilon, True)
            if not 3 <= len(points) <= 256:
                continue
            if len(result) >= 64:
                raise ValueError("检测实例过多，无法可靠分离。")
            result.append(
                {"color": color, "points": points[:, 0].tolist(), "score": float(scores[indices[k]])}
            )
    return result


def _single_color(image: np.ndarray, points: list) -> str | None:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    region = cv2.fillPoly(np.zeros(hsv.shape[:2], np.uint8), [np.int32(points)], 255)
    votes = sorted((cv2.countNonZero(color_vision._mask(hsv, c) & region), c) for c in COLORS)
    return votes[-1][1] if votes[-1][0] > max(votes[-2][0] * 1.5, cv2.countNonZero(region) * 0.2) else None


@dataclass(frozen=True)
class _Runtime:
    stamp: tuple
    size: int
    single: bool
    session: Any
    classes: list[str] | None = None
    wrist_pick_colors: tuple[str, ...] = ()

    def infer(self, image: np.ndarray) -> list[dict]:
        """Use only the current frame, including during the synthetic warm-up."""
        tensor, pad = _letterbox(image, self.size)
        try:
            outputs = self.session.run(None, {self.session.get_inputs()[0].name: tensor})
        except Exception as exc:
            raise ValueError("分割推理失败，请检查 ONNX Runtime 或手动切回 OpenCV。") from exc
        return _decode(outputs, image.shape, self.size, pad, self.single, self.classes)


class Segmenter:
    """Keep separate live and comparison sessions. Never retain images or detections."""

    def __init__(self, models: Any):
        """Bind the model catalogue without importing any optional runtime yet."""
        self.models = models
        self._live_lock = threading.Lock()
        self._wrist_lock = threading.Lock()
        self._review_lock = threading.Lock()
        self._live: _Runtime | None = None
        self._wrist_live: _Runtime | None = None
        self._review: _Runtime | None = None

    def active(self) -> str:
        """Read the operator's current front-camera selection."""
        return self.models.active()

    def active_wrist(self) -> str:
        """Read the operator's current wrist-camera selection."""
        try:
            return self.models.active("wrist")
        except TypeError:
            return "opencv"

    def wrist_pick_colors(self, model_id: str) -> tuple[str, ...]:
        """An unscoped model retains full wrist coverage."""
        if model_id == "opencv":
            return ()
        with self._wrist_lock:
            live = self._wrist_live
            if live and live.stamp[0] == model_id:
                return live.wrist_pick_colors
        return tuple(self.models.info(model_id).get("wrist_pick_colors") or ())

    def _warm(self, stamp: tuple, info: dict, session: Any) -> _Runtime:
        runtime = _Runtime(
            stamp, info["imgsz"], info["single_class"], session, info.get("classes"),
            tuple(info.get("wrist_pick_colors") or ()),
        )
        runtime.infer(np.full((480, 640, 3), 114, dtype=np.uint8))
        if self.models.runtime_stamp(info["id"]) != stamp:
            raise ValueError("预热期间模型发生变化，请重新选择。")
        return runtime

    def prepare_loaded(self, stamp: tuple, info: dict, session: Any) -> None:
        """Complete a dry run before publishing an operator's new selection."""
        if info.get("wrist_pick_colors"):
            raise ValueError("预抓模型不能用于全局摄像头。")
        with self._live_lock:
            self._live = self._warm(stamp, info, session)

    def prepare_loaded_wrist(self, stamp: tuple, info: dict, session: Any) -> None:
        """Complete a dry run before publishing an operator's new wrist selection."""
        with self._wrist_lock:
            self._wrist_live = self._warm(stamp, info, session)

    def prepare_active(self) -> None:
        """Warm persisted selections before acquiring any new camera exposures."""
        model_id = self.active()
        if model_id != "opencv":
            with self._live_lock:
                if self._live is None or self._live.stamp != self.models.runtime_stamp(model_id):
                    self._live = self._warm(*self.models.load_runtime(model_id, activating=True))
                if self._live.wrist_pick_colors:
                    raise ValueError("预抓模型不能用于全局摄像头。")
            if model_id != self.active():
                raise ValueError("预热期间识别版本已变化，请重新识别。")
        self.prepare_active_wrist()

    def prepare_active_wrist(self) -> None:
        """Warm persisted wrist segmentation model before acquiring wrist exposures."""
        model_id = self.active_wrist()
        if model_id == "opencv":
            return
        with self._wrist_lock:
            if self._wrist_live is None or self._wrist_live.stamp != self.models.runtime_stamp(model_id):
                self._wrist_live = self._warm(*self.models.load_runtime(model_id, activating=True))
        if model_id != self.active_wrist():
            raise ValueError("预热期间夹爪识别版本已变化，请重新识别。")

    def predict(self, image: np.ndarray, model_id: str) -> list[dict]:
        """Reject a file swap during a burst instead of hot-swapping the active session."""
        with self._live_lock:
            if self._live is None:
                self._live = self._warm(*self.models.load_runtime(model_id, activating=True))
            if self._live.wrist_pick_colors:
                raise ValueError("预抓模型不能用于全局摄像头。")
            if self._live.stamp != self.models.runtime_stamp(model_id):
                raise ValueError("识别模型文件已变化，请重新核验模型并重新识别。")
            result = self._live.infer(image)
            if self._live.stamp != self.models.runtime_stamp(model_id):
                raise ValueError("视觉复核期间模型文件发生变化，已丢弃结果。")
            return result

    def predict_wrist(self, image: np.ndarray, model_id: str) -> list[dict]:
        """Run isolated CPU ONNX inference for wrist eye-in-hand segmentation."""
        with self._wrist_lock:
            if self._wrist_live is None:
                self._wrist_live = self._warm(*self.models.load_runtime(model_id, activating=True))
            if self._wrist_live.stamp != self.models.runtime_stamp(model_id):
                raise ValueError("夹爪识别模型文件已变化，请重新核验模型并重新识别。")
            result = self._wrist_live.infer(image)
            if self._wrist_live.stamp != self.models.runtime_stamp(model_id):
                raise ValueError("夹爪视觉复核期间模型文件发生变化，已丢弃结果。")
            return result

    def suggest(self, image: np.ndarray, model_id: str) -> list[dict]:
        """Build editable proposals without changing any annotations or active model."""
        if model_id == "opencv":
            return seg_data.suggest(image)
        with self._review_lock:
            if self._review is None or self._review.stamp != self.models.runtime_stamp(model_id):
                stamp, info, session = self.models.load_runtime(model_id)
                self._review = _Runtime(
                    stamp, info["imgsz"], info["single_class"], session, info.get("classes")
                )
            predictions = self._review.infer(image)
        result = []
        for obj in predictions:
            color = obj["color"] or _single_color(image, obj["points"])
            if color:
                result.append({"color": color, "points": obj["points"]})
        return result


def projection(board: dict, table: dict) -> dict:
    """Raw pixels to the measured stone surface, independent of the desktop plane."""
    k, d = table_vision._camera(table)
    inverse = np.linalg.inv(table_vision._homography(board, k, table["stone_height_mm"]))
    return {"k": k.tolist(), "dist": d.tolist(), "inverse": inverse.tolist()}


def project(points: list, mapping: dict) -> np.ndarray:
    """Map distorted raw-camera points onto the recorded stone plane in mm."""
    k = np.asarray(mapping["k"], float).reshape(3, 3)
    dist = np.asarray(mapping["dist"], float).ravel()
    inverse = np.asarray(mapping["inverse"], float).reshape(3, 3)
    corrected = cv2.undistortPoints(np.float64(points).reshape(-1, 1, 2), k, dist, P=k)
    return table_vision._project(corrected[:, 0], inverse)


def _shape(obj: dict) -> tuple:
    points = np.asarray(obj["points"], np.float32)
    center, _ = cv2.minEnclosingCircle(points)
    x, y, w, h = cv2.boundingRect(points)
    mask = cv2.fillPoly(np.zeros((h, w), np.uint8), [points.astype(np.int32) - [x, y]], 1)
    return (x, y, x + w, y + h), mask, center, obj["color"]


def _iou(a: tuple, b: tuple) -> float:
    x, y, r, s = a[0]
    u, v, w, h = b[0]
    x0, y0, x1, y1 = max(x, u), max(y, v), min(r, w), min(s, h)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = cv2.countNonZero(a[1][y0 - y : y1 - y, x0 - x : x1 - x] & b[1][y0 - v : y1 - v, x0 - u : x1 - u])
    return inter / max(1, cv2.countNonZero(a[1]) + cv2.countNonZero(b[1]) - inter)


def compare(sample: dict, predictions: list[dict]) -> dict:
    """One-to-one contour matching independent of class; count colour errors separately."""
    truth = [_shape(p) for p in sample["polygons"]]
    found = [_shape(p) for p in predictions]
    pairs = sorted(
        ((_iou(a, b), i, j) for i, a in enumerate(truth) for j, b in enumerate(found)), reverse=True
    )
    matched, used = set(), set()
    ious, px, mm = [], [], []
    wrong = 0
    for overlap, i, j in pairs:
        if overlap < 0.3 or i in matched or j in used:
            continue
        matched.add(i)
        used.add(j)
        a, b = truth[i], found[j]
        wrong += int(a[3] != b[3])
        ious.append(overlap)
        px.append(math.dist(a[2], b[2]))
        mapping = sample["meta"].get("projection")
        if mapping:
            with contextlib.suppress(KeyError, TypeError, ValueError, cv2.error):
                mm.append(math.dist(*project([a[2], b[2]], mapping)))
    return {
        "expected": len(truth),
        "found": len(found),
        "missing": len(truth) - len(matched),
        "extra": len(found) - len(used),
        "wrong_color": wrong,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "center_error_px": float(np.mean(px)) if px else None,
        "center_error_mm": float(np.mean(mm)) if mm else None,
    }


class Capture(BaseModel, extra="forbid"):
    """Group each new exposure by physical recording session."""

    session: str = Field(min_length=1, max_length=64)
    split: Literal["train", "val", "test"]
    camera: Literal["front", "wrist"] = "front"


class Suggest(BaseModel, extra="forbid"):
    """Run a local candidate or OpenCV without selecting it for the arm."""

    model_id: str = Field(min_length=1, max_length=64)


def router(data: seg_data.SegData, sorting: Any) -> APIRouter:
    """Mount explicit raw capture and offline read-only comparisons."""
    api = APIRouter(prefix="/api/seg")

    @api.post("/capture")
    def capture(body: Capture) -> dict:
        try:
            device, image = (
                sorting.seg_image() if body.camera == "front" else sorting.seg_image(body.camera)
            )
            now = datetime.now().isoformat(timespec="milliseconds")
            meta = {
                "camera": body.camera,
                "device": device,
                "captured": now,
                "calibration_id": "",
                "brightness": float(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).mean()),
            }
            cfg = sorting.state.get("config") or {}
            table = cfg.get("table") or {}
            if body.camera == "front" and is_printed(table) and table.get("surveyed"):
                try:
                    sorting.require_saved(cfg)
                    board = table_vision.locate(image, table)
                    meta.update(
                        calibration_id=fingerprint(cfg),
                        board=board,
                        board_error_mm=board["max_error_mm"],
                        projection=projection(board, table),
                        profile=table["profiles"]["front_pick"],
                    )
                except (KeyError, ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                    # Marker failures are useful training samples too, but never yield mm metrics.
                    meta["registration_error"] = str(exc)[:240]
            elif body.camera == "wrist" and table.get("surveyed"):
                with contextlib.suppress(Exception):
                    sorting.require_saved(cfg)
                    meta["calibration_id"] = fingerprint(cfg)
            prefix = "wrist" if body.camera == "wrist" else "front"
            return data.add_image(
                image, body.session, body.split, f"{prefix}-{now.replace(':', '-')}.png", meta
            )
        except (ValueError, RuntimeError, OSError, TimeoutError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @api.post("/samples/{sample_id}/suggest")
    def suggest(sample_id: str, req: Suggest) -> dict:
        try:
            sample = data.sample(sample_id)
            image = data.image(sample_id)
            start = time.monotonic()
            polygons = sorting.segmenter.suggest(image, req.model_id)
            elapsed = round((time.monotonic() - start) * 1000, 1)
            return {"polygons": polygons, "comparison": compare(sample, polygons), "elapsed_ms": elapsed}
        except (ValueError, RuntimeError, OSError, cv2.error) as exc:
            raise HTTPException(409, str(exc)) from exc

    return api
