"""Track a descending tool and validate stationary R1 observations. No hardware writes here."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import color_vision as vision
from .table_geometry import TIP_ABOVE_TCP_MM

STAGES = ("下降至观察高度", "近距复核", "下降抓取")
ALIGN_MM = 2.0
MAX_TRAVEL_MM = 18.0
MAX_CORRECTIONS = 4
MAX_RETREATS = 2
MAX_RETAKES = 2


class ReobserveError(RuntimeError):
    """Only transient optical/pose uncertainty may request a fresh stationary pair."""


class PauseDescent(RuntimeError):
    """Unwind an open-jaw descent before measuring any corrective motion."""


def above_stone(cfg: dict, z: float) -> bool:
    """The selected stone is excluded from the normal obstacle mesh."""
    table = cfg["table"]
    surface = (table.get("corner") or {}).get("surface_z_mm", 0.0)
    return z + TIP_ABOVE_TCP_MM > surface + table["stone_height_mm"] + table["uncertainty_mm"]


def check_budget(origin: list, corrections: list, candidate: list, delta: list) -> None:
    """Share the original travel and correction count limits across every height."""
    distance = sum(math.hypot(*step) for step in corrections) + math.hypot(*delta)
    if (
        (any(delta) and len(corrections) >= MAX_CORRECTIONS)
        or not math.isfinite(distance)
        or distance > MAX_TRAVEL_MM
        or math.dist(candidate, origin) > MAX_TRAVEL_MM
    ):
        raise RuntimeError("夹爪视觉纠偏超限或未收敛，请检查手眼标定和目标位置。")


@dataclass(frozen=True)
class Observation:
    """Grasp offset and independent absolute centroids from the latest stationary pair."""

    centers: list[list[float]]
    delta: list[float]
    error: float


@dataclass(frozen=True)
class Reference:
    """Use measured change of image scale, never a guessed wrist focal length."""

    area: float
    center_xy: np.ndarray
    contour: np.ndarray
    origin: list[float]

    @classmethod
    def at_hover(cls, pair: tuple, centers: list, origin: list) -> Reference:
        """Remember the measured target at the calibrated pre-grasp plane."""
        area = sum(cv2.contourArea(item[1]) for item in pair) / len(pair)
        if not math.isfinite(area) or area <= 0:
            raise ValueError("夹爪预抓参考轮廓无效。")
        return cls(area, np.mean(centers, axis=0), pair[0][1].copy(), list(origin))

    def observe(self, cfg: dict, yaw: float, xy: list, pair: tuple, offset: list) -> Observation:
        """Scale-normalised image error around the surveyed aim, rotated using measured J1.

        This is a local similarity approximation, not camera intrinsics. Compare with
        the independent FK + hover anchor before trusting the estimate at another Z.
        """
        aim, matrix = vision.wrist_plane(cfg, yaw)
        centers, residuals = [], []
        for uv, contour, _ in pair:
            scale = math.sqrt(cv2.contourArea(contour) / self.area)
            if not 0.80 <= scale <= 2.2:
                raise ReobserveError("下降时目标相对预抓画面的尺寸变化异常")
            # A different object of similar colour must not silently replace A.
            normalized = np.rint((contour - uv) / scale + uv).astype(np.int32)
            if not vision.consistent_wrist_contours(self.contour, normalized):
                raise ReobserveError("下降时目标轮廓与预抓参考不一致")
            delta = matrix @ ((uv - aim) / scale)
            center = xy + delta
            if not np.isfinite(center).all() or math.dist(center, self.center_xy) > 4.0:
                raise ReobserveError("夹爪定位与预抓参考不一致，请核对目标或镜头视差")
            centers.append(center.tolist())
            residuals.append(delta + offset)
        if len(residuals) == 2 and math.dist(*residuals) > ALIGN_MM:
            raise ReobserveError("下降时双帧纠偏量不一致")
        if len(residuals) == 1:
            # Fast path compares two *independent* base-frame observations,
            # one at hover and one after vertical descent. Never duplicate a frame.
            centers.insert(0, self.center_xy.tolist())
        return Observation(
            centers, np.mean(residuals, axis=0).tolist(), max(math.hypot(*delta) for delta in residuals)
        )


@dataclass
class DescentWatch:
    """Cheap motion hint on cached frames. Only fresh, stationary imagery may direct a move.

    Track features *inside the observed target* relative to the last aligned
    exposure. Zoom on descent changes the feature radius, not the aim point.
    There is no camera read, encoder write or segmentation inference here.
    """

    gray: np.ndarray
    points: np.ndarray
    aim: np.ndarray
    matrix: np.ndarray
    timestamp: float
    suspect: int = 0

    @staticmethod
    def _gray(raw: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(cv2.resize(raw, (320, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    @classmethod
    def anchored(
        cls, raw: np.ndarray, contour: np.ndarray, cfg: dict, yaw: float, timestamp: float,
    ) -> DescentWatch | None:
        """An untextured target still gets the stationary endpoint check."""
        gray = cls._gray(raw)
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [(contour / 2).astype(np.int32)], -1, 255, -1)
        points = cv2.goodFeaturesToTrack(gray, maxCorners=48, qualityLevel=0.015, minDistance=5, mask=mask)
        if points is None or len(points) < 6:
            return None
        aim, matrix = vision.wrist_plane(cfg, yaw)
        return cls(gray, points, np.asarray(aim) / 2, matrix * 2, timestamp)

    def shifted(self, stamp: float, raw: np.ndarray, now: float) -> bool:
        """Use only causal new exposures. Ignore blur, lost features and single-frame jitter."""
        if stamp <= self.timestamp or not 0 <= now - stamp < 0.18:
            return False
        self.timestamp = stamp
        if not isinstance(raw, np.ndarray) or raw.shape != (480, 640, 3) or raw.dtype != np.uint8:
            return False
        points, status, error = cv2.calcOpticalFlowPyrLK(
            self.gray, self._gray(raw), self.points, None, winSize=(17, 17), maxLevel=2,
        )
        valid = (status[:, 0] == 1) & (error[:, 0] < 22)
        if valid.sum() < max(6, len(self.points) // 2):
            self.suspect = 0
            return False
        a = self.points[valid, 0] - self.aim
        b = points[valid, 0] - self.aim
        # Estimate isotropic zoom from median pair distances. An affine fit
        # to the whole frame would follow the background or the jaw tips.
        i, j = np.triu_indices(len(a), k=1)
        baseline = np.linalg.norm(a[i] - a[j], axis=1)
        far = baseline > 10
        if far.sum() < 5:
            self.suspect = 0
            return False
        scale = float(np.median(np.linalg.norm(b[i[far]] - b[j[far]], axis=1) / baseline[far]))
        if not 0.80 <= scale <= 2.2:
            self.suspect = 0
            return False
        deltas = (b / scale - a) @ self.matrix.T
        center = np.median(deltas, axis=0)
        if np.median(np.linalg.norm(deltas - center, axis=1)) > 1.0:
            self.suspect = 0
            return False
        self.suspect = self.suspect + 1 if math.hypot(*center) > ALIGN_MM else 0
        return self.suspect >= 2
