"""Stationary, paired image feedback during an R1 pickup. No hardware writes here."""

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
        area = sum(cv2.contourArea(item[1]) for item in pair) / 2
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
        if math.dist(*residuals) > ALIGN_MM:
            raise ReobserveError("下降时双帧纠偏量不一致")
        return Observation(
            centers, np.mean(residuals, axis=0).tolist(), max(math.hypot(*delta) for delta in residuals)
        )
