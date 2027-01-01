"""Track a descending tool and validate stationary R1 observations. No hardware writes here."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import color_vision as vision
from .board_model import is_printed
from .table_geometry import R1_ALIGN_MM, TIP_ABOVE_TCP_MM

STAGES = ("下降至观察高度", "近距复核", "下降抓取")
ALIGN_MM = R1_ALIGN_MM
PAIR_SPREAD_MM = 2.0  # Same-pose repeatability is independent of the grasp tolerance.
HOVER_STEP_MM = 8.0
PAIR_POSITION_MM = 4.0
GLOBAL_POSITION_MM = 6.0
MAX_TRAVEL_MM = 18.0
MAX_CORRECTIONS = 2
MAX_DESCENT_PAUSES = 4
MAX_RETREATS = 2
MAX_RETAKES = 2
# Trigger a *vertical* recovery, not a stop. Compare with the original
# observation plane, never with the previous, possibly sagging endpoint.
HOVER_SAG_MM = 3.0
RESTORE_HOVER = "恢复预抓高度"

# R21: the stone between the pads was about 71 px below the old cross.
# Retain the lateral axis. The operator's screenshot has no synchronous Z,
# so this is only the near endpoint of the per-pick sightline.
R1_CONTACT_UV = (319.0, 395.0)


def contact_aim(cfg: dict) -> list[float] | None:
    """Resolve the pickup-only second plane without rewriting a saved survey."""
    table, wrist = cfg.get("table") or {}, cfg.get("wrist") or {}
    if not is_printed(table) or not table.get("fixed_drop"):
        return None
    if wrist.get("contact_center") is not None:
        return list(wrist["contact_center"])
    # Older R1 competition surveys used the generic optical centre at every
    # distance. Preserve personally measured planes and other wrist mounts.
    if vision.r1_stock_mount(cfg):
        return list(R1_CONTACT_UV)
    return None


def pick_view(
    cfg: dict, z: float, hover_uv: list[float] | None = None, hover_z: float | None = None,
    *, tilt: float = 0.0, anchor_tilt: float = 0.0,
) -> dict:
    """Project the vertical through the pads at the measured pickup pose.

    All angles are in radians. J1 rotates the whole wrist (handled by
    wrist_plane). The camera is on link4, so J5 only rotates the fingers.
    The hover observation already includes the tilt at that instant.
    """
    contact = contact_aim(cfg)
    if contact is None:
        return cfg
    if not all(math.isfinite(x) for x in (z, tilt, anchor_tilt)):
        raise ValueError("夹爪实测姿态无效。")
    if vision.r1_stock_mount(cfg):
        if abs(anchor_tilt) >= math.pi / 2:
            raise ValueError("腕摄未朝向抓取平面。")
        # Resolve the local basis before replacing the generic optical
        # centre. wrist_plane will apply measured J1 at observation time.
        _, local = vision.wrist_plane(cfg, 0.0, tilt=tilt)
        cfg = {**cfg, "wrist": {**cfg["wrist"], "matrix": local.tolist()}}
    span = cfg["hover_mm"] if hover_z is None else hover_z - cfg["pick_z"]
    if not math.isfinite(span) or span <= 0:
        raise ValueError("预抓参考高度无效。")
    t = max(0.0, min(1.0, (z - cfg["pick_z"]) / span))
    hover = cfg["wrist"]["center"] if hover_uv is None else hover_uv
    center = np.array(contact) + t * np.subtract(hover, contact)
    # At pitch pi/2 + tilt the forward tool axis points radially inwards.
    # The point directly below the TCP is therefore displaced outwards by
    # h*tan(tilt) from that axis. Project via the measured mm/px matrix.
    if t and tilt != anchor_tilt:
        _, matrix = vision.wrist_plane(cfg, 0.0)
        radial_mm = t * span * (math.tan(tilt) - math.tan(anchor_tilt))
        center += np.linalg.solve(matrix, [radial_mm, 0.0])
    if not (0 <= center[0] < 640 and 0 <= center[1] < 480):
        raise ValueError("当前姿态的夹爪瞄准点超出画面。")
    return {**cfg, "wrist": {**cfg["wrist"], "center": center.tolist()}}


def reversed_xy(start: list, end: list, command: list) -> bool:
    """Detect actual movement against a command, ignoring encoder jitter."""
    length = math.hypot(*command)
    if length < 1.0:
        return False
    along = np.dot(np.subtract(end[:2], start[:2]), command) / length
    return along < -1.0


def contradicts(delta: list, expected: list) -> bool:
    """Only compare directions when both vectors exceed the alignment noise."""
    return min(math.hypot(*delta), math.hypot(*expected)) > ALIGN_MM and np.dot(delta, expected) <= 0


class ReobserveError(RuntimeError):
    """Only transient optical/pose uncertainty may request a fresh stationary pair."""


class ClippedLowView(ReobserveError):
    """The low view cannot locate the stone. Only withdrawal is admissible."""


class ReferenceMismatch(ReobserveError):
    """A consistent pair conflicts with the hover plane. Do not follow its vector."""

    def __init__(self, center: np.ndarray):
        super().__init__("夹爪定位与预抓参考不一致，请核对目标或镜头视差")
        self.center = center


class PauseDescent(RuntimeError):
    """Unwind an open-jaw descent before measuring any corrective motion."""


def clearance_z(cfg: dict) -> float:
    """Minimum TCP height for horizontal motion above the selected stone."""
    table = cfg["table"]
    surface = (table.get("corner") or {}).get("surface_z_mm", 0.0)
    return surface + table["stone_height_mm"] + table["uncertainty_mm"] - TIP_ABOVE_TCP_MM


def above_stone(cfg: dict, z: float) -> bool:
    """The selected stone is excluded from the normal obstacle mesh."""
    return z > clearance_z(cfg)


class AlignmentLimit(RuntimeError):
    """No further horizontal corrections may be issued for this stone."""


def check_budget(origin: list, corrections: list, candidate: list, delta: list) -> None:
    """Share the original travel and correction count limits across every height."""
    distance = sum(math.hypot(*step) for step in corrections) + math.hypot(*delta)
    if any(delta) and len(corrections) >= MAX_CORRECTIONS:
        raise AlignmentLimit(f"本块玉石已纠偏 {MAX_CORRECTIONS} 次，仍未对准。")
    if not (distance <= MAX_TRAVEL_MM and math.dist(candidate, origin) <= MAX_TRAVEL_MM):
        raise AlignmentLimit("夹爪视觉纠偏超限，请检查手眼标定和目标位置。")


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

    def match_lower_edge(self, report: dict, view: dict) -> bool:
        """Fit the known hover silhouette when only its bottom leaves the contact image.

        Use the two sides and top to infer scale/translation. Require direct
        support in the visible footprint, then a second independent image.
        Never extrapolate an unknown target, a void or a neighbouring mask.
        """
        if report.get("reject_code") != "clipped_or_large" or not report.get("pick_align"):
            return False
        candidates = [c for c in report["candidates"] if c["status"] != "ignored"]
        if len(candidates) != 1 or len(candidates[0]["failed_checks"]) != 1:
            return False
        entry = candidates[0]
        x, y, w, h = entry["bbox"]
        if min(x, y, 640 - x - w) < 3 or y + h != 480 or w * h > 640 * 480 // 2:
            return False
        x0, y0, w0, _ = cv2.boundingRect(self.contour)
        zoom = (w - 1) / max(w0 - 1, 1)
        if not 1.0 <= zoom <= 2.2:
            return False
        contour = np.rint((self.contour - [x0, y0]) * zoom + [x, y]).astype(np.int32)
        uv = np.asarray(vision._centroid(contour))
        u, v = np.rint(uv).astype(int)
        mask = report["masks"]["merged"]
        if not (0 <= u < 640 and 0 <= v < 480 and mask[v, u]):
            return False
        if math.dist(uv, view["wrist"]["center"]) > 32:
            return False
        visible = cv2.drawContours(np.zeros_like(mask), [contour], -1, 255, -1)
        if cv2.countNonZero(visible) < 0.75 * cv2.contourArea(contour):
            return False
        region = np.s_[y:y + h, x:x + w]
        match = cv2.countNonZero((visible & mask)[region]) / max(cv2.countNonZero((visible | mask)[region]), 1)
        if match < 0.90:
            return False
        report.update(ok=True, outcome="matched_bottom", selected=(uv, contour, entry), reject_code="", error="")
        entry.update(bottom_match=round(match, 4), status="matched_bottom")
        return True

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
            if not np.isfinite(center).all():
                raise ReobserveError("夹爪定位结果无效")
            centers.append(center.tolist())
            residuals.append(delta + offset)
        if len(residuals) != 2 or math.dist(*residuals) > PAIR_SPREAD_MM:
            raise ReobserveError("下降时双帧纠偏量不一致")
        # FK bias varies under load. Compare the stable current pair against
        # the bounded search area, not a precise point inferred at another Z.
        if max(math.dist(center, self.center_xy) for center in centers) > MAX_TRAVEL_MM:
            raise ReferenceMismatch(np.mean(centers, axis=0))
        mean = np.mean(residuals, axis=0)
        return Observation(centers, mean.tolist(), math.hypot(*mean))


@dataclass
class DescentWatch:
    """Cheap motion hint on cached frames. Only fresh, stationary imagery may direct a move.

    Track features *inside the observed target* relative to the last aligned
    exposure. Account for magnification and displacement of the sightline.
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

    def shifted(
        self, stamp: float, raw: np.ndarray, now: float, *, aim_uv: list[float] | None = None,
    ) -> bool:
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
        # Subtract the expected parallax before testing for lateral slip.
        b = points[valid, 0] - (self.aim if aim_uv is None else np.asarray(aim_uv) / 2)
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
