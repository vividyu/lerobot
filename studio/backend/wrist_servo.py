"""Map the wrist image at the measured approach pose."""

from __future__ import annotations

import math

import numpy as np

from . import color_vision as vision
from .board_model import is_printed
from .table_geometry import R1_ALIGN_MM, TIP_ABOVE_TCP_MM

ALIGN_MM = R1_ALIGN_MM
HOVER_STEP_MM = 15.0
MAX_CORRECTIONS = 2
MAX_TRAVEL_MM = HOVER_STEP_MM * MAX_CORRECTIONS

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


def clearance_z(cfg: dict) -> float:
    """Minimum TCP height for horizontal motion above the selected stone."""
    table = cfg["table"]
    surface = (table.get("corner") or {}).get("surface_z_mm", 0.0)
    return surface + table["stone_height_mm"] + table["uncertainty_mm"] - TIP_ABOVE_TCP_MM


def above_stone(cfg: dict, z: float) -> bool:
    """The selected stone is excluded from the normal obstacle mesh."""
    return z > clearance_z(cfg)
