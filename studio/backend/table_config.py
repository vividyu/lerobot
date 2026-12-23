"""Typed, explicit open-table calibration. An example is never an execution ticket."""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import Field

from . import table_vision
from .color_planner import validate_table_geometry
from .photo_pose import StrictModel

Pair = Annotated[list[float], Field(min_length=2, max_length=2)]
Rect = Annotated[list[float], Field(min_length=4, max_length=4)]
Box = Annotated[list[float], Field(min_length=6, max_length=6)]


class Plane(StrictModel):
    """Map image displacements to millimetres at one observation height."""

    center: Pair
    matrix: Annotated[list[Pair], Field(min_length=2, max_length=2)]


class FixedWitness(StrictModel):
    """Separate, explicitly selected global view when the wrist cannot see a complete rim."""

    tool_id: int = Field(ge=10, le=49)
    tray_id: int = Field(ge=10, le=49)
    tool_z_hover: float = Field(gt=0, le=550)
    tool_z_lower: float = Field(gt=0, le=550)
    tray_z: float = Field(ge=0, le=150)
    tool_offset: Pair
    tray_offset: Pair


class Release(StrictModel):
    """Bound the loaded alignment loop and choose its sensing method."""

    hover: Plane
    lower: Plane
    yaw_deg: float = Field(ge=-360, le=360)
    max_step_mm: float = Field(gt=0, le=4)
    max_total_mm: float = Field(gt=0, le=8)
    tolerance_mm: float = Field(gt=0, le=2)
    max_steps: int = Field(ge=0, le=3)
    external: FixedWitness | None = None


class OpenTable(StrictModel):
    """Describe one board relative to the fixed arm datum."""

    surveyed: bool
    board_bounds: Rect
    pick_bounds: Rect
    place_bounds: Rect
    obstacles: Annotated[list[Box], Field(max_length=48)]
    start_ticks: Annotated[list[int], Field(min_length=6, max_length=6)]
    stone_radius_mm: float = Field(ge=4, le=27.5)
    tray_radius_mm: float = Field(gt=0, le=250)
    inner_radius_mm: float = Field(gt=0, le=250)
    stone_height_mm: float = Field(gt=0, le=100)
    rim_height_mm: float = Field(ge=0.1, le=100)
    uncertainty_mm: float = Field(gt=0, le=30)
    reserve_mm: float = Field(ge=0, le=30)
    release: Release
    camera: dict
    marker_xy: Annotated[list[Pair], Field(min_length=9, max_length=9)]
    marker_corners: list | None = None
    marker_size_mm: float
    board_tol_mm: float
    drift_tol_mm: float
    profiles: dict
    camera_controls: dict


def template() -> dict:
    """Return a fresh unsurveyed example for offline tests."""
    return {
        "pick": [],
        "place": [],
        "wrist": {
            "center": [320, 240],
            "matrix": [[0.2, 0], [0, -0.2]],
            "yaw_deg": 0,
            "hold_box": [254, 174, 132, 132],
        },
        "pick_z": 20,
        "place_z": 40,
        "hover_mm": 40,
        "transit_z": 80,
        "roll_tick": 2048,
        "open_tick": 1550,
        "close_tick": 2500,
        "table": {
            "surveyed": False,
            "board_bounds": [-250, -300, 450, 300],
            "pick_bounds": [75, 60, 215, 170],
            "place_bounds": [65, -160, 205, -60],
            "stone_radius_mm": 9,
            "tray_radius_mm": 45,
            "inner_radius_mm": 35,
            "stone_height_mm": 18,
            "rim_height_mm": 12,
            "uncertainty_mm": 2,
            "reserve_mm": 0,
            "start_ticks": [1024, 1730, 2089, 2803, 2048, 1550],
            "obstacles": [],
            "release": {
                "hover": {"center": [320, 240], "matrix": [[0.25, 0], [0, -0.25]]},
                "lower": {"center": [320, 240], "matrix": [[0.2, 0], [0, -0.2]]},
                "yaw_deg": 0,
                "max_step_mm": 4,
                "max_total_mm": 8,
                "tolerance_mm": 2,
                "max_steps": 3,
            },
            **table_vision.default_vision(),
        },
    }


def validate_open(cfg: dict) -> None:
    """Check cross-field constraints for vision, release and collision geometry."""
    table = cfg["table"]
    validate_table_geometry(table, cfg)
    table_vision.validate_vision(table)
    release = table["release"]
    if release["max_step_mm"] > release["max_total_mm"]:
        raise ValueError("单步纠偏不得超过总量。")
    if table["inner_radius_mm"] <= table["stone_radius_mm"] + table["uncertainty_mm"] + 5:
        raise ValueError("盘内空间不足以覆盖原石和带载误差。")
    for mode in ("hover", "lower"):
        plane = release[mode]
        x, y = plane["center"]
        a, b = np.linalg.svd(plane["matrix"], compute_uv=False)
        if not (0 <= x < 640 and 0 <= y < 480 and 0.01 <= b <= a <= 2 and a <= 8 * b):
            raise ValueError("请分别标定带载观察和释放高度下的像素换算。")
    extra = release.get("external")
    if extra:
        if extra["tool_id"] == extra["tray_id"] or any(
            abs(x) > 250 for x in extra["tray_offset"] + extra["tool_offset"]
        ):
            raise ValueError("全景见证标记编号须独立，偏移需实测。")
        dz = extra["tool_z_hover"] - extra["tool_z_lower"]
        if abs(dz - cfg["transit_z"] + cfg["place_z"]) > 2:
            raise ValueError("工具标记两次观察的高度差与搬运高度不匹配。")
