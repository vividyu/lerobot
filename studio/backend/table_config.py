"""Typed, explicit open-table calibration. An example is never an execution ticket."""

from __future__ import annotations

from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from . import r1_tray, table_vision
from .board_model import board_label, is_printed
from .bus_manager import BASE_RIGHT_MID_X_MM, MOUNT_HALF_X_MM, MOUNT_HALF_Y_MM, MOUNT_THICKNESS_MM, qt
from .color_planner import validate_table_geometry
from .color_vision import DROP_RADIUS_MM
from .photo_pose import StrictModel
from .table_geometry import PRINTED_DATUMS, R2_BOUNDS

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


class CornerCutout(StrictModel):
    """Rectangular material removed at the upper left. Z is relative to the arm mounting plane."""

    width_mm: float = Field(gt=0)
    depth_mm: float = Field(gt=0)
    surface_z_mm: float = Field(ge=-MOUNT_THICKNESS_MM, le=100)


SortColor = Literal["green", "red", "blue", "yellow", "white", "brown"]


class NumberedDrop(StrictModel):
    """Fixed, board-referenced destination for a single colour."""

    id: int = Field(gt=0)
    xy: Pair
    color: SortColor
    tray_radius_mm: float | None = Field(default=None, gt=0, le=250)
    inner_radius_mm: float | None = Field(default=None, gt=0, le=250)
    bottom_radius_mm: float | None = Field(default=None, gt=0, le=250)
    rim_height_mm: float | None = Field(default=None, ge=0.1, le=100)
    floor_height_mm: float | None = Field(default=None, ge=0, le=100)
    max_drop_mm: float | None = Field(default=None, gt=0, le=250)


class FixedDrop(StrictModel):
    """A surveyed board destination in Studio XY, never an inferred tray."""

    xy: Pair


class UnfoldSpace(StrictModel):
    """Operator-verified free space to the left of the corner board, relative to mount Z=0."""

    left_mm: float = Field(ge=50, le=500)
    height_mm: float = Field(ge=200, le=800)


class OpenTable(StrictModel):
    """Describe one board relative to the fixed arm datum."""

    surveyed: bool
    board_model: Literal["u_r1", "u_r2"] | None = None
    contest_stones: Annotated[bool, Field(strict=True)] | None = None
    contest_third: Literal["taupe"] | None = None
    colored_trays: Annotated[bool, Field(strict=True)] | None = None
    fixed_drop: FixedDrop | None = None
    destinations: list[NumberedDrop] | None = Field(default=None, min_length=1, max_length=6)
    unfold: UnfoldSpace | None = None
    trial_markers: Annotated[bool, Field(strict=True)] | None = None
    board_bounds: Rect
    corner: CornerCutout | None = None
    pick_bounds: Rect
    place_bounds: Rect
    obstacles: Annotated[list[Box], Field(max_length=48)]
    start_ticks: Annotated[list[int], Field(min_length=6, max_length=6)]
    stone_radius_mm: float = Field(ge=4, le=27.5)
    tray_radius_mm: float = Field(gt=0, le=250)
    inner_radius_mm: float = Field(gt=0, le=250)
    bottom_radius_mm: float | None = Field(default=None, gt=0, le=250)
    stone_height_mm: float = Field(gt=0, le=100)
    rim_height_mm: float = Field(ge=0.1, le=100)
    floor_height_mm: float | None = Field(default=None, ge=0, le=100)
    max_drop_mm: float | None = Field(default=None, gt=0, le=250)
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


def template(layout: Literal["rect", "corner", "r1", "r2"] = "rect", fixed: bool = False) -> dict:
    """Return a fresh, unverified example. Printed boards always use numbered drops."""
    if layout == "r2":
        return r2_template()
    if layout == "r1":
        return r1_template()
    cfg = {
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
    if layout == "corner":
        _corner_layout(cfg["table"])
    if fixed:
        _fixed_drop(cfg)
    return cfg


def fixed_template(layout: Literal["rect", "corner", "r1", "r2"] = "corner") -> dict:
    """A non-authorising example for a board and 20 mm tall jade."""
    return template(layout, fixed=True)


# R1 drawing, sheet 3. Paper coordinates start at the uncut upper-left corner.
# X goes right, Y goes down. Slot right x=248 minus half the 168 mm mount gives
# the base centre (164, 60), not the centre of the 169 mm slot.
R1_TAGS = (
    (321, 42), (446, 42), (571, 42), (571, 435), (307, 435),
    (147, 435), (400, 323), (227, 435), (571, 276),
)
R1_DROPS = ((266, 294), (156, 232), (150, 344))
# The R2 artwork retains the same nine tags and U-slot datums. All three
# numbered centres move; the Ø91 mm printed circles do not specify tray sizes.
R2_TAGS = R1_TAGS
R2_DROPS = ((235, 290), (135, 220), (135, 345))
_ARTWORK = {
    "u_r1": (R1_TAGS, R1_DROPS, (350, 130, 460, 245)),
    "u_r2": (R2_TAGS, R2_DROPS, (320, 110, 460, 245)),
}


def _printed_xy(model: str, u: float, v: float) -> list[float]:
    bounds, _ = PRINTED_DATUMS[model]
    return [round(bounds[0] + u, 3), round(bounds[3] - v, 3)]


def _printed_geometry(model: str) -> dict:
    bounds, (right, depth, height) = PRINTED_DATUMS[model]
    tags, drops, (x0, y0, x1, y1) = _ARTWORK[model]
    xs, ys = zip(*drops, strict=True)
    return {
        "board_model": model,
        "board_bounds": list(bounds),
        "corner": {"width_mm": right, "depth_mm": depth, "surface_z_mm": height},
        "pick_bounds": _printed_xy(model, x0, y1) + _printed_xy(model, x1, y0),
        # Centre limits of the three numbered drops, with a 3 mm UI margin.
        "place_bounds": _printed_xy(model, min(xs) - 3, max(ys) + 3)
        + _printed_xy(model, max(xs) + 3, min(ys) - 3),
        "marker_xy": [_printed_xy(model, x, y) for x, y in tags],
        "marker_size_mm": 46.0,
        "trial_markers": False,
    }


def _printed_template(model: str) -> dict:
    cfg = fixed_template()
    cfg["wrist"]["hold_box"] = [164, 242, 307, 215]
    table = cfg["table"]
    table.update(_printed_geometry(model))
    for key in ("front_pick", "front_place"):
        table["profiles"][key]["board_neutral"] = True
    drops = _ARTWORK[model][1]
    table["destinations"] = [
        {"id": i, "xy": _printed_xy(model, x, y), "color": color}
        for i, ((x, y), color) in enumerate(zip(drops, ("green", "red", "brown"), strict=True), 1)
    ]
    table["fixed_drop"] = {"xy": _printed_xy(model, *drops[0])}
    table["unfold"] = {"left_mm": 200.0, "height_mm": 450.0}
    # Absolute TCP heights move with the surface. Hover is already a distance.
    if height := table["corner"]["surface_z_mm"]:
        for key in ("pick_z", "place_z", "transit_z"):
            cfg[key] += height
    return cfg


def r1_template() -> dict:
    """Initial settings for the original 800 × 600 mm print."""
    return _printed_template("u_r1")


def r2_template() -> dict:
    """Initial settings for the 630 × 550 × 5 mm print. Require an independent survey."""
    cfg = _printed_template("u_r2")
    # The previous neutral sample could fall off the right edge of the smaller sheet.
    for key in ("front_pick", "front_place"):
        cfg["table"]["profiles"][key]["gray_roi"] = [440, 272, 16, 16]
    return cfg


def _check_print(table: dict) -> None:
    # A different camera, colour assignment or support can be calibrated, but
    # moving a printed target in a JSON draft must not move its physical goal.
    model = table["board_model"]
    label = board_label(table)
    for key, expected in _printed_geometry(model).items():
        if table.get(key) != expected:
            raise ValueError(f"{label}参数 {key} 与印刷图不符，请恢复相应的图纸参数。")
    if table.get("marker_corners") is not None:
        raise ValueError(f"{label}使用印刷九码，请清除手贴码四角覆盖。")
    slots = table.get("destinations") or []
    if [(s["id"], s["xy"]) for s in slots] != [
        (i, _printed_xy(model, *p)) for i, p in enumerate(_ARTWORK[model][1], 1)
    ]:
        raise ValueError(f"{label}的三个编号落点必须与图纸一致，可交换对应颜色。")


def legacy_r1(table: dict | None) -> bool:
    """Identify only the original drawing export which represented the wing as a box."""
    if not table or table.get("board_model") or not table.get("destinations"):
        return False
    try:
        _check_print({**table, "board_model": "u_r1"})
    except (ValueError, KeyError, TypeError):
        return False
    return True


def restore_r1(cfg: dict) -> bool:
    """Translate an old on-disk R1 export to a review draft, preserving site-specific data."""
    table = cfg.get("table")
    if not legacy_r1(table):
        return False
    table.update(board_model="u_r1", surveyed=False)
    wing = [-219.7, -60, -4, -139.7, 60, 0]
    table["obstacles"] = [box for box in table["obstacles"] if box != wing]
    return True


def _fixed_drop(cfg: dict) -> None:
    table = cfg["table"]
    x0, y0, x1, y1 = table["place_bounds"]
    table.update(
        fixed_drop={"xy": [round((x0 + x1) / 2, 2), round((y0 + y1) / 2, 2)]},
        marker_size_mm=46, stone_height_mm=20, stone_radius_mm=23,
    )
    cfg.update(open_tick=qt.GRIPPER_MIN, close_tick=qt.GRIPPER_MAX, pick_z=5, place_z=15)
    for name, profile in table["profiles"].items():
        profile.pop("gray_board_mm", None)
        profile.update(gray_roi=[520, 130, 16, 16] if name.startswith("front") else [516, 140, 16, 16],
                       target_gray=128)
    if table.get("corner"):
        _measured_vision(table)


def _measured_vision(table: dict) -> None:
    """46 mm black squares. Measurements are right/down from the uncut top-left corner."""
    paper_mm = (
        (241, 35), (365, 35), (482, 35),
        (485, 427), (225, 435), (67, 432),
        (320, 323), (150, 434), (476, 276),
    )
    left, _, _, top = table["board_bounds"]
    table.update(
        marker_xy=[[round(left + x, 3), round(top - y, 3)] for x, y in paper_mm],
        camera={"fx": 272.18, "fy": 272.18, "cx": 320.0, "cy": 240.0, "dist": [0.010001, 0, 0, 0, 0]},
        trial_markers=True,
        surveyed=False,
    )


def legacy_fixed_vision(table: dict | None) -> bool:
    """Match the old corner example as a set, never a lens or a single marker in isolation."""
    if not table or not table.get("fixed_drop") or not table.get("corner"):
        return False
    if table.get("marker_corners") is not None or table.get("trial_markers") is not None:
        return False
    original = template("corner")["table"]
    return table.get("marker_size_mm") == 46 and all(
        table.get(field) == original[field] for field in ("camera", "marker_xy", "board_bounds")
    )


def restore_fixed_vision(cfg: dict) -> bool:
    """Update only a parsed in-memory copy. Keep B, wrist, motion and obstacle settings intact."""
    table = cfg.get("table")
    if not legacy_fixed_vision(table):
        return False
    _measured_vision(table)
    validate_open(cfg)
    return True


def _corner_layout(table: dict) -> None:
    """Convert paper measurements (right/down from the uncut corner) into Studio XY."""
    left = -BASE_RIGHT_MID_X_MM - MOUNT_HALF_X_MM
    top = MOUNT_HALF_Y_MM

    def xy(right: float, down: float) -> list[float]:
        return [round(left + right, 3), round(top - down, 3)]

    def bounds(left: float, top: float, right: float, bottom: float) -> list[float]:
        return xy(left, bottom) + xy(right, top)

    table.update(
        board_bounds=bounds(0, 0, 800, 600),
        corner={"width_mm": 2 * MOUNT_HALF_X_MM, "depth_mm": 2 * MOUNT_HALF_Y_MM, "surface_z_mm": 0.0},
        # Keep the simulated work areas at their tested robot-frame locations.
        pick_bounds=bounds(288.3, 144.3, 358.3, 234.3),
        place_bounds=bounds(98.3, 189.3, 208.3, 289.3),
        marker_xy=[
            xy(215, 46), xy(310, 46), xy(460, 48),
            xy(460, 460), xy(260, 460), xy(50, 460),
            xy(355, 365), xy(125, 385), xy(436, 208),
        ],
        # Keep the example turned inward. Real plans always use measured ticks.
        start_ticks=[1252, 1730, 2089, 2803, 2048, 1550],
    )
    for key in ("front_pick", "front_place"):
        table["profiles"][key]["gray_roi"] = [503, 286, 14, 14]
        # Measured right/down from the uncut corner. The sample follows the board.
        table["profiles"][key]["gray_board_mm"] = [489, 282, 72, 72]


def validate_open(cfg: dict) -> None:
    """Check cross-field constraints for vision, release and collision geometry."""
    table = cfg["table"]
    if is_printed(table):
        _check_print(table)
    elif legacy_r1(table):
        raise ValueError("检测到旧版 R1 草稿，请载入 R1 实体板并复核工位。")
    elif table.get("board_bounds") == list(R2_BOUNDS) and table.get("destinations"):
        raise ValueError("缺少 R2 实体板板型，请载入 R2 图纸并重新核对工位。")
    if table.get("unfold") and not (table.get("corner") and table.get("fixed_drop")):
        raise ValueError("折叠起姿展开仅适用于左上角开口底板的定点抓放。")
    slots = table.get("destinations") or []
    if table.get("contest_third") and not table.get("contest_stones"):
        raise ValueError("请启用标准玉石配色后再选择灰棕石。")
    if table.get("contest_stones") and (
        not is_printed(table) or {slot["color"] for slot in slots} != {"green", "red", "brown"}
    ):
        raise ValueError("标准玉石配色仅适用于 R1、R2 三色落点，请分别指定浅绿、玫紫和乳白。")
    if table.get("colored_trays") and (not is_printed(table) or not slots):
        raise ValueError("彩色实体盘模式仅适用于带编号落点的 R1、R2 底板。")
    if slots:
        if not table.get("fixed_drop") or table["fixed_drop"]["xy"] != slots[0]["xy"]:
            raise ValueError("编号落点需要定点模式，默认 B 点应为首个落点。")
        for key in ("id", "color"):
            if len({slot[key] for slot in slots}) != len(slots):
                raise ValueError("落点编号和颜色不能重复。")
        if r1_tray.enabled(table):
            # Validate all supplied tray dimensions, pairwise non-overlap and per-slot overrides.
            # Missing floor_height_mm/max_drop_mm are allowed only for read-only load/preview;
            # planning/execution enforces require_confirmed=True and never degrades to bare board.
            r1_tray.resolve_trays(table, require_confirmed=False)
        for i, slot in enumerate(slots):
            if not r1_tray.enabled(table) and any(
                np.linalg.norm(np.subtract(slot["xy"], prev["xy"])) < 2 * DROP_RADIUS_MM
                for prev in slots[:i]
            ):
                raise ValueError(f"{slot['id']} 号与其他落点重叠，请拉开落点。")
            local = {**table, "fixed_drop": {"xy": slot["xy"]}}
            try:
                validate_table_geometry(local, cfg, require_confirmed=False)
                table_vision.validate_vision(local)
            except ValueError as exc:
                raise ValueError(f"{slot['id']} 号落点 · {exc}") from exc
    else:
        validate_table_geometry(table, cfg)
        table_vision.validate_vision(table)
    if table.get("fixed_drop"):
        if (cfg["open_tick"], cfg["close_tick"]) != (qt.GRIPPER_MIN, qt.GRIPPER_MAX):
            raise ValueError("定点抓放需使用全开和全合行程。")
        if any(p.get("gray_board_mm") is not None for p in table["profiles"].values()):
            raise ValueError("定点抓放请使用固定中性取样区，无需实体灰卡。")
        return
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
