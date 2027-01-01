"""Single source of truth for printed-board numbered physical tray geometry and release margins.

Applies strictly to printed U-slot boards when enabled and ``colored_trays is True`` with
numbered ``destinations``. Bare printed boards, corner boards and dynamic same-colour
trays keep their legacy paths untouched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .board_model import is_printed
from .photo_pose import MOTION_LIMITS

_MARGIN_MM = float(MOTION_LIMITS["margin_mm"])
WALL_SEGMENTS = 16

# Operator-confirmed physical preset for the R1 curved bowls (outer Ø80, bottom Ø45, height 20 mm).
CURVED_BOWL_PRESET: dict[str, float] = {
    "tray_radius_mm": 40.0,
    "inner_radius_mm": 35.0,
    "bottom_radius_mm": 22.5,
    "rim_height_mm": 20.0,
    "floor_height_mm": 3.0,
    "max_drop_mm": 40.0,
}


def enabled(table: dict | None) -> bool:
    """Return True only for printed boards using numbered physical coloured trays."""
    return bool(
        isinstance(table, dict)
        and is_printed(table)
        and table.get("colored_trays") is True
        and table.get("destinations")
    )


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{label}必须是有限数值。")
    return float(value)


@dataclass(frozen=True)
class TraySpec:
    """Immutable per-slot physical tray specification in robot coordinates (mm)."""

    id: int
    color: str
    xy: tuple[float, float]
    surface_z_mm: float
    outer_radius_mm: float
    inner_radius_mm: float
    bottom_radius_mm: float
    rim_height_mm: float
    floor_height_mm: float | None
    max_drop_mm: float | None

    @property
    def confirmed(self) -> bool:
        return self.floor_height_mm is not None and self.max_drop_mm is not None

    @property
    def vision_floor_mm(self) -> float:
        """Floor height used only for read-only visual projection before dimensions are confirmed."""
        return 0.0 if self.floor_height_mm is None else self.floor_height_mm

    @property
    def inner_sample_radius_mm(self) -> float:
        """Conservative central disk used for bowl-bottom colour/shading estimation."""
        if self.bottom_radius_mm < self.inner_radius_mm - 1.0:
            return max(12.0, min(self.bottom_radius_mm, self.inner_radius_mm - 5.0))
        return max(14.0, min(self.inner_radius_mm - 7.0, 28.0))

    def cache_key(self) -> tuple:
        return (
            self.id,
            self.color,
            round(self.xy[0], 4),
            round(self.xy[1], 4),
            round(self.surface_z_mm, 4),
            round(self.outer_radius_mm, 4),
            round(self.inner_radius_mm, 4),
            round(self.bottom_radius_mm, 4),
            round(self.rim_height_mm, 4),
            None if self.floor_height_mm is None else round(self.floor_height_mm, 4),
            None if self.max_drop_mm is None else round(self.max_drop_mm, 4),
        )


def resolve_trays(table: dict, *, require_confirmed: bool = True) -> tuple[TraySpec, ...]:
    """Resolve and strictly validate all numbered R1 physical trays from one entry point."""
    if not enabled(table):
        return ()
    slots = table.get("destinations") or []
    surface = _finite((table.get("corner") or {}).get("surface_z_mm", 0.0), "底板基准高度 surface_z_mm")
    specs: list[TraySpec] = []
    seen_ids: set[int] = set()
    for slot in slots:
        raw_id = slot.get("id")
        if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id <= 0:
            raise ValueError("实体盘落点编号必须是正整数。")
        if raw_id in seen_ids:
            raise ValueError(f"{raw_id} 号实体盘编号重复。")
        seen_ids.add(raw_id)
        prefix = f"{raw_id} 号实体盘"
        raw_xy = slot.get("xy")
        if not isinstance(raw_xy, (list, tuple)) or len(raw_xy) != 2:
            raise ValueError(f"{prefix}缺少有效的二维坐标 xy。")
        xy = (_finite(raw_xy[0], f"{prefix} xy[0]"), _finite(raw_xy[1], f"{prefix} xy[1]"))

        def pick(field: str):
            val = slot.get(field)
            return table.get(field) if val is None else val

        missing: list[str] = []
        raw_outer = pick("tray_radius_mm")
        raw_inner = pick("inner_radius_mm")
        raw_bottom = pick("bottom_radius_mm")
        raw_rim = pick("rim_height_mm")
        raw_floor = pick("floor_height_mm")
        raw_drop = pick("max_drop_mm")

        if raw_outer is None:
            raise ValueError(f"{prefix}缺少外半径 tray_radius_mm。")
        if raw_inner is None:
            raise ValueError(f"{prefix}缺少有效内半径 inner_radius_mm。")
        if raw_rim is None:
            raise ValueError(f"{prefix}缺少盘沿高度 rim_height_mm。")

        outer = _finite(raw_outer, f"{prefix}外半径 tray_radius_mm")
        inner = _finite(raw_inner, f"{prefix}有效内半径 inner_radius_mm")
        rim = _finite(raw_rim, f"{prefix}盘沿高度 rim_height_mm")
        if not 0 < outer <= 250:
            raise ValueError(f"{prefix}外半径 tray_radius_mm 必须在 (0, 250] mm。")
        if not 0 < inner < outer:
            raise ValueError(f"{prefix}有效内半径 inner_radius_mm ({inner}) 必须满足 0 < Rin < Rout ({outer})。")
        if raw_bottom is None:
            bottom = inner
        else:
            bottom = _finite(raw_bottom, f"{prefix}盘底半径 bottom_radius_mm")
            if not 0 < bottom <= inner:
                raise ValueError(f"{prefix}盘底半径 bottom_radius_mm ({bottom}) 必须满足 0 < Rbot ≤ Rin ({inner})。")
        if not 0 < rim <= 100:
            raise ValueError(f"{prefix}盘沿高度 rim_height_mm 必须在 (0, 100] mm。")

        floor: float | None = None
        if raw_floor is None:
            missing.append("floor_height_mm(盘底承料面高度)")
        else:
            floor = _finite(raw_floor, f"{prefix}盘底承料面高度 floor_height_mm")
            if not 0 <= floor < rim:
                raise ValueError(f"{prefix}盘底承料面高度 floor_height_mm ({floor}) 必须满足 0 ≤ F < H ({rim})。")

        max_drop: float | None = None
        if raw_drop is None:
            missing.append("max_drop_mm(允许最大落差)")
        else:
            max_drop = _finite(raw_drop, f"{prefix}允许最大落差 max_drop_mm")
            if not 0 < max_drop <= 250:
                raise ValueError(f"{prefix}允许最大落差 max_drop_mm ({max_drop}) 必须在 (0, 250] mm。")

        if require_confirmed and missing:
            raise ValueError(f"{prefix}缺少实测尺寸（{'、'.join(missing)}），请补充确认后再规划，不能降级为裸板。")

        specs.append(
            TraySpec(
                id=raw_id,
                color=str(slot.get("color") or ""),
                xy=xy,
                surface_z_mm=surface,
                outer_radius_mm=outer,
                inner_radius_mm=inner,
                bottom_radius_mm=bottom,
                rim_height_mm=rim,
                floor_height_mm=floor,
                max_drop_mm=max_drop,
            )
        )

    for i, a in enumerate(specs):
        for b in specs[:i]:
            dist = math.hypot(a.xy[0] - b.xy[0], a.xy[1] - b.xy[1])
            min_dist = a.outer_radius_mm + b.outer_radius_mm
            if dist < min_dist:
                raise ValueError(
                    f"{a.id} 号与 {b.id} 号实体盘外径相交（盘心距 {dist:.1f} mm < 两盘外径之和 {min_dist:.1f} mm）。"
                )
    return tuple(specs)


def unconfirmed_issues(table: dict) -> list[str]:
    """Return human-readable missing-dimension warnings for old coloured-tray drafts."""
    if not enabled(table):
        return []
    issues = []
    for tray in resolve_trays(table, require_confirmed=False):
        missing = []
        if tray.floor_height_mm is None:
            missing.append("floor_height_mm")
        if tray.max_drop_mm is None:
            missing.append("max_drop_mm")
        if missing:
            issues.append(f"{tray.id} 号实体盘缺少 {', '.join(missing)}")
    return issues


def resolve_tray(
    table: dict,
    *,
    slot_id: int | None = None,
    xy: list[float] | tuple[float, float] | None = None,
    require_confirmed: bool = True,
) -> TraySpec:
    """Resolve one specific numbered R1 physical tray by slot ID or fixed_drop XY."""
    specs = resolve_trays(table, require_confirmed=require_confirmed)
    if not specs:
        raise ValueError("当前配置未启用 R1/R2 彩色实体盘。")
    if slot_id is not None:
        for spec in specs:
            if spec.id == slot_id:
                return spec
        raise ValueError(f"未找到 {slot_id} 号实体盘配置。")
    target_xy = xy if xy is not None else (table.get("fixed_drop") or {}).get("xy")
    if target_xy is None:
        raise ValueError("缺少目标实体盘编号或坐标。")
    tx, ty = float(target_xy[0]), float(target_xy[1])
    for spec in specs:
        if math.hypot(spec.xy[0] - tx, spec.xy[1] - ty) <= 1e-3:
            return spec
    raise ValueError(f"目标落点 ({tx:.1f}, {ty:.1f}) 不在已配置的 R1/R2 实体盘列表中。")


def version_key(table: dict | None, *, require_confirmed: bool = False) -> tuple:
    """Hashable snapshot key for planner, reachability and MuJoCo world cache invalidation."""
    if not enabled(table):
        return ()
    return tuple(spec.cache_key() for spec in resolve_trays(table, require_confirmed=require_confirmed))


def pre_release_radial_margin(
    xy: list[float] | tuple[float, float],
    tray: TraySpec,
    payload_radius_mm: float,
    uncertainty_xy_mm: float,
    margin_mm: float = _MARGIN_MM,
    reserve_mm: float = 0.0,
) -> tuple[float, float]:
    """Compute (offset_mm, remaining_margin_mm) before release; strictly > 0 required."""
    d = math.hypot(float(xy[0]) - tray.xy[0], float(xy[1]) - tray.xy[1])
    margin = (
        tray.inner_radius_mm
        - max(d, float(reserve_mm))
        - float(payload_radius_mm)
        - float(uncertainty_xy_mm)
        - float(margin_mm)
    )
    return d, margin


def post_release_radial_margin(
    stone_xy: list[float] | tuple[float, float],
    tray: TraySpec,
    stone_radius_mm: float,
    measured_radius_mm: float,
    uncertainty_mm: float,
) -> tuple[float, float]:
    """Compute (offset_mm, remaining_margin_mm) after release using wrist proof; strictly > 0 required."""
    d = math.hypot(float(stone_xy[0]) - tray.xy[0], float(stone_xy[1]) - tray.xy[1])
    radius = max(float(stone_radius_mm), float(measured_radius_mm))
    margin = tray.inner_radius_mm - d - radius - float(uncertainty_mm)
    return d, margin


def wrist_survey_z(cfg: dict, tray: TraySpec | None = None) -> float:
    """Unified wrist survey height preserving pickup standoff above the stone's resting surface."""
    base = float(cfg["pick_z"]) + float(cfg["hover_mm"])
    if tray is None:
        return base
    if tray.floor_height_mm is None:
        raise ValueError(f"{tray.id} 号实体盘缺少 floor_height_mm，无法计算夹爪复核高度。")
    return base + tray.floor_height_mm


def vertical_release_check(
    release_z: float,
    nominal_pick_z: float,
    actual_grasp_z: float,
    tray: TraySpec,
    uncertainty_z_mm: float,
    margin_mm: float = _MARGIN_MM,
) -> dict[str, float | bool]:
    """Check above-rim stone-bottom clearance and worst-case drop height onto tray floor F."""
    if tray.floor_height_mm is None or tray.max_drop_mm is None:
        raise ValueError(f"{tray.id} 号实体盘缺少 floor_height_mm 或 max_drop_mm，无法核算释放高度。")
    p = float(nominal_pick_z)
    g = float(actual_grasp_z)
    z = float(release_z)
    uz = float(uncertainty_z_mm)
    m = float(margin_mm)
    if not all(math.isfinite(v) for v in (p, g, z, uz, m)):
        raise ValueError(f"{tray.id} 号实体盘释放高度参数包含非法非有限值。")
    stone_bottom_low = z - max(p, g) - uz
    stone_bottom_high = z - min(p, g) + uz
    rim_clearance = stone_bottom_low - tray.rim_height_mm - m
    max_drop = stone_bottom_high - tray.floor_height_mm
    z_min = max(p, g) + uz + tray.rim_height_mm + m
    z_max = min(p, g) + tray.floor_height_mm + tray.max_drop_mm - uz
    rim_ok = rim_clearance > 1e-9
    drop_ok = max_drop <= tray.max_drop_mm + 1e-9
    return {
        "release_z": z,
        "stone_bottom_low": stone_bottom_low,
        "stone_bottom_high": stone_bottom_high,
        "rim_clearance_mm": rim_clearance,
        "max_drop_mm": max_drop,
        "z_min": z_min,
        "z_max": z_max,
        "rim_ok": rim_ok,
        "drop_ok": drop_ok,
        "ok": rim_ok and drop_ok,
    }


def resolve_release_z(
    cfg: dict,
    table: dict,
    tray: TraySpec,
    *,
    grasp_z: float | None = None,
    margin_mm: float = _MARGIN_MM,
    buffer_mm: float = 2.0,
) -> float:
    """Resolve one safe, repeatable above-rim release height Z within (Z_min, min(Z_max, Z_survey)).

    Treats cfg["place_z"] only as an optional candidate without overwriting the saved calibration.
    """
    if tray.floor_height_mm is None or tray.max_drop_mm is None:
        raise ValueError(f"{tray.id} 号实体盘缺少 floor_height_mm 或 max_drop_mm，无法规划释放高度。")
    p = float(cfg["pick_z"])
    g = float(p if grasp_z is None else grasp_z)
    uz = float(table["uncertainty_mm"])
    survey_z = wrist_survey_z(cfg, tray)
    transit_z = float(cfg["transit_z"])
    if not survey_z < transit_z:
        raise ValueError(
            f"{tray.id} 号实体盘夹爪复核高度 ({survey_z:.1f} mm) 须严格低于搬运高度 ({transit_z:.1f} mm)。"
        )
    z_min = max(p, g) + uz + tray.rim_height_mm + float(margin_mm)
    z_max = min(p, g) + tray.floor_height_mm + tray.max_drop_mm - uz
    hi = min(z_max, survey_z - 1.0, transit_z - 10.0)
    if z_min >= hi - 1e-6:
        if z_min >= z_max - 1e-6:
            raise ValueError(
                f"{tray.id} 号实体盘无可行释放高度区间（盘沿下界 {z_min:.1f} mm ≥ 落差上界 {z_max:.1f} mm），"
                "请核对盘沿高度、盘底高度、抓高或允许落差。"
            )
        raise ValueError(
            f"{tray.id} 号实体盘释放下界 ({z_min:.1f} mm) 过高，无法低于夹爪复核高度 ({survey_z:.1f} mm) 或搬运高度 ({transit_z:.1f} mm)。"
        )
    candidate = float(cfg["place_z"])
    if z_min + 1e-6 < candidate <= hi + 1e-9:
        chosen = candidate
    else:
        chosen = min(hi, z_min + min(buffer_mm, max(0.5, (hi - z_min) * 0.5)))
    check = vertical_release_check(chosen, p, g, tray, uz, margin_mm=margin_mm)
    if not check["ok"]:
        raise ValueError(
            f"{tray.id} 号实体盘释放高度校验失败（盘沿净距 {check['rim_clearance_mm']:.1f} mm，最大落差 {check['max_drop_mm']:.1f} mm）。"
        )
    return round(float(chosen), 3)


def bowl_wall_segments(
    tray: TraySpec,
    uncertainty_mm: float,
    *,
    segments: int = WALL_SEGMENTS,
) -> list[np.ndarray]:
    """Generate closed convex 8-vertex wall wedges forming a hollow curved/tapered bowl rim.

    Vertices are in local tray frame (mm), centred at (0, 0) in XY and relative to board surface S in Z:
      - Bottom inner ring at z = F with radius Rbot
      - Top inner ring at z = H with radius Rin
      - Outer rings circumscribed at (Rout + uncertainty) / cos(pi / N) so no seam under-approximates Rout
    """
    floor = tray.vision_floor_mm
    rim = tray.rim_height_mm
    if rim <= floor:
        raise ValueError(f"{tray.id} 号实体盘盘沿高度 ({rim}) 须大于盘底高度 ({floor})。")
    r_out = (tray.outer_radius_mm + float(uncertainty_mm)) / math.cos(math.pi / segments)
    r_in_bot = min(tray.bottom_radius_mm, tray.inner_radius_mm)
    r_in_top = tray.inner_radius_mm
    # Keep minimum radial thickness >= 0.5 mm for degenerate MuJoCo convex hull stability.
    r_in_top = min(r_in_top, r_out - 0.5)
    r_in_bot = min(r_in_bot, r_in_top)
    wedges: list[np.ndarray] = []
    step = 2.0 * math.pi / segments
    for k in range(segments):
        a0 = k * step
        a1 = (k + 1) * step
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        verts = np.array(
            [
                [r_in_bot * c0, r_in_bot * s0, floor],
                [r_in_bot * c1, r_in_bot * s1, floor],
                [r_out * c0, r_out * s0, floor],
                [r_out * c1, r_out * s1, floor],
                [r_in_top * c0, r_in_top * s0, rim],
                [r_in_top * c1, r_in_top * s1, rim],
                [r_out * c0, r_out * s0, rim],
                [r_out * c1, r_out * s1, rim],
            ],
            dtype=np.float64,
        )
        wedges.append(verts)
    return wedges
