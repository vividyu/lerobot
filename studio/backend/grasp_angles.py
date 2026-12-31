"""Conservative R1 grasp orientation selection, independent of the serial bus."""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import deepcopy
from typing import Any

import cv2
import numpy as np

from . import sort_policy, table_geometry, table_unfold
from .bus_manager import _URDF_CHAIN, TICKS_TO_RAD, _rot_axis_matrix
from .color_planner import ColorPlanner
from .color_vision import MAX_OUTLINE_POINTS
from .photo_pose import MOTION_LIMITS


def enabled(cfg: dict | None) -> bool:
    """Only an R1 survey with explicit alternatives can use the narrower approach check."""
    if not cfg or not (cfg.get("adaptive_pick") or cfg.get("grasp_profiles")):
        return False
    table = cfg.get("table") or {}
    return bool(
        table.get("board_model") == "u_r1"
        and table.get("fixed_drop")
        and table.get("destinations")
        and all(p.get("verified") is True for p in cfg.get("grasp_profiles", []))
    )


def _outline(stone: dict) -> np.ndarray:
    """Return a verified, observed silhouette relative to the overhead grasp centre."""
    points = np.asarray(stone.get("outline_mm"), dtype=float)
    if (
        stone.get("unverified")
        or points.ndim != 2
        or points.shape[1] != 2
        or not 3 <= len(points) <= MAX_OUTLINE_POINTS
        or not np.isfinite(points).all()
    ):
        raise ValueError("缺少完整的玉石轮廓，不能选择抓取角度。")
    center = np.asarray(stone.get("observed_xy", stone["xy"]), dtype=float)
    delta = points - center
    radius = float(np.linalg.norm(delta, axis=1).max())
    if (
        not 4 <= radius <= 27.51
        or abs(radius - stone["outer_radius_mm"]) > 0.05
        or np.linalg.matrix_rank(delta) < 2
    ):
        raise ValueError("目标轮廓与当前抓点不符，请重新识别。")
    return delta


def can_check_close_pair(cfg: dict | None, stone: dict, other: dict) -> bool:
    """Permit *planning* for separated stones only. Never waive physical clearance."""
    if not enabled(cfg):
        return False
    table = cfg["table"]
    if cfg.get("adaptive_pick"):
        return table_geometry.can_check_pair(table, stone, other)
    required = MOTION_LIMITS["margin_mm"] + 2 * table["uncertainty_mm"]
    for item in (stone, other):
        if item.get("unverified") or not item.get("outline_mm"):
            return False
        required += max(item["outer_radius_mm"], item["radius_mm"], table["stone_radius_mm"])
    return math.dist(stone["xy"], other["xy"]) > required


def closing_axis(planner: ColorPlanner, ticks: list[int]) -> np.ndarray:
    """Project the URDF jaw slide axis onto the table using the solved joint angles."""
    direction = np.array([0.0, 1.0, 0.0])
    angles = planner._angles(ticks)
    for i in reversed(range(5)):
        direction = _rot_axis_matrix(_URDF_CHAIN[i][2], angles[i])[:3, :3] @ direction
    size = np.linalg.norm(direction[:2])
    if not 0.99 <= size <= 1.001:
        raise ValueError("夹爪闭合轴偏离桌面，无法核对抓取方向。")
    return direction[:2] / size


def point_candidates(planner: ColorPlanner, stone: dict) -> list[list[float]]:
    """Sample a small cross in the stone frame and the centre of its jaw projections."""
    candidates = [[0.0, 0.0]]
    if not planner.cfg.get("adaptive_pick"):
        return candidates
    outline = _outline(stone)
    contour = outline.astype(np.float32)
    # Use the inner pad margin, never extrapolate a point towards a tip.
    inner = cv2.pointPolygonTest(contour, (0.0, 0.0), True)
    budget = min(3.0, inner * 0.22, inner - planner.table["uncertainty_mm"] - 2)
    if budget < 0.5:
        return candidates
    xyz = np.array([*stone["xy"], planner.cfg["pick_z"]])
    q = planner._ik(xyz, math.pi / 2, planner.roll, planner.cfg["open_tick"], 0)
    axis = closing_axis(planner, q)
    projection = outline @ axis
    balance = axis * np.clip((min(projection) + max(projection)) / 2, -budget, budget)
    _, vectors = np.linalg.eigh(outline.T @ outline)
    for vector in (balance, *(sign * budget * v for v in vectors.T for sign in (-1, 1))):
        delta = np.trunc(vector * 100) / 100
        if (
            min(math.dist(delta, prior) for prior in candidates) >= 0.5
            and cv2.pointPolygonTest(contour, tuple(delta), True) > planner.table["uncertainty_mm"] + 2
        ):
            candidates.append(delta.tolist())
    return candidates


def planned_scene(scene: dict, plan: dict | None) -> dict:
    """Keep the optical centroid immutable. Only the private motion target is translated."""
    if not plan:
        return scene
    private = deepcopy(scene)
    stone = private["stone"]
    offset = plan.get("offset_mm", [0.0, 0.0])
    stone["observed_xy"] = list(stone["xy"])
    stone["pick_offset_mm"] = list(offset)
    stone["xy"] = [v + d for v, d in zip(stone["xy"], offset, strict=True)]
    return private


def measure(
    planner: ColorPlanner,
    stone: dict,
    *,
    pick: list | None = None,
    actual: list | None = None,
    offset: list | None = None,
    center: list | None = None,
) -> tuple[float, float]:
    """Project the whole contour, allowing for asymmetric material and visual residual."""
    cfg = planner.cfg
    outline = _outline(stone)
    offset = [0.0, 0.0] if offset is None else offset
    if any(offset) and (
        not cfg.get("adaptive_pick")
        or math.hypot(*offset) > 3
        or cv2.pointPolygonTest(outline.astype(np.float32), tuple(offset), True)
        <= planner.table["uncertainty_mm"] + 2
    ):
        raise ValueError("偏移抓点超出轮廓内部可用范围。")
    xyz = np.array([*(pick if pick is not None else np.add(stone["xy"], offset)), cfg["pick_z"]])
    joints = planner._ik(xyz, math.pi / 2, planner.roll, cfg["open_tick"], 0)
    if center is not None:
        if actual is None:
            raise ValueError("合爪前缺少实测关节。")
        # Both are in base coordinates. This includes the intentional offset,
        # the wrist residual and the descent error with their actual signs.
        offset = np.subtract(planner.tcp(actual)[:2], center)
        if (
            not np.isfinite(offset).all()
            or cv2.pointPolygonTest(outline.astype(np.float32), tuple(offset), True)
            <= planner.table["uncertainty_mm"] + 2
        ):
            raise ValueError("合爪前实测抓点偏离轮廓内部可用范围。")
    projection = (outline - offset) @ closing_axis(planner, joints if actual is None else actual)
    left, right = -float(projection.min()), float(projection.max())
    if min(left, right) <= 0:
        raise ValueError("抓点偏离轮廓，无法确认两侧都有夹持面。")
    # Until both wrist readings are available, budget the full alignment
    # tolerance. At closure test each actual residual, still reserving the
    # full survey uncertainty and accounting for reduced encoder opening.
    opening = planner.cal["jaw_max_travel_m"] * 1000
    if actual is not None:
        span = cfg["close_tick"] - cfg["open_tick"]
        opening *= min(1.0, max(0.0, (cfg["close_tick"] - actual[5]) / span))
    spare = opening - max(left, right) - cfg["table"]["uncertainty_mm"] - (2 if center is None else 0)
    return left + right, spare


class InsufficientJawRoom(ValueError):
    """The measured contour will not fit between the fingers at this offset."""


def recheck(
    planner: ColorPlanner,
    stone: dict,
    *,
    pick: list | None = None,
    actual: list | None = None,
    before_close: bool = False,
    centers: list | None = None,
    warnings: list[str] | None = None,
) -> None:
    """Never change the approved J5 setting during a descent or on an empty retry."""
    relaxed = sort_policy.collision_only(planner.cfg)
    selected = enabled(planner.cfg)
    measured = before_close and (planner.cfg.get("table") or {}).get("board_model") == "u_r1"
    if not selected and not measured:
        return
    try:
        if selected and (not planner.grasp_plan or planner.grasp_plan["roll_tick"] != planner.roll):
            raise ValueError("缺少匹配的 J5 选角记录，请重新预检。")
        if actual is not None and abs(actual[4] - planner.roll) > 20:
            raise ValueError("当前 J5 已偏离选定档位，已停止。")
        if measured and (
            actual is None or pick is None or np.shape(centers) != (2, 2) or not np.isfinite(centers).all()
        ):
            raise ValueError("合爪前缺少有效的双帧夹爪定位或关节回读。")
        for center in centers if measured else [None]:
            width, spare = measure(
                planner, stone, pick=pick, actual=actual,
                offset=planner.grasp_plan.get("offset_mm") if selected else None, center=center,
            )
            if spare <= 0:
                raise InsufficientJawRoom("当前 J5 方向的夹持余量不足，请重新识别。")
            if selected and abs(width - planner.grasp_plan["width_mm"]) > 2 * planner.table["uncertainty_mm"]:
                raise ValueError("当前轮廓的夹取宽度已变化，请重新识别。")
    except ValueError as exc:
        if not relaxed:
            raise
        sort_policy.add_note(warnings, f"J5 抓取余量复核警报：{exc}")


def _neighbor_gap(planner: ColorPlanner, stone: dict) -> float | None:
    """Measure open-jaw room at touchdown, independent of mesh/route cache history."""
    world = planner.world
    neighbors = [i for i, name in enumerate(world.names) if name.startswith("邻近物体 ")]
    if not neighbors:
        return None
    fingers = [i for i, name in enumerate(world.names) if name in ("left_jaw_link", "right_jaw_link")]
    q = planner._ik(
        np.array([*stone["xy"], planner.cfg["pick_z"]]),
        math.pi / 2,
        planner.roll,
        planner.cfg["open_tick"],
        0,
    )
    # clearance() may be memoized. Set the actual MuJoCo pose before querying pairs.
    world.pair_bounds(q, world.a, world.b)
    return 1000 * min(world.pair_distance(a, b, 0.1) for a in fingers for b in neighbors)


def choose(
    original: ColorPlanner,
    start: list[int],
    scene: dict,
    guard: Callable,
    board: dict | None,
    preflight: Callable,
) -> tuple[ColorPlanner, Any]:
    """Keep independent route caches and validate the full transfer for every viable roll."""
    cfg = original.cfg
    if not enabled(cfg):
        return original, preflight(original, cfg, start, scene, guard, board=board)

    from .wrist_clearance import check_roll_sweep

    trials = []
    accepted = []
    options = [
        {"roll_tick": cfg["roll_tick"], "hold_box": cfg["wrist"]["hold_box"]},
        *cfg.get("grasp_profiles", []),
    ]
    for profile in options:
        guard()
        tick = profile["roll_tick"]
        row = {"roll_tick": tick, "reason": ""}
        trials.append(row)
        local = {**cfg, "roll_tick": tick, "wrist": {**cfg["wrist"], "hold_box": profile["hold_box"]}}
        prototype = ColorPlanner(original.cal, original.limits, None, local, reserve_mm=original.reserve)
        try:
            offsets = point_candidates(prototype, scene["stone"])
            row["point_count"] = len(offsets)
            ranked = []
            for offset in offsets:
                try:
                    width, spare = measure(prototype, scene["stone"], offset=offset)
                    if not any(offset):
                        row["width_mm"] = round(width, 2)
                    if spare > 0:
                        # Prefer balanced jaw contact. Suppress subpixel changes of
                        # the chosen centre when the stock grip is already good.
                        score = spare - 0.3 * math.hypot(*offset) - (0.5 if any(offset) else 0)
                        ranked.append((score, width, offset))
                except ValueError as exc:
                    row["reason"] = str(exc)
            if not ranked:
                raise ValueError(row["reason"] or "夹持宽度或纠偏余量不足")
            wrist_gap = check_roll_sweep(prototype.cal, start[4], tick)
        except ValueError as exc:
            row["reason"] = str(exc)
            continue

        best = None
        for score, width, offset in sorted(ranked, reverse=True):
            guard()
            private = planned_scene(scene, {"offset_mm": offset})
            arm = ColorPlanner(
                original.cal, original.limits, None, local, reserve_mm=original.reserve, home=original.home,
            )
            try:
                departure = preflight(arm, local, start, private, guard, board=board)
                neighbor = None if sort_policy.collision_only(cfg) else _neighbor_gap(arm, private["stone"])
                gap = min(arm.min_mm, wrist_gap, math.inf if neighbor is None else neighbor)
                if not sort_policy.collision_only(cfg) and (not math.isfinite(gap) or gap <= MOTION_LIMITS["margin_mm"]):
                    raise ValueError("整段路径的净距不足")
            except table_unfold.UnsafeStart:
                # A shared start failure ends all trials. Publish its geometry
                # without surfacing transient risks from rejected grasp angles.
                if arm.risk and original.on_risk:
                    original.on_risk(arm.risk)
                raise
            except ValueError as exc:
                if not row["reason"]:
                    row["reason"] = str(exc)
                continue
            room = neighbor is None or neighbor > MOTION_LIMITS["margin_mm"] + 8
            rank_gap = score if not math.isfinite(gap) else min(score, gap)
            rank = (room, rank_gap, -abs(tick - start[4]), -abs(tick - cfg["roll_tick"]))
            details = {
                **row,
                "width_mm": round(width, 2),
                "offset_mm": offset,
                "clearance_mm": math.floor(gap * 100) / 100 if math.isfinite(gap) else None,
                "reason": "预检通过",
            }
            if neighbor is not None:
                details["neighbor_mm"] = math.floor(neighbor * 100) / 100
            if best is None or rank > best[0]:
                best = (rank, arm, departure, details)
            if room:
                break
        if best is not None:
            trials[-1] = best[-1]
            accepted.append(best)
    guard()
    if not accepted:
        summary = "，".join(f"{t['roll_tick']} · {t['reason'].rstrip('。')}" for t in trials)
        if sort_policy.collision_only(cfg):
            # Fallback to default roll_tick and zero offset; MuJoCo rigid collision,
            # limits, IK and roll sweep still remain strictly enforced inside preflight().
            arm = ColorPlanner(
                original.cal, original.limits, None, cfg, reserve_mm=original.reserve, home=original.home,
            )
            arm.on_risk = original.on_risk
            departure = preflight(arm, cfg, start, scene, guard, board=board)
            arm.grasp_plan = {
                "roll_tick": arm.roll,
                "angle_deg": 0.0,
                "width_mm": round(float(scene["stone"].get("outer_radius_mm", 0.0)) * 2, 2),
                "clearance_mm": math.floor(arm.min_mm * 100) / 100 if math.isfinite(arm.min_mm) else 0.0,
                "point_count": 1,
                "offset_mm": [0.0, 0.0],
                "candidates": trials,
                "warnings": [f"J5 选角余量不足，已回落默认档位 {arm.roll} 继续（{summary}）"],
            }
            return arm, departure
        raise ValueError(f"无可用 J5 抓取角度，{summary}")
    _, arm, departure, selected = max(accepted, key=lambda trial: trial[0])
    selected["reason"] = "已选用"
    arm.on_risk = original.on_risk
    arm.grasp_plan = {
        "roll_tick": arm.roll,
        "angle_deg": round(math.degrees((arm.roll - cfg["roll_tick"]) * arm.signs[4] * TICKS_TO_RAD), 2),
        "width_mm": selected["width_mm"],
        "clearance_mm": selected["clearance_mm"],
        "point_count": selected["point_count"],
        "offset_mm": selected["offset_mm"],
        "candidates": trials,
    }
    return arm, departure
