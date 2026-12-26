"""Conservative R1 grasp orientation selection, independent of the serial bus."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from . import table_unfold
from .bus_manager import _URDF_CHAIN, TICKS_TO_RAD, _rot_axis_matrix
from .color_planner import ColorPlanner
from .color_vision import MAX_OUTLINE_POINTS
from .photo_pose import MOTION_LIMITS


def enabled(cfg: dict | None) -> bool:
    """Only an R1 survey with explicit alternatives can use the narrower approach check."""
    if not cfg or not cfg.get("grasp_profiles"):
        return False
    table = cfg.get("table") or {}
    return bool(table.get("board_model") == "u_r1" and table.get("fixed_drop") and table.get("destinations")
                and all(p.get("verified") is True for p in cfg["grasp_profiles"]))


def _outline(stone: dict) -> np.ndarray:
    """Return a verified, observed silhouette relative to the overhead grasp centre."""
    points = np.asarray(stone.get("outline_mm"), dtype=float)
    if (stone.get("unverified") or points.ndim != 2 or points.shape[1] != 2
            or not 3 <= len(points) <= MAX_OUTLINE_POINTS or not np.isfinite(points).all()):
        raise ValueError("缺少完整的玉石轮廓，不能选择抓取角度。")
    center = np.asarray(stone["xy"], dtype=float)
    delta = points - center
    radius = float(np.linalg.norm(delta, axis=1).max())
    if (not 4 <= radius <= 27.51 or abs(radius - stone["outer_radius_mm"]) > 0.05
            or np.linalg.matrix_rank(delta) < 2):
        raise ValueError("目标轮廓与当前抓点不符，请重新识别。")
    return delta


def can_check_close_pair(cfg: dict | None, stone: dict, other: dict) -> bool:
    """Permit *planning* for separated stones only. Never waive physical clearance."""
    if not enabled(cfg):
        return False
    table = cfg["table"]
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


def measure(
    planner: ColorPlanner, stone: dict, *, pick: list | None = None, actual: list | None = None,
) -> tuple[float, float]:
    """Project the whole contour, allowing for asymmetric material and visual residual."""
    cfg = planner.cfg
    outline = _outline(stone)
    xyz = np.array([*(pick if pick is not None else stone["xy"]), cfg["pick_z"]])
    joints = planner._ik(xyz, math.pi / 2, planner.roll, cfg["open_tick"], 0)
    projection = outline @ closing_axis(planner, joints if actual is None else actual)
    left, right = -float(projection.min()), float(projection.max())
    if min(left, right) <= 0:
        raise ValueError("抓点偏离轮廓，无法确认两侧都有夹持面。")
    # The calibrated travel is per jaw. Reserve the existing 2 mm worst-case
    # wrist alignment residual in addition to the survey's uncertainty.
    opening = planner.cal["jaw_max_travel_m"] * 1000
    if actual is not None:
        span = cfg["close_tick"] - cfg["open_tick"]
        opening *= min(1.0, max(0.0, (cfg["close_tick"] - actual[5]) / span))
    spare = opening - max(left, right) - cfg["table"]["uncertainty_mm"] - 2
    return left + right, spare


def recheck(
    planner: ColorPlanner, stone: dict, *, pick: list | None = None, actual: list | None = None,
) -> None:
    """Never change the approved J5 setting during a descent or on an empty retry."""
    if not enabled(planner.cfg):
        return
    if not planner.grasp_plan or planner.grasp_plan["roll_tick"] != planner.roll:
        raise ValueError("缺少匹配的 J5 选角记录，请重新预检。")
    if actual is not None and abs(actual[4] - planner.roll) > 20:
        raise ValueError("当前 J5 已偏离选定档位，已停止。")
    width, spare = measure(planner, stone, pick=pick, actual=actual)
    if spare <= 0:
        raise ValueError("当前 J5 方向的夹持余量不足，请重新识别。")
    if abs(width - planner.grasp_plan["width_mm"]) > 2 * planner.table["uncertainty_mm"]:
        raise ValueError("当前轮廓的夹取宽度已变化，请重新识别。")


def _neighbor_gap(planner: ColorPlanner, stone: dict) -> float | None:
    """Measure open-jaw room at touchdown, independent of mesh/route cache history."""
    world = planner.world
    neighbors = [i for i, name in enumerate(world.names) if name.startswith("邻近物体 ")]
    if not neighbors:
        return None
    fingers = [i for i, name in enumerate(world.names) if name in ("left_jaw_link", "right_jaw_link")]
    q = planner._ik(np.array([*stone["xy"], planner.cfg["pick_z"]]), math.pi / 2,
                    planner.roll, planner.cfg["open_tick"], 0)
    # clearance() may be memoized. Set the actual MuJoCo pose before querying pairs.
    world.pair_bounds(q, world.a, world.b)
    return 1000 * min(world.pair_distance(a, b, 0.1) for a in fingers for b in neighbors)


def choose(
    original: ColorPlanner, start: list[int], scene: dict, guard: Callable, board: dict | None, preflight: Callable,
) -> tuple[ColorPlanner, Any]:
    """Keep independent route caches and validate the full transfer for every viable roll."""
    cfg = original.cfg
    if not enabled(cfg):
        return original, preflight(original, cfg, start, scene, guard, board=board)

    from .wrist_clearance import check_roll_sweep

    trials = []
    accepted = []
    options = [{"roll_tick": cfg["roll_tick"], "hold_box": cfg["wrist"]["hold_box"]}, *cfg["grasp_profiles"]]
    for profile in options:
        guard()
        tick = profile["roll_tick"]
        row = {"roll_tick": tick, "reason": ""}
        trials.append(row)
        local = {**cfg, "roll_tick": tick, "wrist": {**cfg["wrist"], "hold_box": profile["hold_box"]}}
        arm = ColorPlanner(original.cal, original.limits, None, local, reserve_mm=original.reserve)
        try:
            width, spare = measure(arm, scene["stone"])
            row["width_mm"] = round(width, 2)
            if spare <= 0:
                raise ValueError("夹持宽度或纠偏余量不足")
            wrist_gap = check_roll_sweep(arm.cal, start[4], tick)
            guard()
            departure = preflight(arm, local, start, scene, guard, board=board)
            neighbor = _neighbor_gap(arm, scene["stone"])
            gap = min(arm.min_mm, wrist_gap, math.inf if neighbor is None else neighbor)
            if not math.isfinite(gap) or gap <= MOTION_LIMITS["margin_mm"]:
                raise ValueError("整段路径的净距不足")
            row["clearance_mm"] = math.floor(gap * 100) / 100
            row["reason"] = "预检通过"
            # Prefer space for one complete visual correction (8 mm). This
            # score never replaces the next preflight at the corrected point.
            if neighbor is not None:
                row["neighbor_mm"] = math.floor(neighbor * 100) / 100
            room = neighbor is None or neighbor > MOTION_LIMITS["margin_mm"] + 8
            rank = (room, min(spare, gap), -abs(tick - start[4]), -abs(tick - cfg["roll_tick"]))
            accepted.append((rank, arm, departure, row))
        except table_unfold.UnsafeStart:
            raise
        except ValueError as exc:
            row["reason"] = str(exc)
    guard()
    if not accepted:
        summary = "，".join(f"{t['roll_tick']} · {t['reason'].rstrip('。')}" for t in trials)
        raise ValueError(f"无可用 J5 抓取角度，{summary}")
    _, arm, departure, selected = max(accepted, key=lambda trial: trial[0])
    selected["reason"] = "已选用"
    arm.on_risk = original.on_risk
    arm.grasp_plan = {
        "roll_tick": arm.roll,
        "angle_deg": round(math.degrees((arm.roll - cfg["roll_tick"]) * arm.signs[4] * TICKS_TO_RAD), 2),
        "width_mm": selected["width_mm"],
        "clearance_mm": selected["clearance_mm"],
        "candidates": trials,
    }
    return arm, departure
