"""Rank R1 permutations from a single exposure. Never authorise or cache a movement."""

from __future__ import annotations

import math
from copy import copy
from functools import cache
from itertools import permutations

import numpy as np

from . import fixed_vision, grasp_angles
from .photo_pose import MOTION_LIMITS
from .table_geometry import DROP_RADIUS_MM, scene_geometry


def _approaches(planner, cfg: dict, stone: dict) -> list[tuple]:
    """Estimate opening and approach axes once, outside the permutation loop."""
    arm = copy(planner)
    options = [cfg["roll_tick"]]
    if grasp_angles.enabled(cfg):
        options.extend(p["roll_tick"] for p in cfg.get("grasp_profiles") or [])
    result = []
    for roll in options:
        arm.roll = roll
        arm.cfg = {**cfg, "roll_tick": roll}
        try:
            offsets = grasp_angles.point_candidates(arm, stone) if cfg.get("adaptive_pick") else [[0.0, 0.0]]
        except ValueError:
            continue
        for offset in offsets:
            try:
                _, spare = grasp_angles.measure(arm, stone, offset=offset)
                if not math.isfinite(spare) or spare <= 0:
                    continue
                xy = np.asarray(stone["xy"]) + offset
                x0, y0, x1, y1 = cfg["table"]["pick_bounds"]
                if not (x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1):
                    continue
                q = arm._ik(np.array([*xy, cfg["pick_z"]]), math.pi / 2, roll, cfg["open_tick"], 0)
                axis = grasp_angles.closing_axis(arm, q)
                result.append((roll, offset, spare, xy, axis))
            except ValueError:
                continue
    return result


def _gap(other: dict, xy: np.ndarray, axis: np.ndarray, opening: float) -> float:
    """2-D room to the jaw centreline sweep. Not a mesh or path clearance."""
    direction = np.array([axis, [-axis[1], axis[0]]])
    if other.get("outline_mm") and not other.get("unverified"):
        # Use both support intervals of the actual contour. An elongated stone
        # beside a finger need not occupy its enclosing circle in that direction.
        points = (np.asarray(other["outline_mm"]) - xy) @ direction.T
        lo, hi = points.min(axis=0), points.max(axis=0)
        return math.hypot(max(0, lo[0] - opening, -opening - hi[0]), max(0, lo[1], -hi[1]))
    x, y = direction @ (np.asarray(other["xy"]) - xy)
    return math.hypot(max(0, abs(x) - opening), y) - other["outer_radius_mm"]


def _room(stone, others, approaches, planner, cfg):
    """Estimate the most forgiving angle and offset with the current neighbours."""
    for other in others:
        if math.dist(stone["xy"], other["xy"]) < DROP_RADIUS_MM + other[
            "radius_mm"
        ] and not grasp_angles.can_check_close_pair(cfg, stone, other):
            raise ValueError("邻石间距不足")
    if planner is None:
        # No arm calibration was supplied. Do not guess a travel or a J5 angle.
        gap = min(
            (
                math.dist(stone["xy"], o["xy"]) - stone["outer_radius_mm"] - o["outer_radius_mm"]
                for o in others
            ),
            default=None,
        )
        if gap is not None and not math.isfinite(gap):
            raise ValueError("邻石间距无效")
        return {"rolls": [], "offset_mm": [0.0, 0.0], "gap_mm": gap, "spare_mm": None, "room_mm": gap}

    opening = planner.cal["jaw_max_travel_m"] * 1000
    budget = MOTION_LIMITS["margin_mm"] + 2 * cfg["table"]["uncertainty_mm"]
    accepted = []
    for roll, offset, spare, xy, axis in approaches:
        gap = min((_gap(other, xy, axis, opening) for other in others), default=math.inf)
        if gap > budget:
            accepted.append((roll, offset, spare, gap))
    if not accepted:
        raise ValueError("当前抓点或 J5 方向余量不足")
    _, offset, spare, gap = max(accepted, key=lambda a: (min(a[2], a[3] - budget), -math.hypot(*a[1])))
    return {
        "rolls": sorted({int(a[0]) for a in accepted}),
        "offset_mm": list(map(float, offset)),
        "spare_mm": round(float(spare), 2),
        "gap_mm": None if math.isinf(gap) else round(gap, 2),
        "room_mm": round(float(min(spare, gap - budget)), 2),
    }


def plan_order(
    pending: list[dict],
    scene: dict,
    cfg: dict,
    *,
    start_xy=None,
    planner=None,
) -> dict:
    """Re-evaluate the neighbours after each hypothetical success in every possible R1 order.

    The caller takes only the first number and observes again. A blocked item
    stays in the order for the existing deferral policy and never disappears
    from the simulated pick area.
    """
    table = cfg.get("table") or {}
    numbers = sorted(item["number"] for item in pending)
    if not numbers or table.get("board_model") != "u_r1":
        return {"order": numbers, "reason": "按编号复核", "alternatives": []}
    # color_task also uses SortRound's Unavailable exception. Fetch the route
    # lazily and share its actual withdrawal waypoint rather than copying it.
    from .color_task import route

    if start_xy is not None and (len(start_xy) != 2 or not math.isfinite(math.hypot(*start_xy))):
        raise ValueError("无法核实分拣起点坐标。")
    destinations = {s["id"]: s for s in table["destinations"]}
    if (
        len(numbers) > 3
        or len(numbers) != len(set(numbers))
        or any(destinations.get(item["number"], {}).get("color") != item["color"] for item in pending)
    ):
        raise ValueError("待抓颜色和编号与 R1 标定不一致。")
    stones = [item for item in scene["items"] if item["kind"] == "stone"]

    @cache
    def angles(index):
        return _approaches(planner, cfg, stones[index]) if planner is not None else None

    @cache
    def assess(number, removed):
        slot = destinations[number]
        local = {**table, "fixed_drop": {"xy": slot["xy"]}}
        reason = fixed_vision.target_issue(local, scene.get("slots", []))
        if not reason:
            reason = "未见可核实的对应玉石"
            choices = []
            for index, stone in enumerate(stones):
                if index in removed or stone["color"] != slot["color"] or stone.get("unverified"):
                    continue
                others = [s for j, s in enumerate(stones) if j != index and j not in removed]
                try:
                    observed = {
                        "stone": stone,
                        "destination": {"kind": "fixed", "xy": slot["xy"]},
                        "items": [stone, *others],
                        "occupied_slots": scene.get("occupied_slots", []),
                    }
                    scene_geometry(local, observed, use_outlines=bool(cfg.get("adaptive_pick")))
                    room = _room(stone, others, angles(index), planner, cfg)
                except ValueError as exc:
                    reason = str(exc)
                    continue
                xy = [v + d for v, d in zip(stone["xy"], room["offset_mm"], strict=True)]
                choices.append(
                    (
                        index,
                        {
                            "number": number,
                            "feasible": True,
                            "reason": "待重新识别和预检",
                            "xy": xy,
                            **room,
                        },
                    )
                )
            if choices:
                return max(choices, key=lambda c: _space(c[1]))
        return None, {"number": number, "feasible": False, "reason": reason, "gap_mm": None, "rolls": []}

    def evaluate(order):
        steps = []
        removed = frozenset()
        distance, position = 0.0, start_xy
        for pos, number in enumerate(order):
            index, step = assess(number, removed)
            unlocked = []
            if index is not None:
                xy = step["xy"]
                if position is not None:
                    distance += math.dist(position, xy)
                drop = destinations[number]["xy"]
                position = route(cfg, xy, drop)["移出落点"][0][:2]
                distance += math.dist(xy, drop) + math.dist(drop, position)
                after = removed | {index}
                unlocked = [
                    n
                    for n in order[pos + 1 :]
                    if assess(n, removed)[0] is None and assess(n, after)[0] is not None
                ]
                removed = after
            steps.append({**step, "unlocked": unlocked})
        return {
            "order": list(order),
            "feasible_count": len(removed),
            "distance_mm": round(distance, 1),
            "steps": steps,
        }

    alternatives = sorted((evaluate(order) for order in permutations(numbers)), key=_rank)
    best = alternatives[0]
    first = best["steps"][0]
    if not first["feasible"]:
        why = f"当前无明确可抓项，逐项复核。{first['reason']}"
    else:
        freed = "、".join(map(str, first["unlocked"]))
        benefit = f"可为 {freed} 号腾出空间" if freed else f"预计可抓 {best['feasible_count']} 块"
        why = f"先复核 {first['number']} 号，{benefit}，平面行程约 {best['distance_mm']:.0f} mm"
    return {**best, "reason": why, "alternatives": alternatives}


def _space(step):
    # Beyond one complete 8 mm correction, prefer shorter travel over extra space.
    return 8.0 if step.get("room_mm") is None else min(8.0, step["room_mm"])


def _rank(plan):
    steps = plan["steps"]
    return (
        -plan["feasible_count"],
        tuple(not s["feasible"] for s in steps),
        -min((_space(s) for s in steps if s["feasible"]), default=0.0),
        tuple(-len(s["unlocked"]) for s in steps),
        -sum(len(s["rolls"]) for s in steps),
        -math.fsum(_space(s) for s in steps if s["feasible"]),
        plan["distance_mm"],
        plan["order"],
    )
