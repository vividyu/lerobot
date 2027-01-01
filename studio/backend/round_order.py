"""Rank R1 permutations from a single exposure. Never authorise or cache a movement."""

from __future__ import annotations

import math
from copy import copy
from functools import cache
from itertools import permutations

import cv2
import numpy as np

from . import fixed_vision, grasp_angles, photo_planner, r1_tray, sort_policy
from .board_model import is_printed
from .photo_pose import MOTION_LIMITS
from .table_geometry import DROP_RADIUS_MM, obstacle_clear, scene_geometry
from .wrist_clearance import check_roll_sweep

# Lower jaw sections of the supplied NexArm STL (up to 27 mm above the
# nominal board). J6 travel specifies the inner pad, not the outside edge.
_FINGER_WALL_MM = 12.0
_FINGER_HALF_WIDTH_MM = 13.5


def _rolls(planner, cfg: dict, start_roll: int | None) -> dict:
    """Every reachable roll must belong to the same continuous J5 interval."""
    options = [cfg["roll_tick"]]
    if grasp_angles.enabled(cfg):
        options.extend(p["roll_tick"] for p in cfg.get("grasp_profiles") or [])
    if planner is None or photo_planner.mj is None:
        # The offline 2-D screen remains available without the optional engine.
        return dict.fromkeys(options)
    origin = cfg["table"]["start_ticks"][4] if start_roll is None else start_roll
    reachable = {}
    for roll in options:
        try:
            reachable[roll] = check_roll_sweep(planner.cal, origin, roll)
        except ValueError:
            continue
    return reachable


def _approaches(planner, cfg: dict, stone: dict, rolls: dict) -> list[tuple]:
    """Estimate opening and approach axes once, outside the permutation loop."""
    relaxed = sort_policy.collision_only(cfg)
    arm = copy(planner)
    result = []
    for roll, shell in rolls.items():
        arm.roll = roll
        arm.cfg = {**cfg, "roll_tick": roll}
        try:
            offsets = grasp_angles.point_candidates(arm, stone) if cfg.get("adaptive_pick") else [[0.0, 0.0]]
        except ValueError:
            if not relaxed:
                continue
            offsets = [[0.0, 0.0]]
        for offset in offsets:
            try:
                xy = np.asarray(stone["xy"]) + offset
                q = arm._ik(np.array([*xy, cfg["pick_z"]]), math.pi / 2, roll, cfg["open_tick"], 0)
                axis = grasp_angles.closing_axis(arm, q)
                if grasp_angles.enabled(cfg):
                    _, spare = grasp_angles.measure(arm, stone, offset=offset)
                else:
                    # Fixed J5 does not run the alternate-angle selection.
                    # The two actual wrist centres are checked before closure.
                    extent = max(abs(grasp_angles._outline(stone) @ axis))
                    spare = arm.cal["jaw_max_travel_m"] * 1000 - extent - cfg["table"]["uncertainty_mm"]
                if math.isfinite(spare) and (spare > 0 or relaxed):
                    # Check the rounded encoder solution, not an unattainable
                    # infinitesimal displacement between two servo ticks.
                    result.append((roll, offset, max(0.0, spare), arm.tcp(q)[:2], axis, shell))
            except ValueError:
                if relaxed and offset == [0.0, 0.0]:
                    try:
                        q = arm._ik(np.array([*stone["xy"], cfg["pick_z"]]), math.pi / 2, roll, cfg["open_tick"], 0)
                        axis = grasp_angles.closing_axis(arm, q)
                        result.append((roll, [0.0, 0.0], 0.0, arm.tcp(q)[:2], axis, shell))
                    except ValueError:
                        continue
                continue
    return result


def _gap(other: dict, xy: np.ndarray, axis: np.ndarray, opening: float) -> float:
    """Signed gap to both pads swept from full opening to closure, in mm."""
    direction = np.array([axis, [-axis[1], axis[0]]])
    length, width = opening + _FINGER_WALL_MM, _FINGER_HALF_WIDTH_MM
    if other.get("outline_mm") and not other.get("unverified"):
        # The convex Minkowski difference preserves diagonal corner clearance.
        # Axis-aligned intervals alone falsely reject tilted neighbours.
        points = (np.asarray(other["outline_mm"]) - xy) @ direction.T
        corners = np.array([[length, width], [length, -width], [-length, width], [-length, -width]])
        difference = cv2.convexHull(np.float32((points[:, None] - corners).reshape(-1, 2)))
        return -cv2.pointPolygonTest(difference, (0, 0), True)
    x, y = np.abs(direction @ (np.asarray(other["xy"]) - xy)) - [length, width]
    return math.hypot(max(0, x), max(0, y)) + min(0, max(x, y)) - other["outer_radius_mm"]


def _contact_gap(shape, xy, axis, opening, uncertainty):
    """Use the same expanded obstacles and eccentric load as the 3-D planner."""
    carried, _, extras = shape
    gap = math.inf
    for x, y, radius, _, *outline in extras:
        if outline:
            other = {"outline_mm": outline[0]}
            distance = -cv2.pointPolygonTest(np.float32(outline[0]), tuple(xy), True)
        else:
            other = {"xy": [x, y], "outer_radius_mm": radius + uncertainty}
            distance = math.dist(xy, [x, y]) - radius - uncertainty
        # The neighbour is already expanded. Reserve the independent tool /
        # carried-stone allowance once more on this side of the gap.
        gap = min(gap, _gap(other, xy, axis, opening) - uncertainty, distance - carried - uncertainty)
    return gap


def _room(observed, approaches, planner, cfg):
    """Estimate the most forgiving angle and offset with the current neighbours."""
    relaxed = sort_policy.collision_only(cfg)
    stone, others = observed["stone"], observed["items"][1:]
    table = cfg["table"]
    drop_r = (
        max(spec.outer_radius_mm for spec in r1_tray.resolve_trays(table, require_confirmed=False))
        if r1_tray.enabled(table)
        else DROP_RADIUS_MM
    )
    if not relaxed:
        for other in others:
            if other.get("unverified") or other.get("obstacle"):
                if not obstacle_clear(table, other, stone["xy"], drop_r):
                    raise ValueError("障碍物与抓取点间距不足")
                continue
            if math.dist(stone["xy"], other["xy"]) < drop_r + other[
                "radius_mm"
            ] and not grasp_angles.can_check_close_pair(cfg, stone, other):
                raise ValueError("邻石间距不足")
    if planner is None:
        # No arm calibration was supplied. Do not guess a travel or a J5 angle.
        carried, _, extras = scene_geometry(table, observed, use_outlines=True, relaxed=relaxed)
        gap = min(
            (
                (
                    -cv2.pointPolygonTest(np.float32(poly[0]), tuple(stone["xy"]), True)
                    if poly else math.dist(stone["xy"], (x, y)) - radius - table["uncertainty_mm"]
                ) - carried
                for x, y, radius, _, *poly in extras
            ),
            default=None,
        )
        if gap is not None and not math.isfinite(gap):
            raise ValueError("邻石间距无效")
        return {"rolls": [], "offset_mm": [0.0, 0.0], "gap_mm": gap, "spare_mm": None, "room_mm": gap}

    opening = planner.cal["jaw_max_travel_m"] * 1000
    margin = MOTION_LIMITS["margin_mm"]
    uncertainty = table["uncertainty_mm"]
    accepted = []
    shapes = {}
    reason = "当前抓点或 J5 方向余量不足"
    for roll, offset, spare, xy, axis, shell in approaches:
        key = tuple(offset)
        if key not in shapes:
            private = grasp_angles.planned_scene(observed, {"offset_mm": offset}) if any(offset) else observed
            try:
                shapes[key] = scene_geometry(table, private, use_outlines=True, relaxed=relaxed)
            except ValueError as exc:
                reason = str(exc)
                shapes[key] = None
        if shapes[key] is None:
            continue
        gap = _contact_gap(shapes[key], xy, axis, opening, uncertainty)
        if gap > margin or relaxed:
            accepted.append((roll, offset, spare, gap, shell))
    if not accepted:
        raise ValueError(reason)
    _, offset, spare, gap, shell = max(
        accepted, key=lambda a: (min(a[2], a[3] - margin), -math.hypot(*a[1]), a[3])
    )
    return {
        "rolls": sorted({int(a[0]) for a in accepted}),
        "offset_mm": list(map(float, offset)),
        "spare_mm": round(float(spare), 2),
        "gap_mm": None if math.isinf(gap) else round(gap, 2),
        "j5_clearance_mm": None if shell is None else round(shell, 2),
        "room_mm": round(float(min(spare, gap - margin)), 2),
    }


def plan_order(
    pending: list[dict],
    scene: dict,
    cfg: dict,
    *,
    start_xy=None,
    start_roll: int | None = None,
    planner=None,
) -> dict:
    """Re-evaluate the neighbours after each hypothetical success in every possible R1 order.

    The caller takes only the first number and observes again. A blocked item
    stays in the order for the existing deferral policy and never disappears
    from the simulated pick area.
    """
    table = cfg.get("table") or {}
    numbers = sorted(item["number"] for item in pending)
    if not numbers or not is_printed(table):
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
        raise ValueError("待抓颜色和编号与 R1/R2 标定不一致。")
    stones = [item for item in scene["items"] if item["kind"] == "stone"]
    rolls = _rolls(planner, cfg, start_roll)

    @cache
    def angles(index):
        return _approaches(planner, cfg, stones[index], rolls) if planner is not None else None

    @cache
    def assess(number, removed):
        slot = destinations[number]
        local = {**table, "fixed_drop": {"xy": slot["xy"]}}
        reason = "" if sort_policy.collision_only(cfg) else fixed_vision.target_issue(local, scene.get("slots", []))
        if not reason:
            reason = "未见可核实的对应玉石"
            choices = []
            for index, stone in enumerate(stones):
                if (
                    index in removed or stone["color"] != slot["color"]
                    or stone.get("unverified") or stone.get("obstacle")
                ):
                    continue
                others = [s for j, s in enumerate(stones) if j != index and j not in removed]
                try:
                    observed = {
                        "stone": stone,
                        "destination": {"kind": "fixed", "xy": slot["xy"]},
                        "items": [stone, *others],
                        "occupied_slots": scene.get("occupied_slots", []),
                    }
                    room = _room(observed, angles(index), planner, {**cfg, "table": local})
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
                            "stone_xy": list(stone["xy"]),
                            **room,
                        },
                    )
                )
            if choices:
                return choices
        return [(None, {"number": number, "feasible": False, "reason": reason, "gap_mm": None, "rolls": []})]

    def available(number, removed):
        return any(index is not None for index, _ in assess(number, removed))

    def evaluate(order, steps=(), removed=frozenset(), distance=0.0, position=start_xy):
        # Compare the entire remaining round for each possible same-colour
        # choice. Picking the easiest one can strand another colour indefinitely.
        if len(steps) == len(order):
            return {
                "order": list(order),
                "feasible_count": len(removed),
                "distance_mm": round(distance, 1),
                "steps": list(steps),
            }
        number = order[len(steps)]
        branches = []
        for index, step in assess(number, removed):
            after, endpoint, travel = removed, position, distance
            unlocked = []
            if index is not None:
                xy = step["xy"]
                if position is not None:
                    travel += math.dist(position, xy)
                drop = destinations[number]["xy"]
                plan_stages = route(cfg, xy, drop)
                endpoint = plan_stages.get("移出落点", plan_stages["垂直撤离"])[0][:2]
                travel += math.dist(xy, drop) + math.dist(drop, endpoint)
                after = removed | {index}
                unlocked = [
                    n
                    for n in order[len(steps) + 1 :]
                    if not available(n, removed) and available(n, after)
                ]
            branches.append(evaluate(order, (*steps, {**step, "unlocked": unlocked}), after, travel, endpoint))
        return min(branches, key=_rank)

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
    # A narrow jaw opening can cap room_mm for every permutation. Track
    # clearance for lateral wrist corrections separately: do not let a short
    # transfer win when another sequence clears a nearby obstacle first.
    correction = [
        min(8.0, step["gap_mm"] - MOTION_LIMITS["margin_mm"])
        for step in steps
        if step["feasible"] and step["rolls"] and step["gap_mm"] is not None
    ]
    return (
        -plan["feasible_count"],
        tuple(not s["feasible"] for s in steps),
        tuple(-len(s["unlocked"]) for s in steps),
        -min(correction, default=8.0),
        -min((_space(s) for s in steps if s["feasible"]), default=0.0),
        -sum(len(s["rolls"]) for s in steps),
        -math.fsum(_space(s) for s in steps if s["feasible"]),
        plan["distance_mm"],
        plan["order"],
    )
