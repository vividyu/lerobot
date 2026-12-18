"""Validate the exact six-axis handover segment without replanning or sending commands."""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Sequence
from copy import copy
from functools import lru_cache
from numbers import Integral

from . import photo_planner as physics
from .bus_manager import TICKS_TO_RAD, qt, v1_joint_limits

_MARGIN = 0.005  # Same 5 mm clearance as Studio's photo/return planner.
_ROTATION = 0.75 * TICKS_TO_RAD  # Maximum vertex travel per tick of a rotating joint.
_RESOLUTION = 0.00005  # URDF joint conversion rounds to five decimal places.
_WORLD_LOCK = threading.Lock()  # CollisionWorld owns mutable MjData and a pose cache.


@lru_cache(maxsize=1)
def _world(key: str) -> physics.CollisionWorld:
    # Keep an independent calibration snapshot, even if the caller reuses a dict.
    cal = json.loads(key)
    for name in ("zero_ticks", "sign", "offset_deg"):
        if len(cal[name]) != 6 or not all(math.isfinite(v) for v in cal[name]):
            raise ValueError("标定数据异常")
    if any(v not in (-1, 1) for v in cal["sign"]):
        raise ValueError("关节方向异常")
    span = abs(cal.get("gripper_closed_ticks", 2833) - cal.get("gripper_open_ticks", 1195))
    if span <= 1 or not 0 < cal.get("jaw_max_travel_m", 0.032) <= 0.06:
        raise ValueError("夹爪标定异常")
    return physics.CollisionWorld(cal)


def _get_world(calibration: dict) -> physics.CollisionWorld:
    if physics.mj is None:
        raise ValueError("未安装碰撞检查组件，请先运行 python nexarm.py --setup-planner")
    try:
        return _world(json.dumps(calibration, sort_keys=True, allow_nan=False))
    except Exception as exc:
        raise ValueError("无法加载接管碰撞模型，请检查机械臂标定和模型文件") from exc


def warmup_takeover(calibration: dict) -> None:
    """Compile the collision model off the control path."""
    with _WORLD_LOCK:
        _get_world(calibration)


def _checked_pose(values: Sequence[int], bounds: Sequence, label: str) -> tuple[int, ...]:
    if not isinstance(values, Sequence) or len(values) != 6:
        raise ValueError(f"{label}需要六轴位置")
    for i, (value, (lo, hi)) in enumerate(zip(values, bounds, strict=True), 1):
        if not isinstance(value, Integral) or isinstance(value, bool):
            raise ValueError(f"{label} J{i} 位置必须是整数")
        lo, hi = max(1, lo), min(4094, hi)
        if not lo <= value <= hi:
            raise ValueError(f"{label} J{i} 超出关节限位（{value}，允许 {lo}–{hi}）")
    return tuple(map(int, values))


def _blocked(label: str, hit: tuple) -> ValueError:
    distance, a, b = hit
    if "table" in (a, b):
        hint = "请先让两臂远离桌面后重试"
    elif "link2" in (a, b) and ("link4" in (a, b) or "gripper_link" in (a, b)):
        hint = "请先把两臂移出折叠区，抬高 J3 后重试"
    else:
        hint = "请先调整两臂姿态，避开相互靠近的部件后重试"
    return ValueError(f"{label}未通过碰撞检查，{a} 与 {b} 模型净距 {distance * 1000:.2f} mm。{hint}")


def _tick_radius(a: float, b: float, mid: float) -> float:
    # The firmware rounds the magnitude of the offset from the initial pose.
    # Both the ideal segment and all its rounded commands lie in these bounds.
    if a == b:
        return 0.0
    if a < b:
        return max(mid - a, mid - math.floor(a + 0.5), math.floor(b + 0.5) - mid)
    return max(a - mid, math.ceil(a - 0.5) - mid, mid - math.ceil(b - 0.5))


def _other_pairs(world: physics.CollisionWorld) -> physics.CollisionWorld:
    # Exempt only the already folded pair. It can otherwise hide a simultaneous
    # collision of the gripper, even when the tabletop clearance is ample.
    view = copy(world)
    keep = [
        {world.names[i], world.names[j]} != {"link2", "link4"}
        for i, j in zip(world.a, world.b, strict=True)
    ]
    view.a, view.b = world.a[keep], world.b[keep]
    view.cache = {}
    return view


def _validate(world: physics.CollisionWorld, start: tuple, target: tuple) -> None:
    cal = world.cal
    jaw = cal.get("jaw_max_travel_m", 0.032) / abs(
        cal.get("gripper_closed_ticks", 2833) - cal.get("gripper_open_ticks", 1195)
    )
    weights = (_ROTATION,) * 5 + (jaw,)
    checks = 0

    def clearance(pose: tuple, scene: physics.CollisionWorld = world) -> tuple:
        nonlocal checks
        checks += 1
        if checks > 2048:
            raise ValueError("接管路径过于靠近障碍，无法确认净距，请缩小两臂姿态差后重试")
        hit = scene.clearance(pose)
        if not math.isfinite(hit[0]):
            raise ValueError("无法确认接管路径净距，请检查机械臂标定")
        return hit

    first = clearance(start)
    # Only a pure J3 lift can leave the folded link pair. Never add waypoints.
    lifting = (
        first[0] <= _MARGIN and {first[1], first[2]} == {"link2", "link4"}
        and start[:2] == target[:2] and start[3:] == target[3:] and target[2] > start[2]
    )
    if first[0] <= _MARGIN and not lifting:
        raise _blocked("从臂起姿", first)
    last = clearance(target)
    if last[0] <= _MARGIN:
        raise _blocked("接管目标", last)
    multiple_axes = sum(x != y for x, y in zip(start, target, strict=True)) > 1

    # Smooth timing changes progress only. Bound displacement of every mesh
    # from the midpoint of this interval, including the sliding jaws.
    def segment(a: tuple, b: tuple, scene: physics.CollisionWorld = world) -> None:
        mid = tuple((x + y) / 2 for x, y in zip(a, b, strict=True))
        hit = clearance(mid, scene)
        if hit[0] <= _MARGIN:
            raise _blocked("接管途中", hit)
        # Single-axis rounding always stays on the full continuous path.
        sweep = sum(abs(x - m) * k for x, m, k in zip(a, mid, weights, strict=True))
        radius = sweep
        if multiple_axes:
            radius = sum(_tick_radius(x, y, m) * k for x, y, m, k in zip(a, b, mid, weights, strict=True))
        if hit[0] > _MARGIN + radius + _RESOLUTION:
            return
        if sweep <= _RESOLUTION:
            raise _blocked("接管途中", hit)
        segment(a, mid, scene)
        segment(mid, b, scene)

    if lifting:
        others = _other_pairs(world)
        other_hit = clearance(start, others)
        if other_hit[0] <= _MARGIN:
            raise _blocked("从臂起姿", other_hit)
        previous = first[0]
        for j3 in range(start[2] + 1, target[2] + 1):
            pose = (*start[:2], j3, *start[3:])
            hit = clearance(pose)
            if hit[0] < previous or (hit[0] <= _MARGIN and {hit[1], hit[2]} != {"link2", "link4"}):
                raise _blocked("折叠区脱离途中", hit)
            if hit[0] > _MARGIN:
                segment(start, pose, others)
                start = pose
                break
            previous = hit[0]
    if start != target:
        segment(start, target)


def validate_takeover_path(
    start: Sequence[int], target: Sequence[int], calibration: dict, *, limits: Sequence | None = None,
) -> None:
    """Reject invalid joint values and unsafe direct paths. Never move or change either pose."""
    try:
        if limits is None:
            limits = v1_joint_limits(qt.load_sorting_config())
        if not isinstance(limits, Sequence) or len(limits) != 6 or any(
            not isinstance(pair, Sequence) or len(pair) != 2
            or not all(isinstance(v, Integral) and not isinstance(v, bool) for v in pair) for pair in limits
        ):
            raise ValueError
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError("接管关节限位配置异常，请检查六轴限位") from exc
    # Every interpolated joint remains between the two endpoints.
    a = _checked_pose(start, limits, "从臂起姿")
    b = _checked_pose(target, limits, "接管目标")
    with _WORLD_LOCK:
        try:
            _validate(_get_world(calibration), a, b)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("接管碰撞检查失败，请检查机械臂标定和模型文件") from exc
