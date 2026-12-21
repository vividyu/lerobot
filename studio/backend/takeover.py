"""Validate the exact six-axis handover segment without replanning or sending commands."""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Sequence
from copy import copy
from fractions import Fraction
from functools import lru_cache
from numbers import Integral

import numpy as np

from . import photo_planner as physics
from .bus_manager import TICKS_TO_RAD, qt, v1_joint_limits

_MARGIN = 0.005  # Same 5 mm clearance as Studio's photo/return planner.
_ROTATION = 0.75 * TICKS_TO_RAD  # Maximum vertex travel per tick of a rotating joint.
_RESOLUTION = 0.00005  # URDF joint conversion rounds to five decimal places.
_START_DRIFT = (5, 5, 5, 5, 5, 12)  # Controller::checkStart, in encoder ticks.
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


_FOLD_PAIRS = (
    frozenset(("link2", "link4")),
    frozenset(("link2", "gripper_link")),
    frozenset(("link1", "gripper_link")),
)


class _Blocked(ValueError):
    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage


def _blocked(label: str, hit: tuple) -> _Blocked:
    distance, a, b = hit
    stage = {"从臂起姿": "start", "接管目标": "target"}.get(label, "path")
    arm = {"start": "从臂", "target": "主臂", "path": "主臂"}[stage]
    if "table" in (a, b):
        hint = f"请调整{arm}，让从臂路径远离桌面"
    elif frozenset((a, b)) in _FOLD_PAIRS:
        hint = f"请调整{arm}，抬高 J3 并检查腕角 J4"
    else:
        hint = f"请调整{arm}，避开相互靠近的部件"
    if stage == "target":
        hint += "。单独调整从臂不会改变主臂目标"
    return _Blocked(stage, f"{label}未通过碰撞检查，{a} 与 {b} 模型净距 {distance * 1000:.2f} mm。{hint}")


def _view(world: physics.CollisionWorld, ids: list[int]) -> physics.CollisionWorld:
    """Reuse the compiled model under _WORLD_LOCK, never share caches between pair sets."""
    if not ids:
        raise ValueError("接管碰撞模型缺少连杆")
    view = copy(world)
    view.a, view.b = world.a[ids], world.b[ids]
    view.cache = {}
    return view


def _fold_views(world: physics.CollisionWorld, start: tuple) -> tuple[list, physics.CollisionWorld]:
    """Each originally tight pair must open independently. All other pairs retain 5 mm."""
    groups: dict[frozenset[str], list[int]] = {pair: [] for pair in _FOLD_PAIRS}
    full_margin = []
    for index, (i, j) in enumerate(zip(world.a, world.b, strict=True)):
        pair = frozenset((world.names[i], world.names[j]))
        groups.get(pair, full_margin).append(index)
    opening = []
    for ids in groups.values():
        scene = _view(world, ids)
        hit = scene.clearance(start)
        if not math.isfinite(hit[0]) or hit[0] <= _RESOLUTION:
            raise _blocked("从臂起姿", hit)
        if hit[0] <= _MARGIN:
            opening.append((scene, hit[0]))
        else:
            full_margin.extend(ids)
    return opening, _view(world, full_margin)


def _rounding_events(start: tuple, target: tuple):
    """Enumerate every distinct rounded pose on the ESP32's common smoothstep.

    Merge half-tick crossings by exact rational progress. This covers even
    poses skipped by a fast ramp, including simultaneous changes and ties
    rounded away from the origin. No synthetic waypoint is ever sent.
    """
    delta = [y - x for x, y in zip(start, target, strict=True)]
    streams = [range(1, 2 * abs(d), 2) for d in delta]
    events = sorted({Fraction(k, 2 * abs(d)) for d, stream in zip(delta, streams, strict=True) for k in stream})
    for fraction in events:
        n, scale = fraction.numerator, fraction.denominator
        q = tuple(
            x + (1 if d >= 0 else -1) * ((2 * abs(d) * n + scale) // (2 * scale))
            for x, d in zip(start, delta, strict=True)
        )
        yield tuple(x + d * float(fraction) for x, d in zip(start, delta, strict=True)), q
    yield target, target


def _tick_radius(a: float, b: float, mid: float) -> float:
    # The firmware rounds the magnitude of the offset from the initial pose.
    # Both the ideal segment and all its rounded commands lie in these bounds.
    if a == b:
        return 0.0
    if a < b:
        return max(mid - a, mid - math.floor(a + 0.5), math.floor(b + 0.5) - mid)
    return max(a - mid, math.ceil(a - 0.5) - mid, mid - math.ceil(b - 0.5))


def _check_start_drift(world: physics.CollisionWorld, start: tuple, jaw: float) -> None:
    """Exclude contact throughout the feedback box accepted by ESP32 before its ramp.

    For each pair only joints below the common ancestor affect relative distance.
    Apply rotations from root to tip: proximal rotations move the next pivot and
    its geometry together, so each lever arm can be bounded at the box center.
    """
    model = world.model
    if world.keys[:5] != [f"joint{i}" for i in range(1, 6)] or set(world.keys[5:]) != {
        "left_jaw_joint", "right_jaw_joint",
    }:
        raise ValueError("接管模型关节不匹配")
    moves = np.zeros((model.ngeom, model.njnt), dtype=bool)
    for i, body in enumerate(model.geom_bodyid):
        while body:
            moves[i] |= model.jnt_bodyid == body
            body = model.body_parentid[body]
    relative = moves[world.a] ^ moves[world.b]
    pending = [(np.asarray(start, dtype=float), np.asarray(_START_DRIFT, dtype=float))]
    for _ in range(128):
        if not pending:
            return
        center, half = pending.pop()
        bounds = world.pair_bounds(center, world.a, world.b)
        data = world.data
        lengths = np.linalg.norm(data.geom_xpos[:, None] - data.xanchor[None, :5], axis=2)
        travel = (lengths + model.geom_rbound[:, None]) * TICKS_TO_RAD
        cost = np.column_stack((travel, np.full((model.ngeom, 2), jaw))) * moves
        per_joint = (cost[world.a] + cost[world.b]) * relative
        radii = np.column_stack((per_joint[:, :5], per_joint[:, 5:].sum(axis=1))) * half
        required = radii.sum(axis=1) + _RESOLUTION
        if not np.isfinite(bounds).all() or not np.isfinite(required).all():
            raise ValueError("起姿漂移范围无法计算")
        for k in np.flatnonzero(bounds <= required):
            i, j = int(world.a[k]), int(world.b[k])
            gap = world.pair_distance(i, j, float(required[k] + _RESOLUTION))
            if gap > required[k]:
                continue
            if gap <= _RESOLUTION or radii[k].sum() <= _RESOLUTION:
                raise _Blocked("start", f"从臂起姿余量不足，考虑读数偏移后 {world.names[j]} 与 "
                               f"{world.names[i]} 可能接触，请先展开从臂")
            axis = int(radii[k].argmax())
            half = half.copy()
            half[axis] *= 0.5
            step = np.zeros(6)
            step[axis] = half[axis]
            pending.extend(((center - step, half), (center + step, half)))
            break
    raise _Blocked("start", "无法确认从臂起姿在读数偏移范围内的净距，请先展开从臂")


def _validate(world: physics.CollisionWorld, start: tuple, target: tuple, first: tuple, last: tuple) -> bool:
    lifting = first[0] <= _MARGIN
    if lifting and (first[0] <= _RESOLUTION or frozenset(first[1:]) not in _FOLD_PAIRS or target[2] <= start[2]):
        raise _blocked("从臂起姿", first)
    if last[0] <= _MARGIN:
        raise _blocked("接管目标", last)

    cal = world.cal
    jaw = cal.get("jaw_max_travel_m", 0.032) / abs(
        cal.get("gripper_closed_ticks", 2833) - cal.get("gripper_open_ticks", 1195)
    )
    weights = (_ROTATION,) * 5 + (jaw,)
    if first[0] <= sum(x * y for x, y in zip(_START_DRIFT, weights, strict=True)) + _RESOLUTION:
        _check_start_drift(world, start, jaw)
    multiple_axes = sum(x != y for x, y in zip(start, target, strict=True)) > 1
    checks = 0

    def clearance(pose: tuple, scene: physics.CollisionWorld) -> tuple:
        nonlocal checks
        checks += 1
        if checks > 2048:
            raise _Blocked("path", "接管路径过于靠近障碍，无法确认净距，请缩小两臂姿态差后重试")
        return _checked_hit(scene, pose)

    def certify_box(lo: tuple, hi: tuple, scene: physics.CollisionWorld, margin: float) -> None:
        """Bound near-threshold rounding cells, including asynchronous joint rounding."""
        mid = tuple((x + y) / 2 for x, y in zip(lo, hi, strict=True))
        hit = clearance(mid, scene)
        radii = [(m - x) * k for x, m, k in zip(lo, mid, weights, strict=True)]
        if hit[0] > margin + sum(radii) + _RESOLUTION:
            return
        if hit[0] <= margin:
            raise _blocked("接管途中", hit)
        if sum(radii) <= _RESOLUTION:
            raise _Blocked("path", "接管途中净距接近限值，无法验证取整后的路径，请稍微展开主臂")
        i = radii.index(max(radii))
        certify_box(lo, (*hi[:i], mid[i], *hi[i + 1:]), scene, margin)
        certify_box((*lo[:i], mid[i], *lo[i + 1:]), hi, scene, margin)

    def segment(a: tuple, b: tuple, scene: physics.CollisionWorld, margin: float = _MARGIN) -> None:
        # Certify the entire interval, not just the samples used for progress.
        if a == b:
            return
        mid = tuple((x + y) / 2 for x, y in zip(a, b, strict=True))
        hit = clearance(mid, scene)
        if hit[0] <= margin:
            raise _blocked("接管途中", hit)
        sweep = sum(abs(x - m) * k for x, m, k in zip(a, mid, weights, strict=True))
        radius = sweep
        if multiple_axes:
            radius = sum(_tick_radius(x, y, m) * k for x, y, m, k in zip(a, b, mid, weights, strict=True))
        if hit[0] > margin + radius + _RESOLUTION:
            return
        if sweep <= _RESOLUTION:
            # Splitting time again cannot shrink half-tick quantization.
            # Certify the swept box of the ideal and rounded endpoints instead.
            lo, hi = [], []
            for x, y in zip(a, b, strict=True):
                rounding = math.floor if x < y else math.ceil
                offset = 0.5 if x < y else -0.5
                values = (x, y, rounding(x + offset), rounding(y + offset))
                lo.append(min(values))
                hi.append(max(values))
            certify_box(tuple(lo), tuple(hi), scene, margin)
            return
        segment(a, mid, scene, margin)
        segment(mid, b, scene, margin)

    if not lifting:
        segment(start, target, world)
        return False

    opening, others = _fold_views(world, start)
    other_hit = clearance(start, others)
    if not opening or other_hit[0] <= _MARGIN:
        raise _blocked("从臂起姿", other_hit)
    segment(start, target, others)

    # The firmware only accepts one direct segment. Permit a tight *positive*
    # gap solely on departure, with no closing step on any affected pair.
    # Require the full margin again along the entire remaining path.
    for scene, initial in opening:
        prev_ideal = prev_ticks = initial
        for ideal, ticks in _rounding_events(start, target):
            smooth = clearance(ideal, scene)
            command = clearance(ticks, scene)
            # Compare against a running maximum so numerical noise cannot
            # accumulate into a slow closing motion.
            if smooth[0] + _RESOLUTION < prev_ideal or command[0] + _RESOLUTION < prev_ticks:
                raise _blocked("折叠区脱离途中", smooth if smooth[0] + _RESOLUTION < prev_ideal else command)
            if min(smooth[0], command[0]) > _MARGIN:
                segment(start, ideal, scene, 0.0)
                segment(ideal, target, scene)
                break
            prev_ideal, prev_ticks = max(prev_ideal, smooth[0]), max(prev_ticks, command[0])
    return True


def _checked_hit(scene: physics.CollisionWorld, pose: tuple) -> tuple:
    hit = scene.clearance(pose)
    if not math.isfinite(hit[0]):
        raise ValueError("无法确认接管路径净距，请检查机械臂标定")
    return hit


def inspect_takeover_path(
    start: Sequence[int], target: Sequence[int], calibration: dict, *, limits: Sequence | None = None,
) -> dict:
    """Return a diagnostic for this pair only. The caller must resample before approval."""
    report = dict(ok=False, stage="limits", message="", start_mm=None, target_mm=None, unfolding=False)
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
    try:
        a = _checked_pose(start, limits, "从臂起姿")
        b = _checked_pose(target, limits, "接管目标")
    except ValueError as exc:
        return {**report, "message": str(exc)}
    with _WORLD_LOCK:
        try:
            world = _get_world(calibration)
            first, last = _checked_hit(world, a), _checked_hit(world, b)
            report.update(start_mm=round(first[0] * 1000, 3), target_mm=round(last[0] * 1000, 3))
            unfolding = _validate(world, a, b, first, last)
            report.update(
                ok=True, stage="ready", unfolding=unfolding,
                message="路径已验证，可渐进展开" if unfolding else "起姿、主臂目标和接管路径均通过检查",
            )
        except _Blocked as exc:
            report.update(stage=exc.stage, message=str(exc))
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("接管碰撞检查失败，请检查机械臂标定和模型文件") from exc
    return report


def validate_takeover_path(
    start: Sequence[int], target: Sequence[int], calibration: dict, *, limits: Sequence | None = None,
) -> None:
    """Reject invalid joint values and unsafe direct paths. Never move or change either pose."""
    report = inspect_takeover_path(start, target, calibration, limits=limits)
    if not report["ok"]:
        raise ValueError(report["message"])
