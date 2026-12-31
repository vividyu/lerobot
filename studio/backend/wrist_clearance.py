"""Continuous J5 camera-shell clearance, independent of the upstream arm pose."""

from __future__ import annotations

import math
import threading
from functools import lru_cache
from itertools import product
from numbers import Integral, Real

import numpy as np

from . import photo_planner as physics
from .bus_manager import TICKS_TO_RAD
from .photo_pose import MOTION_LIMITS

_CELL_TICKS = 2
_CELLS = 4096 // _CELL_TICKS
_LOCK = threading.Lock()


class _Wrist(physics.CollisionWorld):
    """Check the camera against only the moving tool, in link4 coordinates."""

    def __init__(self, travel: float):
        """Bind one geometry and one serially used MuJoCo state per jaw stroke."""
        xml, meshes = physics.robot_xml(wrist_travel_m=travel)
        self.model = m = physics.mj.MjModel.from_xml_string(xml, assets=meshes)
        self.data = physics.mj.MjData(m)
        physics.mj.mj_fwdPosition(m, self.data)
        camera = [m.geom(f"camera_link_{i}").id for i in range(8)]
        moving = [m.geom(f"gripper_link_{i}").id for i in range(8)]
        moving.extend(
            m.geom(name + "_0").id for name in ("gripper_base_link", "left_jaw_link", "right_jaw_link")
        )
        self.pairs = tuple(product(camera, moving))
        joint = m.joint("joint5")
        self.qpos = int(joint.qposadr[0])
        anchor = self.data.xanchor[joint.id]
        # In the tool frame only the camera rotates. Distance to the tool
        # can decrease by at most its farthest point's arc to the cell edge.
        radii = np.linalg.norm(self.data.geom_xpos[camera] - anchor, axis=1) + m.geom_rbound[camera]
        radius = float(np.max(radii))
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("J5 相机壳包络异常")
        # Cover rounded URDF joint radians and prismatic positions as well.
        self.pad_mm = radius * TICKS_TO_RAD * (_CELL_TICKS / 2) * 1000 + 0.01
        self.gaps: dict[int, float] = {}

    def cell_gap(self, cell: int) -> float:
        """Lower bound in millimetres throughout one angular cell and every jaw opening."""
        cell %= _CELLS
        if cell not in self.gaps:
            self.data.qpos[self.qpos] = (cell + 0.5) * _CELL_TICKS * TICKS_TO_RAD
            physics.mj.mj_fwdPosition(self.model, self.data)
            best = 0.010
            for i, j in self.pairs:
                d = self.pair_distance(i, j, best)
                if not math.isfinite(d):
                    raise ValueError("J5 相机壳净距计算异常")
                best = min(best, d)
                if best <= 0:
                    break
            self.gaps[cell] = best * 1000 - self.pad_mm
        return self.gaps[cell]


@lru_cache(maxsize=1)
def _world(travel: float) -> _Wrist:
    return _Wrist(travel)


def _tick(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value <= 4095:
        raise ValueError("J5 或夹爪编码值无效")
    return int(value)


def _number(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("J5 或夹爪标定值无效")
    return float(value)


class _BlockedRollError(ValueError):
    """A modeled clearance violation, distinct from an unavailable collision check."""


def check_roll_sweep(cal: dict, start_tick: int, end_tick: int, *, margin_mm: float | None = None) -> float:
    """Require a strict camera clearance margin over the actual, unwrapped J5 stroke."""
    if physics.mj is None:
        raise ValueError("J5 相机壳检查需要 MuJoCo，请先配置规划环境")
    try:
        zero = _tick(cal["zero_ticks"][4])
        sign = _number(cal["sign"][4])
        offset = _number(cal["offset_deg"][4])
        travel = _number(cal["jaw_max_travel_m"])
        span = abs(_tick(cal["gripper_open_ticks"]) - _tick(cal["gripper_closed_ticks"]))
        if sign not in (-1, 1) or not 0 < travel <= 0.06 or span < 2:
            raise ValueError("请复核 J5 方向与夹爪行程标定")
        # Reduce only the offset. A commanded long rotation must not be
        # replaced by a shorter arc between equivalent endpoint angles.
        origin = math.remainder(offset, 360) * 4096 / 360
        lo, hi = sorted(
            math.floor((origin + sign * (_tick(tick) - zero)) / _CELL_TICKS)
            for tick in (start_tick, end_tick)
        )
        with _LOCK:
            world = _world(travel)
            gap = min(world.cell_gap(cell) for cell in range(lo, hi + 1))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("J5 相机壳与夹爪净距检查失败，请复核模型和标定") from exc
    if not math.isfinite(gap):
        raise ValueError("J5 相机壳净距计算异常")
    if gap <= (MOTION_LIMITS["margin_mm"] if margin_mm is None else margin_mm):
        raise _BlockedRollError(f"J5 转动时相机壳与夹爪净距不足（保守下界 {gap:.2f} mm）")
    return gap


def connected_roll_limits(cal: dict, start_tick: int, low: int, high: int) -> tuple[int, int]:
    """Intersect soft limits with the continuous safe J5 interval containing the start."""
    start = _tick(start_tick)
    if not _tick(low) <= start <= _tick(high):
        raise ValueError("J5 起点超出关节限位")
    check_roll_sweep(cal, start, start)

    def boundary(direction: int, span: int) -> int:
        # A longer sweep contains every shorter sweep on that side. Search
        # whole strokes, never accept a second safe island across a collision.
        good, bad = 0, span + 1
        while bad - good > 1:
            mid = (good + bad) // 2
            try:
                check_roll_sweep(cal, start, start + direction * mid)
            except _BlockedRollError:
                bad = mid
            else:
                good = mid
        return start + direction * good

    return boundary(-1, start - int(low)), boundary(1, int(high) - start)
