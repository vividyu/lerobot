"""Bounded alternatives for high, open-table traverses. No control writes."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from . import photo_planner as physics
from .bus_manager import BASE_RIGHT_MID_X_MM


class ClearanceError(ValueError):
    """A particular swept path is not clear. Replanning may be appropriate."""


TRANSFERS = {"搬运至 B 点", "接近玉石", "搬运至同色盘", "移出落点", "移出盘面"}


def alternatives(source: list, target: list, step: str) -> Iterator[list[list[float]]]:
    """Only change high traverses. Preserve target and vertical pick/place legs."""
    a, b = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    delta = b[:2] - a[:2]
    length = np.linalg.norm(delta)
    if length < 1:
        return
    for height in (30, 60):
        z = max(a[2], b[2]) + height
        yield [[*a[:2], z], [*b[:2], z], target]
    normal = np.array([-delta[1], delta[0]]) / length
    for offset in (65, -65, 110, -110):
        middle = (a[:2] + b[:2]) / 2 + normal * offset
        yield [[*middle, max(a[2], b[2]) + 10], target]
    # A different final withdrawal direction is valid only after release.
    if step in {"移出落点", "移出盘面"}:
        for sign in (1, -1):
            yield [[*(a[:2] + sign * normal * length), b[2]]]


def risk_geometry(world, ticks, first: str, second: str, distance: float | None) -> dict:
    """Snapshot the offending frame, not the later live arm pose."""
    if not isinstance(world, physics.CollisionWorld):
        return {}
    world.pair_bounds(ticks, world.a, world.b)
    objects = []
    for index, name in enumerate(world.names):
        if name not in (first, second):
            continue
        if name == "夹持物" or name.startswith("邻近物体"):
            center = world.data.geom_xpos[index] * 1000 - [BASE_RIGHT_MID_X_MM, 0, 0]
            radius, half = world.model.geom_size[index, :2] * 1000
            objects.append(dict(name=name, xyz=center.tolist(), radius_mm=float(radius), height_mm=float(2 * half)))
    snapshot = {"objects": objects}
    if distance is None or not math.isfinite(distance) or distance <= 0:
        return snapshot
    # Only attach actual MuJoCo witnesses, never AABB separation bounds.
    for i, j in zip(world.a, world.b, strict=True):
        if world.names[j] != first or world.names[i] != second:
            continue
        points = np.full(6, np.nan, dtype=np.float64)
        actual = physics.mj.mj_geomDistance(world.model, world.data, int(i), int(j), distance + 0.001, points)
        if not np.isfinite(points).all() or not math.isclose(actual, distance, abs_tol=1e-7):
            continue
        if not math.isclose(math.dist(points[:3], points[3:]), actual, abs_tol=1e-6):
            continue
        xyz = points.reshape(2, 3) * 1000 - [BASE_RIGHT_MID_X_MM, 0, 0]
        return {**snapshot, "first_xyz": xyz[1].tolist(), "second_xyz": xyz[0].tolist()}
    return snapshot
