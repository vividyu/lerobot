"""Offline pairwise reachability. Never reads a bus or grants motion authority."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterator
from itertools import product

import numpy as np

from . import r1_tray
from .color_planner import ColorPlanner, validate_table_geometry
from .color_task import check_scene, preflight, route
from .table_geometry import DROP_RADIUS_MM, destination

_MAX_PAIRS = 40_000


def grid(cfg: dict, step_mm: float) -> tuple[list[list[float]], list[list[float]]]:
    """Small 3 × 3 preview by default. Include both edges when a step leaves a remainder."""
    table = cfg.get("table")
    validate_table_geometry(table, cfg, require_confirmed=True)
    if type(step_mm) not in (float, int) or not (step_mm == 0 or 1 <= step_mm <= 1000):
        raise ValueError("网格步长必须为 0（九宫格）或至少 1 mm。")

    def axis(lo: float, hi: float) -> list[float]:
        if not step_mm:
            return [lo, (lo + hi) / 2, hi]
        return [lo + step_mm * i for i in range(math.ceil((hi - lo) / step_mm))] + [hi]

    def points(bounds: list) -> list[list[float]]:
        x0, y0, x1, y1 = bounds
        xs, ys = axis(x0, x1), axis(y0, y1)
        if len(xs) * len(ys) > _MAX_PAIRS:
            raise ValueError("采样点过多，请缩小范围或增大步长。")
        return [[x, y] for x, y in product(xs, ys)]

    fixed = table.get("fixed_drop")
    picks = points(table["pick_bounds"])
    places = [fixed["xy"]] if fixed else points(table["place_bounds"])
    if table.get("destinations"):
        places = [slot["xy"] for slot in table["destinations"]]
    if len(picks) * len(places) > _MAX_PAIRS:
        raise ValueError("超过 40000 个取放组合，请缩小范围或增大步长。")
    return picks, places


class _CancelledError(Exception):
    """Internal control flow so an aborted pair is not reported as unreachable."""


def _probe_corrections(
    planner: ColorPlanner, cfg: dict, scene: dict, dx: float, dy: float, start: list[int],
) -> None:
    """Test a displaced pickup and loaded correction, keeping the measured tray fixed."""
    pick = scene["stone"]["xy"]
    place = destination(scene)["xy"]
    target = [pick[0] + dx, pick[1] + dy]
    drop = place if scene.get("destination") else [place[0] + dx, place[1] + dy]
    corrected = {**scene, "stone": {**scene["stone"], "xy": target}}
    planner.set_scene(corrected)
    steps = route(cfg, target, drop)
    planner.check_release_target(drop, corrected, release_z=steps["下降至释放高度"][0][2])
    current = start
    for step, (xyz, grip, vertical) in steps.items():
        try:
            if step in ("接近玉石", "移至预抓高度"):
                xyz = [*pick, xyz[2]]
            elif step == "搬运至同色盘":
                xyz = [*place, xyz[2]]
            current = planner.segment(current, xyz, grip, vertical=vertical, step=step)[-1]
            if step in ("移至预抓高度", "搬运至同色盘"):
                # Correct at the height actually reached, including IK quantisation
                # and a detour's chosen transit height. Keep the tray itself fixed.
                loaded = step == "搬运至同色盘"
                correction = "带载视觉纠偏" if loaded else "夹爪视觉纠偏"
                goal = [*(drop if loaded else target), planner.tcp(current)[2]]
                current = planner.segment(current, goal, grip, step=correction)[-1]
        except ValueError as exc:
            raise ValueError(f"纠偏余量不足 · {step} · {exc}") from exc


def _point_ik(planner: ColorPlanner, xyz: list[float], grip: int) -> bool:
    """Nominal downward IK only. This says nothing about clearance or the connecting path."""
    try:
        planner._ik(np.asarray(xyz), math.pi / 2, planner.roll, grip, 0.0)
    except ValueError:
        return False
    return True


def build_map(
    cfg: dict, cal: dict, limits: list, step_mm: float, cancel: threading.Event, *, home: list[int] | None = None,
) -> Iterator[dict]:
    """Single-stone/single-plate bound for the nominal route and optional axis probes.

    Grid values never certify an unsampled offset or replace the real preflight.
    """

    def guard() -> None:
        if cancel.is_set():
            raise _CancelledError

    picks, places = grid(cfg, step_mm)
    table = cfg["table"]
    reserve = table["reserve_mm"]
    for place in places:
        local = cfg
        if table.get("destinations"):
            local = {**cfg, "table": {**table, "fixed_drop": {"xy": place}}}
        yield from _pairs(local, cal, limits, reserve, guard, cancel, picks, place, home)


def _pairs(
    cfg: dict, cal: dict, limits: list, reserve: float, guard: Callable[[], None],
    cancel: threading.Event, picks: list[list[float]], place: list[float], home: list[int] | None,
) -> Iterator[dict]:
    table = cfg["table"]
    planner = ColorPlanner(cal, limits, None, cfg, reserve_mm=reserve, guard=guard, home=home)
    for pick in picks:
        if cancel.is_set():
            return
        scene = {
            "stone": {"xy": pick, "radius_mm": table["stone_radius_mm"]},
            "tray": {
                "xy": place,
                "outer_radius_mm": table["tray_radius_mm"],
                "radius_mm": table["inner_radius_mm"],
            },
            "items": [],
            "reason": "",
        }
        if table.get("fixed_drop"):
            scene["tray"] = None
            if r1_tray.enabled(table):
                spec = r1_tray.resolve_tray(table, xy=place, require_confirmed=True)
                scene["destination"] = {
                    "kind": "fixed",
                    "id": spec.id,
                    "xy": place,
                    "radius_mm": spec.inner_radius_mm,
                    "outer_radius_mm": spec.outer_radius_mm,
                }
            else:
                scene["destination"] = {
                    "kind": "fixed", "xy": place, "radius_mm": DROP_RADIUS_MM, "outer_radius_mm": DROP_RADIUS_MM,
                }
        planner.min_mm = math.inf
        # A cached detour from the last source is not the first choice for a new pair.
        planner._routes.clear()
        if planner.world is not None:
            planner.world.carry(False)
        reason = ""
        pick_ik = _point_ik(planner, [*pick, cfg["pick_z"]], cfg["open_tick"])
        release_ik = None
        try:
            release_xyz = route(cfg, pick, place)["下降至释放高度"][0]
            release_ik = _point_ik(planner, release_xyz, cfg["close_tick"])
            check_scene(scene, cfg=cfg)
            departure = preflight(planner, cfg, table["start_ticks"], scene, guard)
            if reserve:
                start = departure.targets[-1] if departure else table["start_ticks"]
                for dx, dy in ((reserve, 0), (-reserve, 0), (0, reserve), (0, -reserve)):
                    guard()
                    _probe_corrections(planner, cfg, scene, dx, dy, start)
            guard()
        except _CancelledError:
            return
        except ValueError as exc:
            reason = str(exc)
            if pick_ik and release_ik:
                reason = f"取放两点逆解可达，完整路径未通过 · {reason}"
        yield {
            "pick": pick,
            "place": place,
            "pick_ik_ok": pick_ik,
            "release_ik_ok": release_ik,
            "ok": not reason,
            "min_mm": round(float(planner.min_mm), 3) if math.isfinite(planner.min_mm) else None,
            "reason": reason,
        }
