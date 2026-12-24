"""Checked escape to a clear overhead view after a verified empty probe."""

from __future__ import annotations

import math

import numpy as np

from . import table_evidence
from .table_geometry import destination, on_board


def require_view(tcp: list, board: dict, table: dict, scene: dict) -> None:
    """Keep both the physical fingers and their projection away from A and B."""
    table_evidence.require_clear_view(tcp, board, table, destination(scene))
    projected, scale = table_evidence.project_tool(tcp, board, table, table["stone_height_mm"])
    stone = scene["stone"]
    radius = max(table["stone_radius_mm"], stone["outer_radius_mm"]) + table["uncertainty_mm"]
    if math.dist(tcp[:2], stone["xy"]) <= radius + 35 or math.dist(projected, stone["xy"]) <= radius + scale * 35:
        raise ValueError("夹爪仍遮挡 A 点，无法确认是否可以重抓。")


def retreat(planner, cfg, scene, board, start, guard) -> tuple[list, list]:
    """Dry-run opening, straight withdrawal and unobstructed observation before issuing any command."""
    table = cfg["table"]
    opened, high = cfg["open_tick"], cfg["transit_z"]
    x, y, z = planner.tcp(start)
    grasp = scene["stone"]
    if math.dist([x, y, z], [*grasp["xy"], grasp["grasp_z_mm"]]) > 2 or planner.contact:
        raise RuntimeError("空夹后夹爪姿态或接触状态改变，无法自动撤离。")
    guard()
    q = planner.segment(start, None, opened)[-1]
    lift = [x, y, high]
    raised = planner.segment(q, lift, opened, vertical=True)[-1]
    a, b = np.asarray([x, y]), np.asarray(destination(scene)["xy"])
    delta = b - a
    perpendicular = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
    for offset in (0, 75, -75, 110, -110):
        guard()
        xy = (a + b) / 2 + offset * perpendicular
        if not on_board(table, xy[None, :]):
            continue
        view = [*xy.tolist(), high]
        try:
            require_view(view, board, table, scene)
            goal = planner.segment(raised, view, opened, vertical=True)[-1]
            require_view(planner.tcp(goal), board, table, scene)
        except ValueError:
            continue
        return lift, view
    raise ValueError("没有通过碰撞和遮挡检查的空夹撤离路径，请人工复核。")
