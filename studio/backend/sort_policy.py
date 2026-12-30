"""Collision-only competition sorting policy and non-blocking warning helpers."""

from __future__ import annotations

import time
from typing import Any

MAX_WARNINGS = 60


def collision_only(cfg: dict | None, *, default: bool = False) -> bool:
    """Return True when only physical mechanical collisions / hardware limits halt sorting."""
    if not isinstance(cfg, dict):
        return default
    if "collision_only_mode" in cfg and cfg["collision_only_mode"] is not None:
        return bool(cfg["collision_only_mode"])
    table = cfg.get("table")
    if isinstance(table, dict):
        for key in ("collision_only_mode", "_collision_only_mode"):
            if key in table and table[key] is not None:
                return bool(table[key])
    return default


def table_collision_only(
    table: dict | None, cfg: dict | None = None, *, default: bool = False
) -> bool:
    """Resolve collision-only flag from cfg first, then runtime table metadata."""
    if cfg is not None:
        return collision_only(cfg, default=default)
    if isinstance(table, dict):
        for key in ("collision_only_mode", "_collision_only_mode"):
            if key in table and table[key] is not None:
                return bool(table[key])
    return default


def make_warning(
    code: str,
    message: str,
    *,
    step: str = "",
    color: str | None = None,
    number: int | None = None,
) -> dict[str, Any]:
    """Create a structured non-blocking operator warning record."""
    return {
        "time": time.strftime("%H:%M:%S"),
        "step": step,
        "code": code,
        "message": str(message),
        "color": color,
        "number": number,
    }


def add_note(warnings: list[str] | None, message: str) -> None:
    """Append a deduplicated warning message when a collector list is provided."""
    if warnings is not None and message and message not in warnings:
        warnings.append(message)
