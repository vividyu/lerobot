"""Full-stroke J6 closure with measured geometry and post-close empty-grasp detection."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .bus_manager import qt

_MAX_STEP = 13  # 240 ticks/s at 20 Hz, allowing one tick of rounding
_FREE_LAG = 25
_MIN_TRAVEL = 100  # distinguish a jam at the open stop from a completed stroke


class EmptyGrip(RuntimeError):
    """The jaws physically reached the closed position with no stone in the gap."""


class GripCloseInterruptedError(RuntimeError):
    """Camera or bus interruption after jaw closing began; never replay closure."""


def _validate_frames(frames: list[list[int]], *, allow_empty: bool) -> None:
    """Validate the entire preplanned close before sending even the first step."""
    if len(frames) < 2 or any(len(q) != 6 for q in frames):
        raise ValueError("缺少完整的六轴合爪轨迹。")
    start = frames[0]
    if not qt.GRIPPER_MIN <= start[5] < qt.GRIPPER_MAX:
        raise ValueError("合爪起点超出夹爪标定行程或已完全闭合。")
    if frames[-1][5] != qt.GRIPPER_MAX or (not allow_empty and start[5] - qt.GRIPPER_MIN > 65):
        raise ValueError("合爪轨迹与夹爪标定行程不符。")
    for previous, q in zip(frames, frames[1:], strict=False):
        if q[:5] != start[:5] or not 0 <= q[5] - previous[5] <= _MAX_STEP:
            raise ValueError("合爪轨迹应仅允许 J6 渐进闭合。")


def close_full_stroke(
    bus: Any,
    frames: list[list[int]],
    guard: Callable[[], None],
    feedback: Callable[[list[int], list[int]], None],
    *,
    pause: Callable[[float], object],
    allow_empty: bool = False,
) -> dict[str, Any]:
    """Send the full planned close. A stone blocking J6 never shortens the command."""
    _validate_frames(frames, allow_empty=allow_empty)
    start = peak = frames[0][5]
    last_actual: int | None = None

    def check(want: list[int], actual: list[int]) -> None:
        nonlocal peak, last_actual
        guard()
        if not actual or len(actual) != 6 or not isinstance(actual[5], int):
            raise RuntimeError("合爪时未收到有效的 J6 位置。")
        tick = actual[5]
        if not qt.GRIPPER_MIN <= tick <= qt.GRIPPER_MAX:
            raise RuntimeError(f"合爪时 J6 回读超出标定行程，实测 {tick}。")
        feedback(want, actual)
        last_actual = tick
        if tick < peak - _FREE_LAG or tick > want[5] + _FREE_LAG:
            raise GripCloseInterruptedError(f"合爪时 J6 位置异常，目标 {want[5]}，实测 {tick}。")
        peak = max(peak, tick)

    def read(want: list[int]) -> int:
        guard()
        actual = bus.sort_read()
        check(want, actual)
        return actual[5]

    for i, want in enumerate(frames[1:], 1):
        # The segment origin is not written. Keep every verified waypoint,
        # even when the measured jaw position stops following the command.
        guard()
        last_actual = None
        bus.sort_segment([frames[i - 1], want], guard, check)
        if last_actual is None:
            read(want)

    # Only after the full-close command: record the real aperture for
    # collision sweeps and distinguish a fully shut, empty jaw.
    end = frames[-1]
    samples = []
    for delay in (0.12, 0.05, 0.05):
        guard()
        pause(delay)
        samples.append(read(end))

    guard()
    target = end[5]
    actual = samples[-1]
    if max(samples) - start < _MIN_TRAVEL:
        raise RuntimeError("J6 合爪后仍停在起始位置，请检查夹爪是否卡住。")
    empty = target - min(samples) <= _FREE_LAG and max(samples) - min(samples) <= 6
    if empty and not allow_empty:
        raise EmptyGrip("夹爪已完全闭合，可能空夹。")

    result: dict[str, Any] = {"target": target, "actual": actual, "hold": target}
    if allow_empty:
        result["contact_detected"] = None
        if empty:
            result.update(contact_detected=False, free_travel=True, warning="夹爪已完全闭合，疑似空夹。")
    return result
