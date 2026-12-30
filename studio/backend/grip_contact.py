"""Contact-limited J6 closure for the fixed-point jade pickup."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .bus_manager import qt

# Trial with a 35 mm stone: command 1891, encoder 1781. A commanded position
# is not a force measurement. Never keep squeezing to the full-close endpoint.
_PROBE_LIMIT = 2180
_BLOCK = 6  # up to 300 ms of the checked 20 Hz profile
_MAX_STEP = 13  # 240 ticks/s at 20 Hz, allowing one tick of rounding
_PROBE_LAG = 65
_CONTACT_LAG = 55
_FREE_LAG = 25
_MIN_TRAVEL = 100  # under ~3 mm from full open suggests an early jam for this stone


class EmptyGrip(RuntimeError):
    """The probe reached its travel limit with no measurable resistance."""


def _probe_end(frames: list[list[int]]) -> int:
    """Use only original collision-checked waypoints, never interpolate a new endpoint."""
    if len(frames) < 2 or any(len(q) != 6 for q in frames):
        raise ValueError("缺少完整的六轴合爪轨迹。")
    start = frames[0]
    if abs(start[5] - qt.GRIPPER_MIN) > 65 or frames[-1][5] != qt.GRIPPER_MAX:
        raise ValueError("合爪轨迹与夹爪标定行程不符。")
    end = 0
    for i, q in enumerate(frames[1:], 1):
        if q[:5] != start[:5] or not 0 <= q[5] - frames[i - 1][5] <= _MAX_STEP:
            raise ValueError("合爪轨迹应仅允许 J6 渐进闭合。")
        if q[5] <= _PROBE_LIMIT:
            end = i
    return end


def close_until_contact(
    bus: Any,
    frames: list[list[int]],
    guard: Callable[[], None],
    feedback: Callable[[list[int], list[int]], None],
    *,
    pause: Callable[[float], object],
    allow_empty: bool = False,
) -> dict[str, Any]:
    """Return a candidate hold based on position only. The caller verifies the lift.

    When allow_empty=True (collision-only competition mode), missing or weak
    contact stops further squeezing safely and returns a warning payload instead
    of halting the arm.
    """
    end = _probe_end(frames)
    start = peak = frames[0][5]
    last_actual = start
    last_target = start
    early_stop: dict[str, Any] | None = None

    def check(want: list[int], actual: list[int]) -> None:
        nonlocal peak, last_actual, last_target, early_stop
        guard()
        if not actual or len(actual) != 6 or not isinstance(actual[5], int):
            raise RuntimeError("合爪时未收到有效的 J6 位置。")
        feedback(want, actual)
        tick = actual[5]
        last_actual = tick
        last_target = want[5]
        if tick < peak - _FREE_LAG or tick > want[5] + _FREE_LAG:
            msg = f"合爪时 J6 位置异常，目标 {want[5]}，实测 {tick}。"
            if allow_empty:
                early_stop = {
                    "target": want[5], "actual": tick, "hold": want[5],
                    "contact_detected": False, "warning": msg + "已停止继续收紧并继续执行。",
                }
                return
            raise RuntimeError(msg)
        if want[5] - tick > _PROBE_LAG + _BLOCK * _MAX_STEP:
            msg = f"J6 提前受阻，目标 {want[5]}，实测 {tick}。"
            if allow_empty:
                early_stop = {
                    "target": want[5], "actual": tick, "hold": want[5],
                    "contact_detected": True, "warning": msg + "已停止继续收紧并继续执行。",
                }
                return
            raise RuntimeError(f"J6 可能卡滞，目标 {want[5]}，实测 {tick}，已停止收紧。")
        peak = max(peak, tick)

    def read(want: list[int]) -> int:
        guard()
        actual = bus.sort_read()
        check(want, actual)
        return actual[5]

    for i in range(0, end, _BLOCK):
        # sort_segment treats the first frame as the starting pose, not a command.
        block = frames[i : min(i + _BLOCK, end) + 1]
        want = block[-1]
        target = want[5]
        guard()
        bus.sort_segment(block, guard, check)
        if early_stop is not None:
            return early_stop
        lag = target - read(want)
        if early_stop is not None:
            return early_stop
        if lag <= _PROBE_LAG and i + _BLOCK < end:
            continue

        # Stop sending. A delayed servo can catch up once the setpoint stops.
        # Confirm three separate reads at rest before classifying the obstruction.
        samples: list[int] = []
        for delay in (0.12, 0.05, 0.05, 0.05, 0.05):
            guard()
            pause(delay)
            samples.append(read(want))
            if early_stop is not None:
                return early_stop
            recent = samples[-3:]
            if len(recent) == 3 and max(recent) - min(recent) <= 6:
                break
        else:
            if allow_empty:
                return {
                    "target": target,
                    "actual": samples[-1],
                    "hold": target,
                    "contact_detected": False,
                    "warning": f"合爪后 J6 位置仍有微动（实测 {samples[-1]}），停止继续收紧并继续执行。",
                }
            raise RuntimeError("合爪后 J6 位置仍在变化，无法确认夹持，已停止收紧。")

        guard()
        if lag > _PROBE_LAG and target - max(recent) > _CONTACT_LAG:
            if min(recent) - start < _MIN_TRAVEL:
                if allow_empty:
                    return {
                        "target": target,
                        "actual": recent[-1],
                        "hold": target,
                        "contact_detected": True,
                        "warning": f"J6 刚开始合爪即受阻（实测 {recent[-1]}），停止继续收紧并继续执行。",
                    }
                raise RuntimeError("J6 刚开始合爪就受阻，请检查夹爪是否卡住。")
            # Preserve the actual last command, not the obstructed encoder value.
            result: dict[str, Any] = {"target": target, "actual": recent[-1], "hold": target}
            if allow_empty:
                result["contact_detected"] = True
            return result
        if target - min(recent) > _FREE_LAG:
            if allow_empty:
                return {
                    "target": target,
                    "actual": recent[-1],
                    "hold": target,
                    "contact_detected": False,
                    "warning": f"夹持阻力较弱（J6 目标 {target}，实测 {recent[-1]}），继续执行。",
                }
            raise RuntimeError(f"夹持状态不确定，J6 目标 {target}，实测 {recent[-1]}，已停止收紧。")

    if allow_empty:
        return {
            "target": last_target,
            "actual": last_actual,
            "hold": last_target,
            "contact_detected": False,
            "warning": "达到合爪试探上限仍未检测到接触（疑似空夹），继续执行。",
        }
    raise EmptyGrip("达到合爪试探上限仍未检测到接触，可能空夹。")
