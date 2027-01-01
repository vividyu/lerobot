"""No hardware or wall-clock sleeps: exercise the same segmented J6 callback as Studio."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from studio.backend.grip_contact import EmptyGrip, close_full_stroke

pytestmark = pytest.mark.base


def _frames() -> list[list[int]]:
    # Same slow start, followed by increments of 12 and a short final step.
    ticks = [*range(1195, 1243, 8), *range(1243, 2833, 12), 2833]
    return [[1200, 1700, 2000, 2700, 2048, tick] for tick in ticks]


class _Bus:
    def __init__(self, stop: int = 1781) -> None:
        self.stop = stop
        self.actual = _frames()[0]
        self.commands: list[int] = []
        self.reads: list[int] = []
        self.waits: list[float] = []
        self.cancelled = False

    def guard(self) -> None:
        if self.cancelled:
            raise RuntimeError("已急停")

    def sort_segment(self, frames: list[list[int]], guard: Callable, feedback: Callable) -> None:
        assert frames[0][5] == (self.commands[-1] if self.commands else 1195)
        assert len(frames) == 2
        guard()
        q = frames[-1]
        self.commands.append(q[5])
        self.actual = [*q[:5], min(self.stop, q[5])]
        feedback(q, self.actual.copy())

    def sort_read(self) -> list[int]:
        self.reads.append(self.actual[5])
        return self.actual.copy()

    def pause(self, seconds: float) -> None:
        self.waits.append(seconds)

    def close(self) -> dict[str, int]:
        return close_full_stroke(self, _frames(), self.guard, lambda *_: None, pause=self.pause)


@pytest.mark.parametrize("stop", [1781, 2139, 2177, 2200, 2342, 2650, 2767, 2777, 2793])
@pytest.mark.parametrize("allow_empty", [False, True])
def test_object_width_never_limits_closure(stop: int, allow_empty: bool) -> None:
    bus = _Bus(stop)
    checks = []

    def after_close(delay: float) -> None:
        assert bus.commands[-1] == 2833
        bus.pause(delay)

    result = close_full_stroke(
        bus, _frames(), bus.guard, lambda want, q: checks.append((want[5], q[5])),
        pause=after_close, allow_empty=allow_empty,
    )
    assert result["target"] == result["hold"] == 2833 and result["actual"] == stop
    assert not result.get("free_travel") and not result.get("warning")
    assert bus.commands == [q[5] for q in _frames()[1:]]
    assert checks[-3:] == [(2833, stop)] * 3
    assert bus.waits == [0.12, 0.05, 0.05]


def test_free_travel_reaches_calibrated_close_without_reopening() -> None:
    bus = _Bus(stop=2833)
    with pytest.raises(EmptyGrip, match="空夹"):
        bus.close()
    assert bus.commands == [q[5] for q in _frames()[1:]]
    assert bus.reads[-3:] == [2833] * 3


def test_jam_at_open_position_cannot_trigger_empty_grip_recovery() -> None:
    bus = _Bus(stop=1195)
    with pytest.raises(RuntimeError, match="卡住") as caught:
        bus.close()
    assert not isinstance(caught.value, EmptyGrip)
    assert bus.commands[-1] == 2833


def test_unsettled_final_read_does_not_prove_an_empty_grip() -> None:
    bus = _Bus(2809)

    def creeping(seconds: float) -> None:
        bus.pause(seconds)
        bus.actual[5] += 8

    result = close_full_stroke(bus, _frames(), bus.guard, lambda *_: None, pause=creeping, allow_empty=True)
    assert result["hold"] == bus.commands[-1] == 2833
    assert not result.get("free_travel")


def test_reversal_during_settling_is_not_a_tighter_grip() -> None:
    bus = _Bus()

    def reverse(seconds: float) -> None:
        bus.pause(seconds)
        bus.actual[5] -= 32

    with pytest.raises(RuntimeError, match="位置异常"):
        close_full_stroke(bus, _frames(), bus.guard, lambda *_: None, pause=reverse)
    assert bus.commands[-1] == 2833 and len(bus.waits) == 1


def test_estop_during_final_readback_blocks_next_read_and_write() -> None:
    bus = _Bus()

    def stop(_: float) -> None:
        bus.cancelled = True

    with pytest.raises(RuntimeError, match="已急停"):
        close_full_stroke(bus, _frames(), bus.guard, lambda *_: None, pause=stop)
    assert not bus.reads
    assert bus.commands[-1] == 2833


def test_feedback_rejection_interrupts_segment() -> None:
    bus = _Bus()

    def reject(want: list[int], actual: list[int]) -> None:
        raise RuntimeError("碰撞")

    with pytest.raises(RuntimeError, match="碰撞"):
        close_full_stroke(bus, _frames(), bus.guard, reject, pause=bus.pause)
    assert len(bus.commands) == 1
    assert not bus.reads


def test_lost_feedback_does_not_start_a_new_step(monkeypatch: pytest.MonkeyPatch) -> None:
    bus = _Bus()
    # If the transport skips the callback the single-step fallback read must succeed.
    segment = bus.sort_segment
    monkeypatch.setattr(bus, "sort_segment", lambda path, guard, cb: segment(path, guard, lambda *_: None))
    monkeypatch.setattr(bus, "sort_read", lambda: None)
    with pytest.raises(RuntimeError, match="未收到"):
        bus.close()
    assert len(bus.commands) == 1


@pytest.mark.parametrize("invalid", [1194, 2834])
def test_out_of_range_settling_sample_never_proves_contact_or_empty(invalid: int) -> None:
    bus = _Bus(2370)

    def fault(_: float) -> None:
        bus.actual[5] = invalid

    with pytest.raises(RuntimeError, match="超出标定行程"):
        close_full_stroke(bus, _frames(), bus.guard, lambda *_: None, pause=fault, allow_empty=True)
    assert len(bus.reads) == 1
    assert bus.commands[-1] == 2833


@pytest.mark.parametrize("allow_empty", [False, True])
def test_collision_after_old_endpoint_interrupts_even_with_more_travel(allow_empty: bool) -> None:
    bus = _Bus(2833)

    def reject(want: list[int], actual: list[int]) -> None:
        if want[5] > 2300:
            raise RuntimeError("碰撞")

    with pytest.raises(RuntimeError, match="碰撞"):
        close_full_stroke(bus, _frames(), bus.guard, reject, pause=bus.pause, allow_empty=allow_empty)
    assert bus.commands[-2] <= 2300 < bus.commands[-1]
    assert not bus.waits


@pytest.mark.parametrize("axis, offset", [(2, 1), (5, -20), (5, 30)])
def test_invalid_waypoint_rejected_before_first_write(axis: int, offset: int) -> None:
    bus = _Bus()
    frames = _frames()
    frames[-5][axis] += offset
    with pytest.raises(ValueError, match="渐进闭合"):
        close_full_stroke(bus, frames, bus.guard, lambda *_: None, pause=bus.pause)
    assert not bus.commands
