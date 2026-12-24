"""No hardware or wall-clock sleeps: exercise the same segmented J6 callback as Studio."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from studio.backend.grip_contact import EmptyGrip, close_until_contact

pytestmark = pytest.mark.base


def _frames() -> list[list[int]]:
    # Six-frame boundaries include the observed targets 1819 and 1891.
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
        assert 2 <= len(frames) <= 7
        for i, q in enumerate(frames[1:], 1):
            guard()
            self.commands.append(q[5])
            self.actual = [*q[:5], min(self.stop, q[5])]
            if i == 1 or i % 3 == 0 or i == len(frames) - 1:
                feedback(q, self.actual.copy())

    def sort_read(self) -> list[int]:
        self.reads.append(self.actual[5])
        return self.actual.copy()

    def pause(self, seconds: float) -> None:
        self.waits.append(seconds)

    def close(self) -> dict[str, int]:
        return close_until_contact(self, _frames(), self.guard, lambda *_: None, pause=self.pause)


def test_stable_contact_preserves_last_command_and_checks_each_read() -> None:
    bus = _Bus()
    checks = []
    result = close_until_contact(
        bus, _frames(), bus.guard, lambda want, q: checks.append((want[5], q[5])), pause=bus.pause
    )
    assert result == {"target": 1891, "actual": 1781, "hold": 1891}
    assert bus.commands == [q[5] for q in _frames()[1:61]]
    assert checks[-3:] == [(1891, 1781)] * 3
    assert bus.waits == [0.12, 0.05, 0.05]


def test_transient_lag_is_not_contact() -> None:
    bus = _Bus()

    def delayed(seconds: float) -> None:
        bus.pause(seconds)
        if len(bus.waits) == 2:
            bus.stop = 1960
            bus.actual[5] = bus.commands[-1]

    result = close_until_contact(bus, _frames(), bus.guard, lambda *_: None, pause=delayed)
    assert result["actual"] == 1960
    assert result["hold"] == bus.commands[-1] > 1960


def test_free_travel_stops_before_full_close_without_reopening() -> None:
    bus = _Bus(stop=2833)
    with pytest.raises(EmptyGrip, match="空夹"):
        bus.close()
    assert bus.commands == [q[5] for q in _frames()[1:] if q[5] <= 2180]
    assert bus.reads[-3:] == [bus.commands[-1]] * 3


@pytest.mark.parametrize("stop, message", [(1195, "卡住"), (2139, "不确定")])
def test_jam_or_inconclusive_end_cannot_trigger_empty_grip_recovery(stop: int, message: str) -> None:
    bus = _Bus(stop)
    with pytest.raises(RuntimeError, match=message) as caught:
        bus.close()
    assert not isinstance(caught.value, EmptyGrip)
    assert max(bus.commands) < stop + 145


def test_unsettled_contact_does_not_resume_or_transport() -> None:
    bus = _Bus()

    def creeping(seconds: float) -> None:
        bus.pause(seconds)
        bus.actual[5] += 8

    with pytest.raises(RuntimeError, match="仍在变化"):
        close_until_contact(bus, _frames(), bus.guard, lambda *_: None, pause=creeping)
    assert bus.commands[-1] == 1891


def test_reversal_during_settling_is_not_a_tighter_grip() -> None:
    bus = _Bus()

    def reverse(seconds: float) -> None:
        bus.pause(seconds)
        bus.actual[5] -= 32

    with pytest.raises(RuntimeError, match="位置异常"):
        close_until_contact(bus, _frames(), bus.guard, lambda *_: None, pause=reverse)
    assert bus.commands[-1] == 1891 and len(bus.waits) == 1


def test_estop_during_contact_wait_blocks_next_read_and_write() -> None:
    bus = _Bus()

    def stop(_: float) -> None:
        bus.cancelled = True

    with pytest.raises(RuntimeError, match="已急停"):
        close_until_contact(bus, _frames(), bus.guard, lambda *_: None, pause=stop)
    assert len(bus.reads) == 10
    assert bus.commands[-1] == 1891


def test_feedback_rejection_interrupts_segment() -> None:
    bus = _Bus()

    def reject(want: list[int], actual: list[int]) -> None:
        raise RuntimeError("碰撞")

    with pytest.raises(RuntimeError, match="碰撞"):
        close_until_contact(bus, _frames(), bus.guard, reject, pause=bus.pause)
    assert len(bus.commands) == 1
    assert not bus.reads


def test_lost_feedback_does_not_start_a_new_block(monkeypatch: pytest.MonkeyPatch) -> None:
    bus = _Bus()
    monkeypatch.setattr(bus, "sort_read", lambda: None)
    with pytest.raises(RuntimeError, match="未收到"):
        bus.close()
    assert len(bus.commands) == 6


@pytest.mark.parametrize("axis, offset", [(2, 1), (5, -20), (5, 30)])
def test_invalid_waypoint_rejected_before_first_write(axis: int, offset: int) -> None:
    bus = _Bus()
    frames = _frames()
    frames[22][axis] += offset
    with pytest.raises(ValueError, match="渐进闭合"):
        close_until_contact(bus, frames, bus.guard, lambda *_: None, pause=bus.pause)
    assert not bus.commands
