"""Manual return transport, entirely in memory (including OEM follower simulation)."""

from __future__ import annotations

import threading
from typing import Any
from unittest.mock import Mock

import pytest

from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_v1 import oem  # noqa: F401
from tests.robots.test_nexarm_vision import arm  # noqa: F401

pytestmark = pytest.mark.base


def _frames(q: list[int]) -> list[list[int]]:
    return [[q[0] + delta, *q[1:]] for delta in (0, 10, 20, 30)]


def _run(bus: Any, frames: list[list[int]], *, cancel: threading.Event | None = None, **kwargs: Any) -> str:
    result: list[str] = []
    bus.launch_photo_motion(
        bus.photo_source(), frames, 20, cancel or threading.Event(), Mock(), result.append,
        destination="高位待命", manual_return=True, **kwargs,
    )
    bus._motion_thread.join(2)
    assert not bus._motion_thread.is_alive()
    assert len(result) == 1
    return result[0]


def test_manual_return_one_read_only_and_report_instead_of_error(arm: Any) -> None:
    _, bus, dev = arm
    frames = _frames(dev.actual)
    # A measured jaw just outside the software limit is recorded, never sent.
    low = bus._snapshot.joint_limits[5][0]
    frames[0][5] = low - 4
    for frame in frames[1:]:
        frame[5] = low
    dev.fault = "tracking"
    dev.read_positions = Mock(wraps=dev.read_positions)
    feedback = Mock(side_effect=AssertionError("legacy checkpoint"))
    assert _run(bus, frames, feedback=feedback, checkpoint=1) == ""
    assert dev.writes == frames[1:]
    feedback.assert_not_called()
    dev.read_positions.assert_called_once_with(retries=1)
    report = bus.get_snapshot()["last_motion_report"]
    assert report["ok"] and not report["precision_ok"]
    assert report["diffs"] == [80, 0, 0, 0, 0, 0]
    assert report["start"] == frames[0] and report["target"] == frames[-1]
    assert bus.get_snapshot()["follower_ticks"] == report["actual"]


@pytest.mark.parametrize("axis", range(6))
def test_manual_return_invalid_intermediate_frame_never_starts(arm: Any, axis: int) -> None:
    _, bus, dev = arm
    frames = _frames(dev.actual)
    frames[2][axis] = bus._snapshot.joint_limits[axis][1] + 1
    with pytest.raises(RuntimeError, match=rf"J{axis + 1}.*软限位"):
        _run(bus, frames)
    assert not dev.writes and bus.get_snapshot()["state"] == "IDLE_MONITOR"


@pytest.mark.parametrize("reason", [
    "cancel", "bus_cancel", "estop", "stop", "unplug", "disconnect", "mode", "torque", "lease",
    "session", "gen", "stale", "limit",
])
def test_manual_return_fault_before_next_frame(arm: Any, reason: str) -> None:
    _, bus, dev = arm
    frames = _frames(dev.actual)
    cancel = threading.Event()
    write = dev.write_positions

    def interrupt(q: list[int]) -> None:
        write(q)
        if reason == "cancel":
            cancel.set()
        elif reason == "bus_cancel":
            bus._active_cancel_event.set()
        elif reason == "estop":
            bus.estop()
        elif reason == "stop":
            bus._stop_motion_event.set()
        elif reason == "unplug":
            dev.is_connected = False
        elif reason == "disconnect":
            bus._snapshot.follower_connected = False
        elif reason == "mode":
            bus._snapshot.sync_mode = "espnow"
        elif reason == "torque":
            bus._snapshot.torque_requested = False
        elif reason == "lease":
            bus._v1.pulse_at = 0
        elif reason == "session":
            bus._publish_v1(bus._v1.status)
            bus._snapshot.state = "JOG_CONTROL"
        elif reason == "gen":
            bus._motion_gen += 1
        elif reason == "stale":
            bus._snapshot.telemetry_stale = True
        elif reason == "limit":
            bus._snapshot.joint_limits[0][1] = q[0]

    dev.write_positions = interrupt
    assert _run(bus, frames, cancel=cancel)
    assert dev.writes == frames[1:2]
    if reason == "bus_cancel":
        assert not cancel.is_set()
    if reason in ("estop", "unplug"):
        assert bus.get_snapshot()["estop"]


def test_manual_return_missing_final_read_still_latches_stop(arm: Any) -> None:
    _, bus, dev = arm
    dev.fault = "comm"
    frames = _frames(dev.actual)
    assert "失去从臂位置反馈" in _run(bus, frames)
    assert dev.writes == frames[1:] and bus.get_snapshot()["estop"]


def test_manual_return_oem_after_wireless_follow(oem: Any) -> None:
    sim, studio = oem
    with studio() as rig:
        api, bus, _ = rig
        v1.oem_follow(rig)
        assert v1.control(api, bus, "pc").status_code == 200
        assert v1.power(api, bus).status_code == 200
        start = bus.read_photo_pose(bus.photo_source())
        frames = _frames(start)
        sim.history.clear()
        assert _run(bus, frames) == ""
        assert sim.history == [97, 97, 97, 96]
        assert bus.get_snapshot()["last_motion_report"]["actual"] == frames[-1]
