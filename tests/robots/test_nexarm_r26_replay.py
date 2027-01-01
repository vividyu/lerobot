"""Report 26: replay both partial closures and simulate holding the full-close target."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from studio.backend.bus_manager import default_urdf_calibration, v1_joint_limits
from studio.backend.color_planner import ColorPlanner
from studio.backend.grip_contact import EmptyGrip, close_full_stroke
from studio.backend.sort_round import for_color
from tests.robots.test_nexarm_collision_only_mode import _r1_relaxed_cfg

pytestmark = pytest.mark.base

# Report 26, controller motion records + asynchronous preview telemetry.
# No commands or position measurements exist beyond the 2177 target.
_DATA = Path(__file__).resolve().parents[1] / "fixtures/nexarm/grip_26.json"
_RECORDED = json.loads(_DATA.read_text(encoding="utf-8"))


@pytest.fixture(params=[False, True], ids=["strict", "competition"])
def allow_empty(request):
    return request.param


@pytest.fixture(params=["green", "red"])
def replay(request, allow_empty):
    color = request.param
    record = _RECORDED[color]
    start, target, actual = record["start"], record["target"], record["actual"]
    assert target[5] == 2177 and actual[5] == {"green": 2164, "red": 2157}[color]
    cfg = for_color(_r1_relaxed_cfg(), color)
    cfg["collision_only_mode"] = allow_empty
    limits = v1_joint_limits({})
    planner = ColorPlanner(default_urdf_calibration(), limits, None, cfg)
    # Synthetic R1 scene at the measured location, not a reconstruction of the stone outline.
    planner.set_scene({
        "stone": {"kind": "stone", "color": color, "xy": planner.tcp(start)[:2], "radius_mm": 12.0},
        "destination": {"kind": "fixed", "xy": cfg["table"]["fixed_drop"]["xy"]},
        "items": [],
    })
    frames = planner.segment(start, None, cfg["close_tick"], step="合爪")
    assert frames[0] == start and target in frames and frames[-1][5] == limits[5][1] == 2833
    return _Replay(planner, frames, record, allow_empty)


class _Replay:
    def __init__(self, planner: ColorPlanner, frames: list[list[int]], record: dict, allow_empty: bool) -> None:
        self.planner, self.frames, self.allow_empty = planner, frames, allow_empty
        self.target, self.measured = record["target"], record["actual"]
        self.samples = record["samples"]
        self.actual = frames[0]
        self.sent, self.checked = [], []
        self.stop_at = frames[-1][5]

    def sort_segment(self, frames, guard, feedback):
        for q in frames[1:]:
            guard()
            assert q == self.frames[len(self.sent) + 1]  # no unchecked jump to full close
            self.sent.append(q)
            if self.stop_at < self.target[5]:
                # An earlier obstruction is counterfactual. Do not inject the
                # real 2177 readback into a run in which J6 stopped at 1781.
                self.actual = [*q[:5], min(q[5], self.stop_at)]
            elif q == self.target:
                self.actual = self.measured
            elif q[5] < self.target[5]:
                self.actual = [*q[:5], min(q[5], self.measured[5])]
            else:
                self.actual = [*self.measured[:5], min(q[5], self.stop_at)]
            feedback(q, self.sort_read())

    def sort_read(self) -> list[int]:
        return self.actual.copy()

    def feedback(self, q, actual):
        self.planner.check(actual)
        self.checked.append((q, actual))

    def close(self) -> dict:
        def pause(_seconds):
            assert self.sent[-1] == self.frames[-1], "Unexpected mid-stroke contact probe"

        return close_full_stroke(
            self, self.frames, lambda: None, self.feedback, pause=pause, allow_empty=self.allow_empty
        )


def test_measured_poses_and_sweeps(replay: _Replay) -> None:
    # Samples are not synchronized with writes. Check them in time order
    # without inventing a corresponding target or inferring contact force.
    previous = replay.frames[0]
    elapsed = -1
    assert len(replay.samples) == (20 if replay.measured[5] == 2164 else 21)
    for ms, *pose in replay.samples:
        assert ms > elapsed
        replay.planner.check(pose)
        replay.planner._sweep(np.asarray(previous), np.asarray(pose))
        previous, elapsed = pose, ms
    replay.planner.check(replay.measured)
    replay.planner._sweep(np.asarray(previous), np.asarray(replay.measured))


@pytest.mark.parametrize("stop_at", [1781, 2370], ids=["early-simulated", "late-after-replay"])
def test_simulated_resistance_keeps_full_close_target(replay: _Replay, stop_at: int) -> None:
    replay.stop_at = stop_at
    result = replay.close()
    if stop_at > replay.target[5]:
        assert (replay.target, replay.measured) in replay.checked
    else:
        assert max(actual[5] for _, actual in replay.checked) == stop_at
    assert result["actual"] == stop_at
    assert result["target"] == result["hold"] == replay.sent[-1][5] == 2833
    if replay.allow_empty:
        assert result["contact_detected"] is None
    assert not result.get("free_travel")

    # Subsequent legs start from the obstructed aperture. The first frame is
    # feedback, while every commanded frame must retain the full-close target.
    planner = replay.planner
    planner.contact = result
    z = planner.cfg["transit_z"]
    above = [*planner.tcp(replay.actual)[:2], z]
    lift = planner.segment(replay.actual, above, planner.closed, vertical=True, step="提起核验")
    lifted = [*lift[-1][:5], stop_at]
    drop = [*planner.table["fixed_drop"]["xy"], z]
    transfer = planner.segment(lifted, drop, planner.closed, step="搬运至 B 点")
    for leg in (lift, transfer):
        assert len(leg) > 1 and leg[0][5] == stop_at and all(q[5] == 2833 for q in leg[1:])


def test_recorded_free_endpoint_then_simulated_full_travel(replay: _Replay, allow_empty: bool) -> None:
    if allow_empty:
        result = replay.close()
        assert result["free_travel"] and result["contact_detected"] is False
        assert result["hold"] == result["actual"] == replay.frames[-1][5]
    else:
        with pytest.raises(EmptyGrip):
            replay.close()
    assert (replay.target, replay.measured) in replay.checked
    assert replay.sent[-1] == replay.frames[-1]


def test_feedback_lost_on_first_command_beyond_recorded_endpoint(replay: _Replay) -> None:
    read = replay.sort_read

    def lose_feedback():
        if replay.sent and replay.sent[-1][5] > replay.target[5]:
            raise RuntimeError("模拟串口失联")
        return read()

    replay.sort_read = lose_feedback
    with pytest.raises(RuntimeError, match="模拟串口失联"):
        replay.close()
    assert (replay.target, replay.measured) in replay.checked
    assert replay.sent[-2] == replay.target and replay.sent[-1][5] == 2189
