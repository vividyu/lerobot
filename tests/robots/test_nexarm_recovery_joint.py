"""Interrupt R1 pre-positioning and loaded transfer on a C++ OEM follower, using synthetic cameras only."""

from __future__ import annotations

import math
import struct
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy as np
import pytest

from lerobot.motors.nexarm.nexarm import CMD_READ_POS, CMD_WRITE_POS
from studio.backend.color_planner import FPS
from studio.backend.photo_pose import MOTION_LIMITS
from studio.backend.table_sim import TableSimulation
from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_color_joint import Scene
from tests.robots.test_nexarm_contest_joint import _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _standby

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1"], indirect=True)]

# R1 positions the upright jaws after the shared high-standby handover.
POSITION = "接近玉石"
STONES = [("green", [218.1, -95.8]), ("brown", [162.1, -179.1])]


class _Capture:
    """Freeze the last exposure and deliver distinct 30 Hz frames during recovery."""

    def __init__(self, render: Callable[[], np.ndarray]) -> None:
        self.render = render
        self.stopped = threading.Event()
        self.frozen = 0.0
        self.resumed = 0.0
        self.exposures: set[float] = set()

    @property
    def timestamp(self) -> float:
        if self.frozen:
            return self.frozen
        now = time.perf_counter()
        if self.resumed:
            return self.resumed + int((now - self.resumed) * 30) / 30
        return now

    def next_frame(self, after: float) -> tuple[float, np.ndarray]:
        if self.resumed and self.timestamp <= after:
            time.sleep(1 / 30)
        frame = self.render()
        stamp = self.timestamp
        if self.resumed and stamp > after:
            self.exposures.add(stamp)
        return stamp, frame


def _start(rig: Scene, scene: TableSimulation, stones: list[tuple[str, list[float]]]) -> None:  # noqa: F811
    _standby(rig, scene)
    scene.q = [972, 3051, 1072, 2072, 2057, 2627]
    rig.sim.step("POSE " + " ".join(map(str, scene.q)))
    scene.table.update(contest_stones=True, contest_third="taupe")
    scene.set_stones(stones)
    saved = rig.post("calibrate", config=scene.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]
    rig.sim.step(v1.LEADER)
    accepted = rig.post(
        "auto",
        colors=[color for color, _ in stones],
        calibration_id=saved.json()["calibration_id"],
        confirmed=True,
        allow_folded_open=True,
    )
    assert accepted.status_code == 200, accepted.text[:300]


@pytest.mark.parametrize(
    ("step", "outcome"),
    [
        pytest.param(POSITION, "resume", id="two-stones"),
        pytest.param(POSITION, "estop", id="estop"),
        pytest.param(POSITION, "encoder_loss", id="encoder-loss"),
        pytest.param("搬运至 B 点", "resume", id="loaded"),
    ],
)
def test_oem_wrist_dropout(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, step: str, outcome: str  # noqa: F811
) -> None:
    """A live radio leader must not take over while the PC awaits the wrist stream."""
    loaded = step == "搬运至 B 点"
    stones = STONES[:1] if loaded else STONES
    sim = rig.sim
    front, wrist = _Capture(lambda: rig.render(True)), _Capture(lambda: rig.render(False))
    feeds = {rig.hw.front_cam: front, rig.hw.wrist_cam: wrist}
    packets: list[tuple[list[int], int]] = []
    before_pause = 10
    write = sim.write
    publish = rig.task.publish

    @contextmanager
    def acquire(idx: int) -> Iterator[_Capture]:
        yield feeds[idx]

    def observe(data: bytes) -> int:
        if data[4] == CMD_WRITE_POS and len(packets) == before_pause:
            # Only count new frames actually received before the first resumed write.
            front.resumed = wrist.resumed = 0.0
        # A second approach follows a complete intermediate pickup and release.
        # Its first command is not adjacent to the end of the interrupted leg.
        if data[4] != CMD_WRITE_POS or rig.task.state["step"] != step or fixed.release_count:
            return write(data)
        goal = list(struct.unpack("<6h", data[5:-1]))
        packets.append((goal, len(sim.history)))
        sent = write(data)
        if len(packets) == before_pause:
            wrist.frozen = time.perf_counter() - 0.8
        return sent

    def notice(**values) -> None:
        publish(**values)
        if wrist.frozen and "暂停" in str(values.get("message", "")):
            sim.paused.set()

    monkeypatch.setattr(rig, "acquire", acquire)
    monkeypatch.setattr(sim, "write", observe)
    monkeypatch.setattr(rig.task, "publish", notice)
    _start(rig, fixed, stones)
    _wait(rig, until_pause=True)
    state = rig.task.status()
    assert sim.paused.is_set() and state["phase"] == "running", state["message"]
    assert state["step"] == step and len(packets) == before_pause
    sim.step(v1.LEADER)
    time.sleep(0.1)
    last, index = packets[before_pause - 1]
    assert CMD_WRITE_POS not in sim.history[index + 1 :]
    actual = sim.step("STEP 0")["pos"]
    assert actual[:5] == last[:5]
    assert state["possible_load"] is loaded
    if loaded:
        assert fixed.grasped and fixed.grasp_attempts == 1 and not fixed.release_count
        assert actual[5] == fixed.contact_tick < last[5]
    else:
        assert actual[5] == last[5]
    # Change the simulated encoder only after the pause. A cached pose, a stale next
    # waypoint or a jump to the endpoint would exceed the 20 Hz joint step.
    actual[0 if loaded else 3] -= 24
    fixed.q = actual.copy()
    sim.step("POSE " + " ".join(map(str, actual)))
    if outcome == "estop":
        assert rig.api.post(v1.STOP).status_code == 200
    elif outcome == "encoder_loss":
        sim.drop = CMD_READ_POS
    restart = len(sim.history)
    front.resumed = wrist.resumed = time.perf_counter()
    wrist.frozen = 0.0
    # STOP revokes the page's heartbeat token before the motion worker
    # necessarily publishes its terminal state. Never pulse a stopped session.
    if outcome != "estop":
        _wait(rig)
    worker = rig.mgr._motion_thread
    worker.join(5)
    assert not worker.is_alive()
    result = rig.task.status()

    if outcome != "resume":
        assert result["phase"] in {"stopped", "error"}, result["message"]
        assert CMD_WRITE_POS not in sim.history[index + 1 :]
        assert not fixed.grasp_attempts and not fixed.release_count
        if outcome == "estop":
            snapshot = rig.mgr.get_snapshot(rig.page)
            assert snapshot["estop"] and "pulse_token" not in snapshot
        else:
            assert CMD_READ_POS in sim.history[restart:]
        return

    assert result["phase"] == "completed", result["message"]
    assert min(len(front.exposures), len(wrist.exposures)) >= 3
    resumed_at = packets[before_pause][1]
    assert CMD_WRITE_POS not in sim.history[index + 1 : resumed_at]
    assert CMD_READ_POS in sim.history[restart:resumed_at]
    previous = actual
    # Both are now ColorPlanner transfers, not legacy joint-unfold arcs.
    speed = MOTION_LIMITS["speed"]
    for goal, _ in packets[before_pause:]:
        delta = max(abs(a - b) for a, b in zip(goal[:5], previous[:5], strict=True))
        assert delta <= math.ceil(speed / FPS) + 1
        assert goal[5] == last[5]
        previous = goal
    assert fixed.grasp_attempts == fixed.release_count == len(stones)
    assert {color for color, _, _ in fixed.releases} == set(dict(stones))
    if loaded:
        grip = [
            struct.unpack("<6h", payload)[5] for cmd, payload in sim.payloads[index:] if cmd == CMD_WRITE_POS
        ]
        assert sum(a >= fixed.contact_tick > b for a, b in zip(grip, grip[1:])) == 1
        assert all(q == last[5] for q in grip[: len(grip) - grip[::-1].index(last[5])])
    slots = {slot["color"]: slot for slot in fixed.table["destinations"]}
    for color, source, xy in fixed.releases:
        assert source == dict(stones)[color]
        assert math.dist(xy, slots[color]["xy"]) < 10
