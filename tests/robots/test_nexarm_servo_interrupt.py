"""Check R1 wrist corrections on the in-memory OEM follower and synthetic cameras."""

import struct
from concurrent.futures import ThreadPoolExecutor

import pytest

from lerobot.motors.nexarm.nexarm import CMD_READ_POS, CMD_TORQUE, CMD_WRITE_POS
from studio.backend import follower_v1
from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1"], indirect=True)]
STONES = [("green", [140.3, -80]), ("red", [230.3, -80]), ("brown", [185.3, -175])]


@pytest.mark.parametrize(
    "step,height", [("夹爪视觉纠偏", None), ("下降抓取", None), ("下降抓取", 26), ("下降抓取", 14)]
)
@pytest.mark.parametrize("fault", ["estop", "feedback_loss"])
def test_r1_interrupt_during_correction_or_descent(
    rig,  # noqa: F811
    fixed,  # noqa: F811
    monkeypatch,
    step: str,
    height: int | None,
    fault: str,
) -> None:
    """Do not retry, descend or advance to another colour after a wrist-stage fault."""
    fixed.tool_offset_mm = [-6.0, 2.0]  # trigger a real wrist move outside the 5 mm tolerance
    sim = rig.sim
    write = sim.write
    writes = []
    dropped = []

    def interrupt(data: bytes) -> int:
        cmd = data[4]
        if rig.task.state["step"] == step:
            if cmd == CMD_WRITE_POS:
                # Interrupt at the old observation heights inside one continuous stroke.
                if height is not None and not writes:
                    target = list(struct.unpack("<6h", data[5:-1]))
                    if rig.task.planner.tcp(target)[2] > height:
                        return write(data)
                writes.append(len(sim.history))
                if fault == "estop" and len(writes) == 1:
                    # The C++ follower consumes this in-flight write before the
                    # host's serial call returns. A pending stop must win next.
                    sim.pause = CMD_WRITE_POS
            elif cmd == CMD_READ_POS and fault == "feedback_loss" and writes and not dropped:
                # Keep every preflight read. Suppress just the first actual
                # position reply after movement. Later communication works.
                dropped.append(len(sim.history))
                sim.drop = CMD_READ_POS
                try:
                    return write(data)
                finally:
                    sim.drop = None
        return write(data)

    monkeypatch.setattr(sim, "write", interrupt)
    _approve(rig, fixed, STONES)
    if fault == "estop":
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                _wait(rig, until_pause=True)
                assert sim.paused.is_set(), rig.task.status()["message"]
                ack = executor.submit(rig.api.post, v1.STOP)
                assert rig.mgr._estop_requested.wait(2)
            finally:
                sim.pause = None
                sim.resume.set()
            assert ack.result(timeout=5).json()["firmware"]["mode"] == "locked"
    else:
        _wait(rig)
        assert len(dropped) == 1, rig.task.status()["message"]
        assert sim.history[dropped[0]] == CMD_READ_POS

    worker = rig.mgr._motion_thread
    worker.join(5)
    assert not worker.is_alive()
    result = rig.task.status()
    if fault == "feedback_loss" and height is not None:
        # Position is sampled every third waypoint in an uninterrupted segment.
        assert 1 <= len(writes) <= 3 and writes[-1] < dropped[0]
    else:
        assert len(writes) == 1, result["message"]
    assert result["step"] == step and result["phase"] in {"stopped", "error"}
    assert not result["plan_id"] and not result["possible_load"]
    assert not fixed.grasp_attempts and not fixed.release_count
    batch = result["batch"]
    assert batch["current"] is None
    assert [item["state"] for item in batch["items"]] == ["interrupted"] * len(STONES)
    assert all(item["rechecks"] == 0 for item in batch["items"])
    assert rig.mgr.get_snapshot()["estop"]
    tail = sim.history[(dropped or writes)[0] + 1 :]
    forbidden = {CMD_WRITE_POS, CMD_TORQUE, follower_v1.RESET, follower_v1.PREPARE, follower_v1.CONFIRM}
    assert follower_v1.STOP in tail and not forbidden.intersection(tail)
    # An arriving leader packet may not take ownership after an interruption.
    stopped = sim.step("STEP 0")
    sim.step(v1.LEADER)
    later = sim.step("STEP 1000")
    assert stopped["mode"] == later["mode"] == 0
    assert stopped["moves"] == later["moves"] and stopped["pos"] == later["pos"]


def test_r1_measured_collision_blocks_further_wrist_corrections(
    rig,  # noqa: F811
    fixed,  # noqa: F811
    monkeypatch,
) -> None:
    """The first correction is safe as planned, but the encoder reports a finger at the board."""
    fixed.tool_offset_mm = [-6.0, 2.0]
    sim = rig.sim
    write = sim.write
    step = "夹爪视觉纠偏"
    # A virtual AT32 measurement, never a commanded target. With the reference
    # R1 calibration this projects a finger just inside the board surface.
    measured = [1278, 1613, 1682, 2279, 2048, 1195]
    injected = []

    def slipped(data: bytes) -> int:
        sent = write(data)
        if data[4] == CMD_WRITE_POS and rig.task.state["step"] == step and not injected:
            injected.append(len(sim.history))
            sim.step("POSE " + " ".join(map(str, measured)))
        return sent

    monkeypatch.setattr(sim, "write", slipped)
    _approve(rig, fixed, STONES)
    _wait(rig)
    worker = rig.mgr._motion_thread
    worker.join(5)
    assert not worker.is_alive()
    result = rig.task.status()
    assert injected and result["phase"] == "error", result["message"]
    assert result["step"] == step and "净距不足" in result["message"]
    risk = result["risk"]
    assert risk["ticks"] == measured and risk["distance_mm"] < 0
    assert "底板" in risk["message"] and "jaw_link" in risk["message"]
    tail = sim.history[injected[0] :]
    assert CMD_READ_POS in tail and CMD_WRITE_POS not in tail
    assert not fixed.grasp_attempts and not fixed.release_count and not result["possible_load"]


def test_r1_wrist_corrects_hover_bias_and_delivers_once(
    rig,  # noqa: F811
    fixed,  # noqa: F811
    monkeypatch,
) -> None:
    """A single biased hover exposure must cause a correction before descent."""
    stage = "夹爪视觉纠偏"
    fixed.tool_offset_mm = [-6.0, 2.0]
    publish = rig.task.publish
    render = fixed.render_wrist
    write = rig.sim.write
    observations = []
    corrections = []
    restored = []

    def wrist():
        if fixed.result["step"] == stage:
            if not observations:
                fixed.tool_offset_mm[0] -= 6.0
            observations.append(tuple(fixed.tool_offset_mm))
        return render()

    def observe(**updates) -> None:
        publish(**updates)
        servo = updates.get("wrist_servo") or {}
        if servo.get("state") == "correcting" and servo["stage"] == stage and "delta_mm" in servo:
            corrections.append((servo["stage"], len(observations), fixed.grasp_attempts))

    def correct(data: bytes) -> int:
        sent = write(data)
        if data[4] == CMD_WRITE_POS and corrections and not restored:
            # Do not clear the offset merely because the controller planned a
            # correction. Wait until a command actually crosses simulated USB.
            restored.append(fixed.grasp_attempts)
        return sent

    monkeypatch.setattr(fixed, "render_wrist", wrist)
    monkeypatch.setattr(rig.task, "publish", observe)
    monkeypatch.setattr(rig.sim, "write", correct)
    _approve(rig, fixed, STONES[:1], colors=["green"])
    result = _wait(rig)
    assert result["phase"] == "completed", result["message"]
    assert observations == [(-12.0, 2.0)] * 2
    assert corrections == [(stage, 1, 0)]
    assert restored == [0]
    assert result["batch"]["items"][0]["state"] == "completed"
    assert fixed.grasp_attempts == fixed.release_count == 1 and not result["possible_load"]
