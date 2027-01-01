"""R28 post-release retreat over the in-memory USB / compiled OEM follower link."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pytest

from lerobot.motors.nexarm.nexarm import CMD_READ_POS, CMD_WRITE_POS
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_color_joint import Scene
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _goals, _standby
from tests.robots.test_nexarm_r1_tray_joint import _assert_independent_deliveries, _configure_curved_bowls

pytestmark = pytest.mark.base

_STONES = [("green", [159, -100]), ("red", [218, -157])]
# Encoder samples at the two segment boundaries in the 15:17 field record.
_R1_ARRIVAL = {
    "搬运至 B 点": [1776, 1733, 1945, 2693, 2052, 2326],
    "下降至释放高度": [1776, 1667, 1854, 2507, 2051, 2326],
}


def _run(rig: Scene, scene: TableSimulation, patch: pytest.MonkeyPatch, fault: str = "") -> tuple:
    _standby(rig, scene)
    _configure_curved_bowls(scene)
    scene.cfg["collision_only_mode"] = True
    scene.contact_tick = 2326  # R28 green stop. Red has not been measured.
    scene.tool_offset_mm = [-16.0, 3.0]
    scene.width_mm = 15.0
    actuate, publish, stream = scene.fixed_feedback, rig.task.publish, rig.mgr.sort_segment
    write, acquire = rig.sim.write, rig.acquire
    settled, retreats, proofs = {}, {}, {}
    commands, stop, wrist = [], [], []
    remaining = 0

    def feedback(step: str, goal: list[int]) -> list[int]:
        nonlocal remaining
        remaining -= 1
        actual = actuate(step, goal)
        if (
            remaining == 0 and scene.table["board_model"] == "u_r1"
            and scene.color == "green" and step in _R1_ARRIVAL
        ):
            actual = _R1_ARRIVAL[step].copy()
            scene.q = actual.copy()
        if step == "松爪" and goal[5] == scene.cfg["open_tick"]:
            # Same deltas as the actual run at 15:17:32. Encoder moves another
            # two J2 ticks between the end-of-opening report and vertical exit.
            actual[1] -= 2
            actual[5] += 4
            scene.q = actual.copy()
        commands.append(goal.copy())
        return actual

    @contextmanager
    def capture(index: int) -> Iterator:
        with acquire(index) as camera:
            if index == rig.hw.wrist_cam:
                wrist[:] = [camera]
            yield camera

    def report(**updates) -> None:
        publish(**updates)
        if updates.get("verification"):
            proofs[scene.color] = updates["verification"].copy()
        if updates.get("step") == "垂直撤离" and scene.color not in settled:
            pose = scene.q.copy()
            pose[1] -= 2
            scene.q = pose.copy()
            rig.sim.step("POSE " + " ".join(map(str, pose)))
            settled[scene.color] = (pose, len(commands))

    def drop_reply(packet: bytes) -> int:
        if (
            packet[4] == CMD_READ_POS and not stop and "green" in retreats
            and len(commands) >= settled["green"][1] + 6
        ):
            stop.append(len(rig.sim.history))
            rig.sim.drop = CMD_READ_POS
        return write(packet)

    def observe_segment(frames: list[list[int]], guard: Callable, check: Callable) -> None:
        nonlocal remaining
        remaining = len(frames) - 1
        state = rig.task.state
        if state["step"] in {"搬运至 B 点", "下降至释放高度"}:
            assert rig.task.planner.world._mode == 2
            assert rig.task.planner.world.release_tray is None
        if state["step"] != "垂直撤离":
            return stream(frames, guard, check)
        world = rig.task.planner.world
        begin = len(commands)
        retreats[scene.color] = (frames, begin, world._mode, world.release_tray, state["possible_load"])

        def interrupt(target: list[int], actual: list[int]) -> None:
            if fault in {"estop", "camera", "collision"} and not stop and len(commands) >= begin + 6:
                stop.append(len(rig.sim.history))
                if fault == "estop":
                    rig.mgr.estop()
                elif fault == "camera":
                    wrist[0].stopped.set()
                else:
                    patch.setattr(world, "clearance", lambda *a, **kw: (-0.001, "link5", "固定障碍物"))
            check(target, actual)

        stream(frames, guard, interrupt)

    patch.setattr(scene, "fixed_feedback", feedback)
    if fault == "camera":
        patch.setattr(rig, "acquire", capture)
    if fault == "serial":
        patch.setattr(rig.sim, "write", drop_reply)
    patch.setattr(rig.task, "publish", report)
    patch.setattr(rig.mgr, "sort_segment", observe_segment)
    _approve(rig, scene, _STONES, ["green", "red"], allow_folded_open=True)
    state = _wait(rig)
    rig.mgr._motion_thread.join(4)
    assert not rig.mgr._motion_thread.is_alive()
    assert _goals(rig) == commands
    if fault:
        assert stop, (state["step"], state["message"])
        assert CMD_WRITE_POS not in rig.sim.history[stop[0]:]
    return state, settled, retreats, proofs


@pytest.mark.parametrize("fixed", ["r1", "r2"], indirect=True)
def test_r28_two_stones_empty_retreat_from_measured_sag(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    state, settled, retreats, proofs = _run(rig, fixed, monkeypatch)
    assert state["phase"] == "completed", (state["message"], state["batch"])
    assert [item["state"] for item in state["batch"]["items"]] == ["completed", "completed"]
    assert not state["possible_load"] and not state["load_jammed"]
    assert fixed.grasp_attempts == fixed.release_count == 2
    _assert_independent_deliveries(fixed, [1, 2])
    assert list(retreats) == ["green", "red"]
    for slot, color in enumerate(retreats, 1):
        pose, settled_at = settled[color]
        frames, sent_at, mode, tray, loaded = retreats[color]
        proof = proofs[color]
        if fixed.table["board_model"] == "u_r1" and color == "green":
            assert pose == [1776, 1663, 1854, 2507, 2051, 1199]
        assert not loaded and mode == 0 and tray == slot
        assert proof["jaw_open"] and proof["delivery_status"] == "unverified"
        assert settled_at == sent_at
        assert frames[0] == pose and pose[5] == 1199
        x, y, z = fixed.planner.tcp(pose)
        path = [fixed.planner.tcp(q) for q in frames]
        assert max(math.dist(point[:2], [x, y]) for point in path) <= 1
        assert min(point[2] for point in path) >= z - 0.5
        assert path[-1][2] == pytest.approx(fixed.cfg["transit_z"], abs=1)
        assert all(q[5] <= pose[5] for q in frames)


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("fault", ["camera", "estop", "serial", "collision"])
def test_r28_no_extra_writes_after_release_fault(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, fault: str  # noqa: F811
) -> None:
    state, _, retreats, proofs = _run(rig, fixed, monkeypatch, fault)
    assert state["phase"] in {"stopped", "error"}, state["message"]
    assert not state["possible_load"] and not state["load_jammed"]
    assert not rig.task.load_marker.exists()
    assert fixed.grasp_attempts == fixed.release_cmd_count == 1
    assert list(retreats) == ["green"]
    assert not proofs
    if fault in {"estop", "serial"}:
        assert rig.mgr.get_snapshot()["estop"]
    if fault == "collision":
        assert "固定障碍物" in state["message"]
    if fault == "camera":
        assert "摄像头" in state["message"] or "双摄" in state["message"]
