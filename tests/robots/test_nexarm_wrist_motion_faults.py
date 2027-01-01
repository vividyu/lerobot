"""Wrist correction faults on the in-memory OEM follower and synthetic cameras."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend import color_task, sort_camera
from studio.backend.table_config import fixed_template
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_collision_only_mode import _configure_relaxed_sim, _standby, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401

pytestmark = pytest.mark.base
STEP = "夹爪视觉纠偏"


def _empty_cycle() -> color_task.ColorCycle:
    arm = TableSimulation(fixed_template("r1"))
    _configure_relaxed_sim(arm)
    arm.q[5] = arm.cfg["open_tick"]
    planner = SimpleNamespace(
        grasp_plan=None, contact=None, check=lambda _pose: None, guard=None,
        tcp=lambda _pose: [*arm.pick, arm.cfg["pick_z"] + arm.cfg["hover_mm"]],
    )
    return color_task.ColorCycle(
        arm, planner, arm.cfg, {"stone": {"xy": list(arm.pick)}},
        "green", arm.cancel, arm.result.update, lambda: None, arm.front, arm.wrist,
    )


@pytest.mark.parametrize(
    "fault",
    [
        ValueError("无法规划"),
        RuntimeError("失去控制"),
        color_task.ClearanceError("碰撞"),
        color_task.MotionStallError("堵转"),
        sort_camera.CameraGap("微调中断流"),
    ],
)
def test_started_motion_never_reenters_visual_retry(monkeypatch, fault: Exception) -> None:
    cycle = _empty_cycle()
    started = []

    def fail(step, _target):
        started.append(step)
        raise fault

    monkeypatch.setattr(cycle, "_align", lambda *_: (cycle.scene, [4, 0], 5, 45))
    monkeypatch.setattr(cycle, "move", fail)
    with pytest.raises(type(fault)) as caught:
        cycle.align(cycle.bus.q)
    assert caught.value is fault and started == [STEP]
    assert not cycle.corrections and not cycle._camera_pauses


@pytest.mark.parametrize("post_action", [False, True])
def test_seven_tick_shift_still_blocks_loaded_and_post_release_recovery(monkeypatch, post_action: bool) -> None:
    cycle = _empty_cycle()
    if not post_action:
        cycle.bus.q[5] = 1781
        cycle.planner.contact = {"actual": 1781, "hold": 1890}

    def shift(*_args):
        cycle.bus.q[5] += 7

    monkeypatch.setattr(sort_camera, "wait_for_pair", shift)
    with pytest.raises(color_task.CameraRecoveryFailedError, match="姿态变化"):
        cycle._recover_at_rest(
            "夹爪复核落点" if post_action else "持物核验", sort_camera.CameraGap("断流"), post_action=post_action,
        )
    assert not cycle.bus.writes


def _green_round(rig, fixed) -> dict:
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    # A surveyed wrist, with a real >5 mm offset, exercises the moving correction branch.
    fixed.cfg["wrist"]["matrix"] = [[0, -.2], [-.2, 0]]
    fixed.tool_offset_mm = [-6., 2.]
    fixed.set_stones([("green", [185.0, -130.0])])
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200, saved.text[:300]
    request = rig.post(
        "auto", colors=["green"], confirmed=True, allow_folded_open=True,
        calibration_id=saved.json()["calibration_id"],
    )
    assert request.status_code == 200, request.text[:300]
    return _wait(rig)


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize(("axis", "reading"), [(4, 3700), (5, 1194)])
@pytest.mark.parametrize("persistent", [False, True])
def test_wrist_outlier_unwinds_before_measured_replan(
    rig, fixed, monkeypatch, axis: int, reading: int, persistent: bool,  # noqa: F811
) -> None:
    """Only a newly checked, measured path may send more commands after a bad feedback sample."""
    from backend.color_planner import ColorPlanner

    send, read, segment = rig.mgr.sort_segment, rig.mgr.sort_read, ColorPlanner.segment
    paused, samples, replans = [], [], []

    def writes() -> int:
        return rig.sim.history.count(CMD_WRITE_POS)

    def inject(frames, guard, feedback):
        if rig.task.state["step"] != STEP or paused:
            return send(frames, guard, feedback)
        start = writes()

        def corrupt(target, actual):
            if writes() == start + 2:
                paused.append(writes())
                actual = actual.copy()
                actual[axis] = reading
            feedback(target, actual)

        send(frames[:3], guard, corrupt)
        pytest.fail("bad feedback did not unwind the old segment")

    def observe():
        actual = read()
        if paused and not replans:
            if persistent:
                actual[axis] = reading
            samples.append((writes(), actual.copy()))
        return actual

    def plan(self, start, *args, **kwargs):
        if paused and kwargs.get("step") == STEP and kwargs.get("replan"):
            replans.append((writes(), list(start)))
        return segment(self, start, *args, **kwargs)

    monkeypatch.setattr(rig.mgr, "sort_segment", inject)
    monkeypatch.setattr(rig.mgr, "sort_read", observe)
    monkeypatch.setattr(ColorPlanner, "segment", plan)
    result = _green_round(rig, fixed)
    assert paused and samples and all(n == paused[0] for n, _ in samples), result["message"]
    assert not any(w["code"] == "wrist_align" for w in result["warnings"])
    if persistent:
        assert result["phase"] == "error" and result["step"] == STEP, result["message"]
        assert f"J{axis + 1}" in result["message"]
        assert writes() == paused[0] and not replans
        assert fixed.grasp_attempts == fixed.release_count == 0
    else:
        assert len(samples) >= 2 and replans == [samples[-1]]
        assert result["phase"] == "completed", result["message"]
        assert len(result["corrections"]) == fixed.grasp_attempts == fixed.release_count == 1


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("shift", [0, 6, 7, None])
def test_fast_gap_reobserves_without_spending_the_single_correction(
    rig, fixed, monkeypatch, shift: int | None,  # noqa: F811
) -> None:
    from backend import color_task, sort_camera

    capture = color_task.ColorCycle.wrist_frame
    attempts = []

    def interrupt(self, *args, **kwargs):
        if rig.task.state["step"] == STEP:
            attempts.append(rig.sim.history.count(CMD_WRITE_POS))
            if len(attempts) == 1 or shift is None:
                raise sort_camera.CameraGap("模拟腕摄断流")
        return capture(self, *args, **kwargs)

    def recover(front, wrist, cancel, control, observe, publish):
        control()
        pose = observe()
        pose[5] += shift or 0
        rig.sim.step("POSE " + " ".join(map(str, pose)))

    monkeypatch.setattr(color_task.ColorCycle, "wrist_frame", interrupt)
    if shift != 0:
        monkeypatch.setattr(sort_camera, "wait_for_pair", recover)
    result = _green_round(rig, fixed)
    # The interrupted exposure and retry precede any correction. After
    # horizontal correction the wrist must establish a new anchor before descent.
    assert len(attempts) >= 2 and attempts[0] == attempts[1], result["message"]
    if shift is None:
        assert result["phase"] == "error" and attempts == [attempts[0]] * 3
        assert rig.sim.history.count(CMD_WRITE_POS) == attempts[0]
        assert fixed.grasp_attempts == fixed.release_count == 0
    else:
        assert result["phase"] == "completed" and len(attempts) == 3, result["message"]
        assert attempts[2] > attempts[1]  # one fresh image after the move
        assert len(result["corrections"]) == fixed.grasp_attempts == fixed.release_count == 1
