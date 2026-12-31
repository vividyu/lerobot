"""Report 14, using simulated cameras, the OEM C++ follower and its virtual AT32."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pytest

from lerobot.motors.nexarm.nexarm import CMD_READ_POS, CMD_WRITE_POS
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_collision_only_mode import _configure_relaxed_sim
from tests.robots.test_nexarm_color_joint import Scene
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _standby
from tests.robots.test_nexarm_r13_joint import PAD_BIAS, _exposure
from tests.robots.test_nexarm_vertical_joint import _Replay

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1"], indirect=True)]

STANDBY = [972, 3047, 1072, 2074, 2049, 1198]
HOVER = [1384, 1470, 2397, 2860, 2045, 1199]
SLIP = [1384, 1457, 2406, 2862, 2046, 1199]
DIP = [1384, 1454, 2402, 2862, 2045, 1199]
RESTORE = "恢复预抓高度"
ALIGN = "夹爪视觉纠偏"
# Centre the virtual jaws like TableSimulation.fixed_feedback, so that
# the physical wrist-to-stone residual equals the one on the field.
GREEN = (np.array([230.09, -177.46]) + PAD_BIAS).tolist()


@dataclass
class _Run:
    # Include partially streamed segments. An abandoned tail is never a write.
    writes: list[tuple[str, list[int], list[int]]] = field(default_factory=list)
    reads: list[tuple[int, list[int]]] = field(default_factory=list)
    views: list[tuple[int, list[int]]] = field(default_factory=list)
    streams: list[str] = field(default_factory=list)
    stop_at: int | None = None


def _round(
    rig: Scene,
    scene: TableSimulation,
    patch: pytest.MonkeyPatch,
    *,
    shoulder: int = 19,
    jitter: int = 0,
    fault: str = "",
) -> tuple[dict, _Run]:
    _standby(rig, scene)
    scene.q = STANDBY.copy()
    rig.sim.step("POSE " + " ".join(map(str, scene.q)))
    _configure_relaxed_sim(scene)
    scene.cfg["wrist"].pop("contact_center", None)
    run = _Run()
    move, capture = scene.fixed_feedback, scene.render_wrist
    transmit, write = rig.mgr.sort_segment, rig.sim.write
    remaining = 0
    recovering = False
    loaded = False
    elbow_floor = None
    phase = 0

    def actuate(step: str, goal: list[int]) -> list[int]:
        nonlocal remaining, recovering, loaded, elbow_floor, phase
        remaining -= 1
        measured = goal.copy()
        # The field poses are fixed. Only the simulated tail oscillates.
        if recovering and step in {RESTORE, ALIGN}:
            phase += 1
        shake = (0, jitter, 0, -jitter)[phase % 4]
        if step == "移至预抓高度" and not remaining:
            measured = HOVER.copy()
        elif step == ALIGN and not recovering:
            # Reproduce the measured disturbance on the first correction.
            measured = SLIP.copy()
        elif step == RESTORE:
            if not recovering or fault == "stuck":
                measured = DIP.copy()
            else:
                # The shoulder loses 19 ticks under load. The elbow follows
                # its downward command almost fully, as in both failed lifts.
                measured[1] = max(DIP[1], goal[1] - shoulder + shake)
                measured[2] = goal[2] - 2 - shake
            # Inject interruptions after the initial dip, while taking up
            # shoulder load. The first restore command is covered by R13.
            loaded = recovering and goal[1] - measured[1] >= 8
            elbow_floor = None
            recovering = True
        elif step == ALIGN:
            # Apply directional elbow loading on *every* subsequent correction.
            if elbow_floor is None:
                elbow_floor = scene.q[2] - 3
            measured[2] = max(elbow_floor, goal[2] - 19 + shake)
        result = move(step, measured)
        run.writes.append((step, goal.copy(), result.copy()))
        return result

    def observe() -> np.ndarray:
        if scene.result["step"] in {ALIGN, RESTORE, "下降至观察高度", "近距复核", "下降抓取"}:
            run.views.append((len(run.writes), scene.q.copy()))
            return _exposure(scene, decoy=False)
        return capture()

    def stream(frames: list[list[int]], guard: Callable, feedback: Callable) -> None:
        nonlocal remaining
        run.streams.append(rig.task.state["step"])
        remaining = len(frames) - 1

        def check(target: list[int], actual: list[int]) -> None:
            if fault == "estop" and loaded and run.stop_at is None:
                run.stop_at = len(rig.sim.history)
                rig.mgr.estop()
            feedback(target, actual)

        transmit(frames, guard, check)

    def usb(packet: bytes) -> int:
        if packet[4] == CMD_READ_POS:
            if fault == "serial" and loaded and run.stop_at is None:
                run.stop_at = len(rig.sim.history)
                rig.sim.drop = CMD_READ_POS
            elif run.stop_at is None:
                run.reads.append((len(run.writes), scene.q.copy()))
        return write(packet)

    patch.setattr(scene, "fixed_feedback", actuate)
    patch.setattr(scene, "render_wrist", observe)
    patch.setattr(rig.mgr, "sort_segment", stream)
    patch.setattr(rig.sim, "write", usb)
    _approve(rig, scene, [("green", GREEN)], ["green"], allow_folded_open=True)
    state = _wait(rig)
    rig.mgr._motion_thread.join(4)
    assert not rig.mgr._motion_thread.is_alive()
    assert len(run.writes) == rig.sim.history.count(CMD_WRITE_POS)
    return state, run


@pytest.mark.parametrize(("shoulder", "jitter"), [(0, 0), (9, 0), (19, 0), (19, 1), (19, 2)])
def test_loaded_shoulder_and_elbow_recover_then_reobserve(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, shoulder: int, jitter: int,  # noqa: F811
) -> None:
    state, run = _round(rig, fixed, monkeypatch, shoulder=shoulder, jitter=jitter)
    assert state["phase"] == "completed", (state["step"], state["message"])
    assert state["wrist_contact_uv"] == [319, 395]
    steps = [step for step, _, _ in run.writes]
    first = steps.index(RESTORE)
    descent = steps.index("下降至观察高度", first)
    resumed = next(i for i in range(first, descent + 1) if steps[i] != RESTORE)
    assert first < resumed <= descent < steps.index("下降抓取") < steps.index("合爪")
    # With an unloaded or lightly loaded shoulder, the stationary pair
    # already falls inside the 5 mm gate. Do not send an extra correction.
    assert run.streams.count(RESTORE) == 1
    assert run.streams.count(ALIGN) == len(state["corrections"]) == (2 if shoulder == 19 else 1)
    assert any(q == HOVER for _, q in run.reads)
    assert run.writes[first - 1][2] == SLIP
    assert (first, SLIP) in run.reads
    assert (first + 1, DIP) in run.reads
    assert all(step == RESTORE and goal[5] == SLIP[5] for step, goal, _ in run.writes[first:resumed])
    replay = _Replay(fixed)
    heights = [replay.pose(q)[2] for _, _, q in run.writes[first:descent]]
    assert min(heights) > 33, "the loaded arm reproduced the old second dip to 31 mm"
    lift_goal, lifted = run.writes[resumed - 1][1:]
    assert abs(lift_goal[1] - lifted[1] - shoulder) <= jitter
    assert round(replay.pose(lifted)[2], 1) == pytest.approx(45.0, abs=3)
    assert sum(i == resumed and q == lifted for i, q in run.views) >= 2
    if shoulder == 19:
        assert resumed < descent
        assert max(goal[2] - q[2] for step, goal, q in run.writes[resumed:descent] if step == ALIGN) == 19 + jitter
    else:
        assert resumed == descent
    assert sum(i == descent and q == run.writes[descent - 1][2] for i, q in run.views) >= 2
    assert sum(np.linalg.norm(delta) for delta in state["corrections"]) <= 18
    before_descent = replay.pose(run.writes[descent - 1][2])
    assert round(before_descent[2], 1) >= 42
    assert np.linalg.norm(np.asarray(before_descent[:2]) + PAD_BIAS - GREEN) <= 5.0
    assert fixed.grasp_attempts == fixed.release_count == 1
    (event,) = fixed.release_events
    assert event["slot_id"] == 1 and event["detached"] and event["independent_contained"]
    assert event["independent_rim_clearance_mm"] > 0


@pytest.mark.parametrize("fault", ["stuck", "serial", "estop"])
def test_restore_cannot_continue_after_an_unrecoverable_fault(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, fault: str,  # noqa: F811
) -> None:
    state, run = _round(rig, fixed, monkeypatch, fault=fault)
    assert state["phase"] in {"stopped", "error"}, state["message"]
    steps = [step for step, _, _ in run.writes]
    first = steps.index(RESTORE)
    assert (first + 1, DIP) in run.reads
    assert set(steps[first:]) == {RESTORE}
    assert fixed.grasp_attempts == fixed.release_count == 0
    if fault == "stuck":
        assert fixed.q == DIP
        assert 1 < len(steps[first:]) < 100
    else:
        assert run.stop_at is not None and rig.mgr.get_snapshot()["estop"]
        assert CMD_WRITE_POS not in rig.sim.history[run.stop_at:]
