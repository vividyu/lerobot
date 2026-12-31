"""R20 AT32 feedback with independent synthetic optics on the OEM C++ follower."""

from __future__ import annotations

import math
from collections.abc import Callable

import cv2
import numpy as np
import pytest

from backend import color_vision
from lerobot.motors.nexarm.nexarm import CMD_READ_POS, CMD_WRITE_POS
from studio.backend.bus_manager import ticks_to_urdf_joints
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_collision_only_mode import _configure_relaxed_sim
from tests.robots.test_nexarm_color_joint import Scene
from tests.robots.test_nexarm_contact_aim import ROSE
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _standby
from tests.robots.test_nexarm_r13_joint import ALIGN, PAD_BIAS
from tests.robots.test_nexarm_r14_joint import _Run

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1"], indirect=True)]

HOVER = [1390, 1568, 2164, 2721, 2045, 1199]
AFTER = [1390, 1559, 2186, 2725, 2045, 1199]
GREEN = np.array([201.4221621427, -163.7168560606])
# Report 20, feedback[-1].load_feedback: J2..5 before each compensation,
# followed by the settled observation. J1 and the aperture never changed.
READINGS = [
    (1566, 2163, 2721, 2045), (1566, 2163, 2721, 2045), (1566, 2163, 2721, 2045),
    (1566, 2164, 2721, 2045), (1566, 2164, 2721, 2045), (1566, 2164, 2721, 2045),
    (1566, 2170, 2721, 2046), (1565, 2171, 2721, 2045), (1565, 2179, 2722, 2046),
    (1562, 2180, 2723, 2046), (1561, 2180, 2723, 2045), (1561, 2180, 2723, 2045),
    (1561, 2180, 2723, 2046), (1561, 2180, 2723, 2045), (1561, 2183, 2723, 2046),
    (1560, 2184, 2723, 2045), (1560, 2184, 2723, 2045), (1560, 2186, 2723, 2045),
    tuple(AFTER[1:5]),
]


def _camera(scene: TableSimulation, shift_u: int) -> np.ndarray:
    """Project the physical stone, without calling any Studio wrist projection."""
    x, y, z = scene.planner.tcp(scene.q)
    joints = ticks_to_urdf_joints(scene.q, scene.cal)
    c, s = math.cos(joints["joint1"]), math.sin(joints["joint1"])
    pitch = joints["joint2"] + joints["joint3"] + joints["joint4"] - math.pi / 2
    dx, dy = scene.pick - [x, y] - PAD_BIAS
    # A radial advance of the camera sends a static stone DOWN the image.
    scale = 0.2 * (1 + (z - 43.6) / 180)
    u = -(s * dx + c * dy) / scale
    v = -(c * dx - s * dy + (z - 5) * math.tan(pitch)) / scale
    fraction = np.clip((z - 5) / 38.6, 0, 1)
    uv = [319 + u - fraction * 14 + shift_u, 396 + v - fraction * 177]
    frame = np.full((480, 640, 3), 175, np.uint8)
    return cv2.circle(frame, tuple(np.rint(uv).astype(int)), round(12.5 / scale), scene.paint, -1)


def _round(rig: Scene, scene: TableSimulation, patch: pytest.MonkeyPatch, case: str) -> tuple[dict, _Run]:
    _standby(rig, scene)
    scene.q = [972, 3047, 1072, 2074, 2049, 1199]
    rig.sim.step("POSE " + " ".join(map(str, scene.q)))
    _configure_relaxed_sim(scene)
    scene.cfg["wrist"].pop("contact_center", None)
    scene.contact_uv = np.array([315.8, 396.4])
    run = _Run()
    transmit, move = rig.mgr.sort_segment, scene.fixed_feedback
    front, wrist = scene.render_front, scene.render_wrist
    remaining = span = corrections = retakes = 0
    project = color_vision._item

    def registered(*args: object, **kwargs: object) -> dict:
        # Replay the archived global registration for this specific stone
        # instead of inheriting the simulated front camera's pixel rounding.
        item = project(*args, **kwargs)
        if item["color"] == "green" and math.dist(item["xy"], GREEN) < 2:
            if "outline_mm" in item:
                item["outline_mm"] = (np.asarray(item["outline_mm"]) + GREEN - item["xy"]).tolist()
            item["xy"] = GREEN.tolist()
        return item

    def global_frame() -> np.ndarray:
        # The virtual pads have a fixed (-4,+2) offset. Render the green
        # stone in the global camera at its archived FK registration, while
        # keeping the physical jaw/stone positions and contact test intact.
        old_pick = scene.pick
        try:
            if scene.color == "green" and not scene.release_count:
                scene.pick = old_pick - PAD_BIAS
            return front()
        finally:
            scene.pick = old_pick

    def stream(frames: list[list[int]], guard: Callable, feedback: Callable) -> None:
        nonlocal remaining, span, corrections
        remaining = span = len(frames) - 1
        if rig.task.state["step"] == ALIGN and not retakes:
            corrections += 1
        transmit(frames, guard, feedback)

    def actuate(step: str, goal: list[int]) -> list[int]:
        nonlocal remaining
        remaining -= 1
        measured = goal.copy()
        if step == "移至预抓高度" and not remaining and not scene.release_count:
            measured = HOVER.copy()
        elif step == ALIGN and not retakes:
            measured = [1390, *READINGS[round((len(READINGS) - 1) * (span - remaining - 1) / (span - 1))], 1199]
        result = move(step, measured)
        run.writes.append((step, goal.copy(), result.copy()))
        return result

    def exposure() -> np.ndarray:
        nonlocal retakes
        step = scene.result["step"]
        if scene.release_count or step not in {ALIGN, "下降至观察高度", "近距复核", "下降抓取"}:
            return wrist()
        if step == ALIGN:
            run.views.append((len(run.writes), scene.q.copy()))
            if corrections:
                retakes += 1
                if retakes == 1 and case in {"estop", "serial"}:
                    run.stop_at = len(rig.sim.history)
                    if case == "serial":
                        rig.sim.drop = CMD_READ_POS
                    else:
                        rig.mgr.estop()
        # After the archived leg, inject either a small unmodelled optical
        # offset or a persistent same-colour distractor in BOTH exposures.
        shift = {"offset": 6, "bias": 37, "decoy": 105}.get(case, 0) if retakes else 0
        return _camera(scene, shift)

    def infer(raw: np.ndarray, model: str) -> list[dict]:
        mask = cv2.inRange(raw, scene.paint, scene.paint)
        (contour,) = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        return [{"color": "green", "score": 0.96, "points": contour[:, 0].tolist()}]

    engine = rig.task.segmenter
    patch.setattr(engine, "active_wrist", lambda: "b" * 32)
    patch.setattr(engine, "prepare_active_wrist", lambda: None)
    patch.setattr(engine, "wrist_pick_colors", lambda key: ("green",))
    patch.setattr(engine, "predict_wrist", infer)
    patch.setattr(color_vision, "_item", registered)
    patch.setattr(scene, "render_front", global_frame)
    patch.setattr(scene, "render_wrist", exposure)
    patch.setattr(scene, "fixed_feedback", actuate)
    patch.setattr(rig.mgr, "sort_segment", stream)
    stones = [("green", (GREEN + PAD_BIAS).tolist())]
    if case == "two":
        stones.append(("red", ROSE))
    _approve(rig, scene, stones, [color for color, _ in stones], allow_folded_open=True)
    state = _wait(rig)
    rig.mgr._motion_thread.join(4)
    assert not rig.mgr._motion_thread.is_alive()
    assert corrections == 1, (corrections, state["message"], run.views, state.get("corrections"))
    assert len(run.writes) == rig.sim.history.count(CMD_WRITE_POS)
    first, post = run.views[0][0], run.views[2][0]
    assert run.views[:2] == [(first, HOVER)] * 2
    assert all(step == ALIGN for step, _, _ in run.writes[first:post])
    assert run.writes[post - 1][2] == AFTER
    return state, run


@pytest.mark.parametrize("case", ["offset", "two"])
def test_reproject_after_r20_leg_before_descent(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, case: str,  # noqa: F811
) -> None:
    state, run = _round(rig, fixed, monkeypatch, case)
    assert state["phase"] == "completed", (state["step"], state["message"], run.views)
    steps = [s for s, _, _ in run.writes]
    descent = steps.index("下降至观察高度")
    assert steps.index("下降抓取") > descent
    after = run.views[2][0]
    assert run.views[2:4] == [(after, AFTER)] * 2
    assert run.writes[after - 1][2] == AFTER
    if case == "offset":
        assert descent == after
        assert run.views[-2:] == [(descent, run.writes[descent - 1][2])] * 2
    before = fixed.planner.tcp(run.writes[descent - 1][2])
    assert math.dist(before[:2], GREEN) <= 2.5 and before[2] >= 42
    slots = [1, 2] if case == "two" else [1]
    assert fixed.grasp_attempts == fixed.release_count == len(slots), (state["message"], fixed.pick_error)
    assert [event["slot_id"] for event in fixed.release_events] == slots
    assert all(event["detached"] and event["independent_contained"] for event in fixed.release_events)


def test_r20_persistent_nearby_bias_cannot_be_reported_as_a_delivery(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    # An in-range 37 px bias in both images can mimic a genuine displacement.
    # It must never pass a failed contact as delivery or run another XY loop.
    state, run = _round(rig, fixed, monkeypatch, "bias")
    assert state["phase"] == "completed" and "跳过 1 项" in state["message"]
    assert fixed.release_count == 0 and not fixed.release_events and not state["possible_load"]
    assert len(state["corrections"]) <= 2 and fixed.grasp_attempts == 1
    steps = list(dict.fromkeys(step for step, _, _ in run.writes))
    assert "空夹张开" in steps and "搬运至 B 点" not in steps and "松爪" not in steps, state["message"]
    first = next(i for i, (step, _, _) in enumerate(run.writes) if step == "空夹张开")
    clearance = [fixed.planner.tcp(q) for _, _, q in run.writes[first:]]
    assert max(math.dist(p[:2], clearance[0][:2]) for p in clearance) < 1.
    assert clearance[-1][2] > 23 and fixed.q[5] == fixed.cfg["open_tick"]


@pytest.mark.parametrize("fault", ["estop", "serial", "decoy"])
def test_r20_retake_fault_never_descends(
    rig: Scene, fixed: TableSimulation, monkeypatch: pytest.MonkeyPatch, fault: str,  # noqa: F811
) -> None:
    state, run = _round(rig, fixed, monkeypatch, fault)
    assert fixed.grasp_attempts == fixed.release_count == 0
    if fault == "decoy":
        assert state["phase"] == "completed" and "跳过 1 项" in state["message"]
        assert len(run.views) >= 4 and not state["possible_load"]
        assert all(step not in {"下降至观察高度", "下降抓取", "合爪"} for step, _, _ in run.writes)
    else:
        assert state["phase"] in {"error", "stopped"}, state["message"]
        assert run.views[2] == (len(run.writes), AFTER)
        assert run.stop_at is not None and rig.mgr.get_snapshot()["estop"]
        assert CMD_WRITE_POS not in rig.sim.history[run.stop_at:]
