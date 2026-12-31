"""R19 horizontal tail on the OEM simulator. Only the initial pair was recorded."""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

from lerobot.motors.nexarm.nexarm import CMD_READ_POS, CMD_WRITE_POS
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_collision_only_mode import _configure_relaxed_sim
from tests.robots.test_nexarm_color_joint import Scene
from tests.robots.test_nexarm_contact_aim import ROSE
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _standby
from tests.robots.test_nexarm_r13_joint import ALIGN, PAD_BIAS, _exposure
from tests.robots.test_nexarm_r14_joint import _Run

pytestmark = [pytest.mark.base, pytest.mark.parametrize("fixed", ["r1"], indirect=True)]

HOVER = [1391, 1568, 2165, 2723, 2045, 1199]
TAIL = [1391, 1562, 2182, 2725, 2045, 1199]
GREEN = np.array([201.3284, -163.4899])
# R19 is a telemetry poll, not a trace of individual bus packets. Reproduce
# its dip, recovery and final 2 ticks of play over simulated feedback over a single new smooth trajectory.
JOINTS = [
    (1566, 2164, 2723), (1566, 2164, 2723), (1566, 2164, 2723),
    (1566, 2165, 2723), (1566, 2168, 2723), (1566, 2172, 2723),
    (1565, 2172, 2724), (1565, 2176, 2724), (1562, 2180, 2724),
] + [(1562, 2180, 2724)] * 5 + [(1562, 2181, 2724), (1562, 2182, 2725)]


def _round(
    rig: Scene, scene: TableSimulation, patch: pytest.MonkeyPatch, scenario: str,
    *, recorded: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[dict, _Run]:
    _standby(rig, scene)
    scene.q = [972, 3047, 1072, 2074, 2049, 1199]
    rig.sim.step("POSE " + " ".join(map(str, scene.q)))
    _configure_relaxed_sim(scene)
    scene.cfg["wrist"].pop("contact_center", None)
    scene.contact_uv = np.array([318.55, 395.44])  # Same synthetic optics as _exposure on the second pick.
    run = _Run()
    transmit, move, capture = rig.mgr.sort_segment, scene.fixed_feedback, scene.render_wrist
    remaining = span = corrections = retakes = 0
    reports = []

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
            measured = HOVER.copy()
            measured[1:4] = JOINTS[round((len(JOINTS) - 1) * (span - remaining - 1) / (span - 1))]
        actual = move(step, measured)
        run.writes.append((step, goal.copy(), actual.copy()))
        return actual

    def wrist() -> np.ndarray:
        nonlocal retakes
        if scene.release_count or scene.result["step"] not in {ALIGN, "下降至观察高度", "下降抓取", "近距复核"}:
            return capture()
        if scene.result["step"] == ALIGN:
            run.views.append((len(run.writes), scene.q.copy()))
            if recorded is not None and not corrections:
                return recorded[len(run.views) - 1].copy()
            if corrections:
                retakes += 1
                if retakes == 1:
                    reports.append(rig.task.state["motion_feedback"][-1])
                if retakes == 1 and scenario in {"estop", "serial"}:
                    run.stop_at = len(rig.sim.history)
                    if scenario == "serial":
                        rig.sim.drop = CMD_READ_POS
                    else:
                        rig.mgr.estop()
                        if recorded is not None:
                            raise RuntimeError("No post-correction exposure in the recording")
        frame = _exposure(scene, decoy=False)
        if scenario == "offset" and retakes:
            # The same encoder readings can hide an extra millimetre of
            # mechanical deflection. Keep the projection offset through descent.
            frame = np.roll(frame, (5, 4), axis=(0, 1))
        if scenario == "unstable" and retakes and retakes % 2 == 0:
            frame = np.roll(frame, 16, axis=1)
        return frame

    def infer(raw: np.ndarray, model: str) -> list[dict]:
        # Exercise the deployed two-frame path with synthetic segmentations.
        mask = cv2.inRange(raw, np.array(scene.paint, np.uint8), np.array(scene.paint, np.uint8))
        (contour,) = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        return [{"color": "green", "score": 0.96, "points": contour[:, 0].tolist()}]

    engine = rig.task.segmenter
    # Synthetic optics include the virtual AT32 pad bias. The recorded
    # exposures already include their real offset from the registered target.
    green = GREEN
    if recorded is None:
        green = GREEN + PAD_BIAS
        patch.setattr(engine, "active_wrist", lambda: "b" * 32)
        patch.setattr(engine, "prepare_active_wrist", lambda: None)
        patch.setattr(engine, "wrist_pick_colors", lambda key: ("green",))
        patch.setattr(engine, "predict_wrist", infer)
    patch.setattr(scene, "fixed_feedback", actuate)
    patch.setattr(scene, "render_wrist", wrist)
    patch.setattr(rig.mgr, "sort_segment", stream)
    stones = [("green", green.tolist())]
    if scenario == "two":
        stones.append(("red", ROSE))
    _approve(rig, scene, stones, [color for color, _ in stones], allow_folded_open=True)
    result = _wait(rig)
    rig.mgr._motion_thread.join(4)
    assert not rig.mgr._motion_thread.is_alive()
    assert len(run.writes) == rig.sim.history.count(CMD_WRITE_POS)
    assert corrections == 1, (corrections, result["message"], run.views, run.writes[-1:])
    assert reports and reports[0]["step"] == ALIGN and reports[0]["tail_recheck"] is True, result["message"]
    assert reports[0]["actual"] == TAIL
    return result, run


@pytest.mark.parametrize("scenario", ["aligned", "offset"])
def test_r19_recheck_at_tail_before_descent(rig, fixed, monkeypatch, scenario):  # noqa: F811
    result, run = _round(rig, fixed, monkeypatch, scenario)
    assert result["phase"] == "completed", (result["step"], result["message"], run.views)
    steps = [s for s, _, _ in run.writes]
    descent = steps.index("下降至观察高度")
    assert descent < steps.index("下降抓取") < steps.index("合爪")
    tail_at = run.views[2][0]
    assert run.views[2:4] == [(tail_at, TAIL)] * 2
    assert run.views[-2:] == [(descent, run.writes[descent - 1][2])] * 2
    assert math.dist(fixed.planner.tcp(TAIL)[:2], GREEN) < 2
    # The offset here is about one millimetre. It no longer costs another move.
    assert tail_at == descent
    assert fixed.grasp_attempts == fixed.release_count == 1
    (event,) = fixed.release_events
    assert event["slot_id"] == 1 and event["detached"] and event["independent_contained"]


def test_r19_tail_recheck_does_not_transfer_to_rose(rig, fixed, monkeypatch):  # noqa: F811
    result, run = _round(rig, fixed, monkeypatch, "two")
    assert result["phase"] == "completed", (result["step"], result["message"], run.views)
    assert [event["slot_id"] for event in fixed.release_events] == [1, 2], (result["message"], fixed.pick_error)
    assert all(event["detached"] and event["independent_contained"] for event in fixed.release_events)
    assert not any(row.get("tail_recheck") for row in result["motion_feedback"])
    assert fixed.grasp_attempts == fixed.release_count == 2 and not result["possible_load"]


@pytest.mark.parametrize("fault", ["estop", "serial", "unstable"])
def test_r19_unstable_pair_skips_but_hard_fault_stops_all_writes(rig, fixed, monkeypatch, fault):  # noqa: F811
    result, run = _round(rig, fixed, monkeypatch, fault)
    assert fixed.grasp_attempts == fixed.release_count == 0
    if fault == "unstable":
        assert result["phase"] == "completed" and "跳过 1 项" in result["message"]
        assert run.views[-2:] == [(run.views[-1][0], TAIL)] * 2
        assert all(step not in {"下降抓取", "合爪"} for step, _, _ in run.writes)
        assert not result["possible_load"]
    else:
        assert result["phase"] in {"error", "stopped"}, result["message"]
        assert run.views[-1] == (len(run.writes), TAIL)
        assert run.stop_at is not None and rig.mgr.get_snapshot()["estop"]
        assert CMD_WRITE_POS not in rig.sim.history[run.stop_at:]


@pytest.mark.skipif(not os.getenv("NEXARM_WRIST_R17_PACKAGE"), reason="Needs local wrist ONNX package")
def test_r19_field_pair_reaches_new_exposure_without_blind_descent(rig, fixed, monkeypatch):  # noqa: F811
    root = Path(__file__).resolve().parents[2] / "studio/data/vision_samples/2026-12-31"
    first = root / "154153_642_00627ed4/raw_wrist.png"
    confirm = root / "154153_642_62da6c33/raw_wrist.png"
    if not first.exists() or not confirm.exists():
        pytest.skip("Needs local 15:41:53 pregrasp images")
    frames = (cv2.imread(str(first)), cv2.imread(str(confirm)))
    assert all(frame is not None for frame in frames)
    engine = rig.task.segmenter
    model = engine.models.import_model(Path(os.environ["NEXARM_WRIST_R17_PACKAGE"]).read_bytes())
    engine.models.activate(model["id"], engine.prepare_loaded_wrist, target="wrist")
    assert engine.wrist_pick_colors(model["id"]) == ("green",)
    infer = engine.predict_wrist
    seen = []

    def record(image: np.ndarray, key: str) -> list[dict]:
        objects = infer(image, key)
        if any(obj["color"] == "green" for obj in objects):
            seen.append(image.copy())
        return objects

    monkeypatch.setattr(engine, "predict_wrist", record)
    fixed.cfg["table"]["profiles"]["wrist_pick"]["board_neutral"] = True
    result, run = _round(rig, fixed, monkeypatch, "estop", recorded=frames)
    assert len(seen) == 2 and all(np.array_equal(a, b) for a, b in zip(seen, frames, strict=True))
    assert [q for _, q in run.views] == [HOVER, HOVER, TAIL], result["message"]
    assert run.stop_at is not None and rig.mgr.get_snapshot()["estop"]
    assert CMD_WRITE_POS not in rig.sim.history[run.stop_at:]
    assert fixed.grasp_attempts == fixed.release_count == 0
