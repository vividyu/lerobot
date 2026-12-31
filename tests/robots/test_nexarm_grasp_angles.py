"""R1 wrist orientation tests with synthetic images and no hardware."""

from __future__ import annotations

import math
import os
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend import grasp_angles, photo_planner
from studio.backend.color_planner import ColorPlanner
from studio.backend.color_sort import SortConfig, preview, validate_config
from studio.backend.color_task import check_scene, preflight
from studio.backend.sort_round import for_color
from studio.backend.table_config import fixed_template, template
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401

pytestmark = [pytest.mark.base, pytest.mark.skipif(photo_planner.mj is None, reason="requires MuJoCo")]


def profiles(*ticks: int) -> list[dict]:
    return [{"roll_tick": t, "hold_box": [168, 245, 300, 210], "verified": True} for t in ticks]


@pytest.mark.parametrize("fault", ["duplicate", "baseline", "unverified", "box", "legacy"])
def test_invalid_wrist_profiles(fault: str) -> None:
    cfg = fixed_template() if fault == "legacy" else template("r1")
    cfg["grasp_profiles"] = profiles(1707)
    if fault == "duplicate":
        cfg["grasp_profiles"] *= 2
    elif fault == "baseline":
        cfg["grasp_profiles"][0]["roll_tick"] = cfg["roll_tick"]
    elif fault == "unverified":
        cfg["grasp_profiles"][0]["verified"] = False
    elif fault == "box":
        cfg["grasp_profiles"][0]["hold_box"] = [500, 300, 200, 100]
    with pytest.raises(ValueError):
        validate_config(SortConfig.model_validate(cfg))


@pytest.mark.parametrize("color", ["green", "red", "brown"])
def test_angle_rehearsal_cannot_teach_real_rolls(color: str) -> None:
    cfg = for_color(template("r1"), color)
    previous = deepcopy(cfg)
    trial = TableSimulation(cfg, color, "angle")
    result = trial.run()
    assert result["phase"] == "completed", result["message"]
    assert result["config"] == previous == cfg
    plan = result["grasp_plan"]
    assert len(plan["candidates"]) == 5 and plan["clearance_mm"] >= 5
    assert plan["width_mm"] < plan["candidates"][0]["width_mm"]
    assert abs(plan["angle_deg"]) == pytest.approx(60, abs=0.1)
    assert trial.q[4] == plan["roll_tick"] and trial.release_count == 1


def test_nearby_is_not_touching_and_a_change_invalidates_the_angle() -> None:
    cfg = template("r1")
    cfg["grasp_profiles"] = profiles(1707)
    sim = TableSimulation(cfg)
    sim.set_stones([("green", [185, -130]), ("red", [234, -90])])
    scene, view = preview(sim.render_front(), cfg, "green")
    with pytest.raises(ValueError, match="间距不足"):
        check_scene(scene)  # Original fixed-angle behaviour.
    check_scene(scene, cfg=cfg)
    arm = ColorPlanner(sim.cal, sim.limits, None, cfg)
    chosen, _ = grasp_angles.choose(arm, sim.q, scene, lambda: None, view["board"], preflight)
    assert chosen.roll == 1707
    assert chosen.cfg["wrist"]["hold_box"] == cfg["grasp_profiles"][0]["hold_box"]
    assert chosen.cfg["wrist"]["hold_box"] != cfg["wrist"]["hold_box"]
    assert "净距不足" in chosen.grasp_plan["candidates"][0]["reason"]
    assert not sim.writes
    with pytest.raises(ValueError, match="选角记录"):
        grasp_angles.recheck(arm, scene["stone"])
    xyz = [*scene["stone"]["xy"], cfg["pick_z"]]
    pose = chosen._ik(np.asarray(xyz), math.pi / 2, chosen.roll, cfg["open_tick"], 0)
    with pytest.raises(ValueError, match="偏离"):
        grasp_angles.recheck(chosen, scene["stone"], actual=[*pose[:4], chosen.roll + 21, pose[5]])
    with pytest.raises(ValueError, match="余量"):
        grasp_angles.recheck(chosen, scene["stone"], actual=[*pose[:5], cfg["close_tick"]])
    for invalid in ({"unverified": True}, {"outline_mm": []}, {"xy": [float("nan"), 0]}):
        with pytest.raises(ValueError):
            grasp_angles.recheck(chosen, {**scene["stone"], **invalid})
    stone = deepcopy(scene["stone"])
    x0, y0 = stone["xy"]
    stone["outline_mm"] = [[x0 - y + y0, y0 + x - x0] for x, y in stone["outline_mm"]]
    with pytest.raises(ValueError, match="余量|宽度"):
        grasp_angles.recheck(chosen, stone)
    assert not sim.writes


@pytest.mark.parametrize("axis,reason", [(4, "偏离选定档位"), (5, "夹爪开度发生变化")])
def test_recheck_measured_jaws_before_first_descent(axis, reason):
    sim = TableSimulation(template("r1"), "green", "angle")
    read, actuate = sim.sort_read, sim.sort_segment
    stages = []

    def slip():
        pose = read()
        if sim.result["step"] == "下降至观察高度":
            pose[axis] += 21 if axis == 4 else 500
        return pose

    def record(frames, guard, feedback):
        stages.append(sim.result["step"])
        actuate(frames, guard, feedback)

    sim.sort_read, sim.sort_segment = slip, record
    result = sim.run()
    assert result["phase"] == "error" and reason in result["message"]
    assert "下降至观察高度" not in stages and sim.grasp_attempts == 0


@pytest.mark.parametrize("offset,reason", [(46, "间距不足"), (-63, "无可用 J5")])
def test_no_angle_no_write(offset: int, reason: str) -> None:
    cfg = template("r1")
    cfg["grasp_profiles"] = profiles(1365, 1707, 2389, 2731)
    sim = TableSimulation(cfg)
    sim.set_stones([("green", [185, -130]), ("red", [185, -130 + offset])])
    result = sim.run()
    assert result["phase"] == "error" and reason in result["message"]
    assert not sim.writes and not sim.grasp_attempts


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("segmented", [False, True])
def test_approved_roll_survives_gateway_and_real_protocol_simulation(rig, fixed, segmented):  # noqa: F811
    """The virtual OEM follower must finish at the chosen, session-only wrist setting."""
    if segmented:
        if not os.getenv("NEXARM_TEST_SEG_PACKAGE"):
            pytest.skip("Requires the synthetic R1 model")
        models = rig.task.segmenter.models
        model = models.import_model(Path(os.environ["NEXARM_TEST_SEG_PACKAGE"]).read_bytes())
        models.activate(model["id"])
    fixed.cfg["grasp_profiles"] = profiles(1707, 1365, 1536)
    original = deepcopy(fixed.cfg)
    _approve(rig, fixed, [("green", [185, -130]), ("red", [234, -90])], ["green"])
    result = _wait(rig)
    assert result["phase"] == "completed", result["message"]
    assert result["batch"]["items"][0]["state"] == "completed", result["batch"]
    plan = result["grasp_plan"]
    assert CMD_WRITE_POS in rig.sim.history and fixed.release_count == 1
    assert fixed.q[4] == plan["roll_tick"] == 1536
    rows = {p["roll_tick"]: p for p in plan["candidates"]}
    assert rows[1536]["neighbor_mm"] > 13 > rows[1707]["neighbor_mm"]
    assert math.dist(fixed.drop, fixed.destination) < 15
    assert result["config"] == original
    assert rig.task.planner.cfg["wrist"]["hold_box"] == original["grasp_profiles"][0]["hold_box"]


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_three_picks_with_profiles_keep_the_original_calibration(rig, fixed):  # noqa: F811
    fixed.cfg["grasp_profiles"] = profiles(1707, 1365, 1536)
    original = deepcopy(fixed.cfg)
    stones = [("green", [140.3, -80]), ("red", [230.3, -80]), ("brown", [185.3, -175])]
    slots = _approve(rig, fixed, stones)
    result = _wait(rig)
    assert result["phase"] == "completed", (result["message"], result["batch"])
    assert [row["state"] for row in result["batch"]["items"]] == ["completed"] * 3
    assert fixed.release_count == fixed.grasp_attempts == len(slots) == 3
    assert result["config"] == original


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("segmented", [False, True], ids=["opencv", "onnx"])
@pytest.mark.parametrize("shift_px", [0, 40], ids=["clear", "toward-neighbour"])
def test_wrist_correction_cannot_consume_collision_margin(
    rig,  # noqa: F811
    fixed,  # noqa: F811
    monkeypatch,
    segmented: bool,
    shift_px: int,
) -> None:
    """A wrist-only displacement must invalidate a formerly safe descent before closure."""
    if segmented:
        if not os.getenv("NEXARM_TEST_SEG_PACKAGE"):
            pytest.skip("Requires the synthetic R1 model")
        models = rig.task.segmenter.models
        model = models.import_model(Path(os.environ["NEXARM_TEST_SEG_PACKAGE"]).read_bytes())
        models.activate(model["id"])
    # Leave one viable approach. A wider second roll could safely avoid the
    # neighbour, hiding whether the correction itself was checked.
    fixed.cfg["grasp_profiles"] = profiles(1707)
    render = fixed.render_wrist

    def wrist():
        frame = render()
        if fixed.result["step"] != "夹爪视觉纠偏" or not shift_px:
            return frame
        # Both stationary wrist frames shift 8 mm at 0.2 mm/px. The global
        # image, neighbour, controller and collision model remain untouched.
        transform = np.float32([[1, 0, shift_px], [0, 1, 0]])
        return cv2.warpAffine(frame, transform, (640, 480), borderMode=cv2.BORDER_REPLICATE)

    monkeypatch.setattr(fixed, "render_wrist", wrist)
    _approve(rig, fixed, [("green", [185, -130]), ("red", [234, -90])], ["green"])
    result = _wait(rig)
    assert result["grasp_plan"]["roll_tick"] == 1707
    if shift_px:
        assert result["phase"] == "error" and "净距不足" in result["message"], result["message"]
        assert "邻近物体" in result["message"]
        assert fixed.grasp_attempts == fixed.release_count == 0 and not result["possible_load"]
    else:
        assert result["phase"] == "completed" and result["corrections"], result["message"]
        assert fixed.grasp_attempts == fixed.release_count == 1
