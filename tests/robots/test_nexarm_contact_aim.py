"""Reproduce the R1 wrist geometry, missed rose and two-stone USB round without hardware."""

from __future__ import annotations

import math
from copy import deepcopy

import cv2
import numpy as np
import pytest

from studio.backend import color_sort, color_task, color_vision, wrist_servo
from studio.backend.color_planner import ColorPlanner
from studio.backend.sort_round import for_color
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_collision_only_mode import _configure_relaxed_sim, _r1_relaxed_cfg
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _standby
from tests.robots.test_nexarm_r13_hover import stock_projection
from tests.robots.test_nexarm_vertical_joint import _trace

pytestmark = pytest.mark.base

ROSE = [162.08, -99.33]
GREEN = [229.97, -177.09]
HOVER = [1299, 1712, 1818, 2516, 2045, 1199]


def test_contact_plane_is_pick_only_and_does_not_mutate_the_survey() -> None:
    cfg = _r1_relaxed_cfg()
    original = deepcopy(cfg)
    for z, expected in [(80, [320, 240]), (45, [320, 240]), (25, [319.5, 317.5]), (5, [319, 395])]:
        view = wrist_servo.pick_view(cfg, z)
        assert view["wrist"]["center"] == expected
        assert view["wrist"]["hold_box"] == cfg["wrist"]["hold_box"]
        assert view["table"]["release"] == cfg["table"]["release"]
    assert original == cfg
    cfg["wrist"]["center"] = [301, 220]
    assert wrist_servo.pick_view(cfg, 5) is cfg
    cfg["wrist"]["contact_center"] = [310, 380]
    parsed = color_sort.validate_config(color_sort.SortConfig.model_validate(cfg))
    assert wrist_servo.pick_view(parsed, 5)["wrist"]["center"] == [310, 380]
    cfg["wrist"]["contact_center"] = [640, 480]
    with pytest.raises(ValueError, match="合爪瞄准点"):
        color_sort.validate_config(color_sort.SortConfig.model_validate(cfg))


def test_virtual_mount_does_not_follow_changes_to_operator_contact_landmark() -> None:
    """A wrong survey must not move the image to make its own test pass."""
    cfg = for_color(_r1_relaxed_cfg(), "green")
    sim = TableSimulation(cfg, "green")
    sim.planner = ColorPlanner(sim.cal, sim.limits, None, cfg)
    sim.q = [1389, 1489, 2158, 2641, 2046, 1199]  # R21 low pose
    sim.set_stones([("green", [202.25, -163.59])])
    sim.result["step"] = "下降抓取"
    first = sim.render_wrist()
    assert wrist_servo.contact_aim(sim.cfg) == [319, 395]
    sim.cfg["wrist"]["contact_center"] = [319, 324]
    assert wrist_servo.contact_aim(sim.cfg) == [319, 324]
    assert np.array_equal(first, sim.render_wrist())


@pytest.mark.parametrize(("color", "xy", "pose", "uv", "paint"), [
    ("red", ROSE, HOVER, (294, 172), (5, 0, 48)),
    ("green", GREEN, [1381, 1470, 2397, 2860, 2046, 1199], (307, 200), (25, 65, 9)),
])
def test_wrist_projection_is_independent_of_global_target_at_hover(color, xy, pose, uv, paint) -> None:
    """The same measured poses and centroids as the field captures, with synthetic pixels."""
    cfg = for_color(_r1_relaxed_cfg(), color)
    cfg["table"]["profiles"]["wrist_pick"]["board_neutral"] = True
    original = deepcopy(cfg)
    sim = TableSimulation(cfg, color)
    sim.q = pose
    scene = {
        "stone": {"kind": "stone", "xy": list(xy), "radius_mm": 19.6, "outer_radius_mm": 19.6, "color": color},
        "destination": {"kind": "fixed", "xy": cfg["table"]["fixed_drop"]["xy"], "outer_radius_mm": 40.0},
        "items": [], "tray": None, "reason": "",
    }
    planner = ColorPlanner(sim.cal, sim.limits, None, cfg)
    planner.set_scene(scene)
    frames = []

    def exposure():
        frames.append(sim.writes)
        frame = np.full((480, 640, 3), 128, np.uint8)
        return cv2.ellipse(frame, uv, (78, 49), 8, 0, 360, paint, -1)

    sim.wrist.render = exposure
    cycle = color_task.ColorCycle(
        sim, planner, cfg, scene, color, sim.cancel, sim.result.update, lambda: None, sim.front, sim.wrist,
    )
    cycle._last_hover_error = math.inf
    proposal = cycle._align(pose, xy)
    assert frames == [0] and sim.writes == 0
    planned, delta, error, z = proposal
    aim, residual = stock_projection(cycle, pose, uv)
    assert cycle._snapshot_aim["aim_uv"] == pytest.approx(aim, abs=.01)
    assert error == pytest.approx(math.hypot(*residual), abs=.15)
    assert wrist_servo.ALIGN_MM < math.hypot(*delta) <= wrist_servo.HOVER_STEP_MM
    assert delta == pytest.approx(residual, abs=.15)
    assert planned["stone"]["xy"] == pytest.approx(np.add(planner.tcp(pose)[:2], delta))
    assert z == planner.tcp(pose)[2]
    # A second global estimate cannot move the cross or hide the same residual.
    assert cycle._align(pose, planner.tcp(pose)[:2])[1] == delta
    assert frames == [0, 0] and not sim.writes
    assert cycle._pick_view(5)["wrist"]["center"] == [319, 395]
    assert cfg == original


@pytest.mark.parametrize("fault", ["none", "low", "visible", "estop", "lost", "blocked"])
def test_single_rose_observation_does_not_override_a_control_or_clearance_fault(fault: str) -> None:
    """Use the captured 4.81 mm miss rather than a perfect synthetic hover."""
    sim = TableSimulation(for_color(_r1_relaxed_cfg(), "red"), "red")
    sim.set_stones([("red", ROSE)])
    original, render = sim.sort_segment, sim.wrist.render
    segments, seen = [], []

    def blocked(*args, **kwargs):
        raise color_task.ClearanceError("模拟下降前障碍物净距不足")

    def blank():
        if sim.result["step"] == "夹爪视觉纠偏":
            seen.append(sim.writes)
            if fault == "estop":
                sim.cancel.set()
            elif fault == "lost":
                sim.pick_valid = lambda token: False
            elif fault == "blocked":
                sim.planner.check = blocked
            elif fault == "visible":
                # The virtual wrist must see the measured pitch after preload.
                from tests.robots.test_nexarm_r13_joint import _exposure
                return _exposure(sim, decoy=False)
            return np.full((480, 640, 3), 160, np.uint8)
        return render()

    def trace(frames, guard, feedback):
        step = sim.result["step"]
        segments.append((step, np.array([sim.planner.tcp(q) for q in frames])))
        original(frames, guard, feedback)
        if step == "移至预抓高度":
            sim.q = HOVER.copy() if fault != "low" else [1299, 1617, 1776, 2377, 2045, 1199]

    sim.wrist.render, sim.sort_segment = blank, trace
    result = sim.run(allow_folded_open=True)
    if fault in {"estop", "lost", "blocked"}:
        assert result["phase"] == "error", result["message"]
        assert not any(step in {"合爪", "下降抓取"} for step, _ in segments)
        assert sim.release_count == sim.grasp_attempts == 0
        assert segments[-1][0] == "移至预抓高度" and seen == [sim.writes]
        if fault == "blocked":
            assert "障碍物净距不足" in result["message"]
        return
    assert result["phase"] == "completed", result["message"]
    assert len(seen) == {"low": 0, "visible": 2, "none": 1}[fault]
    names = [s for s, _ in segments]
    assert names.count("夹爪视觉纠偏") == (2 if fault == "visible" else 0)
    assert "下降至观察高度" not in names and "近距复核" not in names
    assert sim.grasp_attempts == sim.release_count == 1
    if fault == "low":
        assert "下降抓取" not in names
        assert segments[names.index("合爪")][1][0, 2] == pytest.approx(5, abs=.4)
        return
    assert names.count("下降抓取") == 1
    down = segments[names.index("下降抓取")][1]
    if fault == "visible":
        assert seen[0] < seen[1]
        assert math.dist(down[0, :2] + sim.tool_offset_mm, ROSE) < 1
    else:
        assert math.dist(down[0, :2], ROSE) == pytest.approx(4.81, abs=.1)
    assert np.linalg.norm(down[:, :2] - down[0, :2], axis=1).max() <= 1
    assert down[-1, 2] == pytest.approx(5, abs=.4)


def test_bottom_crop_does_not_invent_a_center_from_a_previous_contour() -> None:
    cfg = _r1_relaxed_cfg()
    cfg["wrist"]["contact_center"] = [306, 398]  # earlier mount with bottom cropping
    cfg = wrist_servo.pick_view(cfg, 5)
    frame = np.full((480, 640, 3), 160, np.uint8)
    cv2.circle(frame, (306, 398), 104, (90, 15, 130), -1)
    report = color_vision.inspect_wrist(frame, "red", cfg=cfg, pick_align=True)
    assert not report["ok"] and report["reject_code"] == "clipped_or_large"
    assert report["selected"] is None
    frame.fill(160)
    cv2.circle(frame, (306, 398), 65, (90, 15, 130), -1)
    visible = color_vision.inspect_wrist(frame, "red", cfg=cfg, pick_align=True)
    assert visible["ok"] and math.dist(visible["selected"][0], [306, 398]) < 1


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("legacy", [False, True])
def test_oem_two_stones_with_low_plane_parallax(rig, fixed, monkeypatch, legacy) -> None:  # noqa: F811
    """Project the physical sightline independently from the loaded legacy survey."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    if legacy:
        fixed.contact_uv = np.array([306., 398.])
        fixed.cfg["wrist"]["contact_center"] = [306, 398]
    else:
        fixed.contact_uv = np.array([315.8, 396.4])
        fixed.cfg["wrist"].pop("contact_center")
    trace = _trace(rig, fixed, monkeypatch)
    _approve(rig, fixed, [("green", GREEN), ("red", ROSE)], ["green", "red"], allow_folded_open=True)
    state = _wait(rig)
    assert state["phase"] == "completed", (state["step"], state["message"])
    assert state["wrist_contact_uv"] == ([306, 398] if legacy else [319, 395])
    assert [e["slot_id"] for e in fixed.release_events] == [1, 2]
    assert all(e["detached"] and e["independent_contained"] for e in fixed.release_events)
    assert fixed.grasp_attempts == fixed.release_count == 2
    assert not any(w["step"] in {"下降至观察高度", "近距复核", "下降抓取"} for w in trace["wrist"])
    assert 2 <= sum(w["step"] == "夹爪视觉纠偏" for w in trace["wrist"]) <= 4
    assert trace["feedback"] and not state["possible_load"]


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_oem_rose_miss_descends_vertically_at_the_measured_pose(rig, fixed, monkeypatch) -> None:  # noqa: F811
    """Inject the recorded pose and lose the one wrist observation."""
    _standby(rig, fixed)
    _configure_relaxed_sim(fixed)
    send = fixed.fixed_feedback
    render = fixed.render_wrist
    blanks = []

    def feedback(step, target):
        if step == "移至预抓高度" and fixed.planner.tcp(target)[2] < 45.5:
            return send(step, HOVER.copy())
        return send(step, target)

    def camera():
        if fixed.result["step"] == "夹爪视觉纠偏":
            blanks.append(fixed.q.copy())
            return np.full((480, 640, 3), 160, np.uint8)
        return render()

    monkeypatch.setattr(fixed, "fixed_feedback", feedback)
    monkeypatch.setattr(fixed, "render_wrist", camera)
    trace = _trace(rig, fixed, monkeypatch)
    _approve(rig, fixed, [("red", ROSE)], ["red"], allow_folded_open=True)
    state = _wait(rig)
    assert state["phase"] == "completed", state["message"]
    assert blanks == [HOVER]
    assert any(w["code"] == "wrist_align" for w in state["warnings"])
    assert not any(s["step"] == "夹爪视觉纠偏" for s in trace["segments"])
    move = next(s for s in trace["segments"] if s["step"] == "下降抓取")
    path = np.asarray([fixed.planner.tcp(t) for t in [move["start"], *[g["q"] for g in move["goals"]]]])
    assert math.dist(path[0, :2], ROSE) == pytest.approx(4.81, abs=.1)
    assert np.ptp(path[:, :2], axis=0).max() < 1 and path[-1, 2] == pytest.approx(5, abs=.4)
    assert fixed.grasp_attempts == fixed.release_count == 1
    assert fixed.release_events[0]["slot_id"] == 2 and fixed.release_events[0]["independent_contained"]
