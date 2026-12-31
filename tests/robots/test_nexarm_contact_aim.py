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
def test_legacy_oblique_camera_does_not_chase_the_cross_at_hover(color, xy, pose, uv, paint) -> None:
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
    planned, delta, _, z = cycle._align(pose, xy)
    assert frames == [0, 0] and sim.writes == 0
    assert 0 < math.hypot(*delta) <= 8
    assert math.dist(planned["stone"]["xy"], xy) < 1
    assert z == planner.tcp(pose)[2]
    assert cycle._pick_view(5)["wrist"]["center"] == [319, 395]
    assert cfg == original


@pytest.mark.parametrize("fault", ["none", "low", "recovered", "estop", "lost", "blocked"])
def test_missed_rose_levels_before_descent_and_never_overrides_a_fault(fault: str) -> None:
    """Use the captured 4.81 mm miss rather than a perfect synthetic hover."""
    sim = TableSimulation(for_color(_r1_relaxed_cfg(), "red"), "red")
    sim.set_stones([("red", ROSE)])
    original, render = sim.sort_segment, sim.wrist.render
    segments, seen = [], []

    def blank():
        if sim.result["step"] == "夹爪视觉纠偏" and (fault != "recovered" or len(seen) < 3):
            seen.append(sim.writes)
            return np.full((480, 640, 3), 160, np.uint8)
        return render()

    def trace(frames, guard, feedback):
        step = sim.result["step"]
        segments.append((step, np.array([sim.planner.tcp(q) for q in frames])))
        original(frames, guard, feedback)
        if step == "移至预抓高度":
            sim.q = HOVER.copy() if fault != "low" else [1299, 1617, 1776, 2377, 2045, 1199]
        if step == "夹爪视觉纠偏":
            if fault == "estop":
                sim.cancel.set()
            if fault == "lost":
                sim.pick_valid = lambda token: False
            if fault == "blocked":
                sim.q = HOVER.copy()

    sim.wrist.render, sim.sort_segment = blank, trace
    result = sim.run(allow_folded_open=True)
    if fault in {"estop", "lost", "blocked"}:
        assert result["phase"] == "error", result["message"]
        assert not any(step in {"合爪", "下降抓取"} for step, _ in segments)
        assert sim.release_count == sim.grasp_attempts == 0
        assert segments[-1][0] == "夹爪视觉纠偏"
        return
    assert result["phase"] == "completed", result["message"]
    assert len(seen) >= 3 and len(set(seen[:3])) == 1
    names = [s for s, _ in segments]
    i = names.index("夹爪视觉纠偏")
    if fault == "low":
        # The existing open-jaw recovery lifts in place before observing.
        lift = segments[i-1][1]
        assert lift[-1, 2] - lift[0, 2] > 35 and np.ptp(lift[:, :2], axis=0).max() < 1
    if fault == "recovered":
        assert sim.grasp_attempts == sim.release_count == 1
        assert sim.pick_error <= 2.5
        return
    # This simulated tool has a hidden (-4,+2) mm bias. Global-only
    # correction cannot see it. Completed commands do not prove delivery.
    assert sim.release_count == 0 and "未检测到玉石落盘" in result["message"]
    assert names[i+1:i+3] == ["下降至观察高度", "下降抓取"]
    shift = segments[i][1]
    down = np.vstack([segments[i+1][1], segments[i+2][1]])
    assert segments[i+1][1][-1, 2] == pytest.approx(26, abs=.4)
    assert math.dist(shift[0, :2], ROSE) == pytest.approx(4.81, abs=.1)
    assert np.ptp(shift[:, 2]) < 1 and math.dist(shift[-1, :2], ROSE) < 1
    assert np.linalg.norm(down[:, :2] - down[0, :2], axis=1).max() <= 1
    assert down[-1, 2] == pytest.approx(5, abs=.4)


def test_bottom_crop_needs_one_supported_match_and_visible_center() -> None:
    cfg = _r1_relaxed_cfg()
    cfg["wrist"]["contact_center"] = [306, 398]  # earlier mount with bottom cropping
    cfg = wrist_servo.pick_view(cfg, 5)
    full = cv2.circle(np.zeros((480, 640), np.uint8), (320, 240), 85, 255, -1)
    contour = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
    ref = wrist_servo.Reference.at_hover(((None, contour, {}),), [ROSE], ROSE)
    frame = np.full((480, 640, 3), 160, np.uint8)
    cv2.circle(frame, (306, 398), 104, (90, 15, 130), -1)
    report = color_vision.inspect_wrist(frame, "red", cfg=cfg, pick_align=True)
    assert not report["ok"] and report["reject_code"] == "clipped_or_large"
    for flaw in ("hole", "second", "split", "shape"):
        bad = deepcopy(report)
        if flaw == "hole":
            bad["masks"]["merged"][390:410, 290:320] = 0
        elif flaw == "second":
            bad["candidates"].append({"status": "valid"})
        elif flaw == "split":
            bad["candidates"][0]["failed_checks"].append(("split", "接缝"))
        else:
            bad["masks"]["merged"][:, :285] = 0
        assert not ref.match_lower_edge(bad, cfg)
    assert ref.match_lower_edge(report, cfg)
    assert math.dist(report["selected"][0], [306, 398]) < 1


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
    # Two stationary exposures per stone at both observation heights.
    for step in ("下降至观察高度", "下降抓取"):
        assert sum(w["step"] == step for w in trace["wrist"]) >= 4
    assert trace["feedback"] and not state["possible_load"]


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_oem_rose_miss_reacquires_after_level_move(rig, fixed, monkeypatch) -> None:  # noqa: F811
    """Inject the recorded pose at AT32, lose three frames, then regain sight."""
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
        if fixed.result["step"] == "夹爪视觉纠偏" and len(blanks) < 3:
            blanks.append(fixed.q.copy())
            return np.full((480, 640, 3), 160, np.uint8)
        return render()

    monkeypatch.setattr(fixed, "fixed_feedback", feedback)
    monkeypatch.setattr(fixed, "render_wrist", camera)
    trace = _trace(rig, fixed, monkeypatch)
    _approve(rig, fixed, [("red", ROSE)], ["red"], allow_folded_open=True)
    state = _wait(rig)
    assert state["phase"] == "completed", state["message"]
    assert blanks == [HOVER] * 3
    assert any(w["code"] == "wrist_align" for w in state["warnings"])
    move = next(s for s in trace["segments"] if s["step"] == "夹爪视觉纠偏")
    path = np.asarray([fixed.planner.tcp(t) for t in [move["start"], *[g["q"] for g in move["goals"]]]])
    assert math.dist(path[0, :2], ROSE) > 4 and math.dist(path[-1, :2], ROSE) < 1
    assert np.ptp(path[:, 2]) < 1 and path[:, 2].min() > 40
    assert fixed.grasp_attempts == fixed.release_count == 1
    assert fixed.release_events[0]["slot_id"] == 2 and fixed.release_events[0]["independent_contained"]
