"""R1 same-pose checks and continuous mineral texture, with no hardware or camera access."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from studio.backend import color_vision as vision
from studio.backend.color_task import ColorCycle
from studio.backend.table_config import fixed_template
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_wrist_align import _veined_dark_jade, _veined_projection

pytestmark = pytest.mark.base


@pytest.mark.parametrize("width", [1, 3, 5])
@pytest.mark.parametrize("direction", [(1, 0), (0, 1), (1, 1), (1, -1)])
@pytest.mark.parametrize("background", [(138, 134, 136), (2, 1, 0)])
def test_pick_uses_both_sides_of_a_gap_without_changing_delivery_checks(width, direction, background):
    cfg = fixed_template("r1")
    frame = _veined_dark_jade(circular=True)
    dx, dy = direction
    cv2.line(frame, (320 - 95 * dx, 240 - 95 * dy), (320 + 95 * dx, 240 + 95 * dy), background, width)
    pick = vision.inspect_wrist(frame, "green", cfg=cfg, pick_align=True)
    assert pick["ok"] and pick["selected"][0] == pytest.approx([320, 240], abs=4)
    assert not vision.inspect_wrist(frame, "green", cfg=cfg, delivery=True)["ok"]


@pytest.mark.parametrize("x", [307, 320])
def test_real_five_pixel_gap_through_the_center_or_off_axis(x):
    frame = _veined_dark_jade(circular=True)
    frame[150:330, x - 2 : x + 3] = 128
    report = vision.inspect_wrist(frame, "green", cfg=fixed_template(), pick_align=True)
    assert report["ok"] and report["selected"][0] == pytest.approx([320, 240], abs=4)


@pytest.mark.parametrize("color", [(128, 128, 128), (2, 1, 0)])
def test_tiny_hole_does_not_change_the_pickup_centroid(color):
    frame = _veined_dark_jade(circular=True)
    cv2.circle(frame, (320, 240), 2, color, -1)
    report = vision.inspect_wrist(frame, "green", cfg=fixed_template(), pick_align=True)
    assert report["ok"] and report["selected"][0] == pytest.approx([320, 240], abs=4)


def test_aligned_shape_requires_more_than_identical_area_and_center():
    def ellipse(x, angle):
        return cv2.ellipse2Poly((x, 250), (80, 42), angle, 0, 360, 5).reshape(-1, 1, 2)

    original = ellipse(320, 0)
    assert vision.consistent_wrist_contours(original, ellipse(328, 0))
    assert not vision.consistent_wrist_contours(original, ellipse(328, 0), max_shift_px=6)
    assert not vision.consistent_wrist_contours(original, ellipse(320, 90))


def _cycle(layout="r1"):
    sim = TableSimulation(fixed_template(layout))
    events = []
    sim.q[5] = sim.cfg["open_tick"]
    planner = SimpleNamespace(grasp_plan=None, contact=None, check=lambda q: None, tcp=lambda q: [185, -130, 45])
    cycle = ColorCycle(
        sim, planner, sim.cfg, {"stone": {"xy": list(sim.pick)}},
        "green", sim.cancel, sim.result.update, lambda: None, sim.front, sim.wrist,
        samples=SimpleNamespace(record_wrist=lambda **kwargs: events.append(kwargs)),
    )
    return sim, cycle, events


@pytest.mark.parametrize("descent", [True, False])
def test_timeout_does_not_archive_a_stale_confirmation(descent):
    # The legacy corner workstation still takes a confirmation exposure.
    sim, cycle, events = _cycle("corner")
    next_frame = sim.wrist.next_frame
    stamps = []

    def second_stale(after):
        stamps.append(after)
        if len(stamps) == 2:
            return after - 1, sim.render_wrist()
        return next_frame(after)

    sim.wrist.next_frame = second_stale
    with pytest.raises(RuntimeError, match="过期"):
        if descent:
            cycle.observe_descent()
        else:
            cycle.align(sim.q)
    first, second = events
    assert first["extra"]["pair_id"] == second["extra"]["pair_id"]
    assert first["raw_frame"] is not None and first["report"]["selected"] is not None
    assert not first["confirm_captured"] and not second["confirm_captured"]
    assert second["reject_code"] == "wrist_capture"
    assert second["raw_frame"] is second["norm_frame"] is None
    assert not sim.writes


@pytest.mark.parametrize("case", ["center", "size"])
def test_descent_retains_both_observations_and_rejects_unstable_targets(case):
    sim, cycle, events = _cycle()
    images = iter([
        _veined_dark_jade(circular=True),
        _veined_dark_jade((329, 240) if case == "center" else (320, 240),
                          circular=True, radius=72 if case == "center" else 45),
    ])
    sim.wrist.render = lambda: next(images)
    with pytest.raises(RuntimeError, match="不稳定"):
        cycle.observe_descent()
    first, second = events
    assert first["extra"]["pair_id"] == second["extra"]["pair_id"]
    assert all(record["report"]["selected"] is not None for record in events)
    assert second["reject_code"] == ("descent_drift" if case == "center" else "descent_shape")
    assert not sim.writes


@pytest.mark.parametrize("geometry", ["corner", "r1"])
@pytest.mark.parametrize("side_light", [True, False])
def test_same_veined_stone_through_lift_release_and_withdrawal(geometry, side_light):
    sim = TableSimulation(fixed_template(geometry))
    seen = {}

    def render():
        return _veined_projection(sim.render_wrist(), sim.paint, sim.result["step"], side_light, seen)

    sim.wrist.render = render
    result = sim.run()
    assert result["phase"] == "completed", (result["message"], seen)
    assert sim.grasp_attempts == sim.release_count == 1
    assert seen["试提核验"] == seen["松爪前复核"] == 45
    assert seen["夹爪复核落点"] > 45 and "确认脱爪" not in seen
    assert result["verification"]["tray_frames"] == 2 and result["verification"]["empty_frames"] == 0
    assert result["verification"]["jaw_open"] and not result["possible_load"]


@pytest.mark.parametrize(
    "step,radius,reason,released",
    [
        ("试提核验", 34, "尺寸或轮廓", False),
        ("松爪前复核", 34, "持物不一致", False),
        ("夹爪复核落点", 84, "尺寸或轮廓", True),
    ],
)
def test_same_center_swap_during_transport_or_landing_is_not_success(step, radius, reason, released):
    sim = TableSimulation(fixed_template("r1"))
    calls = 0

    def render():
        nonlocal calls
        image = sim.render_wrist()
        if sim.result["step"] == step:
            calls += 1
            if calls == 2:
                mask = np.all(image == sim.paint, axis=2)
                uv, r = cv2.minEnclosingCircle(cv2.findNonZero(mask.astype(np.uint8)))
                center = tuple(map(round, uv))
                cv2.circle(image, center, round(r) + 3, (175, 175, 175), -1)
                cv2.circle(image, center, radius, sim.paint, -1)
        return image

    sim.wrist.render = render
    result = sim.run()
    assert result["phase"] == "error" and reason in result["message"], result["message"]
    assert calls == 2 and sim.release_count == int(released)
    assert result["possible_load"] is (not released)
    assert not (result.get("verification") or {}).get("cleared")
