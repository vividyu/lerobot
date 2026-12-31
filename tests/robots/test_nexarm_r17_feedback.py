"""Read archived R1 measurements and drive only the in-memory motion interface."""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
import pytest

from studio.backend import color_vision, wrist_servo
from studio.backend.hover_load import HoverLoad, INCREMENT, MAX_LEAD
from studio.backend.sort_paths import ClearanceError
from tests.robots.test_nexarm_r13_hover import LIFT, ROOT, STEP, setup, stone

pytestmark = pytest.mark.base


def _archive(number):
    folder = ROOT.parents[1] / "docs/review/附件"
    path = next(folder.glob(f"{number}-*.json"), None)
    if path is None:
        pytest.skip("Local R1 feedback archive absent")
    return json.loads(path.read_text(encoding="utf8"))


@pytest.mark.parametrize("number", [15, 16])
def test_recorded_side_play_does_not_consume_the_hover_plane(number):
    trace = _archive(number)
    task, _, _ = setup()
    p = task.planner
    hover, side, _ = trace["motion_feedback"][-3:]
    # In 16 the final idle read changed J5/J6 by one tick. In 15 the
    # archived leg already starts after the old controller replanned.
    start = side["legs"][0]["from_ticks"] if number == 16 else hover["actual"]
    assert start[:4] == hover["actual"][:4]
    goal = side["nominal_xyz_mm"]
    frames = p.segment(start, goal, side["nominal_ticks"][5], step=STEP, vertical=True)
    assert frames[-1] == side["nominal_ticks"]
    gap = side["error_ticks"]
    control = HoverLoad(p, False, 45.)
    poses = [start]

    def stream(segment, guard, check):
        for i, cmd in enumerate(segment[1:], 1):
            guard()
            if poses[-1][2] <= start[2]:
                assert cmd[1] >= start[1] and cmd[3] == start[3]
            actual = cmd.copy()
            actual[1] += gap[1]
            actual[2] = max(side["actual"][2], cmd[2] + gap[2])
            actual[3] = max(start[3], cmd[3] + gap[3])
            poses.append(actual)
            if i == 1 or i % 3 == 0 or i == len(segment) - 1:
                check(cmd, actual)

    control.run(frames, stream, task.guard, lambda _, q: p.check(q), lambda: poses[-1],
                lambda _: None, lambda *_: None)
    assert control.interrupted and control.history
    assert all(row["anchor_xyz_mm"] == p.tcp(start) for row in control.history)
    assert max(row["target"][2] - row["actual"][2] for row in control.history) >= abs(gap[2])
    track = [p.tcp(q) for q in poses]
    assert min(v[2] for v in track) >= 42.
    assert abs(track[-1][2] - goal[2]) < .8
    assert math.dist(track[-1][:2], trace["stone_xy_mm"]) < 1.


@pytest.mark.parametrize("number", [15, 16])
def test_field_fk_and_recorded_load_windows(number):
    trace = _archive(number)
    task, sim, _ = setup()
    p = task.planner
    hover, side, lift = trace["motion_feedback"][-3:]
    for row in (hover, side, lift):
        assert p.tcp(row["actual"]) == pytest.approx(row["measured_xyz_mm"], abs=.1)
    assert len(trace["samples"]) == (198 if number == 15 else 0)
    for _, _, q, xyz in trace["samples"]:
        assert p.tcp(q) == pytest.approx(xyz, abs=.1)

    start = hover["actual"]
    slipped = side["actual"]
    anchor = p.tcp(slipped)[:2]
    old_end = p.tcp(lift["actual"])[:2]
    old_drift = math.dist(anchor, old_end)
    assert old_drift == pytest.approx(3.00 if number == 15 else 1.53, abs=.01)
    errors = [math.dist(trace["stone_xy_mm"], p.tcp(q)[:2]) for q in (start, slipped, lift["actual"])]
    assert errors[0] < errors[1] < errors[2]
    assert HoverLoad(p, False, 45.).needs_feedback(start, side["target"], slipped)
    windows = lift["load_feedback"]
    assert len(windows) == 8
    assert all(p.tcp(w["actual"])[2] == pytest.approx(w["z_mm"], abs=.1) for w in windows)
    # The actual in each archived window PRECEDES its command. Difference
    # against the following observation, not the same row, is the load trace.
    offsets = [np.subtract(after["actual"], w["target"]).tolist()
               for w, after in zip(windows, [*windows[1:], lift], strict=True)]
    assert min(d[1] for d in offsets) == (-17 if number == 15 else -18)
    frames = p.segment(slipped, [*anchor, 45.], slipped[5], step=LIFT, vertical=True)
    controller = HoverLoad(p, True, 45.)
    measured = []
    sent = []

    def stream(segment, guard, check):
        for i, cmd in enumerate(segment[1:], 1):
            guard()
            if not sent:
                q = windows[0]["actual"].copy()  # Force the observed dip.
            else:
                # From here on these are synthetic responses to NEW targets.
                d = offsets[min((len(sent) - 1) // 3, len(offsets) - 1)]
                q = cmd.copy()
                for j in (1, 2, 3):
                    q[j] += d[j]
                q[1] = max(q[1], slipped[1] - 2)
                q[3] = min(q[3], slipped[3])
            sent.append(cmd)
            measured.append(q)
            if i == 1 or i % 3 == 0 or i == len(segment) - 1:
                check(cmd, q)

    controller.run(frames, stream, task.guard, lambda _, q: p.check(q), lambda: measured[-1],
                   lambda _: None, lambda *_: None)
    assert controller.history and not sim.writes
    assert all(row["anchor_xyz_mm"] == p.tcp(slipped) for row in controller.history)
    assert all(abs(v) <= MAX_LEAD for row in controller.history for v in row["compensation_ticks"])
    assert np.max(np.abs(np.diff([slipped, *sent], axis=0))) <= INCREMENT
    assert all(q[5] == slipped[5] for q in sent)
    assert sent[0][1] > slipped[1] and sent[0][2] == slipped[2]
    for q, response in zip(sent[1:], measured[:-1], strict=True):
        if response[1] <= slipped[1]:
            assert q[2] >= slipped[2]
    track = [p.tcp(q) for q in measured]
    assert min(v[2] for v in track) >= windows[0]["z_mm"]
    assert track[-1][2] == pytest.approx(45, abs=.7)
    assert math.dist(track[-1][:2], anchor) < min(.8, old_drift / 2)


def test_report_15_reobserves_after_drift_and_only_proposes_a_converging_step():
    trace = _archive(15)
    data = ROOT / "studio/data"
    a, b, c = trace["wrist_samples"]
    files = [data / "vision_samples/2026-12-31" / name / "raw_wrist.png" for name in (b, a, c)]
    files.append(data / "auto_capture/2026-12-31/wrist/133946_777939_failure_65486e93.png")
    if not all(path.exists() for path in files):
        pytest.skip("Local R1 wrist recordings absent")
    shots = iter(files)
    task, sim, _ = setup()
    xy = trace["stone_xy_mm"]
    task.reviewed["stone"]["xy"] = task.scene["stone"]["xy"] = xy
    task.planner.set_scene(task.scene)
    task._last_hover_error = math.inf
    sim.wrist.render = lambda: cv2.imdecode(np.fromfile(next(shots), np.uint8), cv2.IMREAD_COLOR)
    sim.q = trace["motion_feedback"][-3]["actual"]
    _, delta, task._last_hover_error, _ = task._align(sim.q, xy)
    assert delta == pytest.approx(trace["proposed_delta"], abs=.02)
    previous = task._hover_estimate.copy()
    task.corrections.append(delta)
    task._confirm_hover = True
    sim.q = trace["motion_feedback"][-1]["actual"]
    # R20 maps this pair to within 2.06 mm of the previous estimate.
    # A larger residual is credible here: real encoder drift was outward.
    start = task.planner.tcp(sim.q)[:2]
    assert math.dist(start, xy) > task._last_hover_error
    _, move, error, _ = task._align(sim.q, xy)
    assert error > task._last_hover_error
    assert math.dist(previous, task._hover_estimate) == pytest.approx(2.055, abs=.05)
    assert math.dist(xy, task._hover_estimate) < wrist_servo.GLOBAL_POSITION_MM
    assert math.hypot(*move) <= wrist_servo.HOVER_STEP_MM
    assert math.dist(np.add(start, move), xy) < 2.3 < math.dist(start, xy)
    assert next(shots, None) is None and not sim.writes


def test_lateral_drift_despite_positive_projection_requires_two_fresh_views():
    task, sim, _ = setup()
    start = sim.q.copy()
    sim.q[0] += 6
    displacement = np.subtract(task.planner.tcp(sim.q)[:2], task.planner.tcp(start)[:2])
    # Positive projection, yet a larger residual after cross-axis travel.
    delta = np.array([-displacement[1], displacement[0]]) + displacement * .2
    assert delta @ displacement > 0
    assert not wrist_servo.reversed_xy(task.planner.tcp(start), task.planner.tcp(sim.q), delta)
    task._after_horizontal(start, sim.q, delta.tolist(), 45., STEP)
    assert task._confirm_hover and not sim.writes


@pytest.mark.parametrize("delta", [(1.2, 3.5), (.35, 2.8)])
def test_off_axis_pair_cannot_drive_farther_from_the_independent_grasp_origin(monkeypatch, delta):
    task, sim, _ = setup()
    sim.q = [1380, 1565, 2172, 2727, 2045, 1198]
    x, y, z = task.planner.tcp(sim.q)
    xy = [x + 3, y]
    task.scene["stone"]["xy"] = task.reviewed["stone"]["xy"] = xy
    task.planner.set_scene(task.scene)
    task._last_hover_error = 4.
    task._hover_estimate = xy
    task._hover_z = z
    task._hover_uv = [320, 240]
    task._hover_tilt = task._wrist_tilt(sim.q)
    task._confirm_hover = True
    task.corrections = [[3., 0.]]
    sim.wrist.render = lambda: stone(320, 240)
    inspect = color_vision.correction_report
    calls = []

    def cross_axis(*args, **kwargs):
        measurement, contour = inspect(*args, **kwargs)
        calls.append(sim.writes)
        return {**measurement, "delta": list(delta)}, contour

    monkeypatch.setattr(color_vision, "correction_report", cross_axis)
    assert math.dist(np.multiply(.85, delta), [3., 0.]) > 3.
    if delta[0] < .5:
        with pytest.raises(wrist_servo.ReobserveError, match="重新观察"):
            task._align(sim.q, xy)
    else:
        _, move, _, _ = task._align(sim.q, xy)
        assert math.dist(move, [3., 0.]) < 3.
    assert calls == [0, 0] and sim.writes == 0


def test_inward_correction_waits_for_shoulder_to_support_the_elbow():
    task, _, _ = setup()
    p = task.planner
    start = [1380, 1565, 2172, 2727, 2045, 1198]
    x, y, z = p.tcp(start)
    goal = [x - 4., y + 4., z]
    plan = p.segment(start, goal, start[5], step=STEP, vertical=True)
    control = HoverLoad(p, False, 45.)
    measured = [start]

    def stream(segment, guard, check):
        for i, cmd in enumerate(segment[1:], 1):
            guard()
            if measured[-1][1] <= start[1]:
                assert cmd[2] >= start[2]
            q = cmd.copy()
            q[1] = max(start[1] - 2, q[1] - 8)
            q[2] -= 2
            q[3] = min(start[3], q[3] + 3)
            measured.append(q)
            if i == 1 or i % 3 == 0 or i == len(segment) - 1:
                check(cmd, q)

    control.run(plan, stream, task.guard, lambda _, q: p.check(q), lambda: measured[-1],
                lambda _: None, lambda *_: None)
    assert min(p.tcp(q)[2] for q in measured) >= 42.
    assert math.dist(p.tcp(measured[-1])[:2], goal[:2]) < 1.
    assert control.history and all(q[-1] == start[-1] for q in measured)


def test_entry_sweep_checked_before_first_write(monkeypatch):
    task, sim, _ = setup()
    p = task.planner
    start = [1380, 1560, 2172, 2727, 2045, 1199]
    frames = p.segment(start, [*p.tcp(start)[:2], 45.], start[5], step=LIFT, vertical=True)

    def obstacle(a, b):
        assert a.tolist() == start and b[1] == start[1] + 1
        raise ClearanceError("抬升首帧障碍")

    monkeypatch.setattr(p, "_sweep", obstacle)
    with pytest.raises(ClearanceError, match="首帧障碍"):
        HoverLoad(p, True, 45.).run(frames, sim.sort_segment, task.guard, pytest.fail,
                                     pytest.fail, pytest.fail, pytest.fail)
    assert not sim.writes
