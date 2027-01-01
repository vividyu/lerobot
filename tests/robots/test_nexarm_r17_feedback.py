"""Read archived R1 measurements and drive only the in-memory motion interface."""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
import pytest

from studio.backend import wrist_servo
from studio.backend.color_planner import FPS
from studio.backend.hover_load import HoverLoad, MAX_LEAD
from studio.backend.photo_pose import MOTION_LIMITS
from tests.robots.test_nexarm_r13_hover import ROOT, STEP, assert_stock_step, setup, stock_projection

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
    control = HoverLoad(p, 45., prior=trace["motion_feedback"][:-2])
    poses = [start]

    def stream(segment, guard, check):
        for i, cmd in enumerate(segment[1:], 1):
            guard()
            actual = cmd.copy()
            actual[1] += gap[1]
            actual[2] = max(side["actual"][2], cmd[2] + gap[2])
            actual[3] = max(start[3], cmd[3] + gap[3])
            poses.append(actual)
            if i == 1 or i % 3 == 0 or i == len(segment) - 1:
                check(cmd, actual)

    control.run(frames, stream, task.guard, lambda _, q: p.check(q), lambda *_: None)
    assert len(control.history) > 1
    assert all(abs(v) <= MAX_LEAD for row in control.history for v in row["compensation_ticks"])
    commanded = [start] + [row["target"] for row in control.history]
    assert np.max(np.abs(np.diff(commanded, axis=0))) <= 3 * (MOTION_LIMITS["speed"] / FPS + 1)
    assert max(row["target"][2] - row["actual"][2] for row in control.history) >= abs(gap[2])
    track = [p.tcp(q) for q in poses]
    assert min(v[2] for v in track) >= 42.
    assert abs(track[-1][2] - goal[2]) < 2.
    assert math.dist(track[-1][:2], trace["stone_xy_mm"]) < min(3., math.dist(track[0][:2], trace["stone_xy_mm"]))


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
    windows = lift["load_feedback"]
    assert len(windows) == 8
    assert all(p.tcp(w["actual"])[2] == pytest.approx(w["z_mm"], abs=.1) for w in windows)
    # The actual in each archived window PRECEDES its command. Difference
    # against the following observation, not the same row, is the load trace.
    offsets = [np.subtract(after["actual"], w["target"]).tolist()
               for w, after in zip(windows, [*windows[1:], lift], strict=True)]
    assert min(d[1] for d in offsets) == (-17 if number == 15 else -18)


def test_report_15_reobserves_after_drift_and_only_proposes_a_converging_step():
    trace = _archive(15)
    data = ROOT / "studio/data"
    a, b, c = trace["wrist_samples"]
    files = [data / "vision_samples/2026-12-31" / name / "raw_wrist.png" for name in (b, a, c)]
    files.append(data / "auto_capture/2026-12-31/wrist/133946_777939_failure_65486e93.png")
    if not all(path.exists() for path in files):
        pytest.skip("Local R1 wrist recordings absent")
    shots = iter([files[0], files[2]])
    task, sim, _ = setup()
    xy = trace["stone_xy_mm"]
    task.reviewed["stone"]["xy"] = task.scene["stone"]["xy"] = xy
    task.planner.set_scene(task.scene)
    task._last_hover_error = math.inf
    sim.wrist.render = lambda: cv2.imdecode(np.fromfile(next(shots), np.uint8), cv2.IMREAD_COLOR)
    sim.q = trace["motion_feedback"][-3]["actual"]
    _, delta, task._last_hover_error, _ = task._align(sim.q, xy)
    assert_stock_step(task, sim.q, [318.07, 183.61], delta, task._last_hover_error)
    global_error = math.dist(xy, task.planner.tcp(sim.q)[:2])
    assert global_error == pytest.approx(6.70, abs=.02)
    # Reproduce the pose after the original command, not the new proposal.
    assert trace["proposed_delta"] == [4.15, -3.89]
    task.corrections.append(trace["proposed_delta"])
    sim.q = trace["motion_feedback"][-1]["actual"]
    start = task.planner.tcp(sim.q)[:2]
    assert math.dist(start, xy) > global_error
    _, move, error, _ = task._align(sim.q, xy)
    uv = [316.24, 156.24]
    assert_stock_step(task, sim.q, uv, move, error)
    assert error > wrist_servo.HOVER_STEP_MM > task._last_hover_error
    assert math.hypot(*move) <= wrist_servo.HOVER_STEP_MM
    assert math.dist(np.add(start, move), xy) < math.dist(start, xy)
    _, residual = stock_projection(task, sim.q, uv)
    assert math.dist(move, residual) < 2
    assert next(shots, None) is None and not sim.writes


def test_inward_correction_checks_height_during_shoulder_lag():
    task, _, _ = setup()
    p = task.planner
    start = [1380, 1565, 2172, 2727, 2045, 1198]
    x, y, z = p.tcp(start)
    goal = [x - 4., y + 4., z]
    plan = p.segment(start, goal, start[5], step=STEP, vertical=True)
    control = HoverLoad(p, 45., prior=[dict(step="接近玉石", error_ticks=[0, -8, -2, 0, 0, 0])])
    measured = [start]

    def stream(segment, guard, check):
        for i, cmd in enumerate(segment[1:], 1):
            guard()
            q = cmd.copy()
            q[1] = max(start[1] - 2, q[1] - 8)
            q[2] -= 2
            q[3] = min(start[3], q[3] + 3)
            measured.append(q)
            if i == 1 or i % 3 == 0 or i == len(segment) - 1:
                check(cmd, q)

    control.run(plan, stream, task.guard, lambda _, q: p.check(q), lambda *_: None)
    assert min(p.tcp(q)[2] for q in measured) >= 42.
    assert math.dist(p.tcp(measured[-1])[:2], goal[:2]) < 2.
    assert control.history and all(q[-1] == start[-1] for q in measured)
