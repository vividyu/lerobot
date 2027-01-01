"""Offline replay of the Dec 31 R1 samples. No serial, camera or gateway access."""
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
from studio.backend.sort_paths import ClearanceError
from tests.robots.test_nexarm_r13_hover import LIFT, ROOT, STEP, assert_stock_step, setup

pytestmark = pytest.mark.base
HOVER = [1384, 1470, 2397, 2860, 2045, 1199]
SLIP = [1384, 1457, 2406, 2862, 2046, 1199]
DIP = [1384, 1454, 2402, 2862, 2045, 1199]
AFTER = [1384, 1482, 2380, 2840, 2045, 1199]


def test_report_14_replay_two_images_and_both_failing_lifts():
    report = ROOT.parents[1] / "docs/review/附件/14-浅绿恢复预抓高度实测数据.json"
    if not report.is_file():
        pytest.skip("Local report 14 fixture absent")
    trace = json.loads(report.read_text("utf8"))
    task, sim, _ = setup()
    planner = task.planner
    rows = trace["motion_feedback"][-4:]
    assert [row["actual"] for row in rows[:2]] == [HOVER, SLIP]
    # Replay every stored FK sample, including the actual minimum of lift 2.
    for _, _, ticks, xyz in trace["samples"]:
        assert planner.tcp(ticks) == pytest.approx(xyz, abs=.11)
    heights = [xyz[2] for _, step, _, xyz in trace["samples"] if step == LIFT]
    assert min(heights) == pytest.approx(31, abs=.1)
    assert [row["error_ticks"][1] for row in rows[-2:]] == [-19, -19]
    assert planner.tcp(SLIP)[2] < 42
    samples = trace["wrist_samples"]
    images = [ROOT / "studio/data/vision_samples/2026-12-31" / s["sample"] / "raw_wrist.png" for s in samples]
    if not all(p.is_file() for p in images):
        pytest.skip("Local R1 raw images absent")
    task.scene["stone"]["xy"] = trace["stone_xy_mm"]
    task.reviewed["stone"]["xy"] = trace["stone_xy_mm"]
    planner.set_scene(task.scene)
    sim.q = HOVER.copy()
    task._last_hover_error = math.inf
    assert trace["proposed_delta"] == [3.64, -3.62]
    assert math.dist(trace["stone_xy_mm"], planner.tcp(sim.q)[:2]) == pytest.approx(6.05, abs=.02)
    for shot, sample in zip(images, samples, strict=True):
        sim.wrist.render = lambda: cv2.imdecode(np.fromfile(shot, np.uint8), cv2.IMREAD_COLOR)
        _, delta, error, z = task._align(sim.q, trace["stone_xy_mm"])
        assert z == 42.5 and error == pytest.approx(10.49, abs=.02)
        assert_stock_step(task, sim.q, sample["center_uv"], delta, error)
        assert not sim.writes


def test_report_21_low_aim_replaces_report_14_estimate_but_preserves_explicit_calibration():
    task, _, _ = setup()
    cfg = task.cfg
    v = wrist_servo.pick_view(cfg, cfg["pick_z"])
    # R21: the stone was moved between the actual pads, at almost the same
    # lateral position but much lower in the frame than the R14 estimate.
    observed = np.array([315.8, 396.4])
    assert math.dist(observed, v["wrist"]["center"]) < 4
    assert math.dist(observed, [318.55, 324.44]) > 70
    assert cfg["wrist"]["center"] == [320, 240]
    for personal in ([306, 398], [319, 324]):
        cfg["wrist"]["contact_center"] = personal
        assert wrist_servo.pick_view(cfg, cfg["pick_z"])["wrist"]["center"] == personal


@pytest.mark.parametrize("loss", [0, 6, 12, 19, 22])
def test_single_smooth_side_step_completes_through_sag_or_load_release(loss):
    task, _, _ = setup()
    p = task.planner
    q = AFTER.copy()
    frames = p.segment(q, [229.44, -176.82, p.tcp(q)[2]], q[-1], step=STEP, vertical=True)
    prior = dict(step=STEP, error_ticks=[0, 0, -loss, 0, 0, 0])
    loop = HoverLoad(p, p.tcp(q)[2], prior=[prior])
    writes = []

    def send(segment, guard, check):
        assert not writes, "only one path allowed"
        for i, cmd in enumerate(segment[1:], 1):
            guard()
            actual = cmd.copy()
            if i <= len(segment) // 2:
                actual[2] = max(q[2] - 3, cmd[2] - loss)
            writes.append(cmd)
            check(cmd, actual)

    last = loop.run(frames, send, task.guard, lambda c, a: p.check(a), lambda *_: None)
    assert last == writes[-1] and len(loop.history) == len(writes)
    assert max(abs(i) for row in loop.history for i in row["compensation_ticks"]) <= min(loss, MAX_LEAD)
    velocity = np.diff([q, *writes], axis=0)
    assert np.max(np.abs(velocity)) <= MOTION_LIMITS["speed"] / FPS + 1
    assert np.max(np.abs(np.diff(velocity, axis=0))) <= MOTION_LIMITS["acceleration"] / FPS**2 + 2
    assert all(cmd[-1] == 1199 for cmd in writes)
    assert all(row["z_mm"] > 20 for row in loop.history)


def test_compensation_sweep_rejects_obstruction_before_first_write(monkeypatch):
    task, sim, _ = setup()
    p = task.planner
    start = AFTER.copy()
    frames = p.segment(start, [229.44, -176.82, p.tcp(start)[2]], start[-1], step=STEP, vertical=True)
    control = HoverLoad(p, 45., prior=[dict(step=STEP, error_ticks=[0, 0, -12, 0, 0, 0])])

    def obstacle(a, b):
        assert list(a) == start and b[5] == start[5]
        raise ClearanceError("补偿首帧障碍")

    monkeypatch.setattr(p, "_sweep", obstacle)
    with pytest.raises(ClearanceError, match="首帧障碍"):
        control.run(frames, sim.sort_segment, task.guard, pytest.fail, pytest.fail)
    assert not sim.writes

def test_bad_gravity_estimate_keeps_the_original_validated_path(monkeypatch):
    task, _, _ = setup()
    p = task.planner
    frames = p.segment(AFTER, [229.44, -176.82, p.tcp(AFTER)[2]], AFTER[-1], step=STEP, vertical=True)
    control = HoverLoad(p, 45.)
    sent = []

    def bad_estimate(*_):
        raise ArithmeticError("no usable gravity estimate")

    def stream(path, guard, check):
        sent.append(path)
        for q in path[1:]:
            guard()
            check(q, q)

    monkeypatch.setattr(control, "_lead", bad_estimate)
    control.run(frames, stream, task.guard, lambda _, q: p.check(q), lambda *_: None)
    assert sent == [frames] and len(control.history) == len(frames) - 1
