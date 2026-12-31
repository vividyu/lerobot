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
from studio.backend.motion_feedback import MotionStallError
from studio.backend.photo_pose import MOTION_LIMITS
from studio.backend.sort_paths import ClearanceError
from tests.robots.test_nexarm_r13_hover import LIFT, ROOT, STEP, setup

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
    assert planner.tcp(SLIP)[2] < 45 - wrist_servo.HOVER_SAG_MM
    frames = planner.segment(SLIP, [*planner.tcp(SLIP)[:2], 45.], SLIP[-1], step=LIFT, vertical=True)
    controller = HoverLoad(planner, True, 45., prior=rows[:2])
    path, offsets = controller._trajectory(frames, task.guard)
    assert 16 <= offsets[tuple(path[-1])][0] <= MAX_LEAD
    # Freeze the archived load on a new, open-jaw simulated trajectory.
    for row in rows[-2:]:
        predicted = np.add(path[-1], row["error_ticks"]).tolist()
        assert planner.tcp(predicted)[2] == pytest.approx(45., abs=2)
        assert math.dist(planner.tcp(predicted)[:2], planner.tcp(SLIP)[:2]) < 2
    samples = trace["wrist_samples"]
    images = [ROOT / "studio/data/vision_samples/2026-12-31" / s["sample"] / "raw_wrist.png" for s in samples]
    if not all(p.is_file() for p in images):
        pytest.skip("Local R1 raw images absent")
    task.scene["stone"]["xy"] = trace["stone_xy_mm"]
    task.reviewed["stone"]["xy"] = trace["stone_xy_mm"]
    planner.set_scene(task.scene)
    sim.q = HOVER.copy()
    task._last_hover_error = math.inf
    shots = iter(images)
    sim.wrist.render = lambda: cv2.imdecode(np.fromfile(next(shots), np.uint8), cv2.IMREAD_COLOR)
    _, delta, error, z = task._align(sim.q, trace["stone_xy_mm"])
    assert delta == pytest.approx(trace["proposed_delta"], abs=.02)
    assert z == 42.5 and error == pytest.approx(6.05, abs=.02)
    # R20 changed the camera axes. The recorded stationary pair and FK
    # now put the sightline here, leaving the approved XY request intact.
    assert task._hover_uv == pytest.approx([290.23, 229.32], abs=.1)
    assert not sim.writes and next(shots, None) is None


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


def _response(task, *, lift, loss, released_at=999, noise=0, fail=None):
    p = task.planner
    q = SLIP.copy() if lift else AFTER.copy()
    xyz = [*p.tcp(q)[:2], 45.] if lift else [229.44, -176.82, p.tcp(q)[2]]
    frames = p.segment(q, xyz, q[-1], step=LIFT if lift else STEP, vertical=True)
    prior = dict(step=LIFT if lift else STEP, error_ticks=[0, -loss if lift else 0, 0 if lift else -loss, 0, 0, 0])
    loop = HoverLoad(p, lift, 45., prior=[prior, prior])
    writes, actuals = [], []
    measured = q.copy()

    def send(segment, guard, check):
        nonlocal measured
        assert not writes, "feedback must never append another motion segment"
        for i, cmd in enumerate(segment[1:], 1):
            guard()
            a = cmd.copy()
            n = len(writes)
            if lift and not n:
                a = DIP.copy()
            elif n < released_at:
                jitter = noise * ((n % 3) - 1)
                if lift:
                    a[1] = max(DIP[1], cmd[1] - loss + jitter)
                    a[2] -= 2
                else:
                    a[2] = max(q[2] - 3, cmd[2] - loss + jitter)
            measured = a
            actuals.append(a)
            writes.append(cmd)
            if fail:
                fail(n, p, loop, cmd)
            if i == 1 or i % 3 == 0 or i == len(segment) - 1:
                check(cmd, a)

    last = loop.run(frames, send, task.guard, lambda c, a: p.check(a), lambda *_: None, pregrasp=not lift)
    assert last == writes[-1]
    return loop, np.asarray(writes), np.asarray([p.tcp(a) for a in actuals])


@pytest.mark.parametrize("loss", [0, 6, 12, 19, 22])
@pytest.mark.parametrize("lift", [False, True])
def test_one_smooth_segment_bounded_gravity_and_measured_recheck(loss, lift):
    task, _, _ = setup()
    loop, commands, track = _response(task, lift=lift, loss=loss)
    assert loop.history
    assert max(abs(i) for row in loop.history for i in row["compensation_ticks"]) <= MAX_LEAD
    velocity = np.diff([SLIP if lift else AFTER, *commands], axis=0)
    assert np.max(np.abs(velocity)) <= MOTION_LIMITS["speed"] / FPS + 1
    assert np.max(np.abs(np.diff(velocity, axis=0))) <= MOTION_LIMITS["acceleration"] / FPS**2 + 2
    assert all(cmd[-1] == 1199 for cmd in commands)
    assert track[:, 2].min() >= (34.9 if lift else 42)
    assert track[-1, 2] == pytest.approx(45, abs=1.6)
    axis = 0 if lift else 1
    assert max(row["compensation_ticks"][axis] for row in loop.history) <= loss
    if lift:
        axis_xy = task.planner.tcp(SLIP)[:2]
        assert math.dist(track[0, :2], axis_xy) > 1.4  # the forced, unavoidable dip
        assert np.max(np.linalg.norm(track[1:, :2] - axis_xy, axis=1)) < 1.0
        assert math.dist(track[-1, :2], axis_xy) < 1.
    else:
        assert loop.tail_recheck
        error = np.linalg.norm(track[-1, :2] - [229.44, -176.82])
        if loss == 22:
            # Forced worst-case reversal: stop this leg and reshoot, no retry.
            assert loop.interrupted and error > 5
        else:
            assert not loop.interrupted and error < 1.5


def test_early_load_release_discards_tail_without_issuing_another_path():
    task, _, _ = setup()
    loop, _, points = _response(task, lift=True, loss=19, released_at=5)
    assert np.min(np.diff(points[5:, 2])) >= -0.1
    assert points[-1, 2] == pytest.approx(45, abs=1)
    assert loop.interrupted


def test_late_load_release_stops_on_first_excessive_height_feedback():
    task, _, _ = setup()
    sent = []
    # Force the release exactly on the last feedback sample.
    _, baseline, _ = _response(task, lift=True, loss=19)
    event = len(baseline) - 1
    with pytest.raises(MotionStallError, match="高度或夹爪状态异常"):
        _response(task, lift=True, loss=19, released_at=event, fail=lambda n, p, loop, cmd: sent.append(cmd))
    assert len(sent) == event + 1


def test_compensation_sweep_rejects_obstruction_before_issuing_unsafe_goal(monkeypatch):
    task, _, _ = setup()
    sent = []
    sweep = task.planner._sweep

    def barrier(a, b, *args):
        # This joint region is outside the nominal lift but inside a possible
        # fully caught-up compensated command. Enforce the interpolated sweep.
        if max(a[1], b[1]) > 1488:
            raise ClearanceError("测试障碍")
        return sweep(a, b, *args)

    monkeypatch.setattr(task.planner, "_sweep", barrier)
    with pytest.raises(ClearanceError, match="测试障碍"):
        _response(task, lift=True, loss=19, fail=lambda n, p, loop, cmd: sent.append(cmd))
    assert sent == []


def test_controller_does_not_wind_up_on_stall():
    task, _, _ = setup()
    sent = []
    with pytest.raises(MotionStallError):
        _response(task, lift=True, loss=80, fail=lambda n, p, loop, cmd: sent.append(cmd))
    assert len(sent) <= 24 and all(cmd[-1] == SLIP[-1] for cmd in sent)
