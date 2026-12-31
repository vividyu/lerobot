"""Reproduce the 12:31 wrist observations using only saved images and a virtual bus."""
from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest

from studio.backend import color_task, wrist_servo
from studio.backend.color_planner import ColorPlanner
from studio.backend.sort_round import for_color
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_collision_only_mode import _r1_relaxed_cfg

pytestmark = pytest.mark.base

ROOT = Path(__file__).resolve().parents[2]
PICK = [229.87830113836435, -176.9939577039275]
POSES = [
    [1383, 1470, 2399, 2860, 2045, 1199],
    [1383, 1458, 2396, 2862, 2046, 1198],
    [1384, 1456, 2385, 2834, 2045, 1198],
    [1395, 1446, 2384, 2834, 2045, 1199],
]
STEP = "夹爪视觉纠偏"
LIFT = wrist_servo.RESTORE_HOVER


def setup():
    cfg = for_color(_r1_relaxed_cfg(), "green")
    cfg["table"]["profiles"]["wrist_pick"]["board_neutral"] = True
    sim = TableSimulation(cfg, "green")
    sim.q = POSES[0].copy()
    scene = {
        "stone": {"kind": "stone", "xy": PICK.copy(), "radius_mm": 11.71, "outer_radius_mm": 11.71, "color": "green"},
        "destination": {"kind": "fixed", "xy": cfg["table"]["fixed_drop"]["xy"], "outer_radius_mm": 40.0},
        "items": [], "tray": None, "reason": "",
    }
    p = ColorPlanner(sim.cal, sim.limits, None, cfg)
    p.set_scene(scene)
    sim.planner = p
    events = []

    def publish(**values):
        sim.result.update(values)
        if "wrist_servo" in values:
            events.append((sim.writes, values["wrist_servo"], bool(values.get("wrist_image"))))

    task = color_task.ColorCycle(sim, p, cfg, scene, "green", sim.cancel, publish, lambda: None, sim.front, sim.wrist)
    return task, sim, events


def stone(u, v):
    frame = np.full((480, 640, 3), 145, np.uint8)
    return cv2.ellipse(frame, (u, v), (65, 57), 10, 0, 360, (25, 65, 9), -1)


def test_projection_uses_height_and_link4_pitch_but_not_finger_roll():
    task, _, _ = setup()
    task._hover_uv = [273.239, 192.185]
    task._hover_z = 43.
    task._hover_tilt = task._wrist_tilt(POSES[0])
    original = deepcopy(task.cfg)
    assert task._pick_view(43, POSES[0])["wrist"]["center"] == pytest.approx(task._hover_uv)
    assert task._pick_view(5, POSES[3])["wrist"]["center"] == [319., 395.]
    pose = POSES[1]
    tilt_delta = math.radians(17 * 360 / 4096)
    x = (36.3 - 5) / 38
    aim = task._pick_view(36.3, pose)["wrist"]["center"]
    assert aim[0] == pytest.approx(319 + x * (273.239 - 319))
    dx = 31.3 * (math.tan(task._hover_tilt + tilt_delta) - math.tan(task._hover_tilt)) / .2
    # Pitch shifts the pad sightline along -v on the real R1 mounting.
    assert aim[1] == pytest.approx(395 + x * (192.185 - 395) - dx * math.cos(task._hover_tilt + tilt_delta), abs=.01)
    assert task._pick_view(36.3, [*pose[:4], 2390, pose[-1]])["wrist"]["center"] == aim
    assert task.cfg == original
    with pytest.raises(ValueError):
        wrist_servo.pick_view(task.cfg, 30, tilt=float("nan"))


def test_reverse_needs_fresh_pair_at_the_same_height():
    task, sim, events = setup()
    pose = sim.q.copy()
    first = task.planner.tcp(pose)
    # Only yaw changes, causing an uncommanded sideways displacement without sag.
    sim.q[0] -= 9
    task._after_horizontal(pose, sim.q, [0, -4], 45, STEP)
    assert sim.writes == 0 and task._confirm_hover
    assert task.planner.tcp(sim.q)[2] == pytest.approx(first[2], abs=.2)
    calls = []
    sim.wrist.render = lambda: calls.append(sim.writes) or stone(320, 240)
    task._last_hover_error = 5
    task.corrections = [[0, -4]]
    assert task._align(sim.q, PICK) is None
    assert calls == [0, 0]
    assert any("方向相反" in v["message"] for _, v, _ in events if v)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_restore_is_separate_vertical_open_and_not_rebased_to_a_sagged_point(n):
    task, sim, _ = setup()
    sim.q = POSES[n].copy()
    start = task.planner.tcp(sim.q)
    record = []
    send = sim.sort_segment

    def stream(frames, guard, feedback):
        record.append((sim.result["step"], np.array([task.planner.tcp(q) for q in frames])))
        assert all(q[5] == POSES[n][-1] for q in frames)
        send(frames, guard, feedback)

    sim.sort_segment = stream
    result = task._after_horizontal(POSES[0], sim.q, [2.87, -3.3], 45., STEP)
    assert task._confirm_hover and len(record) == 1 and record[0][0] == LIFT
    path = record[0][1]
    # The path includes the blended J2 feedforward, even beyond early lift cutoff.
    assert np.linalg.norm(path[:, :2] - start[:2], axis=1).max() < 3.0
    assert task.planner.tcp(result)[2] == pytest.approx(45., abs=2.)
    assert sim.grasp_attempts == 0 and task._hover_plane == 45.


def test_height_recovery_does_not_hide_a_stuck_joint():
    task, sim, _ = setup()
    sim.q = POSES[1].copy()
    steps = []

    def freeze(frames, guard, feedback):
        steps.append(sim.result["step"])
        for q in frames[1:]:
            guard()
            feedback(q, sim.q.copy())

    sim.sort_segment = freeze
    with pytest.raises(RuntimeError, match="未抬起|持续下沉"):
        task._restore_plane(sim.q, 45.)
    assert steps == [LIFT] and sim.grasp_attempts == 0


def test_late_sag_before_first_write_discards_the_exposure(monkeypatch):
    task, sim, events = setup()
    validate = task.planner.validate_scene
    steps, exposures = [], []
    transmit = sim.sort_segment

    def drift(*args, **kwargs):
        validate(*args, **kwargs)
        sim.q = POSES[1].copy()

    def capture():
        if steps:
            raise FreshPhoto
        exposures.append(sim.q.copy())
        return stone(298, 199)

    class FreshPhoto(Exception):
        pass

    def record(*args):
        steps.append(sim.result["step"])
        transmit(*args)

    monkeypatch.setattr(task.planner, "validate_scene", drift)
    sim.wrist.render, sim.sort_segment = capture, record
    with pytest.raises(FreshPhoto):
        task.align(sim.q)
    assert exposures == [POSES[0], POSES[0]]
    assert steps == [LIFT] and not task.corrections and not sim.grasp_attempts
    assert any(v and v["state"] == "retry" for _, v, _ in events)


def test_global_only_correction_cannot_hide_a_reversal_when_wrist_stays_blank():
    task, sim, _ = setup()
    task.corrections = [[0, -4]]
    task._confirm_hover = True
    photos = []
    sim.wrist.render = lambda: photos.append(sim.writes) or np.full((480, 640, 3), 150, np.uint8)
    with pytest.raises((color_task.vision.WristVisionError, color_task.table_vision.FocusError)):
        task.align(sim.q, global_steps=1)
    assert len(photos) >= 2 and not sim.writes and not sim.grasp_attempts


def test_real_report_13_frames_replay_until_the_paths_diverge():
    capture = ROOT / "studio/data/vision_samples/2026-12-31"
    report = ROOT.parents[1] / "docs/review/附件/13-浅绿预抓纠偏回放数据.json"
    if not report.is_file() or not capture.is_dir():
        pytest.skip("Optional recorded R1 images and report 13")
    data = json.loads(report.read_text(encoding="utf8"))
    files = [capture / x["sample"] / "raw_wrist.png" for x in data["samples"]]
    if not all(f.is_file() for f in files):
        pytest.skip("Not all five field images have been retained")
    assert [r["q"] for r in data["readbacks"]] == POSES
    images = [cv2.imdecode(np.fromfile(f, dtype=np.uint8), cv2.IMREAD_COLOR) for f in files]
    task, sim, events = setup()
    send = sim.sort_segment
    steps, exposures = [], []

    class NewViewRequired(Exception):
        pass

    def frame():
        if len(exposures) == 2:
            raise NewViewRequired  # no recorded photo exists at the new raised pose
        exposures.append(sim.q.copy())
        return images[len(exposures)-1].copy()

    def replay(frames, guard, feedback):
        steps.append((sim.result["step"], frames[-1]))
        send(frames, guard, feedback)
        if len(steps) == 1:
            sim.q = POSES[1].copy()

    sim.wrist.render = frame
    sim.sort_segment = replay
    with pytest.raises(NewViewRequired):
        task.align(sim.q)
    assert [s for s, _ in steps] == [STEP, LIFT]
    assert task.corrections == [[2.87, -3.3]]
    assert task.planner.tcp(sim.q)[2] == pytest.approx(45, abs=2.)
    # The archived aim was computed with the superseded diagonal matrix.
    # Reproject the recorded centroid pair using the physical camera axes.
    assert task._hover_uv == pytest.approx([290.07, 224.52], abs=.1)
    assert task.scene["stone"]["xy"] == PICK
    assert sim.grasp_attempts == 0 and exposures == [POSES[0], POSES[0]]
    assert any(v and v.get("aim_uv") == task._hover_uv for _, v, _ in events)
    # Forensic replay of the remaining old photos, never fed to the new position.
    # Compare against the previous R20 projection, plus only the R21
    # near-plane shift proportional to the measured distance descended.
    projected = [[295.17, 237.98], [297.76, 250.53], [301.79, 262.58]]
    for row, pair in zip(data["readbacks"], data["frame_groups"], strict=True):
        q = row["q"]
        z = task.planner.tcp(q)[2]
        # The first two frames establish the anchor. They cannot be filtered
        # against a reference which does not exist until after both exposures.
        view = wrist_servo.pick_view(task.cfg, z, tilt=task._wrist_tilt(q)) if q == POSES[0] else task._pick_view(z, q)
        yaw = math.degrees(task.planner._angles(q)[0])
        for idx in pair:
            raw = images[idx]
            image, _ = color_task.table_vision.prepare_wrist(raw, task.cfg, "wrist_pick")
            obs, _ = color_task.vision.correction_report(image, view, "green", yaw, pick_align=True, raw_frame=raw)
            assert obs["uv"] == pytest.approx(data["samples"][idx]["center_uv"], abs=.4)
        if q != POSES[0]:
            u, v = projected[POSES.index(q) - 1]
            assert view["wrist"]["center"] == pytest.approx([u, v + 71 * (43 - z) / 38], abs=.1)
