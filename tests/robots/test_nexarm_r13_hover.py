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
LIFT = "恢复预抓高度"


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


def stock_projection(task, pose, uv) -> tuple[np.ndarray, np.ndarray]:
    """Independent R1 reference from recorded joints and pixel coordinates only."""
    yaw, shoulder, elbow, pitch, _ = task.planner._angles(pose)
    tilt = shoulder + elbow + pitch - math.pi / 2
    height = np.clip(task.planner.tcp(pose)[2] - 5., 0., 40.)
    # Optical axes on link4. Project the two surveyed image planes, not the global pick.
    aim = np.array([319 + height / 40, 395 - 155 * height / 40 - height * math.sin(tilt) / .2])
    right, down = np.subtract(uv, aim) * .2
    tangent = np.array([math.sin(yaw), math.cos(yaw)])
    radial = np.array([math.cos(yaw), -math.sin(yaw)])
    return aim, -tangent * right - radial * down / math.cos(tilt)


def assert_stock_step(task, pose, uv, delta, error, *, snapshot=None) -> None:
    """Check direction, unbounded error and the single-move limit independently."""
    aim, residual = stock_projection(task, pose, uv)
    distance = np.linalg.norm(residual)
    assert task._hover_uv is None
    assert (snapshot or task._snapshot_aim)["aim_uv"] == pytest.approx(aim, abs=.01)
    assert error == pytest.approx(distance, abs=.02)
    assert distance > 5.
    assert delta == pytest.approx(residual * min(1., 15. / distance), abs=.02)
    assert math.hypot(*delta) <= 15.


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
    exposures = []
    def frame():
        assert sim.q == POSES[0]
        exposures.append(sim.q.copy())
        return images[0].copy()

    sim.wrist.render = frame
    assert math.dist(task.planner.tcp(POSES[0])[:2], PICK) == pytest.approx(5.155, abs=.001)
    assert data["commands_xy_mm"][0] == [2.87, -3.30]
    _, delta, error, _ = task._align(sim.q, PICK)
    assert_stock_step(task, sim.q, data["samples"][0]["center_uv"], delta, error)
    assert exposures == [POSES[0]] and not sim.writes
    assert any(v and v.get("aim_uv") == task._snapshot_aim["aim_uv"] for _, v, _ in events)
    # Forensic replay of the remaining old photos, never fed to the new position.
    for row, pair in zip(data["readbacks"], data["frame_groups"], strict=True):
        q = row["q"]
        z = task.planner.tcp(q)[2]
        view = task._pick_view(z, q)
        yaw = math.degrees(task.planner._angles(q)[0])
        for idx in pair:
            raw = images[idx]
            image, _ = color_task.table_vision.prepare_wrist(raw, task.cfg, "wrist_pick")
            obs, _ = color_task.vision.correction_report(image, view, "green", yaw, pick_align=True, raw_frame=raw)
            assert obs["uv"] == pytest.approx(data["samples"][idx]["center_uv"], abs=.4)
            aim, residual = stock_projection(task, q, obs["uv"])
            assert view["wrist"]["center"] == pytest.approx(aim, abs=.01)
            assert obs["delta"] == pytest.approx(residual, abs=.01)
