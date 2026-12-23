"""Hardware-free Cartesian sorting tests against the shipped MuJoCo meshes."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "studio"))
from backend import photo_planner as physics  # noqa: E402
from backend.bus_manager import (  # noqa: E402
    compute_tcp_pose,
    default_lightbox_config,
    default_urdf_calibration,
    ticks_to_urdf_joints,
)
from backend.color_planner import FPS, ColorPlanner  # noqa: E402

pytestmark = pytest.mark.skipif(physics.mj is None, reason="MuJoCo not installed")
LIMITS = [(1, 4094), (1, 3120), (1, 4094), (1, 4094), (1, 4094), (1195, 2833)]
START = [1024, 1730, 2089, 2803, 2048, 1550]
CFG = {"roll_tick": 2048, "open_tick": 1550, "close_tick": 2500}


def calibrated_box() -> dict:
    return {
        **default_lightbox_config(),
        "calibrated": True,
        "width_mm": 480,
        "depth_mm": 430,
        "height_mm": 360,
        "floor_z_mm": 4,
        "g_mm": 225,
        "ap_mm": 240,
        "threshold_height_mm": 10,
        "curtain_drop_mm": 85,
    }


@pytest.fixture
def planner() -> ColorPlanner:
    return ColorPlanner(default_urdf_calibration(), LIMITS, calibrated_box(), CFG)


def test_real_geometry_full_cycle_and_correction(planner):
    planner.validate_scene([255, 0], [120, -130], 50)
    q = START.copy()
    steps = [
        ([255, 0, 80], 1550, False),
        ([255, 0, 60], 1550, True),
        ([258, -3, 60], 1550, True),
        ([258, -3, 20], 1550, True),
        (None, 2500, False),
        ([258, -3, 80], 2500, True),
        ([120, -130, 80], 2500, False),
        ([120, -130, 40], 2500, True),
        (None, 1550, False),
        ([120, -130, 80], 1550, True),
    ]
    for xyz, grip, vertical in steps:
        frames = planner.segment(q, xyz, grip, vertical=vertical)
        assert frames[0] == q and frames[-1][5] == grip
        assert FPS == 20 and np.max(np.abs(np.diff(frames, axis=0))) <= 13
        for wp in frames:
            planner.check(wp)
        if xyz is None:
            assert all(row[:5] == q[:5] for row in frames)
        else:
            assert math.dist(planner.tcp(frames[-1]), xyz) < 1
            pose = compute_tcp_pose(ticks_to_urdf_joints(frames[-1], planner.cal))
            assert pose["pitch_deg"] >= 89.7
            initial = np.array(planner.tcp(q))
            delta = np.array(xyz) - initial
            for row in frames:
                f = np.clip((planner.tcp(row) - initial) @ delta / (delta @ delta), 0, 1)
                assert math.dist(initial + f * delta, planner.tcp(row)) < 1
        q = frames[-1]


@pytest.mark.parametrize("roll", [1540, 2150, 2460])
def test_ik_keeps_roll_with_off_axis_tcp(roll):
    cal = default_urdf_calibration()
    cal["zero_ticks"][0] += 5
    cal["offset_deg"][2] += 1
    planner = ColorPlanner(cal, LIMITS, calibrated_box(), {**CFG, "roll_tick": roll})
    frames = planner.segment(START.copy(), [252, 13, 65], 1550)
    assert frames[-1][4] == roll
    assert math.dist(planner.tcp(frames[-1]), [252, 13, 65]) < 1


def test_does_not_release_a_held_stone_at_segment_boundaries(planner):
    measured = [1024, 1467, 2293, 2744, 2048, 2050]
    for target in ([255, 0, 80], [140, -75, 80], [140, -75, 40]):
        frames = planner.segment(measured, target, CFG["close_tick"])
        assert frames[0] == measured
        assert all(row[5] == 2500 for row in frames[1:])
        measured = frames[-1][:5] + [2050]


def test_approach_from_standby_turns_down_before_crossing_door(planner):
    home = [968, 3045, 1071, 2073, 2050, 1550]
    with pytest.raises(ValueError, match="竖直"):
        planner.segment(home, [255, 0, 80], 1550, vertical=True)
    frames = planner.segment(home, [255, 0, 80], 1550)
    assert math.dist(planner.tcp(frames[-1]), [255, 0, 80]) < 1
    for pose in frames:
        planner.check(pose)
        if planner.tcp(pose)[0] >= 207:
            assert abs(planner.tcp(pose)[2] - 80) < 1.0


@pytest.mark.parametrize(
    ("xyz", "cause"),
    [
        ([255, 0, -2], "floor"),
        ([255, 0, 128], "top_curtain"),
        ([205, 0, 8], "threshold"),
        ([180, 0, -4], "table"),
        ([225, -190, 30], "right_frame"),
        ([390, 0, 20], "不可达"),
        ([float("nan"), 0, 20], "XYZ"),
    ],
)
def test_colliding_nonfinite_and_unreachable_targets(planner, xyz, cause):
    with pytest.raises(ValueError, match=cause):
        planner.segment(START.copy(), xyz, 1550)


def test_endpoints_alone_do_not_certify_motion_across_lamp_lip(planner):
    outer = planner.segment(START.copy(), [155, 0, 8], 1550)[-1]
    planner.segment(START.copy(), [245, 0, 8], 1550)
    with pytest.raises(ValueError, match="净距不足"):
        planner.segment(outer, [245, 0, 8], 1550)


def test_refuses_self_collision_even_before_gripper_only_motion(planner):
    folded = [1024, 3100, 1024, 2048, 2048, 2600]
    with pytest.raises(ValueError, match="净距不足"):
        planner.segment(folded, None, 1550)


def test_refuses_unverified_box_and_invalid_servo_limits(planner):
    with pytest.raises(ValueError, match="灯箱"):
        ColorPlanner(planner.cal, LIMITS, default_lightbox_config(), CFG)
    with pytest.raises(ValueError, match="J6"):
        planner.segment(START.copy(), None, 3500)
    with pytest.raises(ValueError, match="J1"):
        planner.segment([0] + START[1:], [255, 0, 20], 1550)
    bounds = LIMITS.copy()
    bounds[3] = (1, 2850)
    restricted = ColorPlanner(planner.cal, bounds, calibrated_box(), CFG)
    with pytest.raises(ValueError, match="J4"):
        restricted.segment(START.copy(), [255, 0, 80], 1550)


@pytest.mark.parametrize(
    ("pick", "tray", "radius"),
    [
        ([218, 0], [120, -100], 40),
        ([255, 280], [120, -100], 40),
        ([255, 0], [185, 0], 40),
        ([255, 0], [10, 0], 40),
        ([255, 0], [120, -100], float("nan")),
    ],
)
def test_scene_rejects_stone_outside_and_tray_overlap(planner, pick, tray, radius):
    with pytest.raises(ValueError):
        planner.validate_scene(pick, tray, radius)


def test_camera_xy_uses_studio_origin_and_rotated_box():
    box = {**calibrated_box(), "yaw_deg": 90, "origin_x_mm": -35, "origin_y_mm": -10}
    planner = ColorPlanner(default_urdf_calibration(), LIMITS, box, CFG)
    planner.validate_scene([-35, 245], [130, 60], 40)
    with pytest.raises(ValueError, match="灯箱"):
        planner.validate_scene([255, 0], [130, 60], 40)
    model = planner.world.model
    # This point is the centre of the door step in the same base-link frame as MuJoCo.
    assert model.geom("threshold").pos[:2] * 1000 == pytest.approx([55.7 - 35, -10 + 225 - 9])
