"""R1 illuminated wrist and stationary recheck regressions. No connected devices."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from studio.backend import color_vision as vision, table_config, table_vision
from tests.robots.test_nexarm_r13_hover import PICK, ROOT, assert_stock_step, setup
from tests.robots.test_nexarm_r17_feedback import _archive

pytestmark = pytest.mark.base


@pytest.fixture
def cfg():
    config = table_config.r1_template()
    config["table"]["contest_stones"] = True
    config["table"]["profiles"]["wrist_pick"]["board_neutral"] = True
    return config


def flecked_stone():
    frame = np.full((480, 640, 3), 128, np.uint8)
    cv2.circle(frame, (320, 240), 60, (25, 68, 20), -1)
    # Enclosed pale mineral grain across the centroid, with direct support around it.
    frame[239:242, 318:323] = (59, 68, 56)
    return frame


def test_pale_green_centre_keeps_the_same_location_throughout_pickup(cfg):
    frame = flecked_stone()
    report = vision.inspect_wrist(frame, "green", cfg=cfg, pick_align=True)
    assert report["ok"]
    assert report["selected"][0] == pytest.approx([320, 240], abs=1)
    for kwargs in ({"delivery": True}, {"box": np.array([225, 145, 190, 190])}):
        # Carry/delivery masks have their own original pigment criteria.
        ordinary = vision.inspect_wrist(frame, "green", cfg=cfg, **kwargs)
        assert ordinary["ok"] and "enclosed_texture" not in ordinary["selected"][2]
    descent = vision.inspect_wrist(frame, "green", cfg=cfg, pick_align=True, descent_reference_area=11000)
    assert descent["ok"] and descent["selected"][0] == pytest.approx(report["selected"][0])


@pytest.mark.parametrize("defect", [
    "neutral", "black", "white", "large", "split", "outside", "near_neighbour", "duplicate", "blur",
])
def test_pale_green_uses_the_visible_colour_around_holes_and_gaps(cfg, defect):
    frame = flecked_stone()
    if defect in ("neutral", "white", "black"):
        frame[240, 320] = {"neutral": 128, "white": 255, "black": 0}[defect]
    elif defect == "large":
        cv2.circle(frame, (320, 240), 16, (59, 68, 56), -1)
    elif defect == "split":
        frame[150:330, 320] = 128
    elif defect == "outside":
        frame[150:240, 320] = 128
    elif defect == "near_neighbour":
        cv2.circle(frame, (395, 240), 10, (25, 68, 20), -1)
    elif defect == "duplicate":
        cv2.circle(frame, (405, 240), 12, (25, 68, 20), -1)
    else:
        frame = cv2.GaussianBlur(frame, (41, 41), 10)
    report = vision.inspect_wrist(frame, "green", cfg=cfg, pick_align=True, hover_reference_area=11100)
    if defect == "blur":
        assert report["reject_code"] == "blur"
    else:
        assert report["ok"] and report["selected"][0] == pytest.approx([320, 240], abs=4)


@pytest.mark.parametrize("size", [15, 18])
def test_weak_fragment_cannot_displace_the_dominant_stone(cfg, size):
    frame = np.full((480, 640, 3), 47, np.uint8)
    cv2.circle(frame, (320, 240), 60, (25, 98, 20), -1)
    frame[211 : 211 + size, 394:399] = (24, 52, 25)
    frame[206 + size : 211 + size, 394 : 394 + size] = (24, 52, 25)
    args = dict(cfg=cfg, pick_align=True)
    for prior in (None, 4000, 11100, 20000):
        report = vision.inspect_wrist(frame, "green", hover_reference_area=prior, **args)
        assert report["ok"]
        assert len(report["candidates"]) == 2
        visible = cv2.moments(report["masks"]["merged"], binaryImage=True)
        expected = [visible[k] / visible["m00"] for k in ("m10", "m01")]
        assert report["selected"][0] == pytest.approx(expected, abs=.01)
        assert np.linalg.norm(np.subtract(expected, [320, 240])) < 1.1


def test_observation_after_a_correction_uses_one_new_exposure_without_moving():
    task, sim, _ = setup()
    task._last_hover_error = 5
    task.corrections = [[1., 0.]]
    events = []
    task.samples = SimpleNamespace(record_wrist=lambda **kwargs: events.append(kwargs))
    second = flecked_stone()
    cv2.circle(second, (320, 240), 2, (0, 0, 0), -1)
    shots = iter([second])
    sim.wrist.render = lambda: next(shots)
    task._align(sim.q, PICK)
    assert [e["frame_role"] for e in events] == ["first"]
    assert events[0]["iteration"] == 2 and not events[0]["confirm_captured"]
    assert events[0]["report"]["ok"] and np.array_equal(events[0]["raw_frame"], second)
    assert not sim.writes and not sim.grasp_attempts


@pytest.mark.parametrize(("path", "prior", "aim", "expected"), [
    ("vision_samples/2026-12-31/133946_402_48bd66fb/raw_wrist.png",
     14227.5, [283.51, 176.19], [316.24, 156.24]),
    ("auto_capture/2026-12-31/wrist/133946_777939_failure_65486e93.png",
     14227.5, [283.51, 176.19], [316.35, 156.44]),
    ("vision_samples/2026-12-31/134536_007_1cb5d5fd/raw_wrist.png",
     11377, [302.24, 192.15], [324.38, 181.88]),
])
def test_recorded_wrist_recheck(cfg, path, prior, aim, expected):
    pic = ROOT / "studio/data" / path
    if not pic.exists():
        pytest.skip("Optional local R1 wrist recording")
    cfg["wrist"]["center"] = aim
    raw = cv2.imdecode(np.fromfile(pic, dtype=np.uint8), cv2.IMREAD_COLOR)
    frame, _ = table_vision.prepare_wrist(raw, cfg, "wrist_pick")
    args = dict(cfg=cfg, pick_align=True, raw_frame=raw)
    for area in (prior, None, 1500, 40000):
        report = vision.inspect_wrist(frame, "green", hover_reference_area=area, **args)
        assert report["ok"], report["error"]
        assert report["selected"][0] == pytest.approx(expected, abs=0.2)


def test_field_replay_uses_one_exposure_at_each_recorded_hover_pose():
    trace = _archive(16)
    directory = ROOT / "studio/data/vision_samples/2026-12-31"
    files = [directory / name / "raw_wrist.png" for name in (
        "134533_358_bb1d6494", "134533_358_ce6302f5", "134536_007_1cb5d5fd",
    )]
    if not all(p.is_file() for p in files):
        pytest.skip("Optional illuminated R1 recordings")
    task, sim, _ = setup()
    xy = [205.27785465751688, -159.30370985603543]
    task.scene["stone"]["xy"] = task.reviewed["stone"]["xy"] = xy
    task.planner.set_scene(task.scene)
    task._last_hover_error = float("inf")
    shots = iter(files)
    calls = []

    def render():
        calls.append(sim.writes)
        path = next(shots)
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

    sim.wrist.render = render
    sim.q = [1380, 1563, 2178, 2728, 2044, 1198]
    # Global registration used to accept this pose. The measured wrist error exceeds 5 mm.
    assert 4.3 < np.linalg.norm(np.subtract(xy, task.planner.tcp(sim.q)[:2])) < 4.5
    for count, uv in enumerate(([323.93, 195.72], [323.06, 196.37]), 1):
        _, delta, error, z = task._align(sim.q, xy)
        assert z == 44.0 and 9.3 < error < 9.5
        assert_stock_step(task, sim.q, uv, delta, error)
        assert len(calls) == count and not task.corrections and not sim.writes
    # Independently replay the historical post-shift pose.
    assert trace["proposed_delta"] == [2.78, -2.46]
    task.corrections.append(trace["proposed_delta"])
    sim.q = [1380, 1570, 2166, 2724, 2045, 1199]
    _, delta, error, z = task._align(sim.q, xy)
    assert_stock_step(task, sim.q, [324.38, 181.88], delta, error)
    assert error == pytest.approx(11.49, abs=.02) and z == pytest.approx(44.9)
    assert calls == [0, 0, 0] and not sim.writes and not sim.grasp_attempts
