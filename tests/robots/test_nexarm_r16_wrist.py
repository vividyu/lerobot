"""R1 illuminated wrist and stationary recheck regressions. No connected devices."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from studio.backend import color_vision as vision, table_config, table_vision
from tests.robots.test_nexarm_r13_hover import PICK, ROOT, setup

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


def test_pale_green_centre_is_local_to_pregrasp(cfg):
    frame = flecked_stone()
    report = vision.inspect_wrist(frame, "green", cfg=cfg, pick_align=True)
    assert report["ok"] and report["selected"][2]["enclosed_texture"]
    assert report["selected"][0] == pytest.approx([320, 240], abs=1)
    for kwargs in ({"delivery": True}, {"box": np.array([225, 145, 190, 190])}):
        # Carry/delivery masks have their own original pigment criteria.
        ordinary = vision.inspect_wrist(frame, "green", cfg=cfg, **kwargs)
        assert ordinary["ok"] and "enclosed_texture" not in ordinary["selected"][2]
    descent = vision.inspect_wrist(frame, "green", cfg=cfg, pick_align=True, descent_reference_area=11000)
    assert descent["reject_code"] == "center_empty"


@pytest.mark.parametrize("defect", [
    "neutral", "black", "white", "large", "split", "outside", "near_neighbour", "duplicate", "blur",
])
def test_pale_green_does_not_hide_ambiguity_or_holes(cfg, defect):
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
    assert not vision.inspect_wrist(frame, "green", cfg=cfg, pick_align=True, hover_reference_area=11100)["ok"]


@pytest.mark.parametrize("size", [15, 18])
def test_weak_fragment_needs_both_a_prior_and_a_single_dominant_stone(cfg, size):
    frame = np.full((480, 640, 3), 47, np.uint8)
    cv2.circle(frame, (320, 240), 60, (25, 98, 20), -1)
    frame[211 : 211 + size, 394:399] = (24, 52, 25)
    frame[206 + size : 211 + size, 394 : 394 + size] = (24, 52, 25)
    args = dict(cfg=cfg, pick_align=True)
    for prior in (None, 4000, 20000):
        assert not vision.inspect_wrist(frame, "green", hover_reference_area=prior, **args)["ok"]
    report = vision.inspect_wrist(frame, "green", hover_reference_area=11100, **args)
    assert report["ok"] == (size == 15)
    if report["ok"]:
        assert report["selected"][0] == pytest.approx([320, 240], abs=1)
        assert any(c["reject_code"] == "hover_speck" for c in report["candidates"])


def test_confirm_failed_second_exposure_is_recorded_without_moving():
    task, sim, _ = setup()
    task._last_hover_error = 5
    task._confirm_hover = True
    task._hover_area = 11100
    task.corrections = [[1., 0.]]
    events = []
    task.samples = SimpleNamespace(record_wrist=lambda **kwargs: events.append(kwargs))
    second = flecked_stone()
    cv2.circle(second, (320, 240), 2, (0, 0, 0), -1)
    shots = iter([flecked_stone(), second])
    sim.wrist.render = lambda: next(shots)
    with pytest.raises(vision.WristVisionError, match="中心为空"):
        task._align(sim.q, PICK)
    assert [e["frame_role"] for e in events] == ["first", "confirm"]
    assert events[0]["extra"]["pair_id"] == events[1]["extra"]["pair_id"]
    assert events[1]["reject_code"] == "center_empty"
    assert not sim.writes and not sim.grasp_attempts


@pytest.mark.parametrize(("path", "prior", "aim", "expected", "reason"), [
    ("vision_samples/2026-12-31/133946_402_48bd66fb/raw_wrist.png",
     14227.5, [283.51, 176.19], [316.53, 156.29], "shape_solidity"),
    ("auto_capture/2026-12-31/wrist/133946_777939_failure_65486e93.png",
     14227.5, [283.51, 176.19], [316.35, 156.44], "blur"),
    ("vision_samples/2026-12-31/134536_007_1cb5d5fd/raw_wrist.png",
     11377, [302.24, 192.15], [324.38, 181.88], "center_empty"),
])
def test_recorded_wrist_recheck(cfg, path, prior, aim, expected, reason):
    pic = ROOT / "studio/data" / path
    if not pic.exists():
        pytest.skip("Optional local R1 wrist recording")
    cfg["wrist"]["center"] = aim
    raw = cv2.imdecode(np.fromfile(pic, dtype=np.uint8), cv2.IMREAD_COLOR)
    frame, _ = table_vision.prepare_wrist(raw, cfg, "wrist_pick")
    args = dict(cfg=cfg, pick_align=True, raw_frame=raw)
    report = vision.inspect_wrist(frame, "green", hover_reference_area=prior, **args)
    assert report["ok"], report["error"]
    assert report["selected"][0] == pytest.approx(expected, abs=0.2)
    if reason == "center_empty":
        assert report["selected"][2]["enclosed_texture"]
    else:
        assert any(e["reject_code"] == "hover_speck" for e in report["candidates"])
        for area in (None, 1500, 40000):
            assert vision.inspect_wrist(frame, "green", hover_reference_area=area, **args)["reject_code"] == reason


def test_field_replay_waits_for_a_new_confirmation_before_another_move():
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

    class NextExposureNeeded(Exception):
        pass

    def render():
        calls.append(sim.writes)
        path = next(shots, None)
        if path is None:
            raise NextExposureNeeded
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

    sim.wrist.render = render
    sim.q = [1380, 1563, 2178, 2728, 2044, 1198]
    # The first observation was already 4.38 mm from the registered pick.
    assert 4.3 < np.linalg.norm(np.subtract(xy, task.planner.tcp(sim.q)[:2])) < 4.5
    assert task._align(sim.q, xy) is None
    assert task._reference and not task.corrections and not sim.writes
    # A separate check on the historical post-shift pose, not a command from
    # the new policy. One remaining image cannot substitute for a fresh pair.
    task._last_hover_error = 4.38
    task._hover_estimate = xy.copy()
    task.corrections.append([2.78, -2.46])
    task._confirm_hover = True
    sim.q = [1380, 1570, 2166, 2724, 2045, 1199]
    with pytest.raises(NextExposureNeeded):
        task._align(sim.q, xy)
    assert calls == [0, 0, 0, 0] and not sim.writes
