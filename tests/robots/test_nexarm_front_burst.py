"""Stationary overhead bursts. All pixels and camera timestamps are generated locally."""

import time
from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from studio.backend import fixed_vision, table_vision as vision
from studio.backend.color_task import fresh_front
from studio.backend.table_config import fixed_template
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_contest_vision import STONES, numbered_layout

pytestmark = pytest.mark.base


@pytest.fixture
def board():
    cfg = numbered_layout(fixed_template())
    return cfg, TableSimulation(cfg).render_front()


def sample(cfg, frames):
    return vision.sample_front(iter(frames).__next__, cfg["table"])


def test_blur_and_missing_tags_during_focus_use_only_fresh_exposures(board):
    cfg, clear = board
    blurred = cv2.GaussianBlur(clear, (0, 0), 7.0)
    blocked = TableSimulation(cfg, scenario="occluded").render_front()
    burst = sample(cfg, [blurred, blocked, clear, clear, blurred, clear])
    assert burst.frame is clear
    report = vision.prepare_front(burst, cfg)[2]
    assert report["samples"] == {"used": 3, "total": 6}
    assert report["fit_ids"] == [1, 2, 3, 4, 5, 6]
    assert set(report["errors_mm"]) == {"7", "8", "9"}
    with pytest.raises(ValueError, match="模糊"):
        sample(cfg, [clear] * 4 + [blurred] * 40)
    with pytest.raises(ValueError, match="复核码"):
        sample(cfg, [clear] * 4 + [blocked] * 40)


def test_focus_sweep_can_last_longer_than_one_burst(board):
    cfg, clear = board
    soft = cv2.GaussianBlur(clear, (0, 0), 1.2)
    assert vision._read_marks(soft).keys() == vision._read_marks(clear).keys()
    burst = sample(cfg, [soft] * 19 + [clear] * 3)
    assert burst.total == 22 and burst.used == 3
    assert burst.frame is clear
    for i, corners in vision._read_marks(clear).items():
        np.testing.assert_array_equal(burst.corners[i], corners)


def test_wait_for_focus_is_bounded_in_wall_time(board, monkeypatch):
    cfg, clear = board
    clock = iter([0, 0.4, 0.8, 1.2, 1.6])
    monkeypatch.setattr(vision, "time", SimpleNamespace(monotonic=clock.__next__))
    with pytest.raises(ValueError, match="模糊"):
        sample(cfg, [np.zeros_like(clear)] * 5)


def test_pixel_median_would_hide_occupied_slot_but_last_frame_wins(board):
    cfg, clear = board
    sim = TableSimulation(cfg)
    sim.set_stones([STONES[0], ("red", [-72, -184])])
    current = sim.render_front()
    burst = sample(cfg, [clear] * 4 + [current])
    view, runtime, *_ = vision.prepare_front(burst, cfg)
    assert vision.raw_frame(burst) is current
    assert fixed_vision.inspect_slots(view, runtime)[1]["state"] == "occupied"


def test_median_uses_tag_id_and_corner_order_without_changing_measurements(board, monkeypatch):
    cfg, clear = board
    detected = vision._read_marks(clear)
    noisy = dict(reversed(deepcopy(detected).items()))
    noisy[2][3] += (5, -4)
    frames = iter([noisy, detected, noisy, detected, detected])
    monkeypatch.setattr(vision, "_read_marks", lambda _, *, relaxed=False: next(frames))
    burst = sample(cfg, [clear] * 5)
    np.testing.assert_array_equal(burst.corners[2], detected[2])
    assert vision.locate(burst, cfg["table"])["fit_errors_mm"]["2"] < 2


def test_only_multi_frame_hand_placed_fitting_corners_gain_extra_allowance(board, monkeypatch):
    cfg, clear = board
    table = cfg["table"]
    detected = vision._read_marks(clear)
    detected[2][3, 0] += 3
    monkeypatch.setattr(vision, "_read_marks", lambda _, *, relaxed=False: detected)
    with pytest.raises(ValueError, match="02 复核误差"):
        vision.locate(clear, table)
    burst = sample(cfg, [clear] * 5)
    result = vision.locate(burst, table)
    assert 3 < result["fit_errors_mm"]["2"] < result["fit_limit_mm"] == 4
    assert table["board_tol_mm"] == 3
    table["board_tol_mm"] = 2.9
    with pytest.raises(ValueError, match="02 复核误差"):
        vision.locate(burst, table)
    table.update(trial_markers=False, board_tol_mm=3)
    with pytest.raises(ValueError):
        vision.locate(burst, table)


@pytest.mark.parametrize("fault", ["witness", "move", "last", "duplicate"])
def test_bad_witness_motion_or_duplicate_cannot_be_averaged_away(board, monkeypatch, fault):
    cfg, clear = board
    table = cfg["table"]
    reference = vision.locate(clear, table)
    marks = vision._read_marks(clear)
    changed = deepcopy(marks)
    if fault == "witness":
        changed[8][:, 0] += 2.8
    else:
        for points in changed.values():
            points[:, 0] += 5
    frames = iter([marks] * 4 + [changed] if fault == "last" else [changed] * 5)

    def read(_, *, relaxed=False):
        if fault == "duplicate":
            raise ValueError("底板标记 02 重复")
        return next(frames)

    monkeypatch.setattr(vision, "_read_marks", read)
    expected = {"witness": "08 中心误差", "move": "相机已移动", "last": "采样期间", "duplicate": "重复"}
    with pytest.raises(ValueError, match=expected[fault]):
        vision.locate(sample(cfg, [clear] * 5), table, reference)


@pytest.mark.parametrize("fault", ["cancel", "stale"])
def test_stale_camera_or_cancel_aborts_mid_burst(board, fault):
    cfg, frame = board
    calls = []

    def capture(after):
        calls.append(after)
        stamp = after if fault == "stale" and len(calls) == 2 else time.perf_counter()
        return stamp, frame

    def guard():
        if fault == "cancel" and len(calls) >= 2:
            raise RuntimeError("取消采样")

    camera = SimpleNamespace(next_frame=capture)
    with pytest.raises(RuntimeError, match="取消采样" if fault == "cancel" else "过期"):
        fresh_front(camera, cfg, guard)
    assert len(calls) == 2
    assert fresh_front(camera, {}) is frame
    assert len(calls) == 3
