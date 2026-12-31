"""Offline checks for small sticker rotations on a fixed-drop test board."""

from copy import deepcopy

import cv2
import numpy as np
import pytest

from studio.backend import table_vision as vision
from studio.backend.table_config import fixed_template
from studio.backend.table_sim import TableSimulation

pytestmark = pytest.mark.base


@pytest.fixture
def board(monkeypatch):
    """Render exact corners with independent camera translation and lens distortion."""
    table = fixed_template()["table"]
    table["trial_markers"] = True
    table["camera"]["dist"][0] = 0.01
    world = vision._marks(table)
    k, dist = vision._camera(table)
    frame = np.zeros((480, 640, 3), np.uint8)

    def observe(missing=(), shift=0, reference=None):
        xyz = world.reshape(-1, 3)
        rvec = np.array([np.pi, 0, 0])
        tvec = np.array([-140.3 + shift, -190.0, 600.0])
        uv = cv2.projectPoints(xyz, rvec, tvec, k, dist)[0].reshape(-1, 4, 2)
        detected = {i: q for i, q in enumerate(uv, 1) if i not in missing}
        monkeypatch.setattr(vision, "_read_marks", lambda _, *, relaxed=False: detected)
        return vision.locate(frame, table, reference)

    return table, world, observe


def rotate(mark, degrees):
    xy = mark[:, :2]
    mat = cv2.getRotationMatrix2D(tuple(xy.mean(axis=0)), -degrees, 1)
    xy[:] = cv2.transform(xy[None], mat)[0]


def test_small_rotation_keeps_the_measured_centre_and_does_not_refit_witnesses(board):
    table, world, observe = board
    previous = deepcopy(table)
    for i in range(6):
        rotate(world[i], (-1) ** i * 3.5)
    reference = observe()
    rotate(world[8], 2.5)
    world[8, :, 0] -= 2.2
    result = observe(reference=reference)
    assert result["fit_ids"] == [1, 2, 3, 4, 5, 6]
    assert result["rvec"] == reference["rvec"]
    assert result["tvec"] == reference["tvec"]
    assert result["marker_angles_deg"]["9"] == pytest.approx(2.5, abs=0.05)
    assert result["center_errors_mm"]["9"] == pytest.approx(2.2, abs=0.05)
    assert result["errors_mm"]["9"] == pytest.approx(2.2, abs=0.05)
    assert table == previous
    table["board_tol_mm"] = 2
    with pytest.raises(ValueError, match="中心误差"):
        observe()


@pytest.mark.parametrize("flag", [False, None])
def test_default_still_checks_unrotated_corners(board, flag):
    table, world, observe = board
    if flag is None:
        del table["trial_markers"]
    else:
        table["trial_markers"] = flag
    rotate(world[8], 2.5)
    world[8, :, 0] -= 2.2
    with pytest.raises(ValueError, match="标记 09 复核误差"):
        observe()


def test_trial_requires_fixed_drop_and_center_only_survey(board):
    table, world, observe = board
    table["marker_corners"] = world.tolist()
    with pytest.raises(ValueError, match="按中心标定"):
        observe()
    del table["marker_corners"], table["fixed_drop"]
    with pytest.raises(ValueError, match="定点抓放"):
        observe()


@pytest.mark.parametrize("tag", [1, 5, 7, 8, 9])
@pytest.mark.parametrize("fault", ["rotation", "translation", "scale", "bad_corner"])
def test_outliers_are_not_absorbed_by_rigid_rotation(board, tag, fault):
    _, world, observe = board
    mark = world[tag - 1]
    if fault == "rotation":
        rotate(mark, -5)
    elif fault == "translation":
        mark[:, 0] += 10
    elif fault == "scale":
        mark[:, 1] += (mark[:, 1] - mark[:, 1].mean()) * 0.12
    else:
        mark[1, 0] += 6
    with pytest.raises(ValueError):
        observe()


def test_occlusion_coverage_and_drift(board):
    _, _, observe = board
    reference = observe()
    assert observe(missing=(2, 5), reference=reference)["fit_ids"] == [1, 3, 4, 6]
    with pytest.raises(ValueError, match="上下左右"):
        observe(missing=(1, 6))
    with pytest.raises(ValueError, match="覆盖"):
        observe(missing=(6,))
    with pytest.raises(ValueError, match="移动"):
        observe(shift=5, reference=reference)


def test_full_image_and_missing_witness():
    cfg = fixed_template()
    cfg["table"]["trial_markers"] = True
    frame = TableSimulation(cfg).render_front()
    board = vision.prepare_front(frame, cfg)[2]
    assert set(board["center_errors_mm"]) == set("123456789")
    blocked = TableSimulation(cfg, scenario="occluded").render_front()
    with pytest.raises(ValueError, match="缺少独立复核码"):
        vision.prepare_front(blocked, cfg)
