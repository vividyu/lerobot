"""Offline registration on the R1 print at an oblique camera angle."""

from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest

from studio.backend import table_config, table_vision as vision

pytestmark = pytest.mark.base


@pytest.fixture(scope="module")
def tilted_board() -> tuple[dict, list[np.ndarray]]:
    """Project the artwork with roughly 20 px far edges and varying compression noise."""
    table = table_config.r1_template()["table"]
    table["camera"]["dist"] = [0.0] * 5
    path = Path(__file__).parents[2] / "studio/frontend/src/assets/board-r1.png"
    print_bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    camera, _ = vision._camera(table)
    paper = np.array([[1 / 3, 0, -219.7], [0, -1 / 3, 60], [0, 0, 1]])
    pose = {"rvec": [2.84, -0.055, -0.043], "tvec": [-156, -284, 466]}
    projected = cv2.warpPerspective(
        print_bgr, vision._homography(pose, camera, 0) @ paper, (640, 480), borderValue=(70,) * 3
    )
    image = cv2.GaussianBlur(projected, (5, 5), 0.9)
    rng = np.random.default_rng(3)
    images = []
    for _ in range(15):
        noise = rng.normal(0, 1.5, image.shape[:2])
        noisy = np.clip(image + noise[:, :, None], 0, 255).astype(np.uint8)
        ok, compressed = cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, 78])
        assert ok
        images.append(cv2.imdecode(compressed, cv2.IMREAD_COLOR))
    return table, images


def test_r1_short_edges_stay_registered_across_jpeg_bursts(tilted_board, monkeypatch):
    table, images = tilted_board
    direct = vision.locate(images[0], table)
    homography = cv2.findHomography

    def no_random_sampling(src, dst, method, *args):
        # All measured corners agree, including the ones on the far edge.
        assert len(src) == 6 * 4 and method == 0
        return homography(src, dst, method, *args)

    monkeypatch.setattr(cv2, "findHomography", no_random_sampling)
    for start in range(0, len(images), 5):
        sample = vision.sample_front(iter(images[start : start + 5]).__next__, table)
        pose = vision.locate(sample, table, direct)
        assert pose["fit_ids"] == list(range(1, 7))
        assert set(pose["errors_mm"]) == {"7", "8", "9"}
        assert pose["fit_limit_mm"] == table["board_tol_mm"] == 3.0
        assert pose["max_error_mm"] <= 3.0
        assert pose["drift_mm"] < 1.0


def test_r1_oblique_view_preserves_ends_and_identifies_cropped_slots():
    # Recorded 640x480 corner observations only. The initial fit misses one
    # corner of 06, then RANSAC loses *both* tags on the left edge.
    corners = np.array([
        [[47.52, 123.44], [72.21, 108.48], [83.63, 125.65], [57.48, 140.8]],
        [[116.8, 82.8], [140.63, 69.16], [153.59, 85.14], [129.36, 99.08]],
        [[181.35, 45.97], [203.36, 33.37], [217.27, 48.23], [194.88, 61.11]],
        [[322.6, 208.49], [347.38, 189.99], [368.81, 213.2], [343.5, 232.58]],
        [[157.47, 331.42], [188.66, 308.05], [207.5, 337.49], [175.54, 362.46]],
        [[37.48, 421.71], [72.14, 395.52], [88.19, 430.67], [53.34, 457.91]],
        [[177.71, 222.22], [205.08, 203.26], [222.45, 226.38], [194.38, 246.35]],
        [[98.43, 375.37], [132.5, 349.77], [150.29, 382.24], [115.35, 409.58]],
        [[258.13, 134.43], [281.87, 118.58], [299.62, 137.69], [275.4, 153.87]],
    ])
    table = table_config.r1_template()["table"]
    camera, dist = vision._camera(table)
    src = vision._marks(table)[:6, :, :2].reshape(-1, 2)
    dst = cv2.undistortPoints(corners[:6].reshape(-1, 1, 2), camera, dist, P=camera)[:, 0]
    assert vision._printed_consensus(src, dst, 1.8)
    assert not vision._printed_consensus(src, dst, 1.0)
    marks = dict(enumerate(corners, 1))
    frame = vision.FrontSample(np.zeros((480, 640, 3), dtype=np.uint8), marks, marks, 5, 5)
    with pytest.raises(ValueError, match="2 号落点（左侧约 65 px）.*3 号落点（左侧约 42 px）"):
        vision.locate(frame, table)
    marks[9][:, 0] += 5
    with pytest.raises(ValueError, match="标记 09 复核误差"):
        vision.locate(frame, table)


@pytest.mark.parametrize("fault", ["missing", "moved", "reordered", "witness", "latest"])
def test_r1_printed_pose_rejects_invalid_evidence(tilted_board, fault):
    table, images = tilted_board
    sample = vision.sample_front(iter(images).__next__, table)
    if fault == "missing":
        for tag in (3, 4):
            del sample.corners[tag]
        message = "上下左右"
    elif fault == "latest":
        sample.latest[8][:, 1] += 5
        message = "采样期间"
    else:
        idx = 9 if fault == "witness" else 4
        points = deepcopy(sample.corners[idx])
        changed = np.roll(points, 1, axis=0) if fault == "reordered" else points + [7, 0]
        sample.corners[idx] = sample.latest[idx] = changed
        message = f"标记 {idx:02} 复核误差"
    with pytest.raises(ValueError, match=message):
        vision.locate(sample, table)


@pytest.mark.parametrize("gap", [2, 3])
@pytest.mark.parametrize("issue", ["blur", "focus", "occluded"])
def test_r1_waits_for_three_uninterrupted_exposures(tilted_board, monkeypatch, gap, issue):
    table, images = tilted_board
    frames = images.copy()
    if issue == "blur":
        frames[gap] = np.zeros_like(images[gap])
    elif issue == "focus":
        focus = vision._marker_focus
        monkeypatch.setattr(
            vision, "_marker_focus", lambda image, tags: 0 if image is frames[gap] else focus(image, tags)
        )
    else:
        detect = vision._table_marks

        def read_marks(image, config, *, relaxed=False):
            if image is frames[gap]:
                raise vision.MissingMarks("缺少独立复核码 09")
            return detect(image, config, relaxed=relaxed)

        monkeypatch.setattr(vision, "_table_marks", read_marks)
    sample = vision.sample_front(iter(frames).__next__, table)
    assert sample.total == gap + 4
    assert sample.frame is frames[gap + 3]
    np.testing.assert_array_equal(sample.exposures, frames[gap + 1 : gap + 4])


def test_r1_intermittent_gaps_never_produce_a_short_vote(tilted_board, monkeypatch):
    table, images = tilted_board
    blank = np.zeros_like(images[0])
    frames = [blank if i % 3 == 1 else images[0] for i in range(7)]
    monkeypatch.setattr(vision, "_MAX_EXPOSURES", len(frames))
    with pytest.raises(ValueError, match="连续三帧"):
        vision.sample_front(iter(frames).__next__, table)


def test_r1_waiting_for_a_fresh_vote_propagates_cancellation(tilted_board):
    table, images = tilted_board

    def read():
        yield from images[:3]
        yield np.zeros_like(images[0])
        yield images[4]
        raise RuntimeError("采样已取消")

    with pytest.raises(RuntimeError, match="采样已取消"):
        vision.sample_front(read().__next__, table)
