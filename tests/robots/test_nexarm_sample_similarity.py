"""Automatic capture de-duplication on synthetic fixed-camera and R1 views."""

import cv2
import numpy as np
import pytest

from studio.backend.sample_similarity import signature, similar
from studio.backend.table_config import r1_template
from studio.backend.table_sim import TableSimulation

pytestmark = pytest.mark.base


def frame(x=330, paint=(0, 100, 0)):
    image = np.full((480, 640, 3), 209, np.uint8)
    for u in range(75, 640, 130):
        cv2.rectangle(image, (u, 44), (u + 32, 76), (2, 2, 2), -1)
        cv2.rectangle(image, (u + 6, 52), (u + 13, 62), (243, 246, 248), -1)
    cv2.circle(image, (x, 298), 8, paint, -1)
    return image


def compare(first, second, expected):
    a, b = signature(first), signature(second)
    assert similar(a, b) is expected
    assert similar(b, a) is expected


def test_repeat_exposure_noise_and_mild_gain_are_duplicates():
    image = frame()
    key = signature(image)
    assert isinstance(key, bytes) and len(key) < 16 * 1024
    assert similar(key, signature(image.copy()))
    rng = np.random.default_rng(3)
    noisy = np.clip(image + rng.normal(5, 4, image.shape), 0, 255).astype(np.uint8)
    compare(image, noisy, True)
    compare(image, cv2.convertScaleAbs(image, alpha=1.04), True)


def test_tiny_target_moves_appears_disappears_and_changes_colour():
    image = frame()
    shifted = frame(x=336)
    assert np.mean(np.any(image != shifted, axis=2)) < 0.001
    compare(image, shifted, False)
    empty = image.copy()
    empty[280:320, 305:355] = 209
    compare(image, empty, False)
    other = frame(paint=(0, 0, 197))
    np.testing.assert_array_equal(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.cvtColor(other, cv2.COLOR_BGR2GRAY)
    )
    compare(image, other, False)


def test_local_shadow_and_real_exposure_or_colour_changes_are_retained():
    image = frame()
    shadow = image.copy()
    shadow[225:331, 269:453] //= 2
    compare(image, shadow, False)
    compare(image, cv2.convertScaleAbs(image, alpha=0.8), False)
    compare(image, cv2.add(image, (0, 10, 0, 0)), False)


def test_r1_one_stone_shift_and_camera_repositioning_are_new_samples():
    sim = TableSimulation(r1_template())

    def snapshot(x):
        sim.set_stones([("red", [x, -86]), ("green", [152, -170]), ("brown", [226, -175])])
        return sim.render_front()

    first = snapshot(185)
    compare(first, snapshot(185), True)
    compare(first, snapshot(190), False)
    sim.shift = 5
    compare(first, snapshot(185), False)


def test_incompatible_or_truncated_history_does_not_suppress_a_new_capture():
    key = signature(frame())
    assert not similar(key, key[:-1])
    assert not similar(key, b"old!" + key[4:])
    assert not similar(key, signature(cv2.resize(frame(), (320, 240))))
    with pytest.raises(ValueError, match="BGR"):
        signature(np.zeros((480, 640), np.uint8))
