"""Registered R1 taupe contours must be backed by three independent overhead views."""

import cv2
import numpy as np
import pytest

from studio.backend import color_vision, contest_stones, table_config

pytestmark = pytest.mark.base


def _tile(*, sigma=1.5, shift=0, bgr=(75, 79, 84), bg=135):
    tile = np.full((64, 64, 3), bg, np.uint8)
    cv2.ellipse(tile, (32 + shift, 32), (8, 7), 10, 0, 360, bgr, -1)
    return cv2.GaussianBlur(tile, (0, 0), sigma)


def _outline(tile):
    mask = contest_stones.mask(tile, cv2.cvtColor(tile, cv2.COLOR_BGR2HSV), "taupe", overhead=True)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    return max(contours, key=cv2.contourArea)


def _scan(tile, previous, *, wide_left=False):
    cfg = table_config.r1_template()
    cfg["table"].update(contest_stones=True, contest_third="taupe", fixed_drop={"xy": [-69.7, -284]})
    if wide_left:
        cfg["table"]["camera"].update(wide_left=True, cx=416)
    # Registered plane centred on the taupe specimen, with an offset into the full frame.
    offsets = [(-50, -50), (50, -50), (50, 50), (-50, 50), (0, 0)]
    cfg["pick"] = [[300 + x, 180 + y, 159 + x, -170 - y] for x, y in offsets]
    cfg["place"] = [[130 + x, 260 + y, -69.7 + x, -284 - y] for x, y in offsets]
    cfg["_contest_history"] = (268, 148, previous)
    image = np.full((480, 640, 3), 135, np.uint8)
    image[148:212, 268:332] = tile
    return color_vision.scan(image, cfg, "brown")


def test_small_taupe_uses_registered_history_and_retains_the_third_slot_key():
    tile = _tile()
    assert not color_vision._sharp(tile, _outline(tile), fixed_pick=True)
    scene = _scan(tile, [_tile(shift=1), _tile(shift=-1)])
    assert not scene["reason"]
    assert scene["stone"]["color"] == "brown"
    assert scene["stone"]["xy"] == pytest.approx([159, -170], abs=1)
    assert scene["destination"]["xy"] == [-69.7, -284]


@pytest.mark.parametrize("problem", ["one_frame", "empty", "shifted", "occluded", "wrong_origin", "ivory"])
def test_bad_history_keeps_the_unverified_contour_as_an_obstacle(problem):
    previous = [_tile(), _tile()]
    if problem == "one_frame":
        previous.pop()
    elif problem == "empty":
        previous[0].fill(135)
    elif problem == "shifted":
        previous[1] = _tile(shift=5)
    elif problem == "occluded":
        previous[0][29:36, 29:36] = 70
    elif problem == "wrong_origin":
        previous[0] = previous[0][:30]
    elif problem == "ivory":
        previous[0] = _tile(bgr=(125, 137, 140))
    scene = _scan(_tile(), previous)
    assert "轮廓不清晰" in scene["reason"]
    assert not scene["stone"]
    assert len(scene["items"]) == 1 and scene["items"][0]["unverified"]


@pytest.mark.parametrize(
    "params",
    [
        {"sigma": 3.5},
        {"bg": 100},
        {"bgr": (76, 76, 76)},
        {"bgr": (76, 77, 80)},
        {"bgr": (20, 20, 20)},
    ],
    ids=["blur", "weak_contrast", "shadow", "warm_shadow", "ink"],
)
def test_stationary_background_and_blur_are_not_recovered_as_taupe(params):
    tile = _tile(**params)
    assert not contest_stones.supported(tile, _outline(_tile()), "taupe", (0, 0, [_tile(**params), _tile(**params)]))


def test_overhead_history_does_not_enable_single_frame_wrist_or_ivory_fallback():
    tile = _tile()
    for pigment in ("taupe", "brown"):
        assert not contest_stones.supported(tile, _outline(tile), pigment, None, wrist=True)
        assert not contest_stones.supported(tile, _outline(tile), pigment, None)


def _low_chroma(*, sigma=0.85, shift=0, paint=(75, 74, 78), board=(149, 148, 147)):
    # Three BGR levels of red cast over a slightly cool board. Absolute
    # hue wraps near zero and the direct pigment mask loses this silhouette.
    return _tile(sigma=sigma, shift=shift, bgr=paint, bg=board)


def test_wide_taupe_needs_three_frames_with_two_independent_channel_steps():
    tile = _low_chroma(paint=(74, 73, 76), board=144)
    previous = [tile.copy(), tile.copy()]
    assert not _scan(tile, previous)["stone"]
    other = _low_chroma(paint=(72, 74, 76), board=144)
    assert _scan(other, [tile, other], wide_left=True)["stone"]
    result = _scan(tile, previous, wide_left=True)
    assert result["stone"] and not result["reason"]
    assert result["destination"]["xy"] == [-69.7, -284]
    for bad in (
        _low_chroma(paint=(74, 74, 74), board=144),
        _low_chroma(paint=(74, 74, 76), board=144),
        _low_chroma(paint=(67, 68, 70), board=144),
        _low_chroma(paint=(72, 74, 76), board=(144, 148, 152)),
        _low_chroma(paint=(74, 73, 76), board=(144, 143, 146)),
        _low_chroma(paint=(74, 73, 76), board=144, shift=5),
        _low_chroma(paint=(74, 73, 76), board=144, sigma=3.5),
    ):
        assert not _scan(tile, [bad, tile], wide_left=True)["stone"]
        assert not _scan(bad, previous, wide_left=True)["stone"]


def test_wide_shadow_passing_direct_taupe_mask_remains_an_unverified_obstacle():
    tile = _low_chroma(paint=(72, 74, 76), board=(144, 148, 152))
    scene = _scan(tile, [tile.copy(), tile.copy()], wide_left=True)
    assert not scene["stone"] and "阴影" in scene["reason"]
    assert len(scene["items"]) == 1 and scene["items"][0]["unverified"]


def test_low_chroma_silhouette_requires_registered_local_contrast():
    tile = _low_chroma()
    assert not _scan(tile, [])["stone"]
    scene = _scan(tile, [_low_chroma(), _low_chroma(paint=(75, 75, 78))])
    assert not scene["reason"]
    assert scene["stone"]["xy"] == pytest.approx([159, -170], abs=1)


@pytest.mark.parametrize(
    "problem", ["missing", "shift", "covered", "ink", "neutral", "warm_board", "shadow", "noise"],
)
def test_low_chroma_fallback_rejects_bad_current_or_past_evidence(problem):
    tile = _low_chroma()
    previous = [_low_chroma(), _low_chroma()]
    if problem == "missing":
        previous.pop()
    elif problem == "shift":
        previous[0] = _low_chroma(shift=5)
    elif problem == "covered":
        previous[1][29:36, 29:36] = 160
    else:
        if problem == "ink":
            tile = _low_chroma(paint=(37, 36, 40))
        elif problem == "neutral":
            tile = _low_chroma(paint=(70, 70, 70))
        elif problem == "warm_board":
            tile = _low_chroma(board=(142, 144, 145))
        elif problem == "shadow":
            tile = _low_chroma(sigma=3.5)
        elif problem == "noise":
            tile.fill(144)
            tile[::4, ::4] = (75, 74, 78)
        previous = [tile.copy(), tile.copy()]
    assert not _scan(tile, previous)["stone"]
