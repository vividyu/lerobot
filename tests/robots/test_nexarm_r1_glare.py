"""R1 illumination alone does not block a pick or count as proof of delivery."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from studio.backend import fixed_vision, table_vision
from studio.backend.table_config import r1_template
from studio.backend.table_sim import TableSimulation
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_folded_open import _standby

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS

pytestmark = pytest.mark.base


@pytest.fixture()
def scene():
    cfg = r1_template()
    table = cfg["table"]
    raw = TableSimulation(cfg).render_front()
    board = table_vision.locate(raw, table)
    xyz = np.array([[*table["destinations"][0]["xy"], table["stone_height_mm"]]], dtype=float)
    uv = cv2.projectPoints(
        xyz, np.asarray(board["rvec"]), np.asarray(board["tvec"]), *table_vision._camera(table)
    )[0]
    center = np.rint(uv[0, 0]).astype(int)

    def stripe(shift=0, *, horizontal=False, width=9, level=252):
        x, y = center
        image = raw.copy()
        tile = image.swapaxes(0, 1) if horizontal else image
        if horizontal:
            x, y = y, x
        distance = np.abs(np.arange(-45, 46) - shift)
        weight = np.clip((width + 5 - distance) / 5, 0, 1)
        # Brighter local board crossed by a neutral light with soft edges.
        tile[y - 55 : y + 56, x - 45 : x + 46] = np.rint(221 + (level - 221) * weight)[None, :, None]
        u, v, w, h = table["profiles"]["front_place"]["gray_roi"]
        image[v : v + h, u : u + w] = (184, 181, 183)
        return image

    return cfg, center, stripe


def _sample(cfg, frames):
    return table_vision.sample_front(iter(frames).__next__, cfg["table"])


def _unknown(cfg, sample, *, obstruction=True):
    view, runtime, _, quality = table_vision.prepare_front(sample, cfg)
    assert quality["front_place"]["local_clip_only"]
    slots = fixed_vision.observed_slots(view, runtime)
    assert slots[0]["state"] == "unknown"
    assert slots[0]["obstruction"] is obstruction
    assert bool(fixed_vision.target_issue(cfg["table"], slots)) is obstruction
    with pytest.raises(ValueError, match="过曝"):
        fixed_vision.require_empty(view, runtime)


@pytest.mark.parametrize("horizontal", [True, False])
def test_matching_strip_is_lighting_only_and_vacancy_still_uses_the_original_pixels(scene, horizontal):
    cfg, _, stripe = scene
    frames = [stripe(shift, horizontal=horizontal) for shift in (0, 0, 1, 0, 0)]
    sample = _sample(cfg, frames)
    view, runtime, _, quality = table_vision.prepare_front(sample, cfg)
    report = quality["front_place"]
    assert report["ok"] and report["reflection_verified"]
    assert report["zone_clip_pct"] > 20
    assert table_vision.lighting_check(sample, cfg["table"], "front_place")["reflection_verified"]
    assert fixed_vision.observed_slots(view, runtime)[0]["state"] == "empty"
    fixed_vision.require_empty(view, runtime)
    # No alteration or erasure of the original reflection or underlying detail.
    single = table_vision.prepare_front(frames[-1], cfg)[0]
    assert np.array_equal(view, single)
    center = tuple(np.rint(runtime["place"][4][:2]).astype(int))
    cv2.circle(view, center, 8, (20, 20, 20), -1)
    assert fixed_vision.observed_slots(view, runtime)[0]["state"] != "empty"
    with pytest.raises(ValueError, match="遮挡"):
        fixed_vision.require_empty(view, runtime)


@pytest.mark.parametrize("horizontal", [False, True])
def test_glare_uses_the_same_subpixel_circle_as_vacancy_check(scene, monkeypatch, horizontal):
    cfg, _, stripe = scene
    masks = []
    real = table_vision._reflection_edges

    def observe(tile, inside):
        masks.append(inside.T if horizontal else inside)
        return real(tile, inside)

    monkeypatch.setattr(table_vision, "_reflection_edges", observe)
    burst = _sample(cfg, [stripe(horizontal=horizontal)] * 5)
    _, runtime, *_ = table_vision.prepare_front(burst, cfg)
    _, _, area = fixed_vision._area(runtime)
    x, y, w, h = cv2.boundingRect(np.rint(np.asarray(runtime["place"])[:4, :2]).astype(np.int32))
    assert len(masks) == 3
    for mask in masks:
        np.testing.assert_array_equal(mask, area[y:y + h, x:x + w])


def test_unproven_light_does_not_claim_vacancy_or_block_a_numbered_pick(scene):
    cfg, _, stripe = scene
    _unknown(cfg, stripe(), obstruction=False)
    sample = _sample(cfg, [stripe()] * 5)
    _unknown(cfg, replace(sample, exposures=sample.exposures[-2:]), obstruction=False)
    _unknown(cfg, _sample(cfg, [stripe(dx) for dx in (0, 0, 5, 0, 0)]), obstruction=False)
    _unknown(cfg, _sample(cfg, [stripe(width=16)] * 5), obstruction=False)
    _unknown(cfg, _sample(cfg, [stripe(level=255)] * 5), obstruction=False)


def test_ringing_outside_the_band_never_heals_an_occlusion_inside_it():
    tile = np.full((86, 86, 3), 223, dtype=np.uint8)
    tile[:, 28:32] = np.array([228, 235, 241, 244])[:, None]
    tile[:, 32:53] = 253
    tile[:, 53:57] = tile[:, 28:32][:, ::-1]
    tile[22, 30] = 246  # one overshoot, followed by a dimmer shoulder
    tile[43, 79] = [226, 225, 212]
    tile[39:41, 74] = [225, 228, 209]  # paired chroma noise with a low channel
    tile[39:41, 75:77] = [224, 212, 236]
    tile[22:25, 20:23] = [224, 217, 233]  # local contrast 12.25, rounded per-channel would give 13
    assert table_vision._reflection_edges(tile) is not None
    dark = tile.copy()
    dark[39, 74] = 209
    assert table_vision._reflection_edges(dark) is None
    colour = tile.copy()
    colour[39:45, 72:78] = [224, 212, 236]
    assert table_vision._reflection_edges(colour) is None
    tile[40, 41] = 240  # a real interruption in the bright core
    assert table_vision._reflection_edges(tile) is None


def test_one_quantized_chroma_peak_cannot_hide_a_patch_or_colour_on_the_light():
    tile = np.full((86, 86, 3), 223, dtype=np.uint8)
    tile[:, 28:32] = np.array([228, 235, 241, 244])[:, None]
    tile[:, 32:53] = 253
    tile[:, 53:57] = tile[:, 28:32][:, ::-1]
    # A 3x3 patch contributes 49/64 to the Gaussian average at its centre.
    tile[35:38, 72:75] = [223, 215, 232]
    tile[36, 73] = [223, 216, 231]
    assert table_vision._reflection_edges(tile) is not None
    tile[35:38, 71:72] = [223, 215, 232]
    assert table_vision._reflection_edges(tile) is None
    tile[35:38, 71:75] = 223
    tile[35:38, 72:75] = [223, 214, 232]
    assert table_vision._reflection_edges(tile) is None


@pytest.mark.parametrize("offset", [-5, 0, 6])
def test_steep_reflection_shoulders_are_distinct_from_an_object_edge(offset):
    # A stripe crosses the whole slot. The transition from 229 to 248
    # is steep, but points into the light on both sides of the stripe.
    tile = np.full((86, 86, 3), 219, dtype=np.uint8)
    start = 32 + offset
    tile[:, start : start + 21] = 253
    ramp = np.array([222, 225, 229, 248, 251])[:, None]
    tile[:, start - 3 : start + 2] = ramp
    tile[:, start + 19 : start + 24] = ramp[::-1]
    tile[20, start + 2] = (246, 245, 247)  # chroma ripple splits a thresholded edge
    assert table_vision._reflection_edges(tile) is not None

    # Identical contrast off the stripe or along its length remains unsafe.
    for row, col, value in [(36, 17, 238), (38, start + 1, 232), (45, start + 10, 241)]:
        occluded = tile.copy()
        occluded[row, col] = value
        assert table_vision._reflection_edges(occluded) is None
    # A white bar has a sharp silhouette even if it crosses the entire slot.
    bar = np.full_like(tile, 219)
    bar[:, start : start + 21] = 253
    assert table_vision._reflection_edges(bar) is None


@pytest.mark.parametrize(
    "bgr", [(190, 205, 209), (255, 255, 255), (228, 228, 228), (40, 40, 40), (105, 65, 126), (131, 152, 125)]
)
@pytest.mark.parametrize("dx", [0, -22])
def test_stone_or_occlusion_in_or_beside_light_band_is_not_empty(scene, bgr, dx):
    cfg, center, stripe = scene
    frame = stripe()
    cv2.circle(frame, center + [dx, 0], 7, bgr, -1)
    _unknown(cfg, _sample(cfg, [frame] * 5))
    _unknown(cfg, _sample(cfg, [stripe()] * 4 + [frame]))


@pytest.mark.parametrize("reverse", [False, True])
def test_reflection_transition_may_end_at_outer_shoulder_but_not_beyond_it(reverse):
    tile = np.full((86, 86, 3), 219, np.uint8)
    tile[:, 32:53] = 253
    tile[:, 28:32] = np.array([226, 228, 245, 244])[:, None]
    tile[:, 53:57] = tile[:, 28:32][:, ::-1]
    if reverse:
        tile = tile[:, ::-1].copy()
    assert table_vision._reflection_edges(tile) is not None
    # The same rise one pixel further out cannot be attributed to this edge.
    tile[:, 28:32] = np.array([228, 245, 245, 244])[:, None]
    assert table_vision._reflection_edges(tile) is None


def test_glare_does_not_bypass_a_bad_overall_exposure(scene):
    cfg, _, stripe = scene
    cfg["table"]["profiles"]["front_place"]["max_clip_pct"] = 0.01
    with pytest.raises(table_vision.ExposureError, match="过曝"):
        table_vision.prepare_front(_sample(cfg, [stripe()] * 5), cfg)


def test_light_only_does_not_invent_an_obstacle_or_erase_a_delivery(scene):
    from studio.backend.sort_round import SortRound, plan_order

    cfg, _, stripe = scene
    burst = _sample(cfg, [stripe(level=255, width=13)] * 5)
    image, runtime, *_ = table_vision.prepare_front(burst, cfg)
    slots = fixed_vision.observed_slots(image, runtime)
    assert fixed_vision.lighting_only(slots[0])
    batch = SortRound(cfg, ["green", "brown"])
    observed = batch.include_delivered({"slots": slots, "items": [
        {"kind": "stone", "color": "green", "xy": [219, -103], "radius_mm": 15, "outer_radius_mm": 15},
        {"kind": "stone", "color": "brown", "xy": [159, -170], "radius_mm": 12, "outer_radius_mm": 12},
    ]})
    assert not observed["occupied_slots"]
    assert plan_order(batch.items, observed, cfg)["feasible_count"] == 2
    first = cfg["table"]["destinations"][0]
    batch.remember(first, {"cleared": True, "landed_xy": first["xy"]}, 15)
    assert batch.include_delivered(observed)["occupied_slots"] == [batch.delivered[1]]
    with pytest.raises(ValueError):
        batch.verify_delivered(slots, 2)


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_oem_two_stones_from_standby_with_saturated_stripe(rig, fixed, scene, monkeypatch):  # noqa: F811
    """No blank-background proof at 1. Still require actual wrist receipts at 1 and 3."""
    _, (x, y), stripe = scene
    overlay = stripe(width=13, level=255)
    render = fixed.render_front
    _standby(rig, fixed)
    fixed.table.update(contest_stones=True, contest_third="taupe")
    fixed.set_stones([("green", [219, -103]), ("brown", [159, -170])])

    def light():
        image = render()
        if not fixed.release_count:
            area = np.s_[y - 55 : y + 56, x - 45 : x + 46]
            image[area] = overlay[area]
        return image

    monkeypatch.setattr(fixed, "render_front", light)
    saved = rig.post("calibrate", config=fixed.cfg, confirmed=True)
    assert saved.status_code == 200
    scan = rig.post("scan", color="green").json()["scene"]
    assert fixed_vision.lighting_only(scan["slots"][0]) and not scan["reason"]
    assert "反光" in scan["occlusion_note"] and CMD_WRITE_POS not in rig.sim.history
    response = rig.post(
        "auto", colors=["green", "brown"], confirmed=True, allow_folded_open=True,
        calibration_id=saved.json()["calibration_id"],
    )
    assert response.status_code == 200
    status = _wait(rig)
    assert status["phase"] == "completed", status["message"]
    assert [(item["number"], item["state"]) for item in status["batch"]["items"]] == [
        (1, "completed"), (3, "completed"),
    ], status["batch"]
    assert fixed.release_count == fixed.grasp_attempts == 2
    assert status["verification"]["cleared"] and status["verification"]["jaw_open"]
    assert status["verification"]["empty_frames"] == 0 and not status["possible_load"]
    assert status["verification"]["tray_frames"] == 2
    for (color, _, xy), index in zip(fixed.releases, [0, 2], strict=True):
        slot = fixed.table["destinations"][index]
        assert color == slot["color"] and np.linalg.norm(np.subtract(xy, slot["xy"])) < 10


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("occupied", [False, True])
def test_oem_round_rechecks_the_same_slot_after_pick(rig, fixed, scene, monkeypatch, occupied):  # noqa: F811
    """Inject only the optical effect at the raw camera, retaining real command and verification paths."""
    _, center, stripe = scene
    x, y = center
    overlay = stripe()
    if occupied:
        cv2.circle(overlay, center, 9, (185, 196, 205), -1)
    render = fixed.render_front
    steps = set()

    def light():
        image = render()
        if not fixed.release_count:
            steps.add(rig.task.state["step"])
            area = np.s_[y - 55 : y + 56, x - 45 : x + 46]
            image[area] = overlay[area]
        return image

    monkeypatch.setattr(fixed, "render_front", light)
    _approve(rig, fixed, [("green", [185, -130])], colors=["green"])
    status = _wait(rig)
    assert status["phase"] == "completed", status["message"]
    item = status["batch"]["items"][0]
    if occupied:
        assert item["state"] == "skipped" and item["rechecks"] == 1
        assert CMD_WRITE_POS not in rig.sim.history
        assert fixed.grasp_attempts == fixed.release_count == 0
    else:
        assert item["state"] == "completed" and "提起核验" in steps
        assert CMD_WRITE_POS in rig.sim.history
        assert fixed.grasp_attempts == fixed.release_count == 1
