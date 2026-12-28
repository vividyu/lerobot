"""No devices. R1 competition colour, optical evidence, instance geometry and OEM round."""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend import (
    color_sort,
    color_task,
    color_vision,
    pick_lighting,
    seg_perception,
    table_sim,
    table_vision,
)
from tests.robots import test_nexarm_v1 as v1
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_contest_stones import FIELD, _config
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401

pytestmark = pytest.mark.base


class InstanceFixture:
    """Synthetic raw masks from the renderer. No access to poses, scene state or projection."""

    def __init__(self, table, *, single=False):
        self.paint = table_sim._contest_paint(table)
        self.single = single
        self.calls = 0

    def active(self):
        return "a" * 32

    def prepare_active(self):
        pass

    def predict(self, frame, model_id):
        assert model_id == self.active()
        self.calls += 1
        rows = []
        for color, paint in self.paint.items():
            mask = cv2.inRange(frame, paint, paint)
            rows.extend(
                {"color": None if self.single else color, "score": 0.95, "points": shape[:, 0].tolist()}
                for shape in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                if cv2.contourArea(shape) > 60
            )
        return rows


@pytest.mark.parametrize("single", [False, True])
def test_contest_palette_does_not_disable_model_and_never_picks_obstacle(single):
    cfg = _config()
    table = cfg["table"]
    table["contest_third"] = "taupe"
    sim = table_sim.TableSimulation(cfg)
    sim.set_stones(FIELD)
    sample = table_vision.sample_front(sim.render_front, table)
    engine = InstanceFixture(table, single=single)
    scene, info = color_sort.preview(sample, cfg, "brown", segmenter=engine)
    assert engine.calls == 3 and info["quality"]["segmentation"]["stable_frames"] == 3
    assert scene["stone"]["color"] == "brown" and len(scene["items"]) == 3
    assert all(len(item["outline_uv"]) >= 3 for item in scene["items"])

    def overlap(frame, model_id):
        stones = InstanceFixture(table).predict(frame, model_id)
        brown = next(obj for obj in stones if obj["color"] == "brown")
        return [*stones, {**brown, "color": "obstacle", "score": 0.38}]

    engine.predict = overlap
    scene, info = color_sort.preview(sample, cfg, "brown", segmenter=engine)
    assert info["quality"]["segmentation"]["obstacles"] == 1
    assert not scene["stone"]
    obstacle = next(i for i in scene["items"] if i.get("obstacle"))
    assert obstacle["unverified"] and obstacle["outline_mm"] and not obstacle["clipped"]
    with pytest.raises(ValueError, match="未核实"):
        color_vision.select_candidate(scene, obstacle)
    color_task.check_neighbors(scene, copy.deepcopy(scene), cfg)
    for change in ("rotate", "class", "disappear"):
        observed = copy.deepcopy(scene)
        item = next(i for i in observed["items"] if i.get("obstacle"))
        if change == "rotate":
            points = np.asarray(item["outline_mm"]) - item["xy"]
            item["outline_mm"] = (points @ [[0, 1], [-1, 0]] + item["xy"]).tolist()
        elif change == "class":
            item["obstacle"] = False
        else:
            observed["items"].remove(item)
        with pytest.raises(color_task.NeighborChanged):
            color_task.check_neighbors(scene, observed, cfg)


def test_offset_instance_uses_only_an_isolated_confirmed_rim_and_retains_the_core():
    mask = np.zeros((140, 180), np.uint8)
    pigment = cv2.ellipse(mask.copy(), (95, 65), (22, 15), 0, 0, 360, 255, -1)
    mask = cv2.ellipse(mask, (91, 65), (22, 15), 0, 0, 360, 255, -1)
    view = np.full((*mask.shape, 3), 128, np.uint8)
    view[pigment > 0] = (87, 91, 98)
    history = (0, 0, [view.copy(), view.copy()])
    aligned = seg_perception._align_stone(mask, pigment, view, history)
    assert not np.any(pigment & ~aligned) and np.any(aligned & ~mask)
    assert not np.any(cv2.erode(mask, None, iterations=2) & ~aligned)
    assert seg_perception._align_stone(mask, pigment, view, None) is mask
    history[2][0][:] = 128
    assert seg_perception._align_stone(mask, pigment, view, history) is mask
    foreign = cv2.rectangle(pigment.copy(), (116, 60), (152, 73), 255, -1)
    assert seg_perception._align_stone(mask, foreign, view, (0, 0, [view, view])) is mask


def test_neutral_overshoot_only_removes_outer_pixels_confirmed_in_all_exposures():
    mask = np.zeros((120, 160), np.uint8)
    pigment = cv2.ellipse(mask.copy(), (80, 60), (22, 16), 0, 0, 360, 255, -1)
    mask = cv2.dilate(pigment, None, iterations=2)
    view = np.full((*mask.shape, 3), 128, np.uint8)
    view[pigment > 0] = (102, 64, 123)
    previous = view.copy()
    previous[59:63, 104] = 70
    refined = seg_perception._align_stone(mask, pigment, view, (0, 0, [view, previous]))
    assert np.all(refined[59:63, 104] == 255)
    assert not np.any(pigment & ~refined)
    assert cv2.countNonZero(refined) < cv2.countNonZero(mask)


def _stripe():
    # A near-white stripe crosses a boundary; most of it is outside the crop.
    columns = np.arange(230)
    profile = np.clip((13 - np.abs(columns - 54)) / 4, 0, 1)
    tile = np.full((220, 230, 3), 222, np.uint8)
    tile[92:] = (222 + 31 * profile[None, :, None]).astype(np.uint8)
    return tile


def test_glare_requires_three_soft_bands_and_context_outside_crop():
    tile = _stripe()
    area, expanded = np.s_[60:150, 60:170], np.s_[0:220, 0:230]

    def check(frames):
        return pick_lighting.glare(frames, area, expanded, tile.shape[:2])

    mask = check([tile.copy() for _ in range(3)])
    assert mask is not None and mask[115, 60] and not mask[115, 58] and not mask[115, 88]
    assert check([tile]) is None
    for kind in ("moved", "hard", "white", "dark", "coloured", "short", "saturated"):
        other = tile.copy()
        if kind == "moved":
            other = np.roll(other, 5, axis=1)
        if kind == "hard":
            other[92:, 40:70] = 222
            other[92:, 42:66] = 253
        if kind == "white":
            other[:] = 222
            cv2.circle(other, (60, 122), 15, (253,) * 3, -1)
        if kind == "dark":
            other[109:134, 60:74] = 55
        if kind == "coloured":
            other[110:121, 66:69] = (95, 143, 90)
        if kind == "short":
            other[160:] = 222
        if kind == "saturated":
            other[95:, 47:63] = 255
        assert check([tile, other, tile]) is None, kind
        if kind != "moved":
            assert check([other] * 3) is None, kind


def test_explicit_obstacle_and_colour_conflict_survive_optical_rejection():
    mask = np.zeros((120, 160), np.uint8)
    mask[20:80, 6:14] = 255
    view = np.full((*mask.shape, 3), 152, np.uint8)
    view[mask > 0] = 186
    region = np.full_like(mask, 255)
    runtime = {"_glare": mask}
    assert seg_perception._fuse(view, runtime, [], region)[1] == []
    obstacle = {"color": "obstacle", "mask": mask, "score": 0.97}
    _, unknown = seg_perception._fuse(view, runtime, [obstacle], region)
    assert not unknown and runtime["_seg_obstacles"] == [obstacle]
    _, unknown = seg_perception._fuse(view, runtime, [{**obstacle, "color": "green"}], region)
    assert len(unknown) == 1


def test_soft_neutral_shadow_needs_history_and_a_nearby_confirmed_object():
    used = np.zeros((120, 160), np.uint8)
    used[35:66, 20:55] = 255
    contour = np.int32([[[59, 38]], [[66, 38]], [[66, 63]], [[59, 63]]])
    view = np.full((*used.shape, 3), 134, np.uint8)
    view[35:68, 57:69] = np.arange(90, 114, 2)[None, :, None]
    runtime = {"_contest_history": (0, 0, [view.copy(), view.copy()])}
    assert pick_lighting.penumbra(view, contour, used, runtime)
    assert runtime["_lighting_artifacts"][0]["kind"] == "shadow"
    assert not pick_lighting.penumbra(view, contour, used, {})
    assert not pick_lighting.penumbra(view, contour, used * 0, runtime)
    for bgr in [(70, 70, 70), (80, 85, 102)]:
        changed = view.copy()
        changed[38:64, 59:67] = bgr
        assert not pick_lighting.penumbra(changed, contour, used, runtime)


@pytest.mark.parametrize("hard", [False, True])
def test_only_diffuse_dark_residual_is_filtered_after_fusion(hard):
    region = np.full((120, 140), 255, np.uint8)
    mask = cv2.rectangle(np.zeros_like(region), (24, 30), (54, 80), 255, -1)
    item = {"color": "green", "score": 0.97, "mask": mask}
    y, x = np.indices(region.shape)
    light = (148 - 49 * np.exp(-((x - 61) / 8) ** 2 - ((y - 54) / 19) ** 2)).astype(np.uint8)
    if hard:
        light[:] = 148
        light[46:64, 58:68] = 90
    view = cv2.cvtColor(light, cv2.COLOR_GRAY2BGR)
    view[mask != 0] = table_sim.PAINT["green"]
    runtime = {"_contest_history": (0, 0, (view.copy(), view.copy()))}
    masks, unknown = seg_perception._fuse(view, runtime, [item], region)
    np.testing.assert_array_equal(mask, masks["green"])
    assert bool(unknown) == hard
    if not hard:
        assert runtime["_lighting_artifacts"][0]["kind"] == "shadow"


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_taupe_contest_palette_round_uses_model_at_every_recheck(rig, fixed, monkeypatch):  # noqa: F811
    fixed.table.update(contest_stones=True, contest_third="taupe")
    engine = InstanceFixture(fixed.table)
    monkeypatch.setattr(rig.task, "segmenter", engine)
    _approve(rig, fixed, [("green", [196, -77]), ("red", [152, -157]), ("brown", [228, -167])])
    result = _wait(rig)
    assert result["phase"] == "completed", (result["message"], result["batch"]["items"])
    assert all(obj["state"] == "completed" for obj in result["batch"]["items"])
    assert CMD_WRITE_POS in rig.sim.history
    assert engine.calls >= 3 * 3 and engine.calls % 3 == 0
    assert fixed.release_count == fixed.grasp_attempts == 3


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_estop_during_segmentation_drops_inflight_result(rig, fixed, monkeypatch):  # noqa: F811
    fixed.table.update(contest_stones=True, contest_third="taupe")
    engine = InstanceFixture(fixed.table)
    predict = engine.predict

    def interrupt(frame, model_id):
        rows = predict(frame, model_id)
        if engine.calls == 1:
            rig.sim.paused.set()
            assert rig.sim.resume.wait(5)
        return rows

    engine.predict = interrupt
    monkeypatch.setattr(rig.task, "segmenter", engine)
    try:
        _approve(rig, fixed, FIELD)
        _wait(rig, until_pause=True)
        assert rig.sim.paused.is_set()
        assert rig.api.post(v1.STOP).status_code == 200
        assert rig.task.cancel.is_set()
    finally:
        rig.sim.resume.set()
    worker = rig.mgr._motion_thread
    worker.join(5)
    assert not worker.is_alive()
    assert rig.mgr.get_snapshot()["estop"]
    assert rig.task.status()["phase"] in ("stopped", "error")
    assert CMD_WRITE_POS not in rig.sim.history
    assert fixed.release_count == fixed.grasp_attempts == 0


@pytest.mark.skipif(
    not os.getenv("NEXARM_TEST_CONTEST_SEG_PACKAGE"), reason="Requires an isolated four-class competition model"
)
@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
def test_trained_four_class_onnx_round_with_stationary_obstacle(rig, fixed, monkeypatch):  # noqa: F811
    fixed.table.update(contest_stones=True, contest_third="taupe")
    registry = rig.task.segmenter.models
    info = registry.import_model(Path(os.environ["NEXARM_TEST_CONTEST_SEG_PACKAGE"]).read_bytes())
    assert info["classes"] == ["green", "red", "brown", "obstacle"]
    registry.activate(info["id"], rig.task.segmenter.prepare_loaded)
    render = fixed.render_front

    def with_block():
        return cv2.rectangle(render(), (428, 122), (465, 158), (46, 85, 180), -1)

    monkeypatch.setattr(fixed, "render_front", with_block)
    stones = [("green", [196, -77]), ("red", [152, -157]), ("brown", [228, -167])]
    slots = _approve(rig, fixed, stones)
    result = _wait(rig)
    assert result["phase"] == "completed", (result["message"], result["batch"]["items"])
    assert all(entry["state"] == "completed" for entry in result["batch"]["items"])
    assert result["quality"]["segmentation"]["obstacles"] == 1
    assert fixed.release_count == fixed.grasp_attempts == 3
    assert CMD_WRITE_POS in rig.sim.history
    for color, source, actual in fixed.releases:
        slot = next(slot for slot in slots if slot["color"] == color)
        assert source == dict(stones)[color]
        assert math.dist(actual, slot["xy"]) + fixed.table["stone_radius_mm"] < 45
