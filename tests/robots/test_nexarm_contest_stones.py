"""The measured R1 set uses a different palette from the training labels."""

import json
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lerobot.motors.nexarm.nexarm import CMD_WRITE_POS
from studio.backend import color_sort, color_vision, contest_stones, seg_train, table_config, table_sim, table_vision
from tests.robots.test_nexarm_contest_joint import _approve, _wait
from tests.robots.test_nexarm_fixed_joint import fixed, rig  # noqa: F401
from tests.robots.test_nexarm_r1 import _gateway

pytestmark = pytest.mark.base
FIELD = [("green", [190.4, -74.2]), ("red", [135.5, -158.1]), ("brown", [238.8, -162.5])]


def _config():
    cfg = table_config.r1_template()
    cfg["table"]["contest_stones"] = True
    return cfg


def test_r1_saved_draft_does_not_inherit_previous_scene_approval(tmp_path):
    cfg = _config()
    path = tmp_path / "color_sort.json"
    path.write_text(json.dumps({"config": cfg, "calibration": "old"}), encoding="utf-8")
    task = _gateway(tmp_path)
    state = task.status()
    assert state["config"] == cfg and state["needs_review"] and not state["calibration_id"]
    assert "R1" in state["message"]
    with pytest.raises(ValueError, match="复核"):
        task.require_saved(cfg)


def test_reject_non_r1_and_incompatible_assignment():
    corner = table_config.template("corner", fixed=True)
    corner["table"]["contest_stones"] = True
    cfg = _config()
    cfg["table"]["destinations"][2]["color"] = "yellow"
    for invalid in (cfg, corner):
        with pytest.raises(ValueError, match="标准玉石"):
            color_sort.open_config(color_sort.SortConfig.model_validate(invalid))
    orphan = table_config.r1_template()
    orphan["table"]["contest_third"] = "taupe"
    with pytest.raises(ValueError, match="灰棕石"):
        color_sort.open_config(color_sort.SortConfig.model_validate(orphan))


def test_competition_palette_allows_deploy_switch_and_explicit_opencv(tmp_path):
    activated = []
    store = SimpleNamespace(activate=lambda name, prepare: activated.append(name))
    app = FastAPI()
    app.include_router(seg_train.router(store))
    with TestClient(app) as client:
        assert client.post("/api/seg/activate", json={"model_id": "old"}).status_code == 200
        assert client.post("/api/seg/activate", json={"model_id": "opencv"}).status_code == 200
    assert activated == ["old", "opencv"]
    cfg = _config()
    sim = table_sim.TableSimulation(cfg)
    sim.set_stones(FIELD)
    burst = table_vision.sample_front(sim.render_front, sim.table)
    task = _gateway(tmp_path)
    task.state["config"] = cfg
    task.segmenter = SimpleNamespace(active=lambda: "model", prepare_active=lambda: activated.append("load"))
    task._prepare_vision(cfg)
    assert task._seg_model() == "model" and activated[-1] == "load"
    task.segmenter.active = lambda: "opencv"
    assert task._seg_model() == "opencv"
    for color, position in FIELD:
        scene, _ = color_sort.preview(burst, cfg, color, segmenter=task.segmenter)
        assert not scene["reason"] and math.dist(scene["stone"]["xy"], position) < 3
        assert len(scene["items"]) == 3


@pytest.mark.parametrize("key,bgr", [("green", (93, 107, 90)), ("red", (72, 47, 86)), ("brown", (125, 137, 140))])
def test_measured_core_colour_has_one_label_on_both_cameras(key, bgr):
    image = np.full((480, 640, 3), 144, np.uint8)
    cv2.ellipse(image, (320, 240), (34, 43), 12, 0, 360, bgr, -1)
    cfg = _config()
    for color, _ in FIELD:
        assert bool(color_vision.target_pixels(image, color, cfg)[240, 320]) == (key == color)
    assert np.linalg.norm(color_vision.wrist_center(image, cfg, key) - [320, 240]) < 1


@pytest.mark.parametrize("bgr", [(255, 255, 255), (134, 134, 134), (21, 33, 240), (48, 91, 149)])
def test_glare_grey_and_legacy_pigments_do_not_become_targets(bgr):
    image = np.full((480, 640, 3), 144, np.uint8)
    image[:, 305:335] = bgr
    assert not any(color_vision.target_pixels(image, color, _config()).any() for color, _ in FIELD)


@pytest.mark.parametrize(
    "paint,expected",
    [((65, 68, 73), True), ((95, 100, 108), True), ((67, 67, 67), False),
     ((67, 68, 70), False), ((37, 37, 37), False), ((125, 137, 140), False), ((90, 56, 102), False)],
)
def test_taupe_is_distinct_from_neutral_shadows_ink_ivory_and_magenta(paint, expected):
    cfg = _config()
    cfg["table"]["contest_third"] = "taupe"
    image = np.full((480, 640, 3), 144, np.uint8)
    cv2.ellipse(image, (301, 242), (19, 28), 25, 0, 360, paint, -1)
    assert bool(color_vision.target_pixels(image, "brown", cfg)[242, 301]) == expected
    if expected:
        assert not color_vision.target_pixels(image, "brown", _config()).any()
        assert np.linalg.norm(color_vision.wrist_center(image, cfg, "brown") - [301, 242]) < 1


@pytest.mark.parametrize("xy,reason", [([245.6, -194.8], "贴边"), ([244, -182], "取料区外")])
def test_taupe_can_be_detected_outside_the_print_without_authorising_pick(xy, reason):
    cfg = _config()
    cfg["table"]["contest_third"] = "taupe"
    cfg["table"]["stone_radius_mm"] = 11
    sim = table_sim.TableSimulation(cfg)
    sim.set_stones([("brown", xy)])
    scene, _ = color_sort.preview(table_vision.sample_front(sim.render_front, sim.table), cfg, "brown")
    assert len(scene["items"]) == 1 and scene["items"][0]["color"] == "brown"
    assert not scene["stone"] and reason in scene["reason"]


def test_out_of_palette_neighbour_remains_an_obstacle():
    cfg = _config()
    sim = table_sim.TableSimulation(cfg)
    sim.set_stones(FIELD[:2])
    sim.stones[1]["paint"] = table_sim.PAINT["red"]
    scene, _ = color_sort.preview(table_vision.sample_front(sim.render_front, sim.table), cfg, "green")
    assert any(item["color"] == "unknown" and item.get("unverified") for item in scene["items"])


def test_pale_edge_requires_two_recent_matching_views_and_local_contrast():
    board = np.full((96, 96, 3), 140, np.uint8)
    tile = board.copy()
    cv2.circle(tile, (48, 48), 18, (125, 137, 140), -1)
    mask = contest_stones.mask(tile, cv2.cvtColor(tile, cv2.COLOR_BGR2HSV), "brown", overhead=True)
    contour = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
    assert contest_stones.supported(tile, contour, "brown", (0, 0, (tile, tile)))
    assert not contest_stones.supported(tile, contour, "brown", (0, 0, (board, tile)))
    blurred = cv2.GaussianBlur(tile, (31, 31), 8)
    assert not contest_stones.supported(blurred, contour, "brown", (0, 0, (blurred, blurred)))


@pytest.mark.parametrize("fixed", ["r1"], indirect=True)
@pytest.mark.parametrize("taupe", [False, True])
def test_oem_field_round_preserves_numbered_drops_and_release_evidence(rig, fixed, taupe):  # noqa: F811
    fixed.table["contest_stones"] = True
    stones = FIELD
    if taupe:
        fixed.table["contest_third"] = "taupe"
        stones = [("green", [196, -77]), ("red", [152, -157]), ("brown", [228, -167])]
    slots = _approve(rig, fixed, stones)
    result = _wait(rig)
    assert result["phase"] == "completed", result["message"]
    assert [item["state"] for item in result["batch"]["items"]] == ["completed"] * 3, result["batch"]["items"]
    assert CMD_WRITE_POS in rig.sim.history
    assert fixed.release_count == fixed.grasp_attempts == 3
    for (color, source, actual), slot, stone in zip(fixed.releases, slots, stones, strict=True):
        assert color == slot["color"] == stone[0] and source == stone[1]
        assert math.dist(actual, slot["xy"]) + fixed.table["stone_radius_mm"] < 45
