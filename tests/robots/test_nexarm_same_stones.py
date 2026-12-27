"""R1 duplicate hues in calibrated, fully synthetic scenes. No camera or serial devices."""

import math
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from studio.backend import color_vision, photo_planner, seg_perception, seg_runtime, seg_train, table_vision
from studio.backend.color_task import NeighborChanged, check_neighbors, check_scene
from studio.backend.sort_round import for_color
from studio.backend.table_config import template
from studio.backend.table_geometry import DROP_RADIUS_MM
from studio.backend.table_sim import PAINT, TableSimulation
from tests.robots.test_nexarm_seg_runtime import Engine

pytestmark = pytest.mark.base
PAIR = [("green", [150, -90]), ("green", [225, -165])]
THREE = [("red", [230.3, -80]), ("green", [140.3, -80]), ("green", [185.3, -175])]
TOUCHING = [("red", [232, -80]), ("green", [142, -173]), ("green", [188, -173])]


def _scene(stones, color="green", *, adaptive=True):
    cfg = for_color(template("r1"), color)
    cfg["adaptive_pick"] = adaptive
    sim = TableSimulation(cfg, color)
    sim.set_stones(stones)
    return sim


def _observe(sim, engine=None):
    sample = table_vision.sample_front(sim.render_front, sim.table)
    view, runtime, board, quality = table_vision.prepare_front(sample, sim.cfg)
    seg_perception.apply(engine, sample, view, runtime, board, quality)
    return view, runtime


@pytest.mark.skipif(photo_planner.mj is None, reason="MuJoCo unavailable")
@pytest.mark.parametrize("segmented", [False, True])
def test_adaptive_lift_preserves_second_green_and_releases_exactly_one(segmented):
    sim = _scene(PAIR)
    if segmented:
        sim.segmenter = Engine()
    report = sim.run()
    assert report["phase"] == "completed", (report["step"], report["message"])
    assert sim.grasp_attempts == sim.release_count == 1
    color, source, placed = sim.releases[0]
    assert color == "green" and source in [xy for _, xy in PAIR]
    assert math.dist(placed, sim.table["fixed_drop"]["xy"]) + sim.table["stone_radius_mm"] < DROP_RADIUS_MM
    for stone, (_, original) in zip(sim.stones, PAIR, strict=True):
        if original != source:
            np.testing.assert_array_equal(stone["xy"], original)
    assert not sim.grasped and not report["possible_load"]


@pytest.mark.parametrize("segmented", [False, True])
def test_neighbour_outline_is_still_checked_during_lift(segmented):
    sim = _scene(PAIR)
    view, runtime = _observe(sim, Engine() if segmented else None)
    original = color_vision.scan(view, runtime, "green")
    target, neighbor = original["candidates"]
    lifted = color_vision.scan(
        view, runtime, "green", held_projection=(target["xy"], 1.2), reference=target,
    )
    assert "outline_mm" not in lifted["stone"]
    peer = next(item for item in lifted["items"] if not item.get("selected"))
    assert peer["outline_mm"] == neighbor["outline_mm"]
    check_neighbors(original, lifted, sim.cfg)
    # The same centre and radius cannot hide a rotation into the jaw path.
    peer["outline_mm"][0][0] += 60
    with pytest.raises(NeighborChanged):
        check_neighbors(original, lifted, sim.cfg)

    # If the target disappears, a projected tip near the remaining peer must
    # not reassign that peer or strip the neighbour's ground-plane geometry.
    remaining = min(PAIR, key=lambda row: math.dist(row[1], neighbor["xy"]))
    view, runtime = _observe(_scene([remaining]), Engine() if segmented else None)
    gone = color_vision.scan(
        view, runtime, "green", held_projection=(neighbor["xy"], 1.2), reference=target,
    )
    assert gone.get("stone_missing") and gone["stone"] is None
    assert gone["items"][0]["outline_mm"] == neighbor["outline_mm"]
    check_neighbors(original, gone, sim.cfg)


@pytest.mark.parametrize("adaptive", [False, True])
def test_separated_instances_survive_reordering_and_multiple_scans(adaptive):
    sim = _scene(THREE, "red", adaptive=adaptive)
    engine = Engine(lambda rows, call: list(reversed(rows)) if call % 2 else rows)
    view, runtime = _observe(sim, engine)
    red = color_vision.scan(view, runtime, "red")
    check_scene(red, cfg=sim.cfg)
    assert len(red["items"]) == 3 and red["stone"]["xy"] == pytest.approx(THREE[0][1], abs=2)
    green_cfg = for_color(runtime, "green")
    green_cfg["place"] = runtime["drop_zones"][1]
    green = color_vision.scan(view, green_cfg, "green")
    assert len(green["candidates"]) == 2
    for stone in green["candidates"]:
        color_vision.select_candidate(green, stone)
        assert len(stone["neighbors"]) == 1
        assert sum(bool(item.get("selected")) for item in green["items"]) == 1
    assert engine.calls == 3 and red["stone"]["selected"]


@pytest.mark.parametrize("gap", [0, -4])
def test_touching_same_hue_instances_become_one_local_obstacle(gap):
    view = np.full((120, 200, 3), 140, np.uint8)
    region = np.full(view.shape[:2], 255, np.uint8)
    rows = []
    for color, x in [("green", 10), ("green", 40 + gap), ("red", 150), ("green", 100)]:
        mask = np.zeros_like(region)
        mask[42:72, x : x + 30] = 255
        view[mask != 0] = PAINT[color]
        rows.append({"mask": mask, "color": color, "score": 0.92})
    for items in (rows, rows[::-1]):
        masks, unknown = seg_perception._fuse(view, {}, items, region)
        np.testing.assert_array_equal(masks["red"], rows[2]["mask"])
        np.testing.assert_array_equal(masks["green"], rows[3]["mask"])
        assert len(unknown) == 1
        assert all(cv2.pointPolygonTest(unknown[0], (x, 55), False) >= 0 for x in [25, 55])


@pytest.mark.skipif(
    not os.getenv("NEXARM_TEST_SEG_PACKAGE") or photo_planner.mj is None,
    reason="Requires synthetic R1 ONNX package and MuJoCo",
)
@pytest.mark.parametrize("stones", [THREE, TOUCHING, PAIR], ids=["spread", "touching", "same-colour"])
def test_real_onnx_delivers_only_one_target_and_leaves_peers_in_place(tmp_path, stones):
    store = seg_train.SegTrain(tmp_path)
    model = store.import_model(Path(os.environ["NEXARM_TEST_SEG_PACKAGE"]).read_bytes())
    color = stones[0][0]
    sim = _scene(stones, color)
    sim.segmenter = seg_runtime.Segmenter(store)
    store.activate(model["id"], sim.segmenter.prepare_loaded)
    report = sim.run()
    assert report["phase"] == "completed", (report["step"], report["message"])
    assert sim.grasp_attempts == sim.release_count == 1
    delivered, source, _ = sim.releases[0]
    assert delivered == color and (delivered, source) in stones
    distance = math.dist(sim.releases[0][2], sim.table["fixed_drop"]["xy"])
    assert distance + sim.table["stone_radius_mm"] < DROP_RADIUS_MM
    for stone, (_, xy) in zip(sim.stones, stones, strict=True):
        if xy != source:
            np.testing.assert_array_equal(stone["xy"], xy)
