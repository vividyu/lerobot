"""An active wrist pickup model covers every pickup height for its colours."""

import json
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from studio.backend import color_vision as vision, seg_runtime, seg_wrist
from studio.backend.sort_paths import ClearanceError
from tests.robots.test_nexarm_r13_hover import PICK, setup, stone
from tests.robots.test_nexarm_seg_train import _archive, _model, ort, store  # noqa: F401

pytestmark = pytest.mark.base


def test_scoped_selection_does_not_enable_full_wrist_or_front(store, ort):  # noqa: F811
    model = store.import_model(_archive({**_model(), "wrist_pick_colors": ["green"]}))
    key = model["id"]
    with pytest.raises(ValueError, match="全局"):
        store.activate(key)
    store.activate(key, target="wrist")
    full = store.import_model(_archive(_model()))["id"]
    store.activate(full)
    raw = json.loads((store.root / "selection.json").read_text(encoding="utf8"))
    assert raw["wrist_active"] == "opencv" and raw["wrist_pick_active"] == key
    status = store.status()
    assert status["active"] == full and status["wrist_active"] == key
    assert next(m for m in status["models"] if m["id"] == key)["wrist_pick_colors"] == ["green"]
    engine = seg_runtime.Segmenter(store)
    assert seg_wrist.active_model(engine, pregrasp_color="green") == key
    assert seg_wrist.active_model(engine) == seg_wrist.active_model(engine, pregrasp_color="red") == "opencv"
    store.activate("opencv", target="wrist")
    assert store.active("wrist") == "opencv" and store.status()["wrist_previous"] == key
    store.activate(key, target="wrist")
    store.activate(full, target="wrist")
    assert store.active("wrist") == full and seg_wrist.active_model(engine) == full


@pytest.mark.parametrize("colors", [[], ["red", "red"], ["obstacle"], [["green"]], "green"])
def test_bad_scope_is_not_general_purpose(store, ort, colors):  # noqa: F811
    with pytest.raises(ValueError, match="预抓模型"):
        store.import_model(_archive({**_model(), "wrist_pick_colors": colors}))


def prediction(x=320, y=240, color="green", score=0.95, axes=(65, 57)):
    return dict(color=color, score=score, points=cv2.ellipse2Poly((x, y), axes, 10, 0, 360, 10).tolist())


class HoverModel:
    def __init__(self, *results):
        self.frames = []
        self.results = iter(results)

    def active_wrist(self):
        return "b" * 32

    def wrist_pick_colors(self, key):
        return ("green",)

    def predict_wrist(self, image, key):
        self.frames.append(image)
        return next(self.results)


def test_use_raw_at_every_pickup_height_without_changing_other_colours_or_delivery():
    task, _, _ = setup()
    raw = stone(320, 240)
    norm = raw.copy()
    engine = HoverModel([prediction()], [prediction()], [prediction()])
    args = dict(cfg=task.cfg, raw_frame=raw, segmenter=engine)
    for extra in (dict(delivery=True), dict(box=np.array([180, 100, 300, 300]))):
        assert vision.inspect_wrist(norm, "green", **args, **extra)["detector"] == "opencv"
    assert vision.inspect_wrist(norm, "red", **args, pick_align=True, pregrasp=True)["detector"] == "opencv"
    assert not engine.frames
    _, report = vision.correction_report(norm, task.cfg, "green", 0, pick_align=True, raw_frame=raw, segmenter=engine)
    assert report["detector"] == "yolo"
    for area in (None, 12000):
        report = vision.inspect_wrist(norm, "green", **args, pick_align=True, descent_reference_area=area)
        assert report["ok"] and report["detector"] == "yolo"
    assert len(engine.frames) == 3 and all(frame is raw for frame in engine.frames)
    with pytest.raises(ValueError, match="原图"):
        vision.correction_report(norm, task.cfg, "green", 0, pick_align=True, segmenter=engine)


@pytest.mark.parametrize("detections,reason", [
    ([], "missing"), ([prediction(color="red")], "missing"), ([prediction(color=None)], "missing"),
    ([prediction(score=.3)], "missing"),
    ([prediction(), prediction(color="obstacle")], "obstacle_overlap"),
])
def test_yolo_ambiguity_is_not_replaced_by_a_positive_colour_mask(detections, reason):
    task, sim, _ = setup()
    img = stone(320, 240)
    with pytest.raises(vision.WristVisionError) as err:
        vision.correction_report(img, task.cfg, "green", 0, pick_align=True, raw_frame=img,
                                 segmenter=HoverModel(detections))
    assert err.value.report["reject_code"] == reason and not sim.writes


def test_small_residual_needs_only_one_raw_exposure():
    task, sim, _ = setup()
    task._last_hover_error = math.inf
    u, v = np.rint(task._pick_view(task.planner.tcp(sim.q)[2], sim.q)["wrist"]["center"]).astype(int)
    sim.wrist.render = lambda: stone(u, v)
    task.segmenter = HoverModel([prediction(u, v)])
    origin = task.planner.tcp(sim.q)[:2]
    assert task._align(sim.q, origin) is None
    assert len(task.segmenter.frames) == 1 and not sim.writes


def test_failed_yolo_observation_records_the_single_raw_exposure():
    task, sim, _ = setup()
    task._last_hover_error = math.inf
    sim.wrist.render = lambda: stone(320, 190)
    task.segmenter = HoverModel([])
    events = []
    task.samples = SimpleNamespace(record_wrist=lambda **kw: events.append(kw))
    with pytest.raises(vision.WristVisionError):
        task._align(sim.q, PICK)
    assert [event["frame_role"] for event in events] == ["first"]
    assert events[0]["reject_code"] == "missing" and not events[0]["confirm_captured"]
    assert events[0]["raw_frame"] is task.segmenter.frames[0]
    assert task._hover_uv is None and not sim.writes


def test_missing_yolo_does_not_switch_to_a_positive_colour_mask_or_move_the_wrist():
    task, sim, _ = setup()
    sim.wrist.render = lambda: stone(320, 240)
    task.segmenter = HoverModel([])
    original = list(task.scene["stone"]["xy"])
    task.align(sim.q)
    assert task.scene["stone"]["xy"] == original and not task.corrections
    assert len(task.segmenter.frames) == 1 and not sim.writes and not sim.grasp_attempts


def test_detected_obstacle_blocks_alignment_before_motion():
    task, sim, _ = setup()
    sim.wrist.render = lambda: stone(320, 240)
    task.segmenter = HoverModel([prediction(), prediction(color="obstacle")])
    with pytest.raises(ClearanceError, match="障碍物重叠"):
        task.align(sim.q)
    assert len(task.segmenter.frames) == 1 and not sim.writes and not sim.grasp_attempts
