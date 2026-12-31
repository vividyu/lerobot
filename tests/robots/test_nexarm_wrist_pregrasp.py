"""A wrist hover model cannot take over other colours, handling or delivery."""

import json
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from studio.backend import color_vision as vision, seg_runtime, seg_train, seg_wrist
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


def test_use_raw_hover_only_even_if_descent_has_no_area_reference():
    task, _, _ = setup()
    raw = stone(320, 240)
    norm = raw.copy()
    engine = HoverModel([prediction()])
    args = dict(cfg=task.cfg, raw_frame=raw, segmenter=engine)
    for extra in (dict(pick_align=True), dict(delivery=True), dict(box=np.array([180, 100, 300, 300])),
                  dict(pregrasp=True, pick_align=True, descent_reference_area=12000)):
        assert not vision.inspect_wrist(norm, "green", **args, **extra).get("pregrasp_only")
    assert not vision.inspect_wrist(norm, "red", **args, pick_align=True, pregrasp=True).get("pregrasp_only")
    assert not engine.frames
    _, report = vision.correction_report(norm, task.cfg, "green", 0, pick_align=True, raw_frame=raw, segmenter=engine)
    assert report["pregrasp_only"] and report["detector"] == "yolo"
    assert len(engine.frames) == 1 and engine.frames[0] is raw
    with pytest.raises(ValueError, match="原图"):
        vision.correction_report(norm, task.cfg, "green", 0, pick_align=True, segmenter=engine)


@pytest.mark.parametrize("detections,reason", [
    ([], "missing"), ([prediction(color="red")], "missing"), ([prediction(color=None)], "missing"),
    ([prediction(score=.3)], "missing"), ([prediction(410, 320)], "missing"),
    ([prediction(278, axes=(30, 30)), prediction(362, axes=(30, 30))], "duplicate"),
    ([prediction(), prediction(color="obstacle")], "obstacle_overlap"),
])
def test_yolo_ambiguity_is_not_replaced_by_a_positive_colour_mask(detections, reason):
    task, sim, _ = setup()
    img = stone(320, 240)
    if reason == "duplicate":
        img.fill(145)
        for item in detections:
            cv2.fillPoly(img, [np.int32(item["points"])], (25, 65, 9))
    with pytest.raises(vision.WristVisionError) as err:
        vision.correction_report(img, task.cfg, "green", 0, pick_align=True, raw_frame=img,
                                 segmenter=HoverModel(detections))
    assert err.value.report["reject_code"] == reason and not sim.writes


def test_even_small_residual_gets_independent_confirmation():
    task, sim, _ = setup()
    task._last_hover_error = math.inf
    u, v = np.rint(task._pick_view(task.planner.tcp(sim.q)[2], sim.q)["wrist"]["center"]).astype(int)
    sim.wrist.render = lambda: stone(u, v)
    task.segmenter = HoverModel([prediction(u, v)], [prediction(u, v)])
    assert task._align(sim.q, PICK) is None
    a, b = task.segmenter.frames
    assert a is not b and not sim.writes


def test_confirmation_failure_when_binding_anchor_records_both_exposures():
    task, sim, _ = setup()
    task._last_hover_error = math.inf
    sim.wrist.render = lambda: stone(320, 190)
    task.segmenter = HoverModel([prediction(320, 190)], [])
    events = []
    task.samples = SimpleNamespace(record_wrist=lambda **kw: events.append(kw))
    with pytest.raises(vision.WristVisionError):
        task._align(sim.q, PICK)
    assert [event["frame_role"] for event in events] == ["first", "confirm"]
    assert events[1]["reject_code"] == "missing"
    assert task._hover_uv is None and not sim.writes


def test_unresolved_hover_does_not_use_blind_global_fallback():
    task, sim, _ = setup()
    sim.wrist.render = lambda: stone(320, 240)
    task.segmenter = HoverModel(*([[]] * 10))
    with pytest.raises(vision.WristVisionError):
        task.align(sim.q)
    assert len(task.segmenter.frames) >= 2 and not sim.writes and not sim.grasp_attempts
