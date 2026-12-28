"""The segmentation path has no authorization to open serial ports or move the arm."""

from __future__ import annotations

import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from studio.backend import seg_perception, seg_runtime, table_sim, table_vision
from studio.backend.color_sort import preview
from studio.backend.color_task import NeighborChanged, check_neighbors, check_scene
from studio.backend.server import ExternalJobManager, LogHub, create_app
from studio.backend.sort_round import SortRound, Unavailable, for_color
from studio.backend.table_config import template
from studio.backend.vision_samples import VisionSampleStore


def test_letterbox_decode_crops_to_original_coordinates():
    blob, padding = seg_runtime._letterbox(np.full((48, 96, 3), (15, 17, 22), np.uint8), 64)
    np.testing.assert_allclose(blob[0, :, 25, 25], np.array([22, 17, 15]) / 255)
    rows = np.zeros((1, 39, 84), np.float32)
    rows[0, :4, :2] = np.array([[32, 32, 32, 16]]).T
    rows[0, 5, :2] = [0.99, 0.96]
    rows[0, 7, :2] = 1
    proto = np.ones((1, 32, 16, 16), np.float32)
    masks = seg_runtime._decode([rows, proto], (48, 96, 3), 64, padding, False)
    assert len(masks) == 1 and masks[0]["color"] == "red"
    assert cv2.boundingRect(np.int32(masks[0]["points"])) == (24, 12, 48, 24)
    rows[0, 5, 0] = np.nan
    with pytest.raises(ValueError, match="异常"):
        seg_runtime._decode([rows, proto], (48, 96, 3), 64, padding, False)
    with pytest.raises(ValueError, match="异常"):
        seg_runtime._decode([rows, proto], (48, 96, 3), 64, padding, True)


@pytest.mark.base
def test_stone_nms_cannot_suppress_overlapping_or_disconnected_obstacles():
    image = np.full((64, 64, 3), 114, np.uint8)
    _, pad = seg_runtime._letterbox(image, 64)
    names = ["green", "red", "brown", "obstacle"]
    rows = np.zeros((1, 40, 84), np.float32)
    rows[0, :4, :3] = np.array([[32, 32, 32, 32]]).T
    rows[0, 4, 0] = 0.98
    rows[0, 7, 1:3] = [0.83, 0.79]
    rows[0, 8, 0] = 1
    rows[0, 9, 1:3] = 1
    proto = np.ones((1, 32, 16, 16), np.float32)
    proto[0, 1, :, 7:9] = -1
    results = seg_runtime._decode([rows, proto], image.shape, 64, pad, False, names)
    assert [obj["color"] for obj in results] == ["green", "obstacle", "obstacle"]
    assert [obj["score"] for obj in results] == pytest.approx([0.98, 0.83, 0.83])
    assert all(cv2.boundingRect(np.int32(o["points"]))[2] < 16 for o in results[1:])
    # A single contradictory anchor cannot authorize a stone pick.
    rows[0, 7, 0] = 0.93
    results = seg_runtime._decode([rows, proto], image.shape, 64, pad, False, names)
    assert len(results) == 1 and results[0]["color"] == "obstacle"
    assert results[0]["score"] == pytest.approx(0.93)
    for single, declared in [(False, None), (False, names[::-1]), (True, names)]:
        with pytest.raises(ValueError):
            seg_runtime._decode([rows, proto], image.shape, 64, pad, single, declared)
    for broken in (-0.02, 1.1, np.nan):
        rows[0, 5, 0] = broken
        with pytest.raises(ValueError, match="异常"):
            seg_runtime._decode([rows, proto], image.shape, 64, pad, False, names)


@pytest.mark.base
@pytest.mark.parametrize("classes", [["stone"], ["green", "red", "brown", "obstacle"]])
def test_live_inference_and_annotation_keep_model_kind(classes):
    single = len(classes) == 1
    info = {"id": "fixture", "imgsz": 64, "single_class": single, "classes": classes}
    rows = np.zeros((1, 36 + len(classes), 84), np.float32)
    rows[0, :4, 0] = [32, 32, 16, 16]
    rows[0, 3 + len(classes), 0] = 0.88
    rows[0, 4 + len(classes), 0] = 1
    proto = np.ones((1, 32, 16, 16), np.float32)
    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="image")], run=lambda *_: [rows, proto]
    )
    models = SimpleNamespace(
        runtime_stamp=lambda _: ("fixture",), load_runtime=lambda *_: (("fixture",), info, session)
    )
    engine = seg_runtime.Segmenter(models)
    engine.prepare_loaded(("fixture",), info, session)
    frame = np.full((64, 64, 3), (0, 150, 0), np.uint8)
    assert engine.predict(frame, "fixture")[0]["color"] == (None if single else "obstacle")
    assert engine.suggest(frame, "fixture")[0]["color"] == ("green" if single else "obstacle")


def test_one_to_one_never_counts_merged_instances_twice():
    a = {"points": [[1, 2], [10, 2], [10, 11], [1, 11]], "color": "green"}
    b = {"points": [[11, 2], [20, 2], [20, 11], [11, 11]], "color": "red"}
    both = {"points": [[1, 2], [20, 2], [20, 11], [1, 11]], "color": "brown"}
    result = seg_runtime.compare({"polygons": [a, b], "meta": {}}, [both])
    assert result["missing"] == result["wrong_color"] == 1
    assert result["extra"] == 0 and result["center_error_mm"] is None
    assert result["mean_iou"] == 0.5


class Engine:
    def __init__(self, change=None):
        self.calls = 0
        self.change = change

    def active(self):
        return "synthetic"

    def predict(self, image, model_id):
        self.calls += 1
        rows = []
        for color in seg_runtime.COLORS:
            paint = table_sim.PAINT[color]
            mask = cv2.inRange(image, paint, paint)
            contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            for contour in contours:
                if cv2.contourArea(contour) > 100:
                    rows.append({"color": color, "score": 0.93, "points": contour[:, 0].tolist()})
        return self.change(rows, self.calls) if self.change else rows


def sample_for(stones, shift=0):
    cfg = template("r1")
    sim = table_sim.TableSimulation(cfg)
    sim.shift = shift
    sim.set_stones(stones)
    return table_vision.sample_front(sim.render_front, cfg["table"]), cfg


SPREAD = [("green", [142, -173]), ("red", [232, -162]), ("brown", [180, -83])]


@pytest.mark.parametrize("shift", [0, 5, -5])
def test_stationary_front_projection_with_camera_shift(shift):
    sample, cfg = sample_for(SPREAD, shift)
    engine = Engine()
    scene, view = preview(sample, cfg, "green", segmenter=engine)
    assert engine.calls == 3 and view["quality"]["segmentation"]["unknown"] == 0
    check_scene(scene)
    np.testing.assert_allclose(scene["stone"]["xy"], SPREAD[0][1], atol=3)
    assert len(scene["items"]) == 3


@pytest.mark.parametrize(
    "change",
    [
        lambda rows, _: rows[1:],
        lambda rows, _: [{**rows[0], "color": "red"}, *rows[1:]],
        lambda rows, _: [{**rows[0], "score": 0.40}, *rows[1:]],
    ],
)
def test_missed_conflicting_or_weak_predictions_retain_occupancy(change):
    sample, cfg = sample_for(SPREAD)
    scene, view = preview(sample, cfg, "green", segmenter=Engine(change))
    assert view["quality"]["segmentation"]["unknown"] >= 1
    assert scene["stone"] is None
    assert any(i.get("unverified") and i["color"] == "unknown" for i in scene["items"])


def test_neutral_neighbor_is_an_obstacle_even_if_both_detectors_miss_it():
    cfg = template("r1")
    sim = table_sim.TableSimulation(cfg)
    sim.set_stones([("green", [142, -173]), ("brown", [195, -173])])
    sim.stones[1]["paint"] = (52, 52, 52)
    sample = table_vision.sample_front(sim.render_front, cfg["table"])
    scene, _ = preview(sample, cfg, "green", segmenter=Engine())
    assert any(i.get("unverified") and i["color"] == "unknown" for i in scene["items"])
    with pytest.raises(ValueError):
        check_scene(scene)


def test_unverified_neighbor_can_gain_identity_but_cannot_disappear_move_or_lose_it():
    a = {"kind": "stone", "color": "unknown", "xy": [140, -80], "outer_radius_mm": 23, "unverified": True}
    b = {**a, "color": "red", "unverified": False}
    check_neighbors({"items": [a]}, {"items": [b]})
    for measured in ([], [{**b, "xy": [145, -80]}], [{**b, "outer_radius_mm": 27}]):
        with pytest.raises(NeighborChanged):
            check_neighbors({"items": [a]}, {"items": measured})
    with pytest.raises(NeighborChanged):
        check_neighbors({"items": [b]}, {"items": [a]})


def test_touching_does_not_authorize_pick_and_prefers_free_stone():
    stones = [("green", [142, -173]), ("red", [188, -173]), ("brown", [220, -84])]
    sample, cfg = sample_for(stones)
    scene, _ = preview(sample, cfg, "green", segmenter=Engine())
    with pytest.raises(ValueError):
        check_scene(scene)
    batch = SortRound(cfg, ["green", "red", "brown"])
    assert batch.prefer(batch.items, scene)["color"] == "brown"
    other, _ = preview(sample, for_color(cfg, "brown"), "brown", segmenter=Engine())
    check_scene(other)


def test_disagreement_or_timeout_never_uses_old_prediction(monkeypatch):
    sample, cfg = sample_for(SPREAD)
    with pytest.raises(table_vision.ExposureError):
        preview(sample, cfg, "green", segmenter=Engine(lambda rows, n: rows if n == 1 else []))
    with pytest.raises(table_vision.ExposureError):
        preview(sample.frame, cfg, "green", segmenter=Engine())
    view, runtime, board, quality = table_vision.prepare_front(sample, cfg)
    clock = iter([1.0, 2.0])
    monkeypatch.setattr(seg_perception, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    with pytest.raises(ValueError, match="超时"):
        seg_perception.apply(Engine(), sample, view, runtime, board, quality)
    assert "_seg_masks" not in runtime


def test_resume_never_repeats_a_confirmed_drop_or_ignores_a_changed_slot():
    cfg = template("r1")
    batch = SortRound(cfg, ["green", "red", "brown"])
    slot = cfg["table"]["destinations"][2]

    def perform(i):
        if i["number"] != 3:
            raise Unavailable("贴靠")
        batch.remember(slot, {"cleared": True, "landed_xy": slot["xy"]}, 20)

    batch.run(perform, lambda: None, lambda **kwargs: None)
    assert batch.snapshot()["can_resume"]
    with pytest.raises(ValueError):
        batch.resume(["green", "red"])
    new = batch.resume(["green", "red", "brown"])
    assert new.id == batch.id and new.resuming
    observation = {**slot, "state": "occupied", "observed_xy": slot["xy"]}
    new.verify_delivered([observation], 3)
    for patch in [{"state": "unknown"}, {"color": "green"}, {"observed_xy": [0, 0]}]:
        with pytest.raises(ValueError):
            new.verify_delivered([{**observation, **patch}], 3)
    performed = []
    new.run(lambda row: performed.append(row["number"]), lambda: None, lambda **kwargs: None)
    assert performed == [1, 2]
    assert not new.snapshot().get("can_resume")


def test_capture_suggest_and_model_mutex_without_robot(tmp_path: Path, monkeypatch):
    app = create_app(auto_connect_on_startup=False, audit_log_path=None, seg_root=tmp_path / "seg")
    sort = app.state.color_sort
    sort.load_marker = tmp_path / "no_load"
    sort.hardware = lambda: SimpleNamespace(front_cam=5)
    sample, cfg = sample_for(SPREAD)
    cfg["table"]["surveyed"] = True
    sort.state["config"] = cfg
    monkeypatch.setattr(sort, "require_saved", lambda cfg: None)

    @contextmanager
    def acquire(device):
        assert device == 5
        yield SimpleNamespace(next_frame=lambda after: (time.perf_counter(), sample.frame))

    sort.cameras.acquire = acquire
    monkeypatch.setattr(sort.bus, "launch_sort", lambda *_: pytest.fail("unexpected motion"))
    with TestClient(app) as client:
        response = client.post("/api/seg/capture", json={"session": "test-front", "split": "train"})
        assert response.status_code == 200, response.text
        raw = response.json()
        assert raw["meta"]["camera"] == "front"
        assert raw["meta"]["calibration_id"] and "projection" in raw["meta"]
        url = f"/api/seg/samples/{raw['id']}/suggest"
        assert client.post(url, json={"model_id": "opencv"}).status_code == 200
        assert client.post(url, json={"model_id": "missing"}).status_code == 409
        assert not app.state.seg_data.sample(raw["id"])["reviewed"]
        assert client.post("/api/jobs/start", json={"kind": "yolo_train", "params": {}}).status_code == 409
        sort.load_marker.touch()
        assert client.post("/api/seg/activate", json={"model_id": "opencv"}).status_code == 409
        assert not client.get("/api/jobs/status").json()["running"]


def test_last_front_exposure_archived_with_wrist_event(tmp_path):
    sample, cfg = sample_for(SPREAD)
    _, _, board, quality = table_vision.prepare_front(sample, cfg)
    store = VisionSampleStore(tmp_path, enabled=True, min_free_bytes=0)
    try:
        event = store.record_wrist(
            step="test",
            frame_role="first",
            color="green",
            raw_frame=sample.frame,
            norm_frame=sample.frame,
            front_frame=sample.frame,
            front_context={"board": board, "quality": quality},
        )
        assert store.flush(5) and event
        folder = next(tmp_path.glob(f"*/{event}"))
        np.testing.assert_array_equal(cv2.imread(str(folder / "raw_front.png")), sample.frame)
    finally:
        store.close()


def test_training_blocks_device_requests_before_any_motion(tmp_path, monkeypatch):
    app = create_app(auto_connect_on_startup=False, audit_log_path=None, seg_root=tmp_path / "seg")
    monkeypatch.setattr(
        ExternalJobManager, "status", lambda _: {"kind": "yolo_train", "running": True, "uses_camera": False}
    )
    with TestClient(app) as client:
        for path in (
            "motion/jog",
            "motion/gripper",
            "motion/move-pose",
            "trajectories/play",
            "pick/start",
            "photo-pose/plan",
            "photo-pose/execute",
            "color-sort/auto",
        ):
            r = client.post("/api/" + path, json={})
            assert r.status_code == 409 and "训练中" in r.json()["detail"]
        assert client.post("/api/seg/activate", json={"model_id": "opencv"}).status_code == 409
        assert client.post("/api/jobs/stop").status_code == 200


def test_training_exclusive_until_registration_finishes():
    entered, release = threading.Event(), threading.Event()
    jobs = ExternalJobManager(LogHub())

    def finish(rc, stopped):
        assert rc == 0 and not stopped
        entered.set()
        release.wait(5)

    cmd = [sys.executable, "-c", "print('ok')"]
    jobs.start("yolo_train", cmd, on_exit=finish)
    try:
        assert entered.wait(5) and jobs.status()["running"]
        with pytest.raises(RuntimeError):
            jobs.start("train", cmd)
    finally:
        release.set()
